"""Retrieval evaluation: Recall@K, Precision@K and MRR for each index backend, plus refusals.

Usage:
    python -m document_search.evaluation --docs data/samples --eval-set data/eval/eval_set.json
    python -m document_search.evaluation --llm   # also ask the LLM (uses the API key, costs money)

Relevance is defined by text, not by chunk id, so the eval set survives changes to
chunking: a chunk is relevant if it comes from the given file and contains the
given substring.

Each question has a language (``q_lang``) and a target corpus (``corpus``: ru, en or
ky, defaulting to ru). Every corpus folder gets its own index, and metrics are also
reported per scenario ``q_lang->corpus`` (e.g. ``ky->ru``) with the distribution of
top-1 similarity scores, to check whether one MIN_SCORE fits every language pair.
The backend comparison runs on the ru corpus questions only; --llm runs every case.

Questions marked ``"answerable": false`` have no answer in the documents. They are left
out of the ranking metrics and measure refusals instead: CorrectRefusal is the share of
them that get no answer, FalseRefusal the share of answerable questions that get none.
Without --llm a refusal means no chunk cleared MIN_SCORE; with --llm it means the full
RAG pipeline returned no answer.

With --llm every case also gets answer-level checks: citation hit (at least one cited
chunk is relevant), citations pointing outside the retrieved set, answer language vs
question language, and a literal check of the short ``answer_must_contain`` facts
(numbers, e-mails, names). The run uses temperature 0 where the model accepts it, logs
the cumulative cost from the token usage the API returns, and stops once it passes
--max-cost. Calls are spaced at least --llm-delay seconds apart (free-tier rate limits;
default 6.5 s for gemini, 0 otherwise). A rate-limit error (HTTP 429) is retried after a
wait at most --rate-limit-retries times; other errors are never retried beyond the SDK's
own per-call retries.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from document_search.config import get_settings
from document_search.generation import (
    BaseLLMClient,
    LLMError,
    build_llm_client,
    detect_language,
    generate_answer,
    split_no_answer,
)
from document_search.ingestion import Chunk, ingest_document
from document_search.retrieval import (
    BaseEmbedder,
    SentenceTransformerEmbedder,
    create_index,
)
from document_search.retrieval.index import INDEX_BACKENDS


def chunk_key(chunk: Chunk) -> str:
    return f"{chunk.filename}#{chunk.chunk_index}"


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / k


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, key in enumerate(retrieved, 1):
        if key in relevant:
            return 1.0 / rank
    return 0.0


DEFAULT_CORPUS = "ru"
DEFAULT_CORPORA = {
    "ru": Path("data/samples"),
    "en": Path("data/samples_en"),
    "ky": Path("data/samples_ky"),
}


@dataclass
class EvalCase:
    question: str
    relevant: set[str]
    answerable: bool = True
    q_lang: str = DEFAULT_CORPUS
    corpus: str = DEFAULT_CORPUS
    id: str = ""
    # Expected facts from ``answer_must_contain`` (some literal, some descriptions).
    facts: list[str] = field(default_factory=list)

    @property
    def scenario(self) -> str:
        """Question language -> corpus language, e.g. ``ky->ru``."""
        return f"{self.q_lang}->{self.corpus}"


def load_cases(path: Path, chunks: list[Chunk] | dict[str, list[Chunk]]) -> list[EvalCase]:
    """Load the eval set. ``chunks`` is one corpus (a list, taken as ``ru``) or
    a mapping corpus -> chunks; each question is matched against its own corpus.
    Entries without ``q_lang``/``corpus`` default to ``ru``. An unanswerable question
    may list several corpora (``"corpus": ["ky", "ru"]``): it then becomes one case per
    corpus, i.e. one per scenario."""
    by_corpus = chunks if isinstance(chunks, dict) else {DEFAULT_CORPUS: chunks}
    cases = []
    for number, item in enumerate(json.loads(path.read_text(encoding="utf-8")), 1):
        q_lang = item.get("q_lang", DEFAULT_CORPUS)
        corpus = item.get("corpus", DEFAULT_CORPUS)
        case_id = item.get("id") or f"q{number:02d}"
        facts = list(item.get("answer_must_contain", []))
        if item.get("answerable", True) is False:
            if item.get("relevant"):
                raise ValueError(
                    f"Unanswerable question lists relevant chunks: {item['question']!r}"
                )
            names = corpus if isinstance(corpus, list) else [corpus]
            for name in names:
                cid = f"{case_id}@{name}" if len(names) > 1 else case_id
                cases.append(EvalCase(item["question"], set(), False, q_lang, name, cid, facts))
            continue
        targets = corpus if isinstance(corpus, list) else [corpus]
        if len(targets) != 1:
            raise ValueError(f"An answerable question targets one corpus: {item['question']!r}")
        corpus = targets[0]
        if corpus not in by_corpus:
            raise ValueError(f"Unknown corpus {corpus!r} for: {item['question']!r}")
        relevant = {
            chunk_key(c)
            for spec in item["relevant"]
            for c in by_corpus[corpus]
            if c.filename == spec["filename"] and spec["contains"] in c.text
        }
        if not relevant:
            raise ValueError(f"No chunk matches the relevance spec for: {item['question']!r}")
        cases.append(EvalCase(item["question"], relevant, True, q_lang, corpus, case_id, facts))
    return cases


def refusal_metrics(refused: list[bool], cases: list[EvalCase]) -> dict:
    """CorrectRefusal over unanswerable cases, FalseRefusal over answerable ones."""
    by_kind = {
        kind: [r for r, c in zip(refused, cases, strict=True) if c.answerable is not kind]
        for kind in (True, False)
    }
    metrics = {}
    if by_kind[True]:
        metrics["CorrectRefusal"] = float(np.mean(by_kind[True]))
    if by_kind[False]:
        metrics["FalseRefusal"] = float(np.mean(by_kind[False]))
    return metrics


def evaluate(
    embedder: BaseEmbedder,
    chunks: list[Chunk],
    cases: list[EvalCase],
    ks: list[int],
    backends: list[str],
    min_score: float | None = None,
) -> dict:
    """Ranking metrics over answerable cases; with ``min_score``, retrieval-level refusals."""
    vectors = embedder.embed_documents([c.text for c in chunks])
    query_vectors = [embedder.embed_query(case.question) for case in cases]
    max_k = max(ks)
    answerable = [c for c in cases if c.answerable]
    report: dict = {
        "chunks": len(chunks),
        "questions": len(answerable),
        "unanswerable": len(cases) - len(answerable),
        "min_score": min_score,
        "backends": {},
    }

    for backend in backends:
        index = create_index(backend)
        index.add(vectors, chunks)
        start = time.perf_counter()
        hits = [index.search(q, max_k) for q in query_vectors]
        elapsed_ms = (time.perf_counter() - start) * 1000
        rankings = [
            [chunk_key(r.chunk) for r in h]
            for h, c in zip(hits, cases, strict=True)
            if c.answerable
        ]

        metrics = {
            "MRR": float(
                np.mean(
                    [
                        reciprocal_rank(r, c.relevant)
                        for r, c in zip(rankings, answerable, strict=True)
                    ]
                )
            )
        }
        for k in ks:
            metrics[f"Recall@{k}"] = float(
                np.mean(
                    [
                        recall_at_k(r, c.relevant, k)
                        for r, c in zip(rankings, answerable, strict=True)
                    ]
                )
            )
            metrics[f"Precision@{k}"] = float(
                np.mean(
                    [
                        precision_at_k(r, c.relevant, k)
                        for r, c in zip(rankings, answerable, strict=True)
                    ]
                )
            )
        not_refused = []
        if min_score is not None:
            # Refused at retrieval level: no chunk clears the threshold, so the LLM never runs.
            refused = [not any(r.score >= min_score for r in h) for h in hits]
            metrics.update(refusal_metrics(refused, cases))
            not_refused = [
                c.question
                for r, c in zip(refused, cases, strict=True)
                if not c.answerable and not r
            ]
        report["backends"][backend] = {
            "metrics": metrics,
            "avg_search_ms": elapsed_ms / len(cases),
            "misses_at_1": [
                c.question
                for r, c in zip(rankings, answerable, strict=True)
                if r[:1] and r[0] not in c.relevant
            ],
            "not_refused": not_refused,
        }
    return report


def _score_stats(scores: list[float]) -> dict | None:
    if not scores:
        return None
    return {
        "min": float(np.min(scores)),
        "median": float(np.median(scores)),
        "max": float(np.max(scores)),
    }


def _group_metrics(rows: list[dict], ks: list[int], min_score: float | None) -> dict:
    """Ranking, refusal and top-1 score metrics for one group of per-question rows."""
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    metrics: dict = {}
    if answerable:
        metrics["MRR"] = float(np.mean([r["rr"] for r in answerable]))
        for k in ks:
            metrics[f"Recall@{k}"] = float(np.mean([r[f"recall@{k}"] for r in answerable]))
    if min_score is not None:
        cases = [EvalCase("", set(), r["answerable"]) for r in rows]
        metrics.update(refusal_metrics([r["refused"] for r in rows], cases))
    return {
        "questions": len(answerable),
        "unanswerable": len(unanswerable),
        "metrics": metrics,
        "top1_score_answerable": _score_stats([r["top1_score"] for r in answerable]),
        "top1_score_unanswerable_max": (
            max(r["top1_score"] for r in unanswerable) if unanswerable else None
        ),
    }


def evaluate_scenarios(
    embedder: BaseEmbedder,
    chunks_by_corpus: dict[str, list[Chunk]],
    cases: list[EvalCase],
    ks: list[int],
    min_score: float | None = None,
) -> dict:
    """Search every question in its own corpus' index and report metrics per
    scenario (``q_lang->corpus``) and overall, plus top-1 score distributions,
    so one MIN_SCORE can be checked against every language pair."""
    max_k = max(ks)
    indexes = {}
    start = time.perf_counter()
    for corpus, chunks in chunks_by_corpus.items():
        if chunks:
            index = create_index("numpy")
            index.add(embedder.embed_documents([c.text for c in chunks]), chunks)
            indexes[corpus] = index
    index_s = time.perf_counter() - start

    rows = []
    query_s = 0.0
    for case in cases:
        if case.corpus not in indexes:
            raise ValueError(f"No documents for corpus {case.corpus!r}: {case.question!r}")
        start = time.perf_counter()
        hits = indexes[case.corpus].search(embedder.embed_query(case.question), max_k)
        query_s += time.perf_counter() - start
        ranking = [chunk_key(h.chunk) for h in hits]
        row = {
            "question": case.question,
            "scenario": case.scenario,
            "answerable": case.answerable,
            "top1": ranking[0] if ranking else None,
            "top1_score": float(hits[0].score) if hits else 0.0,
            "refused": min_score is not None and not any(h.score >= min_score for h in hits),
        }
        if case.answerable:
            row["rr"] = reciprocal_rank(ranking, case.relevant)
            for k in ks:
                row[f"recall@{k}"] = recall_at_k(ranking, case.relevant, k)
            row["hit_at_1"] = bool(ranking[:1]) and ranking[0] in case.relevant
        rows.append(row)

    scenarios = sorted({r["scenario"] for r in rows})
    return {
        "min_score": min_score,
        "corpus_chunks": {c: len(ch) for c, ch in chunks_by_corpus.items()},
        # Wall-clock on this machine: embedding every corpus, and embed + search per question.
        "timing": {
            "index_all_corpora_s": index_s,
            "query_mean_ms": query_s * 1000 / len(cases) if cases else 0.0,
        },
        "scenarios": {
            s: _group_metrics([r for r in rows if r["scenario"] == s], ks, min_score)
            for s in scenarios
        },
        "overall": _group_metrics(rows, ks, min_score),
        "cases": rows,
    }


# --- LLM-level evaluation -------------------------------------------------------

LANGUAGE_NAMES = {"ru": "Russian", "en": "English", "ky": "Kyrgyz"}

# Assumed list prices in USD per 1M (input, output) tokens. Not fetched from the
# provider: check the current price list and override with --price-in/--price-out.
PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
}

_CITATION_MARKER = re.compile(r"\[(\d+)\]")
_LATIN_LETTER = re.compile(r"[a-z]", re.IGNORECASE)
_SPACE_IN_NUMBER = re.compile(r"(?<=\d)\s+(?=\d)")
_ERROR_CODES_THAT_STOP_THE_RUN = {"auth", "quota", "model"}
# Requests per minute on the free tiers are small: ~6.5 s apart stays under 10 RPM.
DEFAULT_LLM_DELAY_S = {"gemini": 6.5}
# Free tiers count every HTTP request against a small daily quota (Gemini: 20/day per
# model), so for these providers the SDK makes exactly one request per call (our
# RateLimiter still retries 429) and a hung call fails after at most this many seconds.
QUOTA_LIMITED_PROVIDERS = {"gemini"}
QUOTA_LIMITED_TIMEOUT_S = 60.0


def eval_client_options(provider: str, timeout_s: float) -> dict:
    """SDK retries and timeout for the --llm evaluation client."""
    if provider in QUOTA_LIMITED_PROVIDERS:
        return {"max_retries": 0, "timeout_s": min(timeout_s, QUOTA_LIMITED_TIMEOUT_S)}
    return {"max_retries": 2, "timeout_s": timeout_s}


class RateLimiter:
    """Keeps LLM calls at least ``min_interval_s`` apart and retries HTTP 429 a few times.

    ``sleep`` and ``clock`` are injectable so tests run without waiting."""

    def __init__(
        self,
        min_interval_s: float = 0.0,
        retries: int = 3,
        retry_wait_s: float = 30.0,
        sleep=time.sleep,
        clock=time.monotonic,
        log=None,
    ) -> None:
        self.min_interval_s, self.retries, self.retry_wait_s = min_interval_s, retries, retry_wait_s
        self.sleep, self.clock, self.log = sleep, clock, log
        self._last: float | None = None
        self.rate_limit_retries = 0  # total retries over the run, for the report

    def _wait_turn(self) -> None:
        if self._last is not None:
            remaining = self.min_interval_s - (self.clock() - self._last)
            if remaining > 0:
                self.sleep(remaining)
        self._last = self.clock()

    def call(self, fn, *args):
        """Run ``fn(*args)``; on LLMError('rate_limit') wait and retry, at most ``retries`` times."""
        for attempt in range(self.retries + 1):
            self._wait_turn()
            try:
                return fn(*args)
            except LLMError as exc:
                if exc.code != "rate_limit" or attempt == self.retries:
                    raise
                wait = self.retry_wait_s * (attempt + 1)
                self.rate_limit_retries += 1
                if self.log is not None:
                    self.log(
                        f"rate limited (429); retry {attempt + 1}/{self.retries} in {wait:.0f}s"
                    )
                self.sleep(wait)
        raise AssertionError("unreachable")


def literal_facts(facts: list[str]) -> list[str]:
    """The facts that can be checked by substring: numbers, e-mails and words in the
    corpus scripts. English descriptions ("another day off") and refusal notes are not."""
    return [
        f
        for f in facts
        if not f.lower().startswith("refusal") and ("@" in f or not _LATIN_LETTER.search(f))
    ]


def _normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = _SPACE_IN_NUMBER.sub("", text)  # "4 500" == "4500", also no-break spaces
    return " ".join(text.split())


def fact_found(fact: str, text: str) -> bool:
    """``fact`` may list alternatives separated by " / " (e.g. "самолёт / учак")."""
    haystack = _normalize(text)
    return any(_normalize(alt) in haystack for alt in fact.split(" / ") if alt.strip())


def citations_outside(reply: str, n_sources: int) -> int:
    """[n] markers in the raw reply that point at no retrieved source."""
    return sum(1 for m in _CITATION_MARKER.finditer(reply) if not 1 <= int(m.group(1)) <= n_sources)


def reply_language(reply: str) -> str | None:
    """Language of the reply text, ignoring [n] markers and the NO_ANSWER prefix."""
    _, text = split_no_answer(reply)
    return detect_language(_CITATION_MARKER.sub(" ", text))


@dataclass
class CostTracker:
    """Cumulative spend from the token usage the API reports."""

    price_in: float  # USD per 1M input tokens
    price_out: float  # USD per 1M output tokens
    max_cost: float
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_calls: int = 0  # calls whose usage was missing and had to be estimated

    @property
    def cost(self) -> float:
        return (self.input_tokens * self.price_in + self.output_tokens * self.price_out) / 1e6

    @property
    def exceeded(self) -> bool:
        return self.cost > self.max_cost

    def add(self, usage: dict[str, int] | None, prompt_chars: int, reply_chars: int) -> None:
        if usage is None:
            # No usage from the provider: count conservatively (~2 chars per token).
            self.estimated_calls += 1
            usage = {"input_tokens": prompt_chars // 2, "output_tokens": reply_chars // 2}
        self.input_tokens += usage["input_tokens"]
        self.output_tokens += usage["output_tokens"]


class _RecordingLLM(BaseLLMClient):
    """Delegates to ``inner`` and keeps the raw reply, latency and prompt size of the last call."""

    def __init__(self, inner: BaseLLMClient) -> None:
        self.inner = inner
        self.provider, self.model = inner.provider, inner.model
        self.reset()

    def reset(self) -> None:
        self.called, self.reply, self.latency_s, self.prompt_chars = False, "", 0.0, 0

    def complete(self, system: str, user: str) -> str:
        self.called, self.prompt_chars = True, len(system) + len(user)
        start = time.perf_counter()
        try:
            self.reply = self.inner.complete(system, user)
        finally:
            self.latency_s = time.perf_counter() - start
        return self.reply


def _ratio(values: list[bool]) -> float | None:
    return float(np.mean(values)) if values else None


def llm_group_metrics(records: list[dict]) -> dict:
    """LLM-level metrics for one group of per-case records (errors are left out)."""
    done = [r for r in records if r["error"] is None]
    answerable = [r for r in done if r["answerable"]]
    unanswerable = [r for r in done if not r["answerable"]]
    answered = [r for r in answerable if not r["refused"]]
    with_reply = [r for r in done if r["language_match"] is not None]
    facts = [ok for r in answerable for ok in r["literal_facts"].values()]
    return {
        "cases": len(records),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "errors": len(records) - len(done),
        "CorrectRefusal": _ratio([r["refused"] for r in unanswerable]),
        "FalseRefusal": _ratio([r["refused"] for r in answerable]),
        "CitationHit": _ratio([r["citation_hit"] for r in answered]),
        "citations_outside_retrieved": sum(r["citations_outside"] for r in done),
        "LanguageMatch": _ratio([r["language_match"] for r in with_reply]),
        "LiteralFacts": _ratio(facts),
        "literal_facts_checked": len(facts),
        "input_tokens": sum(r["input_tokens"] or 0 for r in records),
        "output_tokens": sum(r["output_tokens"] or 0 for r in records),
        "mean_latency_s": _ratio([r["latency_s"] for r in records if r["llm_called"]]),
    }


def evaluate_answers(
    llm: BaseLLMClient,
    embedder: BaseEmbedder,
    chunks: list[Chunk] | dict[str, list[Chunk]],
    cases: list[EvalCase],
    top_k: int,
    min_score: float | None,
    cost: CostTracker | None = None,
    log=None,
    limiter: RateLimiter | None = None,
    checkpoint: Path | None = None,
    max_consecutive_errors: int | None = None,
) -> dict:
    """Run the full RAG pipeline on every case, each in its own corpus' index, and
    record the answer, refusal, citations, language and literal facts per case.

    Stops early (``aborted``) once ``cost`` passes its cap or the provider rejects the
    key, quota or model, or keeps rate-limiting after the retries: those errors would
    repeat on every remaining call.

    With ``checkpoint`` (a JSON-lines file), every finished case is appended to it and a
    later run with the same file skips the cases already done without an error, so a
    small daily quota can be spread over several days. The file is tied to one model,
    top_k and MIN_SCORE; a mismatch raises ValueError instead of mixing runs.

    ``max_consecutive_errors`` stops the run after that many LLM errors in a row (e.g.
    timeouts or 503s while the provider is overloaded): on a daily-quota free tier every
    failed request still counts, so it is better to stop and resume later."""
    limiter = limiter or RateLimiter(retries=0)
    run = {"model": f"{llm.provider}/{llm.model}", "top_k": top_k, "min_score": min_score}
    done = load_checkpoint(checkpoint, run) if checkpoint is not None else {}
    resumed = 0
    consecutive_errors = 0
    by_corpus = chunks if isinstance(chunks, dict) else {DEFAULT_CORPUS: chunks}
    indexes = {}
    for corpus, corpus_chunks in by_corpus.items():
        if corpus_chunks:
            index = create_index("numpy")
            index.add(embedder.embed_documents([c.text for c in corpus_chunks]), corpus_chunks)
            indexes[corpus] = index
    recorder = _RecordingLLM(llm)
    records: list[dict] = []
    aborted = None
    for number, case in enumerate(cases, 1):
        if cost is not None and cost.exceeded:
            aborted = f"cost ${cost.cost:.4f} passed the cap ${cost.max_cost:.2f}"
            break
        if case.corpus not in indexes:
            raise ValueError(f"No documents for corpus {case.corpus!r}: {case.question!r}")
        previous = done.get((case.id, case.scenario, case.question))
        if previous is not None:
            records.append(previous)
            resumed += 1
            if cost is not None and previous["llm_called"]:
                cost.add(
                    {"input_tokens": previous["input_tokens"] or 0,
                     "output_tokens": previous["output_tokens"] or 0},
                    0,
                    0,
                )  # fmt: skip
            continue
        results = indexes[case.corpus].search(
            embedder.embed_query(case.question), top_k, min_score=min_score
        )
        recorder.reset()
        llm.last_usage = None
        error = error_message = None
        try:
            answer = (
                limiter.call(generate_answer, recorder, case.question, results)
                if results
                else generate_answer(recorder, case.question, results)  # no LLM call
            )
        except LLMError as exc:
            error, answer = exc.code, None
            error_message = describe_llm_error(exc)
        usage = llm.last_usage if recorder.called else None
        if cost is not None and recorder.called:
            cost.add(usage, recorder.prompt_chars, len(recorder.reply))
        records.append(_answer_record(case, results, recorder, answer, error, usage))
        records[-1]["error_message"] = error_message
        if checkpoint is not None and error is None:
            with checkpoint.open("a", encoding="utf-8") as f:
                entry = {"run": run, "record": records[-1]}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if log is not None and recorder.called:
            spent = f", cumulative ${cost.cost:.4f}" if cost is not None else ""
            tokens = f"{usage['input_tokens']}/{usage['output_tokens']}" if usage else "?"
            log(
                f"[{number}/{len(cases)}] {case.id} {case.scenario}: "
                f"{recorder.latency_s:.1f}s, tokens in/out {tokens}{spent}"
                + (f", error {error}: {error_message}" if error else "")
            )
        if error in _ERROR_CODES_THAT_STOP_THE_RUN or (error == "rate_limit" and limiter.retries):
            aborted = f"LLM error '{error}' would repeat on every call"
            break
        consecutive_errors = consecutive_errors + 1 if error else 0
        if max_consecutive_errors and consecutive_errors >= max_consecutive_errors:
            aborted = (
                f"{consecutive_errors} LLM errors in a row (last: {error}); "
                "the provider looks unavailable, resume later"
            )
            break

    scenarios = sorted({r["scenario"] for r in records})
    report: dict = {
        "model": f"{llm.provider}/{llm.model}",
        "temperature": getattr(llm, "temperature", None),
        "top_k": top_k,
        "min_score": min_score,
        "aborted": aborted,
        "complete": aborted is None and len(records) == len(cases),
        "resumed_from_checkpoint": resumed,
        "min_interval_s": limiter.min_interval_s,
        "rate_limit_retries": limiter.rate_limit_retries,
        "scenarios": {
            s: llm_group_metrics([r for r in records if r["scenario"] == s]) for s in scenarios
        },
        "overall": llm_group_metrics(records),
        "records": records,
    }
    if cost is not None:
        report["cost"] = {
            "usd": cost.cost,
            "max_usd": cost.max_cost,
            "price_per_mtok": {"input": cost.price_in, "output": cost.price_out},
            "input_tokens": cost.input_tokens,
            "output_tokens": cost.output_tokens,
            "calls_with_estimated_usage": cost.estimated_calls,
        }
    return report


def describe_llm_error(exc: LLMError) -> str:
    """The error message plus the underlying SDK exception, e.g. HTTP status or timeout."""
    cause = exc.__cause__
    if cause is None:
        return str(exc)
    status = getattr(cause, "status_code", None)
    detail = f"{type(cause).__name__}" + (f" {status}" if status else "")
    return f"{exc} [{detail}]"


def load_checkpoint(path: Path, run: dict) -> dict[tuple[str, str, str], dict]:
    """Records saved by earlier runs, keyed by (case id, scenario, question); {} if the file is new."""
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry["run"] != run:
            raise ValueError(
                f"Checkpoint {path} was made with {entry['run']}, not {run}; "
                "use a new checkpoint file for a different model or settings."
            )
        record = entry["record"]
        done[(record["id"], record["scenario"], record["question"])] = record
    return done


def _answer_record(case, results, recorder, answer, error, usage) -> dict:
    reply = recorder.reply
    if not results:
        refusal = "retrieval"  # nothing cleared MIN_SCORE, the LLM was not called
    elif error is not None:
        refusal = None
    elif split_no_answer(reply.strip())[0]:
        refusal = "no_answer"
    elif not answer.answer_found:
        refusal = "no_citation"
    else:
        refusal = None
    cited = [chunk_key(r.chunk) for r in answer.citations] if answer else []
    expected_lang = LANGUAGE_NAMES.get(case.q_lang)
    detected = reply_language(reply) if reply.strip() else None
    answered = answer is not None and answer.answer_found
    return {
        "id": case.id,
        "scenario": case.scenario,
        "question": case.question,
        "answerable": case.answerable,
        "facts": case.facts,
        "relevant": sorted(case.relevant),
        "retrieved": [
            {
                "chunk": chunk_key(r.chunk),
                "score": float(r.score),
                "excerpt": " ".join(r.chunk.text.split())[:160],
            }
            for r in results
        ],
        "llm_called": recorder.called,
        "error": error,
        "reply": reply,
        "answer": answer.text if answer else "",
        "refused": error is None and not answered,
        "refusal_kind": refusal,
        "cited": cited,
        "citation_hit": bool(set(cited) & case.relevant) if case.answerable else None,
        "citations_outside": citations_outside(reply, len(results)),
        "expected_language": expected_lang,
        "answer_language": detected,
        "language_match": (detected == expected_lang) if detected is not None else None,
        "literal_facts": (
            {f: answered and fact_found(f, answer.text) for f in literal_facts(case.facts)}
            if case.answerable
            else {}
        ),
        "latency_s": recorder.latency_s if recorder.called else None,
        "input_tokens": usage["input_tokens"] if usage else None,
        "output_tokens": usage["output_tokens"] if usage else None,
    }


def _md_inline(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def answers_markdown(report: dict) -> str:
    """One section per case, for manual review of the model's answers."""
    lines = [
        "# LLM evaluation: answers for manual review",
        "",
        (
            f"- **Model:** `{report['model']}`, temperature {report['temperature']}, "
            f"top_k {report['top_k']}, MIN_SCORE {report['min_score']}"
        ),
        "- Generated by `python -m document_search.evaluation --llm --answers-md ...`.",
        (
            "- *Refused* = the pipeline showed no answer: `retrieval` (no chunk cleared MIN_SCORE, "
            "LLM not called), `no_answer` (the model replied NO_ANSWER) or `no_citation` "
            "(a reply without a valid [n] citation is discarded)."
        ),
        (
            "- *Literal facts* are substring checks of the short expected facts (numbers, e-mails, "
            "names); English descriptions in *Expected facts* are for the reviewer only."
        ),
        "",
    ]
    for r in report["records"]:
        lines += [f"## {r['id']} ({r['scenario']})", ""]
        lines.append(f"- **Question:** {r['question']}")
        kind = "answerable" if r["answerable"] else "unanswerable"
        facts = "; ".join(r["facts"]) if r["facts"] else "–"
        lines.append(f"- **Type:** {kind}. **Expected facts:** {facts}")
        if r["error"]:
            lines.append(f"- **LLM error:** `{r['error']}`")
        refused = f"yes ({r['refusal_kind']})" if r["refused"] else "no"
        if r["error"]:
            refused = "– (no reply)"
        lines.append(f"- **Refused:** {refused}")
        if r["answerable"] and r["error"] is None:
            hit = {True: "yes", False: "no", None: "–"}[r["citation_hit"]]
            lines.append(f"- **Citation hit:** {hit} (relevant: {', '.join(r['relevant'])})")
        if r["answer_language"] is not None:
            match = "yes" if r["language_match"] else "**NO**"
            lines.append(
                f"- **Language:** question {r['expected_language']}, "
                f"answer {r['answer_language']} → match {match}"
            )
        if r["literal_facts"]:
            checks = ", ".join(
                f"`{f}` {'✓' if ok else '✗'}" for f, ok in r["literal_facts"].items()
            )
            lines.append(f"- **Literal facts:** {checks}")
        if r["citations_outside"]:
            lines.append(f"- **Citations outside the retrieved set:** {r['citations_outside']}")
        if r["llm_called"]:
            lines.append(
                f"- **Latency / tokens:** {r['latency_s']:.1f} s, "
                f"{r['input_tokens'] if r['input_tokens'] is not None else '?'} in / "
                f"{r['output_tokens'] if r['output_tokens'] is not None else '?'} out"
            )
        lines += ["", "**Model's full answer:**", ""]
        reply = r["reply"].strip() if r["llm_called"] else "(LLM not called)"
        lines += ["> " + line if line else ">" for line in (reply or "(empty)").splitlines()]
        lines.append("")
        by_key = {x["chunk"]: x for x in r["retrieved"]}
        if r["cited"]:
            lines.append("**Citations:**")
            lines.append("")
            for key in r["cited"]:
                mark = " (relevant)" if key in r["relevant"] else ""
                lines.append(f"- `{key}`{mark}: {_md_inline(by_key[key]['excerpt'])}…")
            lines.append("")
    return "\n".join(lines)


def use_utf8_output() -> None:
    """Print UTF-8 regardless of the console code page: on a cp1251 Windows console
    or pipe, Kyrgyz letters (ң ө ү) would otherwise raise UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def load_corpus(folder: Path, max_chars: int, overlap_chars: int) -> list[Chunk]:
    """Chunk every .txt/.pdf in ``folder``; a missing folder is an empty corpus."""
    if not folder.is_dir():
        return []
    chunks: list[Chunk] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in {".txt", ".pdf"}:
            chunks.extend(
                ingest_document(
                    path.read_bytes(),
                    path.name,
                    max_chars=max_chars,
                    overlap_chars=overlap_chars,
                ).chunks
            )
    return chunks


def benchmark_latency(backends: list[str], n: int, dim: int, queries: int = 100) -> dict:
    """Search latency on random unit vectors; measures speed only, not quality."""
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(n, dim)).astype(np.float32)
    query_vectors = rng.normal(size=(queries, dim)).astype(np.float32)
    dummy = [Chunk("x", "x", None, i, 0, 0, "") for i in range(n)]
    result = {}
    for backend in backends:
        index = create_index(backend)
        index.add(vectors, dummy)
        index.search(query_vectors[0], 5)  # warm-up
        start = time.perf_counter()
        for q in query_vectors:
            index.search(q, 5)
        result[backend] = (time.perf_counter() - start) * 1000 / queries
    return result


def _print_report(report: dict, ks: list[int]) -> None:
    print(f"\nChunks: {report['chunks']}, questions: {report['questions']}")
    columns = ["MRR"] + [f"{m}@{k}" for k in ks for m in ("Recall", "Precision")]
    print(f"{'backend':8} " + " ".join(f"{c:>12}" for c in columns) + f" {'ms/query':>9}")
    for backend, data in report["backends"].items():
        values = " ".join(f"{data['metrics'][c]:12.3f}" for c in columns)
        print(f"{backend:8} {values} {data['avg_search_ms']:9.3f}")
    for backend, data in report["backends"].items():
        if data["misses_at_1"]:
            print(f"\n[{backend}] top-1 misses:")
            for question in data["misses_at_1"]:
                print(f"  - {question}")
    if report.get("unanswerable") and report.get("min_score") is not None:
        # Exact search: every backend refuses the same questions, so show one.
        data = next(iter(report["backends"].values()))
        _print_refusals(
            f"Retrieval refusals (MIN_SCORE={report['min_score']}, "
            f"{report['unanswerable']} unanswerable questions)",
            data["metrics"],
            data["not_refused"],
        )
    if "by_scenario" in report:
        _print_scenarios(report["by_scenario"], ks)
    if "llm_eval" in report:
        _print_llm_eval(report["llm_eval"])
    if "latency_benchmark" in report:
        bench = report["latency_benchmark"]
        print(f"\nLatency on {bench['n']} random {bench['dim']}-d vectors (ms/query):")
        for backend, ms in bench["ms_per_query"].items():
            print(f"  {backend:8} {ms:.3f}")


def _print_scenarios(data: dict, ks: list[int]) -> None:
    def fmt(value: float | None) -> str:
        return f"{value:.3f}" if value is not None else "-"

    sizes = ", ".join(f"{c}={n}" for c, n in data["corpus_chunks"].items())
    print(
        f"\nPer scenario (question lang -> corpus), chunks: {sizes}, MIN_SCORE={data['min_score']}"
    )
    columns = [f"Recall@{k}" for k in ks] + ["MRR", "CorrectRefusal", "FalseRefusal"]
    print(f"{'scenario':10} {'n':>3} {'unans':>5} " + " ".join(f"{c:>14}" for c in columns))
    groups = {**data["scenarios"], "overall": data["overall"]}
    for name, group in groups.items():
        values = " ".join(f"{fmt(group['metrics'].get(c)):>14}" for c in columns)
        print(f"{name:10} {group['questions']:3} {group['unanswerable']:5} {values}")
    print("\nTop-1 similarity score:")
    print(f"{'scenario':10} {'ans min':>8} {'median':>8} {'max':>8} {'unans max':>10}")
    for name, group in groups.items():
        stats = group["top1_score_answerable"] or {}
        print(
            f"{name:10} {fmt(stats.get('min')):>8} {fmt(stats.get('median')):>8} "
            f"{fmt(stats.get('max')):>8} {fmt(group['top1_score_unanswerable_max']):>10}"
        )


def _print_llm_eval(data: dict) -> None:
    def fmt(value: float | None) -> str:
        return f"{value:.3f}" if value is not None else "-"

    print(
        f"\nLLM-level evaluation with {data['model']} (temperature {data['temperature']}, "
        f"top_k {data['top_k']}, MIN_SCORE {data['min_score']}):"
    )
    columns = ["CorrectRefusal", "FalseRefusal", "CitationHit", "LanguageMatch", "LiteralFacts"]
    print(
        f"{'scenario':10} {'n':>3} {'unans':>5} {'err':>3} "
        + " ".join(f"{c:>14}" for c in columns)
        + f" {'cites out':>9}"
    )
    for name, group in {**data["scenarios"], "overall": data["overall"]}.items():
        values = " ".join(f"{fmt(group[c]):>14}" for c in columns)
        print(
            f"{name:10} {group['answerable']:3} {group['unanswerable']:5} {group['errors']:3} "
            f"{values} {group['citations_outside_retrieved']:9}"
        )
    for r in data["records"]:
        if not r["answerable"] and not r["refused"] and r["error"] is None:
            print(f"  answered but unanswerable: {r['id']} {r['question']}")
        elif r["answerable"] and r["refused"]:
            print(f"  refused but answerable ({r['refusal_kind']}): {r['id']} {r['question']}")
        elif r["error"]:
            print(f"  LLM error ({r['error']}): {r['id']} {r['question']}")
        if r["language_match"] is False:
            print(
                f"  language mismatch ({r['expected_language']} -> {r['answer_language']}): "
                f"{r['id']}"
            )
    if "cost" in data:
        cost = data["cost"]
        print(
            f"Tokens: {cost['input_tokens']} in / {cost['output_tokens']} out, "
            f"cost ${cost['usd']:.4f} (cap ${cost['max_usd']:.2f})"
        )
    if data["aborted"]:
        print(f"ABORTED: {data['aborted']}")


def _print_refusals(title: str, metrics: dict, not_refused: list[str]) -> None:
    print(f"\n{title}:")
    for name in ("CorrectRefusal", "FalseRefusal"):
        if name in metrics:
            print(f"  {name:15} {metrics[name]:.3f}")
    for question in not_refused:
        print(f"  not refused: {question}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--docs", type=Path, default=DEFAULT_CORPORA["ru"], help="the ru corpus folder"
    )
    parser.add_argument(
        "--corpus",
        action="append",
        default=[],
        metavar="LANG=DIR",
        help="corpus folder per language (repeatable); defaults: "
        + ", ".join(f"{lang}={path.as_posix()}" for lang, path in DEFAULT_CORPORA.items()),
    )
    parser.add_argument("--eval-set", type=Path, default=Path("data/eval/eval_set.json"))
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument(
        "--bench-n", type=int, default=50_000, help="0 disables the latency benchmark"
    )
    parser.add_argument("--out", type=Path, default=None, help="optional JSON report path")
    parser.add_argument(
        "--llm",
        action="store_true",
        help="also run every case through the configured LLM (one API call each, costs money)",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=0.10,
        help="--llm stops once the spend reported by the API passes this many USD",
    )
    parser.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    parser.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    parser.add_argument(
        "--llm-delay",
        type=float,
        default=None,
        help="--llm: minimum seconds between LLM calls (default: 6.5 for gemini, else 0)",
    )
    parser.add_argument(
        "--rate-limit-retries",
        type=int,
        default=3,
        help="--llm: retries after an HTTP 429, waiting 30 s, 60 s, ... (0 = none)",
    )
    parser.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=3,
        help="--llm: stop after this many LLM errors in a row, e.g. timeouts (0 = never)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="--llm: JSON-lines file; finished cases are saved there and skipped on re-runs",
    )
    parser.add_argument(
        "--answers-md", type=Path, default=None, help="with --llm: write every answer here"
    )
    parser.add_argument(
        "--model", default=None, help="embedding model to evaluate (default: EMBEDDING_MODEL)"
    )
    parser.add_argument(
        "--query-prefix",
        default=None,
        help='query prefix for --model (default: EMBEDDING_QUERY_PREFIX); "" for none',
    )
    parser.add_argument(
        "--passage-prefix",
        default=None,
        help='passage prefix for --model (default: EMBEDDING_PASSAGE_PREFIX); "" for none',
    )
    args = parser.parse_args(argv)
    use_utf8_output()

    settings = get_settings()
    # Overrides apply to this evaluation run only; the app keeps its configured model.
    model = args.model or settings.embedding_model
    query_prefix = (
        settings.embedding_query_prefix if args.query_prefix is None else args.query_prefix
    )
    passage_prefix = (
        settings.embedding_passage_prefix if args.passage_prefix is None else args.passage_prefix
    )
    corpus_dirs = {**DEFAULT_CORPORA, DEFAULT_CORPUS: args.docs}
    for spec in args.corpus:
        lang, sep, folder = spec.partition("=")
        if not sep or not lang or not folder:
            parser.error(f"--corpus expects LANG=DIR, got {spec!r}")
        corpus_dirs[lang] = Path(folder)
    chunks_by_corpus = {
        lang: load_corpus(folder, settings.chunk_max_chars, settings.chunk_overlap_chars)
        for lang, folder in corpus_dirs.items()
    }

    all_cases = load_cases(args.eval_set, chunks_by_corpus)
    # Backend comparison and --llm run on the ru corpus, as before the per-language split.
    chunks = chunks_by_corpus[DEFAULT_CORPUS]
    cases = [c for c in all_cases if c.corpus == DEFAULT_CORPUS]
    backends = list(INDEX_BACKENDS)
    embedder = SentenceTransformerEmbedder(
        model, query_prefix=query_prefix, passage_prefix=passage_prefix
    )
    start = time.perf_counter()
    dim = int(embedder.embed_query("warm-up").shape[0])  # loads the model
    model_load_s = time.perf_counter() - start
    report = evaluate(embedder, chunks, cases, args.k, backends, min_score=settings.min_score)
    report["by_scenario"] = evaluate_scenarios(
        embedder, chunks_by_corpus, all_cases, args.k, min_score=settings.min_score
    )
    if args.llm:
        price = PRICES_USD_PER_MTOK.get(settings.resolved_llm_model)
        price_in = args.price_in if args.price_in is not None else (price or (None, None))[0]
        price_out = args.price_out if args.price_out is not None else (price or (None, None))[1]
        if price_in is None or price_out is None:
            parser.error(
                f"--llm: no assumed price for {settings.resolved_llm_model!r}; "
                "pass --price-in and --price-out (USD per 1M tokens)"
            )
        options = eval_client_options(settings.llm_provider, settings.llm_timeout_s)
        llm = build_llm_client(
            settings.llm_provider,
            settings.llm_api_key(),
            settings.resolved_llm_model,
            settings.llm_effort,
            settings.llm_max_tokens,
            options["timeout_s"],
            temperature=0.0,
            max_retries=options["max_retries"],
        )

        def log(line: str) -> None:
            print(line, file=sys.stderr, flush=True)

        if llm is None:
            print("--llm: no LLM provider or API key configured; skipping the LLM evaluation.")
        else:
            report["llm_eval"] = evaluate_answers(
                llm,
                embedder,
                chunks_by_corpus,
                all_cases,
                settings.top_k,
                settings.min_score,
                cost=CostTracker(price_in, price_out, args.max_cost),
                log=log,
                limiter=RateLimiter(
                    min_interval_s=(
                        args.llm_delay
                        if args.llm_delay is not None
                        else DEFAULT_LLM_DELAY_S.get(settings.llm_provider, 0.0)
                    ),
                    retries=args.rate_limit_retries,
                    log=log,
                ),
                checkpoint=args.checkpoint,
                max_consecutive_errors=args.max_consecutive_errors,
            )
            if args.answers_md:
                args.answers_md.parent.mkdir(parents=True, exist_ok=True)
                args.answers_md.write_text(
                    answers_markdown(report["llm_eval"]) + "\n", encoding="utf-8"
                )
    report["embedding_model"] = model
    report["embedding_prefixes"] = {"query": query_prefix, "passage": passage_prefix}
    report["embedding_dim"] = dim
    report["model_load_s"] = model_load_s
    report["chunking"] = {
        "max_chars": settings.chunk_max_chars,
        "overlap_chars": settings.chunk_overlap_chars,
    }
    if args.bench_n > 0:
        report["latency_benchmark"] = {
            "n": args.bench_n,
            "dim": dim,
            "ms_per_query": benchmark_latency(backends, args.bench_n, dim),
        }

    _print_report(report, args.k)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
