import json

import pytest

from document_search.evaluation import (
    DEFAULT_CORPORA,
    CostTracker,
    EvalCase,
    RateLimiter,
    answers_markdown,
    benchmark_latency,
    citations_outside,
    eval_client_options,
    evaluate,
    evaluate_answers,
    evaluate_scenarios,
    fact_found,
    literal_facts,
    load_cases,
    load_corpus,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    reply_language,
)
from document_search.generation import LLMError
from document_search.ingestion import Chunk
from tests.test_generation import FakeLLM

RETRIEVED = ["a", "b", "c", "d"]


def test_recall_at_k():
    assert recall_at_k(RETRIEVED, {"b", "z"}, 1) == 0.0
    assert recall_at_k(RETRIEVED, {"b", "z"}, 2) == 0.5
    assert recall_at_k(RETRIEVED, {"a", "c"}, 3) == 1.0
    assert recall_at_k(RETRIEVED, set(), 3) == 0.0


def test_precision_at_k():
    assert precision_at_k(RETRIEVED, {"a", "c"}, 1) == 1.0
    assert precision_at_k(RETRIEVED, {"a", "c"}, 4) == 0.5
    assert precision_at_k(RETRIEVED, {"a"}, 0) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(RETRIEVED, {"a"}) == 1.0
    assert reciprocal_rank(RETRIEVED, {"c", "d"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RETRIEVED, {"z"}) == 0.0


CHUNKS = [
    Chunk("1", "hr.txt", None, 0, 0, 0, "Отпуск 28 календарных дней."),
    Chunk("1", "hr.txt", None, 1, 0, 0, "Удалённая работа два дня в неделю."),
    Chunk("2", "it.txt", None, 0, 0, 0, "Пароль менять каждые 90 дней."),
]


def test_load_cases_matches_by_text(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(
        json.dumps(
            [{"question": "q", "relevant": [{"filename": "it.txt", "contains": "90 дней"}]}]
        ),
        encoding="utf-8",
    )
    assert load_cases(path, CHUNKS)[0].relevant == {"it.txt#0"}


def test_load_cases_rejects_stale_spec(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(
        json.dumps([{"question": "q", "relevant": [{"filename": "it.txt", "contains": "нет"}]}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_cases(path, CHUNKS)


def test_evaluate_both_backends_agree(embedder):
    pytest.importorskip("faiss")
    cases = [
        EvalCase("пароль менять 90 дней", {"it.txt#0"}),
        EvalCase("отпуск 28 дней", {"hr.txt#0"}),
    ]
    report = evaluate(embedder, CHUNKS, cases, [1, 3], ["numpy", "faiss"])
    numpy_metrics = report["backends"]["numpy"]["metrics"]
    assert numpy_metrics == report["backends"]["faiss"]["metrics"]
    assert numpy_metrics["MRR"] == 1.0 and numpy_metrics["Recall@1"] == 1.0


def test_load_cases_accepts_unanswerable_questions(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(
        json.dumps(
            [
                {"question": "q", "relevant": [{"filename": "it.txt", "contains": "90 дней"}]},
                {"question": "бюджет на корпоратив?", "answerable": False, "relevant": []},
            ]
        ),
        encoding="utf-8",
    )
    cases = load_cases(path, CHUNKS)
    assert [c.answerable for c in cases] == [True, False]
    assert cases[1].relevant == set()


def test_load_cases_rejects_unanswerable_with_relevant_spec(tmp_path):
    path = tmp_path / "eval.json"
    spec = [{"filename": "it.txt", "contains": "90 дней"}]
    path.write_text(
        json.dumps([{"question": "q", "answerable": False, "relevant": spec}]), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        load_cases(path, CHUNKS)


MIXED_CASES = [
    EvalCase("пароль менять 90 дней", {"it.txt#0"}),
    EvalCase("отпуск 28 дней", {"hr.txt#0"}),
    EvalCase("квантовая хромодинамика", set(), answerable=False),
]


def test_evaluate_scores_refusals_and_keeps_ranking_on_answerable(embedder):
    report = evaluate(embedder, CHUNKS, MIXED_CASES, [1], ["numpy"], min_score=0.3)
    data = report["backends"]["numpy"]
    assert report["questions"] == 2 and report["unanswerable"] == 1
    # the unanswerable case does not drag the ranking metrics down
    assert data["metrics"]["MRR"] == 1.0
    assert data["metrics"]["CorrectRefusal"] == 1.0
    assert data["metrics"]["FalseRefusal"] == 0.0
    assert data["not_refused"] == []


def test_evaluate_without_min_score_reports_no_refusals(embedder):
    data = evaluate(embedder, CHUNKS, MIXED_CASES, [1], ["numpy"])["backends"]["numpy"]
    assert "CorrectRefusal" not in data["metrics"] and data["not_refused"] == []


def test_evaluate_answers_counts_rag_refusals(embedder):
    # Answers every question with a citation, so only empty retrieval can refuse.
    report = evaluate_answers(FakeLLM("Ответ [1]."), embedder, CHUNKS, MIXED_CASES, 3, 0.3)
    overall = report["overall"]
    assert (overall["CorrectRefusal"], overall["FalseRefusal"]) == (1.0, 0.0)
    unanswerable = report["records"][2]
    assert unanswerable["refusal_kind"] == "retrieval" and not unanswerable["llm_called"]

    # A model that never cites anything refuses everything, answerable or not.
    report = evaluate_answers(FakeLLM("Без ссылок."), embedder, CHUNKS, MIXED_CASES, 3, 0.0)
    assert (report["overall"]["CorrectRefusal"], report["overall"]["FalseRefusal"]) == (1.0, 1.0)
    assert [r["refusal_kind"] for r in report["records"]] == ["no_citation"] * 3


def test_evaluate_answers_records_llm_errors_and_stops_on_quota(embedder):
    llm = FakeLLM(error=LLMError("quota", "no credits"))
    report = evaluate_answers(llm, embedder, CHUNKS, MIXED_CASES, 3, 0.0)
    # A quota error would repeat on every call: the run stops after the first one.
    assert len(llm.calls) == 1 and "quota" in report["aborted"]
    assert [r["error"] for r in report["records"]] == ["quota"]
    assert report["overall"]["errors"] == 1 and report["overall"]["FalseRefusal"] is None


def test_evaluate_answers_keeps_going_after_a_transient_error(embedder):
    llm = FakeLLM(error=LLMError("network", "timeout"))
    report = evaluate_answers(llm, embedder, CHUNKS, MIXED_CASES, 3, 0.0)
    assert len(llm.calls) == 3 and report["aborted"] is None


def test_literal_facts_keep_numbers_emails_and_corpus_words():
    facts = [
        "28 календардык күн",
        "security@example.kg",
        "another day off",
        "yes, at own expense",
        "refusal: not covered by the documents",
        "9:00",
    ]
    assert literal_facts(facts) == ["28 календардык күн", "security@example.kg", "9:00"]


def test_fact_found_normalizes_numbers_case_and_alternatives():
    assert fact_found("4 500 сом", "Лимит — 4500 сом за ночь [1].")
    assert fact_found("4 500 сом", "Лимит 4 500 сом [1].")  # no-break space
    assert fact_found("0312 000 111", "Чалыңыз: 0312000111")
    assert fact_found("самолёт / учак", "Ошко учак менен барасыз [1].")
    assert fact_found("Самолёт", "на самолете")  # ё == е
    assert not fact_found("90 күн", "ар 60 күн сайын")


def test_citations_outside_and_reply_language():
    assert citations_outside("Ответ [1][4]. Ещё [0].", 3) == 2
    assert citations_outside("Ответ [1][3].", 3) == 0
    assert reply_language("NO_ANSWER: Документтерде мындай маалымат жок.") == "Kyrgyz"
    assert reply_language("Отпуск 28 дней [1].") == "Russian"


LLM_CASES = [
    EvalCase("пароль менять 90 дней", {"it.txt#0"}, id="ru-1", facts=["90 дней", "a note"]),
    # The relevant chunk is not the top hit the fake model cites: a citation miss.
    EvalCase("отпуск 28 дней", {"hr.txt#1"}, id="ru-2", facts=["35 дней"]),
    EvalCase(
        "сырсөздү ар 90 күн сайын алмаштыруу", {"hr_ky.txt#1"}, q_lang="ky", corpus="ky", id="ky-1"
    ),
    EvalCase("квантовая хромодинамика", set(), answerable=False, id="none-1"),
]


def test_evaluate_answers_scores_citations_language_and_facts(embedder):
    # A Russian answer citing [1] and an out-of-range [9] for every question.
    llm = FakeLLM("Пароль менять каждые 90 дней [1][9].")
    report = evaluate_answers(llm, embedder, BY_CORPUS, LLM_CASES, 2, 0.0)
    records = {r["id"]: r for r in report["records"]}

    ru1 = records["ru-1"]
    assert ru1["cited"] == ["it.txt#0"] and ru1["citation_hit"] is True
    assert ru1["citations_outside"] == 1
    assert ru1["literal_facts"] == {"90 дней": True}  # "a note" is not literal
    assert ru1["language_match"] is True
    assert "[9]" not in ru1["answer"] and "[9]" in ru1["reply"]

    assert records["ru-2"]["cited"] == ["hr.txt#0"] and records["ru-2"]["citation_hit"] is False
    assert records["ru-2"]["literal_facts"] == {"35 дней": False}
    # A Russian reply to a Kyrgyz question.
    ky = records["ky-1"]
    assert (ky["expected_language"], ky["answer_language"]) == ("Kyrgyz", "Russian")
    assert ky["language_match"] is False
    # Unanswerable but answered: a hallucination; no citation hit or facts are scored.
    none = records["none-1"]
    assert not none["refused"] and none["citation_hit"] is None and none["literal_facts"] == {}

    overall = report["overall"]
    assert overall["CorrectRefusal"] == 0.0 and overall["FalseRefusal"] == 0.0
    assert records["ky-1"]["cited"] == ["hr_ky.txt#1"]
    assert overall["CitationHit"] == pytest.approx(2 / 3)
    assert overall["citations_outside_retrieved"] == 4
    assert overall["LanguageMatch"] == pytest.approx(3 / 4)
    assert overall["LiteralFacts"] == 0.5 and overall["literal_facts_checked"] == 2
    assert set(report["scenarios"]) == {"ru->ru", "ky->ky"}
    assert report["scenarios"]["ky->ky"]["LanguageMatch"] == 0.0


def test_evaluate_answers_no_answer_reply_is_a_refusal_in_the_question_language(embedder):
    llm = FakeLLM("NO_ANSWER: Документтерде бул тууралуу маалымат жок.")
    report = evaluate_answers(llm, embedder, BY_CORPUS, LLM_CASES[2:], 2, 0.0)
    ky, none = report["records"]
    assert ky["refused"] and ky["refusal_kind"] == "no_answer"
    assert ky["language_match"] is True and ky["literal_facts"] == {}
    assert none["refused"] and report["overall"]["CorrectRefusal"] == 1.0


class MeteredLLM(FakeLLM):
    """FakeLLM that reports token usage like a real client."""

    def __init__(self, reply: str, usage: dict | None) -> None:
        super().__init__(reply)
        self.usage = usage

    def complete(self, system: str, user: str) -> str:
        self.last_usage = self.usage
        return super().complete(system, user)


def test_evaluate_answers_tracks_cost_and_stops_at_the_cap(embedder):
    llm = MeteredLLM("Ответ [1].", {"input_tokens": 400_000, "output_tokens": 10_000})
    cost = CostTracker(price_in=0.15, price_out=0.60, max_cost=0.10)
    logged = []
    report = evaluate_answers(
        llm, embedder, BY_CORPUS, LLM_CASES[:3], 2, 0.0, cost=cost, log=logged.append
    )
    # Each call costs $0.06 + $0.006 = $0.066: the cap is passed after the 2nd call.
    assert len(llm.calls) == 2 and "cap" in report["aborted"]
    assert report["cost"]["usd"] == pytest.approx(0.132)
    assert report["cost"]["input_tokens"] == 800_000
    assert report["records"][0]["input_tokens"] == 400_000
    assert report["overall"]["output_tokens"] == 20_000
    assert "cumulative $0.1320" in logged[-1]


def test_cost_tracker_estimates_missing_usage_conservatively():
    cost = CostTracker(price_in=1.0, price_out=1.0, max_cost=1.0)
    cost.add(None, prompt_chars=3000, reply_chars=400)
    assert (cost.input_tokens, cost.output_tokens, cost.estimated_calls) == (1500, 200, 1)


def test_answers_markdown_has_one_section_per_case(embedder):
    llm = FakeLLM("Ответ 90 дней [1].")
    report = evaluate_answers(llm, embedder, BY_CORPUS, LLM_CASES, 2, 0.0)
    text = answers_markdown(report)
    for case in LLM_CASES:
        assert f"## {case.id} ({case.scenario})" in text
    assert "> Ответ 90 дней [1]." in text and "`it.txt#0` (relevant)" in text
    assert "**Language:** question Kyrgyz, answer Russian → match **NO**" in text


def test_benchmark_latency_runs():
    result = benchmark_latency(["numpy"], n=100, dim=8, queries=3)
    assert result["numpy"] >= 0


KY_CHUNKS = [
    Chunk("3", "hr_ky.txt", None, 0, 0, 0, "Өргүү 28 календардык күндү түзөт."),
    Chunk("3", "hr_ky.txt", None, 1, 0, 0, "Сырсөздү ар 90 күн сайын алмаштыруу керек."),
]
BY_CORPUS = {"ru": CHUNKS, "ky": KY_CHUNKS}


def test_eval_case_defaults_to_ru_scenario():
    assert EvalCase("q", set()).scenario == "ru->ru"
    assert EvalCase("q", set(), q_lang="ky", corpus="ru").scenario == "ky->ru"


def test_load_cases_matches_each_question_in_its_own_corpus(tmp_path):
    path = tmp_path / "eval.json"
    items = [
        # old-style entry without q_lang/corpus -> ru
        {"question": "q1", "relevant": [{"filename": "it.txt", "contains": "90 дней"}]},
        {
            "question": "q2",
            "q_lang": "ky",
            "corpus": "ky",
            "relevant": [{"filename": "hr_ky.txt", "contains": "90 күн"}],
        },
        {"question": "q3", "q_lang": "ky", "corpus": "ky", "answerable": False, "relevant": []},
    ]
    path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    cases = load_cases(path, BY_CORPUS)
    assert [(c.scenario, c.relevant) for c in cases] == [
        ("ru->ru", {"it.txt#0"}),
        ("ky->ky", {"hr_ky.txt#1"}),
        ("ky->ky", set()),
    ]


def test_load_cases_spec_does_not_match_other_corpus(tmp_path):
    path = tmp_path / "eval.json"
    # hr_ky.txt exists only in the ky corpus, so a ru-corpus question cannot use it.
    spec = [{"filename": "hr_ky.txt", "contains": "90 күн"}]
    path.write_text(json.dumps([{"question": "q", "relevant": spec}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_cases(path, BY_CORPUS)


def test_load_cases_rejects_unknown_corpus(tmp_path):
    path = tmp_path / "eval.json"
    spec = [{"filename": "it.txt", "contains": "90 дней"}]
    path.write_text(
        json.dumps([{"question": "q", "corpus": "xx", "relevant": spec}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unknown corpus"):
        load_cases(path, BY_CORPUS)


SCENARIO_CASES = [
    EvalCase("пароль менять 90 дней", {"it.txt#0"}),
    EvalCase("отпуск 28 дней", {"hr.txt#0"}),
    EvalCase("квантовая хромодинамика", set(), answerable=False),
    EvalCase("сырсөздү ар 90 күн сайын алмаштыруу", {"hr_ky.txt#1"}, q_lang="ky", corpus="ky"),
    # Russian question against the ky corpus: lexical hashing finds nothing relevant.
    EvalCase("отпуск 28 дней", {"hr_ky.txt#0"}, q_lang="ru", corpus="ky"),
]


def test_evaluate_scenarios_groups_by_language_pair(embedder):
    report = evaluate_scenarios(embedder, BY_CORPUS, SCENARIO_CASES, [1, 3], min_score=0.3)
    assert set(report["scenarios"]) == {"ru->ru", "ky->ky", "ru->ky"}
    assert report["corpus_chunks"] == {"ru": 3, "ky": 2}

    ru = report["scenarios"]["ru->ru"]
    assert (ru["questions"], ru["unanswerable"]) == (2, 1)
    assert ru["metrics"]["Recall@1"] == 1.0 and ru["metrics"]["CorrectRefusal"] == 1.0
    assert report["scenarios"]["ky->ky"]["metrics"]["Recall@1"] == 1.0
    assert "CorrectRefusal" not in report["scenarios"]["ky->ky"]["metrics"]

    overall = report["overall"]
    assert (overall["questions"], overall["unanswerable"]) == (4, 1)
    assert len(report["cases"]) == len(SCENARIO_CASES)


def test_evaluate_scenarios_searches_only_the_target_corpus(embedder):
    report = evaluate_scenarios(embedder, BY_CORPUS, SCENARIO_CASES, [1])
    tops = {(r["scenario"], r["question"]): r["top1"] for r in report["cases"]}
    assert tops[("ky->ky", "сырсөздү ар 90 күн сайын алмаштыруу")].startswith("hr_ky.txt")
    assert tops[("ru->ky", "отпуск 28 дней")].startswith("hr_ky.txt")
    assert tops[("ru->ru", "отпуск 28 дней")] == "hr.txt#0"


def test_evaluate_scenarios_score_distribution(embedder):
    report = evaluate_scenarios(embedder, BY_CORPUS, SCENARIO_CASES, [1])
    ru = report["scenarios"]["ru->ru"]
    rows = [r for r in report["cases"] if r["scenario"] == "ru->ru"]
    answerable_scores = sorted(r["top1_score"] for r in rows if r["answerable"])
    stats = ru["top1_score_answerable"]
    assert stats["min"] == pytest.approx(answerable_scores[0])
    assert stats["max"] == pytest.approx(answerable_scores[-1])
    assert stats["min"] <= stats["median"] <= stats["max"]
    unanswerable = [r["top1_score"] for r in rows if not r["answerable"]]
    assert ru["top1_score_unanswerable_max"] == pytest.approx(max(unanswerable))
    # no unanswerable questions in ky->ky; without min_score there are no refusal metrics
    assert report["scenarios"]["ky->ky"]["top1_score_unanswerable_max"] is None
    assert "FalseRefusal" not in report["overall"]["metrics"]


def test_evaluate_scenarios_rejects_question_for_empty_corpus(embedder):
    case = EvalCase("q", set(), answerable=False, q_lang="en", corpus="en")
    with pytest.raises(ValueError, match="No documents"):
        evaluate_scenarios(embedder, {**BY_CORPUS, "en": []}, [case], [1])


def test_repository_eval_set_matches_its_corpora():
    """Every relevance spec in data/eval/eval_set.json resolves in its own corpus."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    by_corpus = {
        lang: load_corpus(root / folder, 500, 100) for lang, folder in DEFAULT_CORPORA.items()
    }
    cases = load_cases(root / "data/eval/eval_set.json", by_corpus)
    assert {c.scenario for c in cases} >= {"ru->ru", "en->ru", "ky->ky", "ky->ru", "ru->ky"}


def test_unanswerable_question_with_corpus_list_becomes_one_case_per_corpus(tmp_path):
    path = tmp_path / "eval.json"
    item = {"question": "q", "q_lang": "ky", "corpus": ["ky", "ru"], "answerable": False}
    path.write_text(json.dumps([{**item, "relevant": []}]), encoding="utf-8")
    cases = load_cases(path, BY_CORPUS)
    assert [c.scenario for c in cases] == ["ky->ky", "ky->ru"]
    assert not any(c.answerable for c in cases)


def test_answerable_question_cannot_list_several_corpora(tmp_path):
    path = tmp_path / "eval.json"
    spec = [{"filename": "it.txt", "contains": "90 дней"}]
    path.write_text(
        json.dumps([{"question": "q", "corpus": ["ru", "ky"], "relevant": spec}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="one corpus"):
        load_cases(path, BY_CORPUS)


def test_use_utf8_output_survives_kyrgyz_on_cp1251(monkeypatch):
    import io
    import sys

    from document_search.evaluation import use_utf8_output

    with pytest.raises(UnicodeEncodeError):  # the crash this guards against
        io.TextIOWrapper(io.BytesIO(), encoding="cp1251").write("өргүү")
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1251"))
    use_utf8_output()
    print("Өргүү ң")
    sys.stdout.flush()
    assert "Өргүү ң".encode() in raw.getvalue()


def test_cli_runs_with_model_and_prefix_overrides(tmp_path, monkeypatch, embedder):
    import io
    import sys

    from document_search import evaluation

    ru, ky = tmp_path / "ru", tmp_path / "ky"
    ru.mkdir()
    ky.mkdir()
    (ru / "it.txt").write_text("Пароль менять каждые 90 дней.", encoding="utf-8")
    (ky / "it_ky.txt").write_text("Сырсөздү ар 90 күн сайын алмаштыруу керек.", encoding="utf-8")
    eval_set = tmp_path / "eval.json"
    items = [
        {"question": "пароль 90 дней", "relevant": [{"filename": "it.txt", "contains": "90"}]},
        {
            "question": "сырсөз 90 күн",
            "q_lang": "ky",
            "corpus": "ky",
            "relevant": [{"filename": "it_ky.txt", "contains": "90"}],
        },
        {"question": "өргүү?", "q_lang": "ky", "corpus": ["ky", "ru"], "answerable": False},
    ]
    eval_set.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    created = []

    def fake_embedder(model, query_prefix, passage_prefix):
        created.append((model, query_prefix, passage_prefix))
        return embedder

    monkeypatch.setattr(evaluation, "SentenceTransformerEmbedder", fake_embedder)
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1251"))
    out = tmp_path / "report.json"
    evaluation.main(
        [
            "--docs",
            str(ru),
            "--corpus",
            f"ky={ky}",
            "--corpus",
            f"en={tmp_path / 'none'}",
            "--eval-set",
            str(eval_set),
            "--bench-n",
            "0",
            "--out",
            str(out),
            "--model",
            "BAAI/bge-m3",
            "--query-prefix",
            "",
            "--passage-prefix",
            "",
        ]
    )
    sys.stdout.flush()
    assert created == [("BAAI/bge-m3", "", "")]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["embedding_model"] == "BAAI/bge-m3"
    assert report["embedding_prefixes"] == {"query": "", "passage": ""}
    scenarios = report["by_scenario"]["scenarios"]
    assert scenarios["ky->ru"]["unanswerable"] == 1 and scenarios["ky->ky"]["unanswerable"] == 1
    assert report["by_scenario"]["timing"]["query_mean_ms"] >= 0
    assert b"ky->ky" in raw.getvalue()


def test_cli_llm_runs_every_case_and_writes_answers(tmp_path, monkeypatch, embedder):
    from document_search import evaluation

    ru, ky = tmp_path / "ru", tmp_path / "ky"
    ru.mkdir()
    ky.mkdir()
    (ru / "it.txt").write_text("Пароль менять каждые 90 дней.", encoding="utf-8")
    (ky / "it_ky.txt").write_text("Сырсөздү ар 90 күн сайын алмаштыруу керек.", encoding="utf-8")
    eval_set = tmp_path / "eval.json"
    items = [
        {"question": "пароль 90 дней", "relevant": [{"filename": "it.txt", "contains": "90"}]},
        {"question": "сырсөз?", "q_lang": "ky", "corpus": ["ky", "ru"], "answerable": False},
    ]
    eval_set.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    llm = MeteredLLM("Пароль раз в 90 дней [1].", {"input_tokens": 900, "output_tokens": 40})
    llm.provider, llm.model = "openai", "gpt-4o-mini"
    seen = {}

    def fake_build(*args, temperature=None, max_retries=2):
        seen["temperature"], seen["max_retries"] = temperature, max_retries
        return llm

    monkeypatch.setattr(evaluation, "SentenceTransformerEmbedder", lambda *a, **k: embedder)
    monkeypatch.setattr(evaluation, "build_llm_client", fake_build)
    out, answers = tmp_path / "report.json", tmp_path / "answers.md"
    evaluation.main(
        [
            "--docs", str(ru), "--corpus", f"ky={ky}", "--corpus", f"en={tmp_path / 'none'}",
            "--eval-set", str(eval_set), "--bench-n", "0", "--out", str(out),
            "--llm", "--answers-md", str(answers), "--price-in", "1", "--price-out", "2",
            "--llm-delay", "0",
        ]
    )  # fmt: skip
    data = json.loads(out.read_text(encoding="utf-8"))["llm_eval"]
    assert seen["temperature"] == 0.0
    assert [r["scenario"] for r in data["records"]] == ["ru->ru", "ky->ky", "ky->ru"]
    assert data["cost"]["price_per_mtok"] == {"input": 1.0, "output": 2.0}
    assert data["cost"]["max_usd"] == 0.10
    assert "## q02@ky (ky->ky)" in answers.read_text(encoding="utf-8")


def test_cli_llm_refuses_to_run_without_a_known_price(monkeypatch, embedder, tmp_path):
    from document_search import evaluation
    from document_search.config import Settings

    monkeypatch.setattr(evaluation, "SentenceTransformerEmbedder", lambda *a, **k: embedder)
    settings = Settings(_env_file=None, llm_model="unknown-model", openai_api_key="sk-test")
    monkeypatch.setattr(evaluation, "get_settings", lambda: settings)
    (tmp_path / "it.txt").write_text("Пароль менять каждые 90 дней.", encoding="utf-8")
    eval_set = tmp_path / "eval.json"
    spec = [{"filename": "it.txt", "contains": "90"}]
    eval_set.write_text(json.dumps([{"question": "q", "relevant": spec}]), encoding="utf-8")
    args = ["--docs", str(tmp_path), "--corpus", f"ky={tmp_path}", "--corpus", f"en={tmp_path}"]
    with pytest.raises(SystemExit):
        evaluation.main([*args, "--eval-set", str(eval_set), "--bench-n", "0", "--llm"])


class FakeClock:
    def __init__(self) -> None:
        self.now, self.sleeps = 0.0, []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def __call__(self) -> float:
        return self.now


def test_rate_limiter_spaces_calls_by_the_minimum_interval():
    clock = FakeClock()
    limiter = RateLimiter(min_interval_s=6.5, sleep=clock.sleep, clock=clock)
    limiter.call(lambda: "a")
    clock.now += 2.0  # the call itself took 2 s
    limiter.call(lambda: "b")
    assert clock.sleeps == [pytest.approx(4.5)]


def test_rate_limiter_retries_429_a_limited_number_of_times():
    clock = FakeClock()
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise LLMError("rate_limit", "429")
        return "ok"

    limiter = RateLimiter(retries=3, retry_wait_s=30, sleep=clock.sleep, clock=clock)
    assert limiter.call(flaky) == "ok"
    assert clock.sleeps == [30, 60] and limiter.rate_limit_retries == 2

    def always_429():
        raise LLMError("rate_limit", "429")

    limiter = RateLimiter(retries=2, retry_wait_s=1, sleep=clock.sleep, clock=clock)
    with pytest.raises(LLMError):
        limiter.call(always_429)
    assert limiter.rate_limit_retries == 2  # gave up instead of looping


def test_rate_limiter_does_not_retry_other_errors():
    clock = FakeClock()
    limiter = RateLimiter(retries=3, sleep=clock.sleep, clock=clock)
    calls = []

    def broken():
        calls.append(1)
        raise LLMError("network", "timeout")

    with pytest.raises(LLMError):
        limiter.call(broken)
    assert len(calls) == 1 and clock.sleeps == []


def test_evaluate_answers_retries_429_then_stops_when_it_persists(embedder):
    clock = FakeClock()
    llm = FakeLLM(error=LLMError("rate_limit", "429"))
    limiter = RateLimiter(min_interval_s=6.5, retries=2, sleep=clock.sleep, clock=clock)
    report = evaluate_answers(llm, embedder, CHUNKS, MIXED_CASES, 3, 0.0, limiter=limiter)
    # 1 call + 2 retries on the first case, then the run stops instead of hammering on.
    assert len(llm.calls) == 3 and "rate_limit" in report["aborted"]
    assert report["rate_limit_retries"] == 2 and report["min_interval_s"] == 6.5


def test_evaluate_answers_resumes_from_a_checkpoint(embedder, tmp_path):
    checkpoint = tmp_path / "ckpt.jsonl"
    llm = FakeLLM(error=LLMError("quota", "per day"))
    first = evaluate_answers(llm, embedder, CHUNKS, MIXED_CASES, 3, 0.3, checkpoint=checkpoint)
    assert not first["complete"] and not checkpoint.exists()  # errors are not saved

    llm = FakeLLM("Ответ [1].")
    second = evaluate_answers(llm, embedder, CHUNKS, MIXED_CASES, 3, 0.3, checkpoint=checkpoint)
    assert second["complete"] and len(llm.calls) == 2  # the 3rd case needs no LLM call
    assert len(checkpoint.read_text(encoding="utf-8").splitlines()) == 3

    llm = FakeLLM("Другой ответ [1].")
    third = evaluate_answers(llm, embedder, CHUNKS, MIXED_CASES, 3, 0.3, checkpoint=checkpoint)
    assert llm.calls == [] and third["resumed_from_checkpoint"] == 3
    assert [r["answer"] for r in third["records"]] == [r["answer"] for r in second["records"]]


def test_checkpoint_refuses_a_different_model_or_threshold(embedder, tmp_path):
    checkpoint = tmp_path / "ckpt.jsonl"
    evaluate_answers(
        FakeLLM("Ответ [1]."), embedder, CHUNKS, MIXED_CASES, 3, 0.3, checkpoint=checkpoint
    )
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate_answers(
            FakeLLM("x [1]"), embedder, CHUNKS, MIXED_CASES, 3, 0.5, checkpoint=checkpoint
        )


def test_eval_client_options_make_one_request_per_call_on_gemini():
    assert eval_client_options("gemini", 120.0) == {"max_retries": 0, "timeout_s": 60.0}
    assert eval_client_options("gemini", 30.0) == {"max_retries": 0, "timeout_s": 30.0}
    assert eval_client_options("openai", 120.0) == {"max_retries": 2, "timeout_s": 120.0}


FIVE_CASES = [EvalCase(f"Отпуск дней {i}?", {"hr.txt#0"}, id=f"c{i}") for i in range(5)]


class FlakyLLM(FakeLLM):
    """Fails on the calls whose (1-based) number is in ``failing``."""

    def __init__(self, failing: set[int]) -> None:
        super().__init__("Отпуск 28 дней [1].")
        self.failing = failing

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if len(self.calls) in self.failing:
            raise LLMError("network", "Cannot reach the API.") from TimeoutError()
        return self.reply


def test_evaluate_answers_stops_after_consecutive_errors(embedder):
    llm = FlakyLLM(failing={1, 2, 3, 4, 5})
    report = evaluate_answers(llm, embedder, CHUNKS, FIVE_CASES, 3, 0.0, max_consecutive_errors=3)
    assert len(llm.calls) == 3 and "3 LLM errors in a row" in report["aborted"]
    assert report["records"][0]["error_message"] == "Cannot reach the API. [TimeoutError]"


def test_consecutive_error_count_resets_after_a_success(embedder):
    llm = FlakyLLM(failing={1, 2, 4, 5})
    report = evaluate_answers(llm, embedder, CHUNKS, FIVE_CASES, 3, 0.0, max_consecutive_errors=3)
    assert len(llm.calls) == 5 and report["aborted"] is None
    assert [r["error"] for r in report["records"]] == ["network", "network", None] + ["network"] * 2
