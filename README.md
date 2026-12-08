# DocuMind KG

**Ask your company's documents a question in Kyrgyz, Russian or English, and get a short answer that cites its sources, or an honest "the documents don't say".**

[![CI](https://github.com/erbolka25/intelligent-document-search/actions/workflows/ci.yml/badge.svg)](https://github.com/erbolka25/intelligent-document-search/actions/workflows/ci.yml)

![DocuMind KG demo: upload, a Russian answer with a citation, a Kyrgyz question about a Russian document answered in Kyrgyz, a refusal, and the switch to English](docs/demo/demo.gif)

<sub>51-second demo, recorded automatically by [`scripts/record_demo.py`](scripts/record_demo.py) against PostgreSQL + pgvector (Neon) and Gemini. Waits for the LLM are cut. [MP4 version](docs/demo/demo.mp4).</sub>

## The problem

In Kyrgyzstan, internal documents (HR rules, IT-security policies, travel regulations) are usually written in Russian. Employees ask about them in Russian or Kyrgyz, and Kyrgyz is often typed on a Russian keyboard without ң, ө and ү. Keyword search fails across languages, and a general chatbot invents plausible-sounding rules.

DocuMind KG is a retrieval-augmented generation (RAG) service for that situation:

- **Cross-language search.** Multilingual semantic search finds the right passage even when the question and the document are in different languages.
- **Grounded answers.** The model sees only the retrieved passages. Every claim must cite a numbered source, and a reply without a valid citation is discarded.
- **Refusals.** When the documents don't contain the answer, it says so instead of guessing.
- **Answer language.** The answer comes in the language of the question, Kyrgyz included, even when the source is Russian.

**Who it is for:** small and mid-sized organizations with internal Russian/Kyrgyz documents, and HR, IT or office managers who answer the same questions over and over. The current MVP is a single-team tool with a shared password; per-user accounts are on the [roadmap](docs/ROADMAP.md).

## Key results

All numbers come from the evaluation in [docs/EVALUATION.md](docs/EVALUATION.md). The set has 53 questions over 3 small corpora (ru, ky, en), with 57 cases in the LLM run. Treat them as indicative, not as accuracy on real company documents.

**Retrieval, Hit@1** (the top-ranked passage is a relevant one), `multilingual-e5-base`:

| ru→ru | en→ru | ky→ky | ky→ru | ru→ky | Overall |
|---|---|---|---|---|---|
| 21/21 | 3/3 | 8/8 | 5/8 | 4/4 | **41/44** |

**Full pipeline with an LLM** (`gemini-3.6-flash`, free tier, temperature 0):

| Metric | Result |
|---|---|
| Correct refusals: unanswerable questions answered with "not in the documents" | **13/13** (all 8 Kyrgyz ones included) |
| False refusals: answerable questions refused | **2/44** (both ky→ru: the right passage was not among those retrieved) |
| Citation hit: answers citing at least one relevant passage | **42/42** |
| Unsupported facts | **0 found**. Every number in the 42 answers appears in a cited passage (automated check), and a manual read found no invented content |
| Answer in the question's language (manual check) | 54/56 |

**Kyrgyz detection** (typed without ң/ө/ү), [before → after](docs/DEVELOPMENT_LOG.md):

| Set | Before | After |
|---|---|---|
| Eval questions | 51/53 | **53/53** |
| Eval questions in Kyrgyz | 18/20 | **20/20** |
| Kyrgyz sentences with ң/ө/ү removed | 21/63 | **62/63** |
| Russian sentences misread as Kyrgyz | 0/65 | **0/65** |

The two Russian answers to Kyrgyz questions in the LLM run came from the old detector. The answer-language rows above were measured before the fix, and the run was not repeated afterwards.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        U["Upload<br/>.txt .md .pdf .docx"] --> P["Parse and clean<br/>(PyMuPDF, python-docx)"]
        P --> C["Sentence-aware chunks<br/>500 chars, 100 overlap"]
        C --> E1["multilingual-e5-base<br/>passage embeddings (768-d)"]
        E1 --> DB[("PostgreSQL + pgvector<br/>HNSW cosine index")]
    end
    subgraph Answering
        Q["Question<br/>ky / ru / en"] --> E2["Query embedding"]
        E2 --> S["Top-k cosine search<br/>MIN_SCORE, document_ids filter"]
        DB --> S
        S --> G["Grounded prompt<br/>numbered sources, answer language"]
        Q --> LD["Language detection"] --> G
        G --> L["LLM<br/>Gemini, OpenAI or Anthropic"]
        L --> V["Citation validation<br/>NO_ANSWER, invalid [n] removed"]
        V --> A["Answer + citations<br/>or refusal"]
    end
```

Every upload goes `uploaded → processing → ready | failed`, and the status and failure reason are visible in the UI and the API. Storage is pluggable. With `STORAGE_BACKEND=file` (the default, no database), a NumPy/FAISS index is kept on disk. With `postgres`, documents live in PostgreSQL + pgvector. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/DATABASE_SCHEMA.md](docs/DATABASE_SCHEMA.md).

### How multilingual retrieval works

Questions and passages are embedded by the same multilingual model, so "Чет өлкөгө иш сапарында суткалык акы канча?" lands close to the Russian sentence about the foreign per diem. E5 needs the `query: ` / `passage: ` prefixes, and the stored index records which model and prefixes produced its vectors. If the configured model changes, the next startup re-embeds every chunk, so vectors from different models are never mixed. Search returns the top-k chunks above `MIN_SCORE`, optionally only from selected documents.

### How citations are generated and validated

- **Prompt.** Each retrieved passage goes into the prompt as a numbered `<source id="n" file="…">` block.
- **Model rules.** The system prompt tells the model to use only these sources, cite `[n]` after every sentence, and reply `NO_ANSWER:` with one sentence when the sources don't contain the answer.
- **Language reminder.** A note after the question names the answer language. It is either detected from the question (Kyrgyz cue scoring, so Kyrgyz typed without ң/ө/ү is recognized) or set by the API's `answer_language` field.
- **Validation:**
  - `NO_ANSWER` becomes a refusal.
  - `[n]` markers that point at no source are removed.
  - A reply left without any valid citation is discarded as unsupported.
  - A lexical check of each citation against its sentence is logged.
- **Untrusted text.** Document text is treated as untrusted: `<` in front of a source tag inside a document is escaped, so a document cannot close its block or forge another one.

More in [docs/RAG_METHODOLOGY.md](docs/RAG_METHODOLOGY.md).

### Why PostgreSQL + pgvector

- **One store.** Documents, statuses and vectors live in one transactional store. A document's chunks are inserted in the same transaction that marks it `ready`, and deleting a document removes its chunks through `ON DELETE CASCADE`.
- **Indexed search.** An HNSW cosine index serves the search. pgvector's iterative scan keeps filtered queries (`status = ready`, `document_ids`) from returning fewer than `top_k` rows.
- **Shared by processes.** Several app processes can share one database.
- **Free to run.** It works on a free Neon project.
- **Same tests for both backends.** The file backend remains for zero-setup local use, and contract tests run against both.

### Why `multilingual-e5-base`

It was compared with e5-small and bge-m3 on the same eval set ([model comparison](docs/EVALUATION.md#embedding-model-comparison)):
- **Against bge-m3:** it ties bge-m3 on overall Hit@1 (41/44), with half the vectors (768-d), about 3.5× faster queries and a model half the size (~1.1 GB).
- **Score scale:** it keeps e5's scale, so `MIN_SCORE=0.75` causes no false refusals.
- **bge-m3's edge:** one more ky→ru question on this small set. That edge would also mean recalibrating the threshold.

## Screenshots

| Answer with a citation | Kyrgyz question about a Russian document |
|---|---|
| [![Answer with citations](docs/screenshots/answer_with_citations.png)](docs/screenshots/answer_with_citations.png) | [![Kyrgyz answer](docs/screenshots/kyrgyz_answer.png)](docs/screenshots/kyrgyz_answer.png) |
| **Refusal when the documents don't say** | **Documents with processing status** |
| [![Refusal](docs/screenshots/refusal.png)](docs/screenshots/refusal.png) | [![Document list with statuses](docs/screenshots/documents.png)](docs/screenshots/documents.png) |

## Quick start

Requires Python 3.12+ and about 2.5 GB of disk space. Windows PowerShell:

```powershell
python -m venv venv; .\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu; pip install --only-binary=:all: -e ".[dev]"
Copy-Item .env.example .env   # set APP_PASSWORD, SESSION_SECRET and an LLM key, e.g. LLM_PROVIDER=gemini + GEMINI_API_KEY
uvicorn document_search.api.app:app --port 8000
```

- **First start.** The embedding model (~1.1 GB) downloads on the first start; after that it loads from the local cache. Startup takes about 35–70 s on a laptop CPU.
- **Using it.** Open http://localhost:8000 and sign in with `APP_PASSWORD`. Upload the samples from `data/samples` (ru) and `data/samples_ky` (ky).
- **Without an LLM key.** The app still searches and shows the best-matching passages.
- **PowerShell blocks `Activate.ps1`?** Run `Set-ExecutionPolicy -Scope Process Bypass` first.

**PostgreSQL option.**
1. Set `DATABASE_URL` (e.g. a free Neon project, with `sslmode=require`) and `STORAGE_BACKEND=postgres` in `.env`.
2. Run `alembic upgrade head` once.
3. Start the app.

`GET /api/v1/health` then reports `"database": "ok"`. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md#postgresql-storage-optional-eg-neon-free-tier).

**Docker option.**

```powershell
Copy-Item .env.example .env   # then edit it
docker compose up --build     # the first build downloads ~1.5 GB (CPU torch, model baked in)
```

The index and uploads persist in the `app-data` volume. Inside the container, `python -m document_search.db upgrade` creates the PostgreSQL tables. **The image has not been re-verified since the sign-in, UI and PostgreSQL changes:** Docker Desktop is installed on the development machine, but its engine did not start in this session, so `docker compose up` was not run.

> **Privacy: Gemini free tier.** Google may use prompts and responses sent on the free tier, including the document passages sent as sources, to improve its products, and human reviewers may read them. Use the free tier only with public or synthetic documents such as `data/samples*`. For real documents, use a paid tier or another provider whose terms fit your data.

All settings: [docs/CONFIGURATION.md](docs/CONFIGURATION.md). API reference (v1 and legacy routes, curl and PowerShell examples): [docs/API.md](docs/API.md).

## Testing

```powershell
pytest                    # no network, no model download: a hashing embedder and a fake LLM
ruff check .; ruff format --check .
$env:TEST_DATABASE_URL = "postgresql://…/documind_test?sslmode=require"; pytest tests/test_store_contract.py
```

- **497 tests.** 13 of them are Postgres storage contract tests, which are skipped unless `TEST_DATABASE_URL` points at a **disposable** database; they empty its tables.
- **Coverage:**
  - ingestion (PDF, DOCX zip-bomb guard, Markdown), chunking and language detection;
  - retrieval and re-embedding;
  - prompt building, citation validation and prompt-injection escaping;
  - auth, rate limits, API v1 statuses and the legacy routes;
  - the evaluation tooling;
  - the UI's JavaScript, through Node harnesses.
- **CI** (GitHub Actions, on every push and PR) runs `ruff check`, `ruff format --check` and the full `pytest` suite. A `pgvector/pgvector:pg17` service container is provided, so the Postgres contract tests run there too.

## Project layout

```
src/document_search/
  api/            FastAPI app, API v1 router, auth, rate limits, schemas, static UI (ru/en)
  ingestion.py    parse, clean, chunk (.txt .md .pdf .docx)
  language.py     Kyrgyz / Russian / English detection
  retrieval/      embeddings, NumPy/FAISS indexes
  storage/        DocumentStore interface, MemoryStore, PgVectorStore
  db/             SQLAlchemy models, Alembic migrations
  generation.py   prompt, LLM clients, citation validation
  service.py      upload pipeline with statuses, search, ask
  evaluation.py   retrieval and LLM-level evaluation
scripts/record_demo.py   automated demo recording (Playwright + ffmpeg)
data/samples*/           synthetic ru / ky / en company documents
data/eval/               evaluation set and reports
```

## Limitations

- **Small evaluation set.** 53 questions and 4 short documents per language; one question moves a Kyrgyz scenario by 12–25 points.
- **AI-written Kyrgyz.** The Kyrgyz documents and questions were written by AI and reviewed by one native speaker. Real employees' Kyrgyz may differ.
- **Weakest scenario: Kyrgyz questions about Russian documents (ky→ru).** Hit@1 is 5/8, and both false refusals in the LLM run are ky→ru retrieval misses.
- **Free Gemini tier.** About 20 requests per model per day, slow and sometimes overloaded, and the privacy note above applies.
- **Sessions are per process.**
  - Sessions and rate limits live in memory, and uploads on local disk. Run one app process, or add sticky sessions and a shared upload directory.
  - One shared password, no per-user accounts.
- **No OCR.** Scanned PDFs without a text layer are rejected with a clear status.
- **Background processing runs inside the app process** (no job queue). An upload interrupted by a restart is marked `failed`.
- **No public hosting yet.** Free container hosts without a card offer about 512 MB of RAM, too little for torch plus e5-base, so the demo is the recording above.
- **No HTTPS in the app.** Put it behind a TLS reverse proxy.

## Roadmap

Hybrid search (BM25 + vectors), a multilingual reranker for ky→ru, OCR for scanned PDFs, document collections, per-user accounts and roles, a React UI, and hosting. Details and order: [docs/ROADMAP.md](docs/ROADMAP.md).

## Documentation

| Document | Contents |
|---|---|
| [PRODUCT_SPECIFICATION.md](docs/PRODUCT_SPECIFICATION.md) | Users, use cases, scope of the MVP |
| [RAG_METHODOLOGY.md](docs/RAG_METHODOLOGY.md) | Chunking, embeddings, retrieval, prompting, refusal, evaluation method |
| [EVALUATION.md](docs/EVALUATION.md) | All evaluation results, model comparison, limitations |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, storage backends |
| [DATABASE_SCHEMA.md](docs/DATABASE_SCHEMA.md) | PostgreSQL tables, indexes, document lifecycle |
| [API.md](docs/API.md) | API v1 and legacy routes |
| [CONFIGURATION.md](docs/CONFIGURATION.md) | Settings, PostgreSQL setup, security, UI languages |
| [ROADMAP.md](docs/ROADMAP.md) | What comes next |
| [DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) | How the project was built, session by session |
