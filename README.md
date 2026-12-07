# Intelligent Document Searcher

[![CI](https://github.com/erbolka25/intelligent-document-search/actions/workflows/ci.yml/badge.svg)](https://github.com/erbolka25/intelligent-document-search/actions/workflows/ci.yml)

Semantic search and question answering (RAG) over your own `.txt`, `.md`, `.pdf` and `.docx` documents, with a password-protected web UI in Russian and English.

- **Semantic search** finds passages by meaning, not exact words. It works across languages, so an English query finds Russian text.
- **Ask** answers a question using **only** the uploaded documents. Every claim cites a numbered source (file and page or chunk), and clicking `[n]` jumps to that passage. If the documents don't contain the answer, it says so instead of guessing: a reply with no valid citation is discarded as unsupported. The answer is written in the language of the question.
- **Never-dies demo**: without an LLM key, or if the LLM call fails, `/ask` falls back to showing the best-matching passages with a short notice.

```
upload ─► uploaded ─► processing: parse (.txt/.md/.pdf/.docx) ─► clean ─► sentence-aware chunks ─► embeddings ─► store ─► ready | failed
question ─► embedding ─► top-k chunks (optionally only from chosen documents) ─► LLM with numbered sources ─► answer + citations
```

Storage is pluggable (`STORAGE_BACKEND`): local files with a FAISS/NumPy index (default), or PostgreSQL with pgvector, e.g. a free Neon database. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Component | Choice |
|---|---|
| API | FastAPI + Pydantic. Static HTML/JS UI at `/`, sign-in page at `/login` |
| Embeddings | `intfloat/multilingual-e5-base`: multilingual (incl. Russian and Kyrgyz), 768-dim, runs on CPU. Chosen over e5-small and bge-m3 in [docs/EVALUATION.md](docs/EVALUATION.md#embedding-model-comparison) |
| Storage | `file`: FAISS `IndexFlatIP` or NumPy brute force (both exact cosine search), saved to `data/index/<backend>/`. `postgres`: PostgreSQL + pgvector (HNSW cosine index), SQLAlchemy 2.x + Alembic + psycopg 3. Schema in [docs/DATABASE_SCHEMA.md](docs/DATABASE_SCHEMA.md) |
| LLM | OpenAI (default provider), Anthropic or Google Gemini (free tier, via its OpenAI-compatible endpoint), chosen with `LLM_PROVIDER`. The key comes from `.env` only |
| UI languages | Russian (default) and English, from `src/document_search/api/static/i18n.json` |

## Quick start (Windows, PowerShell)

Requires Python 3.12+ and about 2.5 GB of free disk space. The embedding model (~470 MB) is downloaded once, so do it while online, before the demo. After that, the app loads it from the local cache and needs the internet only for LLM answers.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# CPU-only PyTorch (~200 MB download)
pip install torch --index-url https://download.pytorch.org/whl/cpu
# --only-binary avoids pip trying to compile numpy from source on Python 3.13
pip install --only-binary=:all: -e ".[dev]"

# Download the embedding model once (~1.1 GB)
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-base')"

Copy-Item .env.example .env
# Edit .env: set APP_PASSWORD, SESSION_SECRET and OPENAI_API_KEY (see "Configuration")

uvicorn document_search.api.app:app --port 8000
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process Bypass` in the same window first. Alternatively, skip activation and start the server with `.\venv\Scripts\python.exe -m uvicorn document_search.api.app:app --port 8000`.

Open http://localhost:8000 and sign in with `APP_PASSWORD`. The server is ready when the log prints `Application startup complete`, which takes about 35–70 seconds. Start it a few minutes before a demo. Stop the server with `Ctrl+C`. Interactive API docs are at http://localhost:8000/docs (after sign-in).

On Linux/macOS, use `source venv/bin/activate` and `cp .env.example .env`. Everything else is the same.

### Docker

```bash
cp .env.example .env        # then set APP_PASSWORD, SESSION_SECRET and an API key
docker compose up --build   # first build downloads ~1.5 GB (CPU torch + model baked into the image)
```

The index and uploads persist in the `app-data` volume. `data/` is not copied into the image, so upload the demo documents through the UI. The Docker setup was not re-tested after the sign-in and UI changes.

### PostgreSQL storage (optional, e.g. Neon free tier)

By default documents live in local files (`STORAGE_BACKEND=file`). To keep them in PostgreSQL with pgvector instead:

1. Create a free project at [neon.tech](https://neon.tech): pgvector is available, storage is limited (check the current free-plan quota), and the compute sleeps after 5 idle minutes. Copy the connection string; it ends with `?sslmode=require`.
2. In `.env`, set `DATABASE_URL=<connection string>` and `STORAGE_BACKEND=postgres`.
3. Create the tables (this also runs `CREATE EXTENSION IF NOT EXISTS vector`):
   ```powershell
   alembic upgrade head
   ```
   Inside Docker, or from an installed package, use `python -m document_search.db upgrade`.
4. Start the app as usual. `GET /api/v1/health` reports `"database": "ok"`.

After the database has slept, the first request takes a few seconds longer while it wakes up. Uploaded files are still kept in `DATA_DIR/uploads`. Switching backends does not copy documents between them: upload them again.

To run the Postgres contract tests, create a **separate** database (e.g. `documind_test`, in the same Neon project, or a local `pgvector/pgvector` container) and set `TEST_DATABASE_URL`. The tests empty its tables, so never use the main database.

## Using the web UI

- **Upload**: drag `.txt`, `.md`, `.pdf` or `.docx` files onto the upload area. Each document shows its chunk count and a **×** button that deletes it (after confirmation). Re-uploading the same file is detected as a duplicate.
- **Ask a question / Semantic search**: two tabs. *Ask* returns an answer with clickable `[n]` citations plus the retrieved passages. If the documents don't answer, the closest passages stay collapsed behind *Show closest passages* and are marked as possibly unrelated. *Search* returns the closest passages. Each passage shows only its rank by closeness ("closeness: 1 of 5"), not the raw similarity score, because the score is not a confidence measure. The API still returns `score`.
- **Header**: status pills (documents, chunks, index, whether the AI is connected), language (Русский / English), theme (system / light / dark) and **Sign out**. Language and theme are remembered in the browser.

## Demo script (5 steps)

`data/samples/` holds four fictional policies of a fictional company, ОсОО «Ала-Тоо Сервис», in Russian, with amounts in som: working time and vacation, information security, business trips, and benefits and training.

For an English-language demo, use `data/samples_en/`: the same four policies of the fictional Ala-Too Services LLC in English, with amounts in USD. Questions answered in them: `How much is the daily allowance for business trips abroad?` (40 USD per day), `How many days of annual paid vacation do employees get?` (28 calendar days), `How often must I change my password?` (every 90 days). Not answered (shows "no answer"): `What is the budget for the company party?`.

1. **Upload.** Drag the four files from `data/samples/` (or the client's documents) onto the upload area. Point out the chunk counts. Upload one file again to show duplicate detection.
2. **Search by meaning.** On the *Семантический поиск* tab, search `Как часто менять пароль?`. The IT security passage comes first. Then search `how often should I change my password`: the same Russian passage is still on top.
3. **Ask a question.** On the *Задать вопрос* tab, ask `Сколько платят суточные за границей?`. The answer (3 500 сом в день) cites `[n]`. Click the citation to jump to the passage.
4. **Show honesty and languages.** Ask `Какой бюджет на корпоратив?`: the system says the documents don't contain this. Ask `How much is the daily allowance for trips inside Kyrgyzstan?`: the answer comes in English from the Russian documents. Switch the UI to English to show the interface translation.
5. **Show resilience.** Restart the server: the documents are still indexed. Optionally remove the API key and restart: `/ask` still returns the relevant passages, with a notice that AI answers are off.

## API

Everything except `/login`, `/auth/login`, `/auth/logout`, `/health`, `/api/v1/health` and `/static/*` needs a session cookie from `/auth/login`. Without it, API calls return `401` and pages redirect to `/login`. Interactive docs are at `/docs` after sign-in.

### API v1

| Method | Path | Body | Purpose |
|---|---|---|---|
| `GET` | `/api/v1/health` | – | `{"status", "storage", "database"}`. With `STORAGE_BACKEND=postgres` it runs `SELECT 1`, and answers `503` with `"database": "unavailable"` if that fails |
| `POST` | `/api/v1/documents` | multipart `file` | Upload. Returns `202` with the document in status `uploaded` and processes it in the background. The same file again returns `200` with `"duplicate": true` |
| `GET` | `/api/v1/documents?status=` | – | Documents with `status`, `language`, `file_size`, `total_pages`, `total_chunks`, `processing_error`, timestamps. Optional status filter |
| `GET` | `/api/v1/documents/{id}` | – | One document |
| `GET` | `/api/v1/documents/{id}/status` | – | `uploaded` → `processing` → `ready` or `failed`, with `processing_error` (a stable code such as `no_text`) and a localized `processing_error_message` |
| `DELETE` | `/api/v1/documents/{id}` | – | Delete the document, its chunks and its file |
| `POST` | `/api/v1/chat/ask` | `{"question": str, "document_ids"?: [id], "answer_language"?: "ky"\|"ru"\|"en", "top_k"?: 1..20}` | Answer with citations. `insufficient_evidence: true` when the documents do not support an answer. `document_ids` must be ready documents (`404` unknown, `409` not ready). Without `answer_language`, the answer follows the question's language |

```json
{
  "question": "Жылдык эмгек өргүүсү канча календардык күн?",
  "answer": "Жыл сайынкы акы төлөнүүчү өргүү 28 календардык күндү түзөт [1].",
  "citations": [{"source": 1, "document_id": "…", "filename": "otpusk_i_rabochee_vremya_ky.txt", "page": null, "chunk_index": 0, "score": 0.86, "text": "…"}],
  "insufficient_evidence": false,
  "mode": "rag",
  "notice": null,
  "notice_message": null
}
```

### Legacy routes

The web UI uses these. They run the same code as API v1; `POST /documents` processes the upload before answering.

| Method | Path | Body | Purpose |
|---|---|---|---|
| `POST` | `/auth/login` | `{"password": str}` | Sign in. Sets an HttpOnly session cookie |
| `POST` | `/auth/logout` | – | Sign out. Revokes the session |
| `GET` | `/health` | – | Liveness probe: `{"status": "ok"}` |
| `GET` | `/stats` | – | Document/chunk counts, index backend, document limit, whether the LLM is enabled, provider and model |
| `GET` | `/documents` | – | Indexed documents: `doc_id`, `filename`, `chunks` |
| `POST` | `/documents` | multipart `file` | Upload `.txt`/`.md`/`.pdf`/`.docx` (≤ `MAX_UPLOAD_MB`). Returns `chunks`, `duplicate` and `skipped_pages` (PDF pages without readable text) |
| `DELETE` | `/documents/{doc_id}` | – | Delete one document from the index and disk |
| `DELETE` | `/documents` | – | Delete all documents |
| `POST` | `/search` | `{"query": str, "top_k": 1..20}` | Top-k chunks with cosine score and source |
| `POST` | `/ask` | `{"question": str, "top_k": 1..20}` | Answer with citations (`mode: "rag"`), or passages only (`mode: "retrieval_only"` plus a `notice` code) |

Errors always look like `{"error": "<code>", "message": "<localized text>"}`; `422` responses add `"fields"`. Responses never include stack traces. Unexpected errors return `500` with a request ID that matches the server log. The message language comes from `?lang=`, then the `X-Lang` header, then `Accept-Language`, and defaults to Russian.

With curl (bash on Linux/macOS; on Windows, Git Bash and `curl.exe` send Cyrillic in `-d` in the wrong encoding, and the server answers `400 bad_request`):

```bash
curl -c cookies.txt -H "Content-Type: application/json" \
     -d '{"password": "YOUR_PASSWORD"}' http://localhost:8000/auth/login

curl -b cookies.txt -F "file=@data/samples/komandirovki.txt" http://localhost:8000/documents

curl -b cookies.txt -H "Content-Type: application/json" \
     -d '{"query": "как часто менять пароль", "top_k": 3}' http://localhost:8000/search

curl -b cookies.txt -H "Content-Type: application/json" \
     -d '{"question": "Сколько платят суточные за границей?"}' http://localhost:8000/ask
```

PowerShell (tested on Windows PowerShell 5.1). Send the body as UTF-8 bytes so Cyrillic survives:

```powershell
Invoke-RestMethod http://localhost:8000/auth/login -Method Post -ContentType "application/json" `
  -Body '{"password": "YOUR_PASSWORD"}' -SessionVariable s
Invoke-RestMethod http://localhost:8000/ask -Method Post -WebSession $s -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes('{"question": "Сколько платят суточные за границей?"}'))
```

Shape of an `/ask` response (abridged):

```json
{
  "question": "Сколько платят суточные за границей?",
  "mode": "rag",
  "answer": "Суточные при командировках за границу составляют 3 500 сом в день [1].",
  "answer_found": true,
  "citations": [{"rank": 1, "doc_id": "…", "filename": "komandirovki.txt", "page": null, "chunk_index": 0, "score": 0.846, "text": "…"}],
  "results": ["… all retrieved chunks …"],
  "notice": null,
  "notice_message": null
}
```

## Configuration

All settings come from environment variables or `.env` in the project root (see `.env.example`). `.env` is git-ignored. Never commit it.

| Variable | Default | Notes |
|---|---|---|
| `APP_PASSWORD` | empty | **Required.** Shared sign-in password. If empty, nobody can sign in (`/auth/login` returns 503) |
| `SESSION_SECRET` | random per start | Signs session cookies. Set a long random string, e.g. `python -c "import secrets; print(secrets.token_urlsafe(32))"`. If unset, every restart signs everyone out |
| `SESSION_MAX_AGE_S` | `28800` | Session lifetime (8 h) |
| `COOKIE_SECURE` | `auto` | `auto` marks the cookie Secure when the request came over HTTPS |
| `LLM_PROVIDER` | `openai` | `openai`, `anthropic`, `gemini` or `none` (`none` = passages only). `gemini` calls `https://generativelanguage.googleapis.com/v1beta/openai/` through the OpenAI SDK. **Read the Gemini privacy note below** |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` | empty | The key for the chosen provider. Missing key = passages only. A free Gemini key comes from Google AI Studio |
| `LLM_MODEL` | provider default | Empty means `gpt-6-luna` (OpenAI), `claude-opus-5-5` (Anthropic) or `gemini-flash-latest` (Gemini). The demo was tested with `gpt-4o-mini` |
| `LLM_EFFORT` | `low` | `low`…`max`, for models that support reasoning effort. Higher means slower but more thorough. Gemini accepts up to `high`; `xhigh`/`max` are sent as `high` |
| `LLM_MAX_TOKENS` / `LLM_TIMEOUT_S` | `4000` / `60` | |
| `LOGIN_RATE_PER_MIN` | `5` | Sign-in attempts per IP per minute |
| `ASK_RATE_PER_MIN` | `20` | `/ask` and `/search` calls per session per minute |
| `UPLOAD_RATE_PER_MIN` | `30` | Uploads and deletes per session per minute |
| `STORAGE_BACKEND` | `file` | `file` (index files under `DATA_DIR`) or `postgres` (see "PostgreSQL storage") |
| `DATABASE_URL` | empty | PostgreSQL connection string for `STORAGE_BACKEND=postgres`, with `sslmode=require` for hosted databases. A secret: keep it in `.env` only |
| `DB_POOL_SIZE` | `5` | Connections per app process |
| `PROCESSING_TIMEOUT_S` | `900` | An upload still `uploaded`/`processing` after this long counts as interrupted and is marked `failed` at the next startup |
| `TEST_DATABASE_URL` | empty | Tests only: a disposable database for the Postgres contract tests. Read from the environment, not from `.env` |
| `INDEX_BACKEND` | `faiss` | `faiss` or `numpy` (file storage). Each backend keeps its own index under `data/index/<backend>/` |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | The index stores which model built it (`index_meta.json`). After a change, the next startup re-embeds all stored chunks with the new model, with no re-upload needed |
| `TOP_K` / `MIN_SCORE` | `5` / `0.75` | Passages below `MIN_SCORE` never reach the LLM. `0.75` is calibrated for the e5 models (with e5-base, answerable eval questions score ≥ 0.765). Re-tune it if you change the model: bge-m3, for example, scores about 0.25 lower |
| `MAX_UPLOAD_MB` / `MAX_DOCUMENTS` | `10` / `50` | |
| `MAX_PDF_PAGES` | `500` | PDFs with more pages are rejected before any page is processed |
| `MAX_DOCX_UNCOMPRESSED_MB` | `50` | Zip-bomb guard: a `.docx` whose files unpack to more than this (or with more than 10,000 entries) is rejected before it is parsed |
| `CHUNK_MAX_CHARS` / `CHUNK_OVERLAP_CHARS` | `500` / `100` | |
| `DATA_DIR` | `data` | Uploads and index location |
| `LOG_LEVEL` | `INFO` | Logs are JSON lines, one per request |

> **Privacy note: Gemini free tier.** On the free tier of the Gemini API, Google may use the prompts and responses you submit (including the document passages DocuMind sends as sources) to provide, improve and develop its products, and human reviewers may read them. **Do not process real or confidential documents with a free-tier key.** Use the free tier only with public or synthetic test documents such as `data/samples*`; for real documents, use a paid tier or another provider whose terms fit your data.

## Security

- One shared password per installation. Sessions are random IDs in a signed, HttpOnly, SameSite=Lax cookie and are revoked on sign-out.
- In-memory rate limits for sign-in, questions and uploads.
- Uploads: extension allow-list (`.txt`, `.md`, `.pdf`, `.docx`; macro-enabled `.docm` is not accepted), size limit checked before the body is read, content check (`%PDF-` header, ZIP header for `.docx`, no binary in text files), zip-bomb guard for `.docx` (`MAX_DOCX_UNCOMPRESSED_MB`), sanitized filenames. Files are stored under a content hash, never under the user's filename.
- Security headers on every response: Content-Security-Policy (no inline scripts or styles), `X-Frame-Options: DENY`, `nosniff`. HTML pages are sent with `Cache-Control: no-store`.
- The LLM prompt treats document text as untrusted and tells the model to ignore instructions found inside it. Each passage sits in a `<source …>` block, and `<` in front of any `source` tag inside the document text is escaped, so a document cannot close its block or forge another one. File names in the tag are HTML-escaped.
- There is no HTTPS in the app itself. To expose it beyond your own machine, put it behind a reverse proxy with TLS and run uvicorn with `--proxy-headers`.

## Adding a UI language

All UI, error and notice texts are in `src/document_search/api/static/i18n.json`, one top-level block per language (`"ru"`, `"en"`). To add Kyrgyz, copy the `"en"` block as `"ky"`, set `"meta": {"name": "Кыргызча"}` and translate the values. Keep the `{placeholders}` as they are. The language appears in the switcher automatically. `pytest tests/test_i18n.py` checks that the new block has exactly the same keys and placeholders as Russian.

## Development

```powershell
pytest          # no network, no model download: the tests use a hashing embedder and a fake LLM
ruff check .
```

The Postgres contract tests are skipped unless `TEST_DATABASE_URL` points at a disposable database. CI provides one in a `pgvector/pgvector:pg17` service container:

```powershell
$env:TEST_DATABASE_URL = "postgresql://USER:PASSWORD@HOST/documind_test?sslmode=require"; pytest tests/test_store_contract.py
```

Layout:

- `src/document_search/`
  - `config.py`: settings from `.env`.
  - `ingestion.py`: parse, clean and chunk.
  - `retrieval/`: embeddings and indexes.
  - `storage/`: the `DocumentStore` interface, `MemoryStore` (file backend) and `PgVectorStore`.
  - `db/`: SQLAlchemy models, engine, Alembic migrations.
  - `language.py`: Kyrgyz/Russian/English detection.
  - `generation.py`: prompt, OpenAI, Anthropic and Gemini clients, citations.
  - `service.py`: upload pipeline with statuses, orchestration and fallback.
  - `i18n.py`: server-side translations.
  - `evaluation.py`
  - `api/`: FastAPI app, API v1 router, auth, rate limiter, schemas, static UI.

## Evaluation

```powershell
python -m document_search.evaluation --out data/eval/report.json
```

`data/eval/eval_set.json` holds 53 questions: 44 answerable and 9 marked `"answerable": false`. Each question has a language (`q_lang`: ru, en, ky) and a target corpus (`corpus`): `data/samples` (ru), `data/samples_en` (en) or `data/samples_ky` (ky). Every corpus gets its own index. The command reports Recall@K, MRR, CorrectRefusal, FalseRefusal and the top-1 similarity score distribution, both overall and per scenario (question language → corpus, e.g. `ky->ru`). The unanswerable Kyrgyz questions are run against both the ky and the ru corpus. A chunk counts as relevant if it comes from the expected file and contains the expected text. This measures **retrieval only**, not the quality of LLM answers.

By default a refusal means that no chunk cleared `MIN_SCORE`. With `--llm`, every case also goes through the full RAG pipeline (one API call each; costs money on paid providers), and a refusal means the answer came back as not found. `--llm-delay` keeps calls apart (default 6.5 s for `gemini`, to stay under the free tier's requests-per-minute limit; 0 otherwise), and an HTTP 429 is retried after 30 s, 60 s, … at most `--rate-limit-retries` times (default 3) before the run stops. A daily quota (the Gemini free tier allows about 20 requests per model per day) stops the run at once. So do `--max-consecutive-errors` (default 3) LLM errors in a row, such as timeouts or 503s while the provider is overloaded, because failed requests count against the quota too. With `--checkpoint FILE.jsonl`, every finished case is saved, and re-running the same command the next day skips them, so one model can be evaluated over several days. `--model`, `--query-prefix` and `--passage-prefix` evaluate another embedding model without changing the app's settings.

The results, observations and limitations are in **[docs/EVALUATION.md](docs/EVALUATION.md)**.

The command also compares the NumPy and FAISS backends on the ru corpus. Both do **exact** search, so their quality is identical by design, and the choice is about speed and operations. On a separate benchmark with 50,000 random 384-d vectors, NumPy took 6.1 ms/query and FAISS 8.6 ms/query: at this scale, brute force is as fast as `IndexFlatIP`.

## Known limitations

- **Supported formats.** `.txt` and `.md` are read as UTF-8 (or Windows-1251). Markdown markup is stripped: headings stay as text, links keep their text, and code blocks are kept as plain text. `.docx` is read with python-docx: paragraphs and headings in order, plus table cells (one line per row, cells separated by ` | `). Text boxes, footnotes, headers/footers and embedded images are not read. DOCX and Markdown have no pages, so their citations show `page: null`, and each chunk stores the nearest heading in `section`.
- **Scanned PDFs** (images without a text layer) are rejected. There is no OCR. Pages with broken fonts are skipped, and the upload result lists them.
- **One process, one shared password.**
  - With file storage, the index lives in memory, and sessions and rate limits do with either backend. Run a single uvicorn worker.
  - With `STORAGE_BACKEND=postgres`, the documents are shared, but uploaded files stay on local disk and sessions stay in memory. Several workers still need sticky sessions and a shared upload directory.
  - A restart keeps documents but signs everyone out if `SESSION_SECRET` is unset.
  - This is fine for a demo and small teams, not for high load or per-user accounts.
- **Background processing runs in the app process.** An upload interrupted by a restart is marked `failed` (`interrupted`) and must be uploaded again. There is no job queue.
- **No HTTPS** in the app itself (see Security).
- **UI languages**: Russian and English only. Kyrgyz is planned, as one more block in `i18n.json`.
- **Answer language** is detected from the question:
  - Latin → English.
  - Kyrgyz letters ң/ө/ү → Kyrgyz.
  - Other Cyrillic is scored for Kyrgyz cues (common words, stems with Kyrgyz endings, suffixes, long vowels) against Russian cues, so Kyrgyz typed on a Russian keyboard is recognized too.
  - Very short Kyrgyz phrases without these cues (e.g. "Электрондук почта") are still read as Russian; `answer_language` in API v1 overrides the detection.
- **Cross-lingual ranking is imperfect.** With `multilingual-e5-base`, Kyrgyz questions about Russian documents put the right passage first in 5 of 8 eval questions, and in the top 3 for 7 of 8. `/ask` sends the top 5 to the LLM, which compensates. Changing `EMBEDDING_MODEL` re-embeds the stored index at the next startup.
- **Sentence splitting is rule-based.** It can split on some abbreviations, and a chunk may end with a dangling section number such as `3.`. The effect on retrieval is minor.
- **Startup takes about 35–70 s** on a laptop CPU. Most of it is importing PyTorch/transformers (~40 s). Loading the model itself takes ~8 s. After the first download the model loads from the local cache with no network calls, so search works offline. Without internet, `/ask` shows passages with a "could not reach the AI service" notice.
