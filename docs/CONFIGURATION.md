# Configuration and operations

## Settings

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

## PostgreSQL storage (optional, e.g. Neon free tier)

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

## Security

- One shared password per installation. Sessions are random IDs in a signed, HttpOnly, SameSite=Lax cookie and are revoked on sign-out.
- In-memory rate limits for sign-in, questions and uploads.
- Uploads: extension allow-list (`.txt`, `.md`, `.pdf`, `.docx`; macro-enabled `.docm` is not accepted), size limit checked before the body is read, content check (`%PDF-` header, ZIP header for `.docx`, no binary in text files), zip-bomb guard for `.docx` (`MAX_DOCX_UNCOMPRESSED_MB`), sanitized filenames. Files are stored under a content hash, never under the user's filename.
- Security headers on every response: Content-Security-Policy (no inline scripts or styles), `X-Frame-Options: DENY`, `nosniff`. HTML pages are sent with `Cache-Control: no-store`.
- The LLM prompt treats document text as untrusted and tells the model to ignore instructions found inside it. Each passage sits in a `<source …>` block, and `<` in front of any `source` tag inside the document text is escaped, so a document cannot close its block or forge another one. File names in the tag are HTML-escaped.
- There is no HTTPS in the app itself. To expose it beyond your own machine, put it behind a reverse proxy with TLS and run uvicorn with `--proxy-headers`.

## Adding a UI language

All UI, error and notice texts are in `src/document_search/api/static/i18n.json`, one top-level block per language (`"ru"`, `"en"`). To add Kyrgyz, copy the `"en"` block as `"ky"`, set `"meta": {"name": "Кыргызча"}` and translate the values. Keep the `{placeholders}` as they are. The language appears in the switcher automatically. `pytest tests/test_i18n.py` checks that the new block has exactly the same keys and placeholders as Russian.
