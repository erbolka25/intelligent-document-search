# Database schema (PostgreSQL + pgvector)

Used with `STORAGE_BACKEND=postgres`. The schema is created by the Alembic migrations in `src/document_search/db/migrations/`. The SQLAlchemy models in `src/document_search/db/models.py` must match them, and a check compares the two: Alembic autogenerate against a migrated database reports no differences.

Apply the migrations with either command (both read `DATABASE_URL` from `.env`):

```powershell
alembic upgrade head                      # from the project root
python -m document_search.db upgrade      # from an installed package, e.g. inside Docker
```

Baseline revision: `0001_baseline`. It runs `CREATE EXTENSION IF NOT EXISTS vector`.

## `documents`

One row per uploaded file. The id is a content hash, so uploading the same file twice is a duplicate.

| Column | Type | Notes |
|---|---|---|
| `id` | `varchar(64)` PK | `compute_doc_id`: the first 16 hex digits of the file's SHA-256 |
| `filename` | `text` not null | Sanitized display name |
| `original_filename` | `text` not null | Name as uploaded, after sanitizing (never used as a path) |
| `mime_type` | `varchar(255)` | From the extension: `text/plain`, `text/markdown`, `application/pdf`, DOCX |
| `file_size` | `bigint` | Bytes |
| `storage_path` | `text` | File name under `DATA_DIR/uploads/` (`<id><ext>`); null after a failure |
| `language` | `varchar(8)` | `ky`, `ru` or `en`: the language of most of the text, by chunk length |
| `status` | `varchar(16)` not null | `uploaded`, `processing`, `ready` or `failed` (check constraint `ck_documents_status`) |
| `total_pages` | `integer` | PDFs only |
| `total_chunks` | `integer` not null, default 0 | |
| `processing_error` | `text` | A stable code when `failed`: `no_text`, `corrupted_pdf`, `embedding_unavailable`, `interrupted`, `internal_error`, … |
| `created_at` / `updated_at` | `timestamptz` not null, default `now()` | |

Indexes: `ix_documents_status`, `ix_documents_created_at`.

## `document_chunks`

| Column | Type | Notes |
|---|---|---|
| `id` | `bigint` identity PK | |
| `document_id` | `varchar(64)` not null | FK → `documents.id` **ON DELETE CASCADE**: deleting a document deletes its chunks in the same statement |
| `chunk_index` | `integer` not null | Position in the document; unique per document |
| `content` | `text` not null | The chunk text |
| `page_number` | `integer` | 1-based PDF page; null for TXT/MD/DOCX |
| `char_start` / `char_end` | `integer` not null | Offsets in the cleaned page text |
| `token_count` | `integer` | Approximate: words plus punctuation marks |
| `language` | `varchar(8)` | `ky`, `ru`, `en` or null |
| `section` | `text` | Nearest heading (DOCX and Markdown) |
| `embedding` | `vector(768)` not null | L2-normalized `multilingual-e5-base` passage embedding |
| `created_at` | `timestamptz` not null, default `now()` | |

Indexes:

- `uq_document_chunks_document_chunk`: unique `(document_id, chunk_index)`. It also serves lookups by document and the cascade.
- `ix_document_chunks_embedding_hnsw`: **HNSW** on `embedding vector_cosine_ops`.
  - Search orders by `embedding <=> :query` (cosine distance), and the score is `1 - distance`.
  - Search sets `hnsw.iterative_scan = strict_order` (pgvector ≥ 0.8). With it, filters such as `status = 'ready'` and `document_id IN (…)` cannot leave fewer than `top_k` rows when more exist.

## `store_meta`

Key/value settings for the whole store.

| Column | Type | Notes |
|---|---|---|
| `key` | `varchar(64)` PK | |
| `value` | `jsonb` not null | |
| `updated_at` | `timestamptz` not null | |

Key `embedding`: `{"model", "query_prefix", "passage_prefix", "dim"}` of the embedder behind every stored vector.
- **Model changed:** at startup, if the configured embedder differs, all chunks are re-embedded in one transaction. Vectors from different models are never mixed.
- **Dimension differs:** a model with a dimension other than 768 is refused, because changing the column type needs its own migration.

## Lifecycle of a document

```
POST /api/v1/documents ─► uploaded ─► processing ─► ready
                                            └──────► failed (processing_error = code)
```

- **`uploaded`:** the file is saved and the row is written.
- **`processing`:** a background task parses, chunks and embeds the file.
- **`ready`:** the chunks are inserted in the same transaction that sets `ready`, so a document is searchable either completely or not at all.
- **`failed`:** the stored file is removed, and uploading the same file again retries it.
- **Interrupted processing:** an upload left in `uploaded`/`processing` for longer than `PROCESSING_TIMEOUT_S` (default 900 s) is marked `failed` with `interrupted` at the next startup.
- **Search:** only `ready` documents are searched.

## Neon notes

- Use the connection string Neon shows, with `sslmode=require`. The pooled host (`-pooler`) works: the app turns off psycopg's server-side prepared statements, and `SET LOCAL` stays inside each search transaction.
- Neon suspends idle compute after about 5 minutes. The engine pings each pooled connection before using it (`pool_pre_ping`), so the first request after a pause reconnects instead of failing. That request is slower.
- Tests: create a separate database in the same project (e.g. `documind_test`) and point `TEST_DATABASE_URL` at it. The contract tests clear their tables, so **never** point it at the main database.
