# Architecture

```
                 ┌──────────── FastAPI (api/) ────────────┐
 browser UI ───► │ legacy routes: /documents, /ask, …     │
 API clients ──► │ API v1: /api/v1/documents, /chat/ask … │
                 └───────────────┬────────────────────────┘
                                 ▼
                          RagService (service.py)
          ┌──────────────┬───────┴────────┬──────────────────┐
          ▼              ▼                ▼                  ▼
   ingestion.py    embeddings         DocumentStore      generation.py
 parse/clean/chunk  (e5-base, 768)   (storage/base.py)   prompt, LLM client,
                                     ┌──────┴──────┐      citations, language
                                     ▼             ▼
                               MemoryStore    PgVectorStore
                            NumPy/FAISS index  PostgreSQL + pgvector
                            + documents.json   (db/ models + Alembic)
```

## Layers

- **API** (`api/app.py`, `api/v1.py`, `api/common.py`, `api/schemas.py`)
  - Handles sign-in, rate limits, upload validation, localized errors, and the request and response models.
  - Legacy routes and API v1 call the same `RagService` methods. The legacy routes stay as thin aliases for the web UI and old clients.
- **Service** (`service.py`)
  - Runs the upload pipeline (`register_upload` → `process_document`), search, ask, and delete.
  - Holds a lock so one process never interleaves two writes.
  - Talks to storage only through the `DocumentStore` interface.
- **Storage** (`storage/`)
  - `DocumentStore` defines what a backend must do:
    - document records with a status;
    - an atomic add of a record with its chunks and vectors;
    - delete and clear;
    - cosine search with `top_k`, `min_score` and a `document_ids` filter;
    - a check that the embedder matches the stored vectors (re-embedding when it changed);
    - a health check.
  - `MemoryStore` is the file backend. It wraps the NumPy/FAISS index and writes `documents.json` next to it, for one app process. With `STORAGE_BACKEND=file` (the default), `data/index/<backend>/` works as before.
  - `PgVectorStore` is the PostgreSQL backend. Several processes can share one database. See [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md).
- **Ingestion, retrieval and generation** are unchanged by the storage choice. The answer language comes from the question:
  - `language.py` scores Kyrgyz against Russian cues, so Kyrgyz typed without ң/ө/ү is still recognized.
  - The `answer_language` request field in API v1 overrides the detected language.

## Choosing a backend

| | `STORAGE_BACKEND=file` | `STORAGE_BACKEND=postgres` |
|---|---|---|
| Setup | none | `DATABASE_URL` + `alembic upgrade head` |
| Processes | one uvicorn worker | several workers or hosts can share the documents |
| Search | exact (brute force) | HNSW, approximate, with filtered iterative scan |
| Persistence | `data/index/<backend>/` | the database, plus uploaded files in `DATA_DIR/uploads` |

In both backends, uploaded files stay on local disk, and sessions and rate limits stay in memory. A multi-process deployment on Postgres therefore still needs sticky sessions, or one worker, until those move to shared storage.

## Contract tests

`tests/test_store_contract.py` runs the same tests against every backend. The memory store always runs. The Postgres store runs when `TEST_DATABASE_URL` is set: locally against a separate Neon database, and in CI against a `pgvector/pgvector:pg17` service container. A new backend is done when it passes these tests.
