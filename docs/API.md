# API reference

Interactive OpenAPI docs are served at `/docs` once the app runs (after sign-in).

Everything except `/login`, `/auth/login`, `/auth/logout`, `/health`, `/api/v1/health` and `/static/*` needs a session cookie from `/auth/login`. Without it, API calls return `401` and pages redirect to `/login`. Interactive docs are at `/docs` after sign-in.

## API v1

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

## Legacy routes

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
