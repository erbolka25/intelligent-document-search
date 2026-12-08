# Roadmap

The MVP is complete: multilingual RAG with citations and refusals, Kyrgyz detection, PostgreSQL + pgvector storage, API v1 with document statuses, CI, and an automated demo. Next steps, roughly in order of value:

## 1. Retrieval quality

- **Hybrid search.** Combine pgvector cosine search with PostgreSQL full-text (BM25-like) ranking and merge with reciprocal rank fusion. This helps exact terms: numbers, e-mail addresses, policy names.
- **Multilingual reranker.** A cross-encoder over the top 20 candidates, aimed at the weakest scenario: Kyrgyz questions about Russian documents (ky→ru Hit@1 5/8, both false refusals of the LLM run).
- **Larger Kyrgyz evaluation set.** Questions written by several native speakers, including real phrasing typed without ң/ө/ү. The current set is too small to separate close models such as e5-base and bge-m3.
- **Re-run the LLM evaluation** with the new language detector, to confirm that the two answer-language mismatches are gone.

## 2. Documents

- **OCR** for scanned PDFs (e.g. Tesseract with the Russian and Kyrgyz models). Today they fail with `no_text`.
- **Collections:** group documents (HR, IT, Finance) and ask within a collection; `document_ids` is the first step.
- **A job queue** for background processing, so uploads survive restarts and several workers can share the load.

## 3. Users and deployment

- **Per-user accounts and roles** (admin, editor, reader), replacing the shared password. Sessions and rate limits move to the database or Redis, so several app processes work behind a load balancer.
- **Hosting:** a host with at least 2 GB of RAM for torch plus e5-base, or a hosted embedding API to shrink the container, with TLS and backups of the database.
- **Kyrgyz UI:** one more block in `i18n.json`.

## 4. Interface

- **A React UI:** chat history, citation previews in a side panel, upload progress through the status endpoint, and document filters.
- **Feedback buttons** on answers, feeding the evaluation set.
