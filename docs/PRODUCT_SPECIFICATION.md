# Product specification (MVP)

## Problem

Internal rules in Kyrgyz organizations (HR, IT security, business travel, benefits) are mostly written in Russian. Employees ask about them in Russian or Kyrgyz, often typing Kyrgyz without ң/ө/ү. The same questions reach HR and IT again and again. Keyword search misses cross-language matches, and a general chatbot answers confidently without a source.

## Users

| User | Need |
|---|---|
| Employee | A quick, trustworthy answer in their own language, with the paragraph it comes from |
| HR / IT / office manager | Fewer repeated questions; control over which documents are used |
| Administrator | Simple deployment, no per-seat cost, data kept in the company's own database |

## Core use cases

1. **Upload documents** (`.txt`, `.md`, `.pdf`, `.docx`, up to `MAX_UPLOAD_MB`) and see each one's status (`uploaded`, `processing`, `ready` or `failed`) and, on failure, the reason.
2. **Ask a question** in Kyrgyz, Russian or English and get a short answer in the question's language. Each sentence cites a numbered source; clicking it jumps to the passage.
3. **Get a refusal** when the documents don't contain the answer, instead of a guess.
4. **Restrict a question** to selected documents (API v1 `document_ids`) or force the answer language (`answer_language`).
5. **Semantic search** without an LLM: the best-matching passages, ranked.
6. **Manage documents:** list them, delete one (its chunks and file go with it), or clear all.

## Functional requirements (MVP)

- Answers use only the uploaded documents. A reply without a valid citation is never shown as an answer.
- The answer language follows the question, including Kyrgyz typed without Kyrgyz letters. An explicit `answer_language` overrides it.
- Upload processing reports a stable error code for unreadable files (scans without text, corrupted PDFs, DOCX zip bombs, wrong content type).
- The app works without an LLM key (retrieval-only mode with a notice) and without a database (file storage).
- The UI is in Russian and English (Kyrgyz UI planned). The API returns localized error messages.

## Non-functional requirements

- **Cost:** runs on free tiers (Neon PostgreSQL, Gemini API free tier) or entirely locally. The embedding model runs on CPU.
- **Privacy:** documents stay in the operator's storage. Only the retrieved passages are sent to the chosen LLM provider. The free Gemini tier is for synthetic or public documents only (see the README's privacy note).
- **Security:** a shared password with signed HttpOnly session cookies, rate limits, upload validation, a strict Content-Security-Policy, and prompt-injection escaping of document text.
- **Quality bar:** measured on the evaluation set ([EVALUATION.md](EVALUATION.md)). No regression in CorrectRefusal, citation hit or Russian language detection is acceptable.

## Out of scope for the MVP

Per-user accounts and roles, document collections and permissions, OCR, hybrid keyword search, reranking, public hosting, and a mobile app. See [ROADMAP.md](ROADMAP.md).
