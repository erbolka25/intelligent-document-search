"""Orchestrates ingestion, retrieval and generation behind one object."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from document_search.config import Settings
from document_search.generation import (
    BaseLLMClient,
    LLMError,
    build_llm_client,
    generate_answer,
)
from document_search.ingestion import compute_doc_id, file_extension, ingest_document
from document_search.language import detect_language_code
from document_search.retrieval import (
    BaseEmbedder,
    BaseVectorIndex,
    SearchResult,
    SentenceTransformerEmbedder,
    load_index,
)
from document_search.storage import (
    DocumentRecord,
    DocumentStatus,
    DocumentStore,
    EmbeddingError,
    MemoryStore,
)

logger = logging.getLogger(__name__)


class DocumentLimitError(RuntimeError):
    """The index already holds the maximum number of documents."""


__all__ = [
    "AddResult",
    "AskResult",
    "DocumentLimitError",
    "EmbeddingError",
    "RagService",
    "build_service",
    "create_store",
]


@dataclass
class AddResult:
    doc_id: str
    filename: str
    chunks: int
    duplicate: bool
    skipped_pages: list[int] = field(default_factory=list)


@dataclass
class AskResult:
    mode: Literal["rag", "retrieval_only"]
    answer: str | None
    answer_found: bool
    citations: list[SearchResult] = field(default_factory=list)
    results: list[SearchResult] = field(default_factory=list)
    # Why the answer is missing, as a stable code the UI translates: llm_disabled,
    # embedding_unavailable, or an LLMError code (auth, quota, rate_limit, network, ...).
    notice: str | None = None


class RagService:
    def __init__(
        self,
        settings: Settings,
        embedder: BaseEmbedder,
        store: DocumentStore | BaseVectorIndex,
        llm: BaseLLMClient | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        # A bare vector index is the file backend: keep it on disk in settings.index_dir.
        if isinstance(store, BaseVectorIndex):
            store = MemoryStore(store, settings.index_dir)
        self.store = store
        self.llm = llm
        # One process, one writer: the lock keeps vectors and document records in sync.
        self._lock = threading.RLock()
        self.store.ensure_embedder(embedder)

    @property
    def index(self) -> BaseVectorIndex:
        """The in-memory vector index (file backend only)."""
        if not isinstance(self.store, MemoryStore):
            raise AttributeError("index exists only with the file storage backend")  # noqa: TRY004
        return self.store.index

    def _ready_count(self) -> int:
        return len(self.store.list_documents(DocumentStatus.READY))

    def add_document(self, data: bytes, filename: str) -> AddResult:
        doc_id = compute_doc_id(data)
        with self._lock:
            existing = self.store.get_document(doc_id)
            if existing is not None and existing.status == DocumentStatus.READY:
                return AddResult(doc_id, existing.filename, existing.total_chunks, duplicate=True)
            if self._ready_count() >= self.settings.max_documents:
                raise DocumentLimitError(
                    f"Limit of {self.settings.max_documents} documents reached."
                )

        ingested = ingest_document(
            data,
            filename,
            max_chars=self.settings.chunk_max_chars,
            overlap_chars=self.settings.chunk_overlap_chars,
            max_docx_uncompressed_bytes=self.settings.max_docx_uncompressed_mb * 1024 * 1024,
            max_pdf_pages=self.settings.max_pdf_pages,
        )
        chunks = ingested.chunks
        try:
            vectors = self.embedder.embed_documents([c.text for c in chunks])
        except Exception as exc:
            logger.exception("Embedding %s failed", filename)
            raise EmbeddingError("The embedding model failed.") from exc

        with self._lock:
            existing = self.store.get_document(doc_id)
            if existing is not None and existing.status == DocumentStatus.READY:
                return AddResult(doc_id, filename, len(chunks), duplicate=True)  # concurrent
            upload_path = self._upload_path(doc_id, filename)
            record = DocumentRecord(
                doc_id,
                filename,
                original_filename=filename,
                mime_type=mime_type_for(filename),
                file_size=len(data),
                storage_path=upload_path.name,
                language=document_language(chunks),
                status=DocumentStatus.READY,
                total_pages=ingested_pages(chunks),
                total_chunks=len(chunks),
            )
            try:
                upload_path.write_bytes(data)
                self.store.add_document(record, chunks, vectors)
            except Exception:
                # The store rolled its own part back; the uploaded file goes too.
                logger.exception("Indexing %s failed; rolling back", filename)
                upload_path.unlink(missing_ok=True)
                raise
        logger.info("Indexed %s (doc_id=%s, %d chunks)", filename, doc_id, len(chunks))
        return AddResult(doc_id, filename, len(chunks), False, ingested.skipped_pages)

    def _upload_path(self, doc_id: str, filename: str) -> Path:
        # Stored under a content-derived name: user input never reaches the path.
        upload_dir = self.settings.upload_dir
        upload_dir.mkdir(parents=True, exist_ok=True)
        return upload_dir / f"{doc_id}{file_extension(filename)}"

    def search(
        self,
        query: str,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        """Chunks scoring at least ``min_score``, optionally only from ``document_ids``.

        Raises EmbeddingError if the model fails."""
        try:
            query_vector = self.embedder.embed_query(query)
        except Exception as exc:
            logger.exception("Embedding the query failed")
            raise EmbeddingError("The embedding model failed.") from exc
        with self._lock:
            return self.store.search(
                query_vector,
                top_k or self.settings.top_k,
                min_score=self.settings.min_score,
                document_ids=document_ids,
            )

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
        answer_language: str | None = None,
    ) -> AskResult:
        try:
            results = self.search(question, top_k, document_ids)
        except EmbeddingError:
            return AskResult("retrieval_only", None, False, notice="embedding_unavailable")
        # search() already dropped chunks below min_score, so without an LLM "found"
        # means at least one passage cleared the relevance threshold.
        if self.llm is None:
            return AskResult(
                "retrieval_only",
                None,
                bool(results),
                results=results,
                notice="llm_disabled",
            )
        try:
            answer = generate_answer(self.llm, question, results, answer_language)
        except LLMError as exc:
            logger.warning(
                "LLM failed, falling back to retrieval-only",
                extra={"fields": {"llm_error": exc.code, "detail": str(exc)}},
            )
            return AskResult(
                "retrieval_only", None, bool(results), results=results, notice=exc.code
            )
        except Exception:  # never let an SDK surprise break /ask
            logger.exception("Unexpected LLM failure, falling back to retrieval-only")
            return AskResult("retrieval_only", None, bool(results), results=results, notice="api")
        return AskResult("rag", answer.text or None, answer.answer_found, answer.citations, results)

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document, its chunks and its upload; False if it is unknown."""
        with self._lock:
            if not self.store.delete_document(doc_id):
                return False
            self._delete_upload(doc_id)
        logger.info("Deleted document %s", doc_id)
        return True

    def clear_documents(self) -> int:
        """Remove every document; returns how many were removed."""
        with self._lock:
            doc_ids = self.store.clear()
            for doc_id in doc_ids:
                self._delete_upload(doc_id)
        logger.info("Cleared %d documents", len(doc_ids))
        return len(doc_ids)

    def _delete_upload(self, doc_id: str) -> None:
        # doc_id is a hex content hash, never raw user input, so the glob stays inside upload_dir.
        if self.settings.upload_dir.is_dir():
            for path in self.settings.upload_dir.glob(f"{doc_id}.*"):
                path.unlink(missing_ok=True)

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            return self.store.get_document(doc_id)

    def list_documents(self, status: str | None = None) -> list[DocumentRecord]:
        with self._lock:
            return self.store.list_documents(status)

    def documents(self) -> list[dict]:
        """Searchable documents in the legacy shape: doc_id, filename, chunks."""
        return [
            {"doc_id": r.doc_id, "filename": r.filename, "chunks": r.total_chunks}
            for r in self.list_documents(DocumentStatus.READY)
        ]

    def stats(self) -> dict:
        with self._lock:
            return {
                "documents": self._ready_count(),
                "chunks": self.store.chunk_count(),
                "index_backend": self.store.name,
                "llm_enabled": self.llm is not None,
                "llm_provider": self.llm.provider if self.llm else None,
                "llm_model": self.llm.model if self.llm else None,
            }


_MIME_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def mime_type_for(filename: str) -> str:
    return _MIME_TYPES.get(file_extension(filename), "application/octet-stream")


def document_language(chunks: list) -> str | None:
    """The language most of the document's text is in, by chunk length."""
    totals: dict[str, int] = {}
    for chunk in chunks:
        code = getattr(chunk, "language", None) or detect_language_code(chunk.text)
        if code:
            totals[code] = totals.get(code, 0) + len(chunk.text)
    return max(totals, key=totals.__getitem__) if totals else None


def ingested_pages(chunks: list) -> int | None:
    pages = [c.page for c in chunks if c.page is not None]
    return max(pages) if pages else None


def create_store(settings: Settings) -> DocumentStore:
    """The storage backend selected by STORAGE_BACKEND."""
    if settings.storage_backend == "postgres":
        if settings.database_url is None or not settings.database_url.get_secret_value():
            raise RuntimeError("STORAGE_BACKEND=postgres needs DATABASE_URL.")
        from document_search.storage.pgvector import PgVectorStore  # needs psycopg

        # The schema comes from `alembic upgrade head`, run before the app starts.
        return PgVectorStore(
            settings.database_url.get_secret_value(), pool_size=settings.db_pool_size
        )
    return MemoryStore(load_index(settings.index_backend, settings.index_dir), settings.index_dir)


def build_service(settings: Settings) -> RagService:
    """Wire up real components from settings."""
    embedder = SentenceTransformerEmbedder(
        settings.embedding_model,
        query_prefix=settings.embedding_query_prefix,
        passage_prefix=settings.embedding_passage_prefix,
    )
    store = create_store(settings)
    llm = build_llm_client(
        settings.llm_provider,
        settings.llm_api_key(),
        settings.resolved_llm_model,
        settings.llm_effort,
        settings.llm_max_tokens,
        settings.llm_timeout_s,
    )
    return RagService(settings, embedder, store, llm)
