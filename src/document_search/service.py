"""Orchestrates ingestion, retrieval and generation behind one object."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Literal

from document_search.config import Settings
from document_search.generation import (
    BaseLLMClient,
    LLMError,
    build_llm_client,
    generate_answer,
)
from document_search.ingestion import (
    IngestionError,
    compute_doc_id,
    file_extension,
    ingest_document,
)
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
    utc_now,
)

logger = logging.getLogger(__name__)


class DocumentLimitError(RuntimeError):
    """The index already holds the maximum number of documents."""


_IN_PROGRESS = (DocumentStatus.UPLOADED, DocumentStatus.PROCESSING)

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
        self._recover_interrupted()

    def _recover_interrupted(self) -> None:
        """Fail uploads whose processing was cut off (e.g. by a restart).

        The file store has one process, so anything unfinished at startup was cut off.
        A shared database may have other processes working, so only uploads untouched
        for PROCESSING_TIMEOUT_S count as cut off."""
        single_process = isinstance(self.store, MemoryStore)
        cutoff = utc_now() - timedelta(seconds=self.settings.processing_timeout_s)
        for record in self.store.list_documents():
            if record.status not in _IN_PROGRESS:
                continue
            if single_process or record.updated_at is None or record.updated_at < cutoff:
                logger.warning("Upload %s was interrupted; marking it failed", record.doc_id)
                self._mark_failed(record, "interrupted")

    @property
    def index(self) -> BaseVectorIndex:
        """The in-memory vector index (file backend only)."""
        if not isinstance(self.store, MemoryStore):
            raise AttributeError("index exists only with the file storage backend")  # noqa: TRY004
        return self.store.index

    def _active_count(self, exclude: str | None = None) -> int:
        """Documents that are ready or on their way there (they count toward the limit)."""
        return sum(
            1
            for r in self.store.list_documents()
            if r.status != DocumentStatus.FAILED and r.doc_id != exclude
        )

    def _ready_count(self) -> int:
        return len(self.store.list_documents(DocumentStatus.READY))

    def _is_stale(self, record: DocumentRecord) -> bool:
        cutoff = utc_now() - timedelta(seconds=self.settings.processing_timeout_s)
        return record.updated_at is None or record.updated_at < cutoff

    # --- upload pipeline: uploaded -> processing -> ready | failed ------------------
    def register_upload(self, data: bytes, filename: str) -> tuple[DocumentRecord, bool]:
        """Store the file and an "uploaded" record; (record, True) if it needs processing.

        A file that is already ready, or being processed, is returned with False. A file
        whose earlier upload failed is accepted again."""
        doc_id = compute_doc_id(data)
        with self._lock:
            existing = self.store.get_document(doc_id)
            if existing is not None:
                if existing.status == DocumentStatus.READY:
                    return existing, False
                if existing.status in _IN_PROGRESS and not self._is_stale(existing):
                    return existing, False
            if self._active_count(exclude=doc_id) >= self.settings.max_documents:
                raise DocumentLimitError(
                    f"Limit of {self.settings.max_documents} documents reached."
                )
            upload_path = self._upload_path(doc_id, filename)
            upload_path.write_bytes(data)
            record = DocumentRecord(
                doc_id,
                filename,
                original_filename=filename,
                mime_type=mime_type_for(filename),
                file_size=len(data),
                storage_path=upload_path.name,
                status=DocumentStatus.UPLOADED,
                created_at=existing.created_at if existing else utc_now(),
            )
            try:
                self.store.save_document(record)
            except Exception:
                upload_path.unlink(missing_ok=True)
                raise
        logger.info("Registered upload %s (doc_id=%s)", filename, doc_id)
        return record, True

    def process_document(self, doc_id: str) -> tuple[DocumentRecord, list[int]]:
        """Parse, chunk, embed and index a registered upload.

        Returns the ready record and the PDF pages that could not be read. On failure the
        record turns "failed" with ``processing_error`` set to a stable code, the stored
        file is removed, and the original exception is re-raised."""
        record = self.store.get_document(doc_id)
        if record is None or record.storage_path is None:
            raise KeyError(doc_id)
        record.status = DocumentStatus.PROCESSING
        self.store.save_document(record)
        try:
            data = (self.settings.upload_dir / record.storage_path).read_bytes()
            ingested = ingest_document(
                data,
                record.filename,
                max_chars=self.settings.chunk_max_chars,
                overlap_chars=self.settings.chunk_overlap_chars,
                max_docx_uncompressed_bytes=self.settings.max_docx_uncompressed_mb * 1024 * 1024,
                max_pdf_pages=self.settings.max_pdf_pages,
            )
            chunks = ingested.chunks
            try:
                vectors = self.embedder.embed_documents([c.text for c in chunks])
            except Exception as exc:
                logger.exception("Embedding %s failed", record.filename)
                raise EmbeddingError("The embedding model failed.") from exc
            record.status = DocumentStatus.READY
            record.language = document_language(chunks)
            record.total_pages = ingested_pages(chunks)
            record.total_chunks = len(chunks)
            record.processing_error = None
            with self._lock:
                self.store.add_document(record, chunks, vectors)
        except Exception as exc:
            if isinstance(exc, IngestionError):
                code = exc.code
            elif isinstance(exc, EmbeddingError):
                code = "embedding_unavailable"
            else:
                logger.exception("Indexing %s failed; rolling back", record.filename)
                code = "internal_error"
            self._mark_failed(record, code)
            raise
        logger.info(
            "Indexed %s (doc_id=%s, %d chunks)", record.filename, doc_id, record.total_chunks
        )
        return record, ingested.skipped_pages

    def _mark_failed(self, record: DocumentRecord, code: str) -> None:
        """Best effort: a failure to record the failure must not hide the original error."""
        if record.storage_path:
            (self.settings.upload_dir / record.storage_path).unlink(missing_ok=True)
        record.status = DocumentStatus.FAILED
        record.processing_error = code
        record.storage_path = None
        record.total_chunks = 0
        try:
            self.store.save_document(record)
        except Exception:
            logger.exception("Could not mark %s as failed", record.doc_id)

    def add_document(self, data: bytes, filename: str) -> AddResult:
        """Register and process an upload in one call (the legacy POST /documents)."""
        record, needs_processing = self.register_upload(data, filename)
        if not needs_processing:
            return AddResult(record.doc_id, record.filename, record.total_chunks, duplicate=True)
        record, skipped_pages = self.process_document(record.doc_id)
        return AddResult(record.doc_id, record.filename, record.total_chunks, False, skipped_pages)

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
