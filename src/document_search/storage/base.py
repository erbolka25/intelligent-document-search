"""The storage interface RagService talks to: documents, their chunks and vectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from document_search.ingestion import Chunk
    from document_search.retrieval import BaseEmbedder, SearchResult


class EmbeddingError(RuntimeError):
    """The embedding model failed, so text cannot be searched or indexed right now."""


class DocumentStatus(StrEnum):
    """uploaded -> processing -> ready, or failed (with processing_error)."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass
class DocumentRecord:
    """One uploaded document. ``doc_id`` is the content hash (compute_doc_id)."""

    doc_id: str
    filename: str
    original_filename: str | None = None
    mime_type: str | None = None
    file_size: int | None = None
    storage_path: str | None = None
    language: str | None = None  # most frequent chunk language: ky, ru or en
    status: str = DocumentStatus.READY
    total_pages: int | None = None
    total_chunks: int = 0
    processing_error: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = str(self.status)
        data["created_at"] = self.created_at.isoformat()
        data["updated_at"] = self.updated_at.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> DocumentRecord:
        values = dict(data)
        for key in ("created_at", "updated_at"):
            if isinstance(values.get(key), str):
                values[key] = datetime.fromisoformat(values[key])
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in values.items() if k in known})


class DocumentStore(ABC):
    """Documents with their chunks and embeddings, and cosine search over them.

    Implementations: MemoryStore (NumPy/FAISS index plus JSON files on disk) and
    PgVectorStore (PostgreSQL with pgvector). Both are covered by the same contract
    tests (tests/test_store_contract.py)."""

    name: str

    @abstractmethod
    def ensure_embedder(self, embedder: BaseEmbedder) -> None:
        """Make the stored vectors match ``embedder``; re-embed all chunks if they don't.

        Raises EmbeddingError if re-embedding fails; the stored data is then unchanged."""

    @abstractmethod
    def get_document(self, doc_id: str) -> DocumentRecord | None: ...

    @abstractmethod
    def list_documents(self, status: str | None = None) -> list[DocumentRecord]:
        """Documents in upload order, optionally only those with ``status``."""

    @abstractmethod
    def save_document(self, record: DocumentRecord) -> None:
        """Create or update a document's metadata (status changes), without chunks."""

    @abstractmethod
    def add_document(
        self, record: DocumentRecord, chunks: list[Chunk], vectors: np.ndarray
    ) -> None:
        """Store the chunks and vectors and the record (normally status ready) together:
        if anything fails, no chunk of the document is stored and the error is raised."""

    @abstractmethod
    def delete_document(self, doc_id: str) -> bool:
        """Remove the document and all its chunks; False if it did not exist."""

    @abstractmethod
    def clear(self) -> list[str]:
        """Remove every document; returns their ids."""

    @abstractmethod
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        min_score: float | None = None,
        document_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        """Best chunks by cosine similarity, best first, ranks from 1. ``document_ids``
        restricts the search to those documents (an empty list matches nothing)."""

    @abstractmethod
    def chunk_count(self) -> int: ...

    def check(self) -> None:
        """Raise if the backing storage is unreachable (used by /api/v1/health)."""

    def close(self) -> None:
        """Release connections."""
