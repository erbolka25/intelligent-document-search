"""MemoryStore: the NumPy/FAISS vector index, with document metadata in a JSON file."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

from document_search.ingestion import Chunk
from document_search.retrieval import BaseEmbedder, BaseVectorIndex, SearchResult
from document_search.storage.base import (
    DocumentRecord,
    DocumentStatus,
    DocumentStore,
    EmbeddingError,
)

logger = logging.getLogger(__name__)

# Document metadata (status, sizes, timestamps) next to the index files. An index saved
# before this file existed gets one ready record per document found in its chunks.
DOCUMENTS_FILE = "documents.json"


class MemoryStore(DocumentStore):
    """Everything in memory, persisted to ``index_dir`` after every change.

    One process, one writer: RagService serializes calls with its lock."""

    def __init__(self, index: BaseVectorIndex, index_dir: str | Path) -> None:
        self.index = index
        self.index_dir = Path(index_dir)
        self.name = index.name
        self._records: dict[str, DocumentRecord] = self._load_records()

    # --- metadata file ----------------------------------------------------------
    def _load_records(self) -> dict[str, DocumentRecord]:
        records: dict[str, DocumentRecord] = {}
        path = self.index_dir / DOCUMENTS_FILE
        if path.exists():
            try:
                for item in json.loads(path.read_text(encoding="utf-8")):
                    record = DocumentRecord.from_dict(item)
                    records[record.doc_id] = record
            except (ValueError, TypeError, KeyError):
                logger.warning("Ignoring unreadable %s; rebuilding it from the index", path)
                records = {}
        # The chunks are the source of truth for which documents are searchable.
        indexed = {d["doc_id"]: d for d in self.index.documents()}
        for doc_id, doc in indexed.items():
            record = records.get(doc_id)
            if record is None:
                records[doc_id] = DocumentRecord(
                    doc_id, doc["filename"], total_chunks=doc["chunks"]
                )
            elif record.status != DocumentStatus.READY:
                record.status, record.total_chunks = DocumentStatus.READY, doc["chunks"]
        for doc_id, record in list(records.items()):
            if record.status == DocumentStatus.READY and doc_id not in indexed:
                del records[doc_id]  # its chunks are gone (e.g. saved before a crash)
        return records

    def _save_records(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        path = self.index_dir / DOCUMENTS_FILE
        tmp = path.with_suffix(".json.tmp")
        payload = [r.to_dict() for r in self._records.values()]
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    # --- DocumentStore ----------------------------------------------------------
    def ensure_embedder(self, embedder: BaseEmbedder) -> None:
        """Re-embed the stored chunks if they were embedded by another model or prefixes.

        Vectors from different embedders are not comparable, even at the same dimension,
        so they are never mixed: an index without metadata (saved before it existed) is
        re-embedded too. The files on disk are replaced only after re-embedding succeeds.
        """
        current = embedder.identity
        stored = self.index.embedding
        if stored == current:
            return
        if not len(self.index):
            self.index.embedding = current
            return
        old_dim = self.index.dim
        logger.warning(
            "Index in %s was built with %s (dim %s), but the configured embedder is %s: "
            "re-embedding %d chunks",
            self.index_dir,
            stored or "an unknown model (no metadata)",
            old_dim,
            current,
            len(self.index),
            extra={"fields": {"stored": stored, "configured": current}},
        )
        try:
            vectors = embedder.embed_documents([c.text for c in self.index.chunks()])
        except Exception as exc:
            raise EmbeddingError("Re-embedding the index failed.") from exc
        self.index.replace_vectors(vectors)
        self.index.embedding = current
        self.index.save(self.index_dir)
        logger.warning(
            "Re-embedded %d chunks (dim %s -> %s) and saved the index",
            len(self.index),
            old_dim,
            self.index.dim,
        )

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        return self._records.get(doc_id)

    def list_documents(self, status: str | None = None) -> list[DocumentRecord]:
        return [r for r in self._records.values() if status is None or r.status == status]

    def save_document(self, record: DocumentRecord) -> None:
        self._records[record.doc_id] = record
        self._save_records()

    def add_document(
        self, record: DocumentRecord, chunks: list[Chunk], vectors: np.ndarray
    ) -> None:
        # Re-adding replaces the document's chunks instead of duplicating them.
        self.index.remove_document(record.doc_id)
        self.index.add(vectors, chunks)
        try:
            self.index.save(self.index_dir)
        except Exception:
            # Undo in memory and on disk, so a failed save never leaves a document
            # that is searchable now but gone after a restart.
            self.index.remove_document(record.doc_id)
            self._try_save()
            raise
        self._records[record.doc_id] = record
        self._save_records()

    def _try_save(self) -> None:
        """Best effort: a save interrupted between its two files leaves them mismatched."""
        try:
            self.index.save(self.index_dir)
        except Exception:
            logger.exception("Could not re-save the index after a rollback")

    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self._records and not self.index.has_document(doc_id):
            return False
        if self.index.remove_document(doc_id):
            self.index.save(self.index_dir)
        self._records.pop(doc_id, None)
        self._save_records()
        return True

    def clear(self) -> list[str]:
        doc_ids = list(self._records)
        self.index.clear()
        self.index.save(self.index_dir)
        self._records.clear()
        self._save_records()
        return doc_ids

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        min_score: float | None = None,
        document_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        # Chunks of a document that is not ready (e.g. being re-processed) are skipped.
        hidden = {d for d, r in self._records.items() if r.status != DocumentStatus.READY}
        if document_ids is None and not hidden:
            return self.index.search(query_vector, top_k, min_score=min_score)
        wanted = None if document_ids is None else set(document_ids)
        # Brute force over everything, then filter: fine at this index size.
        ranked = self.index.search(query_vector, len(self.index), min_score=min_score)
        kept = [
            r
            for r in ranked
            if r.chunk.doc_id not in hidden and (wanted is None or r.chunk.doc_id in wanted)
        ][:top_k]
        return [SearchResult(r.chunk, r.score, rank) for rank, r in enumerate(kept, 1)]

    def chunk_count(self) -> int:
        return len(self.index)
