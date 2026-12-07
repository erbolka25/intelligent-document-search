"""PgVectorStore: documents and chunk embeddings in PostgreSQL with pgvector.

Search orders by cosine distance (``<=>``) and is served by the HNSW index; filters
(status, document_ids) use pgvector's iterative index scan, so a filter cannot starve
the result list. Several app processes may share one database."""

from __future__ import annotations

import logging

import numpy as np
from sqlalchemy import delete, func, insert, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from document_search.db import (
    EMBEDDING_DIM,
    DocumentChunkRow,
    DocumentRow,
    StoreMeta,
    create_db_engine,
    run_migrations,
)
from document_search.ingestion import Chunk
from document_search.retrieval import BaseEmbedder, SearchResult
from document_search.storage.base import (
    DocumentRecord,
    DocumentStatus,
    DocumentStore,
    EmbeddingError,
    utc_now,
)

logger = logging.getLogger(__name__)

EMBEDDING_META_KEY = "embedding"
_REEMBED_BATCH = 64


def _to_record(row: DocumentRow) -> DocumentRecord:
    return DocumentRecord(
        doc_id=row.id,
        filename=row.filename,
        original_filename=row.original_filename,
        mime_type=row.mime_type,
        file_size=row.file_size,
        storage_path=row.storage_path,
        language=row.language,
        status=DocumentStatus(row.status),
        total_pages=row.total_pages,
        total_chunks=row.total_chunks,
        processing_error=row.processing_error,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _row_values(record: DocumentRecord) -> dict:
    return {
        "id": record.doc_id,
        "filename": record.filename,
        "original_filename": record.original_filename or record.filename,
        "mime_type": record.mime_type,
        "file_size": record.file_size,
        "storage_path": record.storage_path,
        "language": record.language,
        "status": str(record.status),
        "total_pages": record.total_pages,
        "total_chunks": record.total_chunks,
        "processing_error": record.processing_error,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


class PgVectorStore(DocumentStore):
    name = "pgvector"

    def __init__(self, url: str, pool_size: int = 5, create_schema: bool = False) -> None:
        if create_schema:
            run_migrations(url)
        self.engine = create_db_engine(url, pool_size=pool_size)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def _begin(self) -> Session:
        return self._session.begin()

    # --- embedder identity -------------------------------------------------------
    def ensure_embedder(self, embedder: BaseEmbedder) -> None:
        """Record the embedder behind the stored vectors; re-embed if it changed."""
        dim = int(np.asarray(embedder.embed_query("dimension check")).shape[-1])
        if dim != EMBEDDING_DIM:
            raise ValueError(
                f"The embedding model returns {dim}-dim vectors, but the database column is "
                f"vector({EMBEDDING_DIM}). Use a {EMBEDDING_DIM}-dim model or add a migration."
            )
        current = {**embedder.identity, "dim": dim}
        with self._begin() as session:
            meta = session.get(StoreMeta, EMBEDDING_META_KEY, with_for_update=True)
            if meta is not None and meta.value == current:
                return
            count = session.scalar(select(func.count()).select_from(DocumentChunkRow)) or 0
            if count:
                logger.warning(
                    "Stored vectors were built with %s, the configured embedder is %s: "
                    "re-embedding %d chunks",
                    meta.value if meta else "an unknown model",
                    current,
                    count,
                )
                self._reembed(session, embedder)
            if meta is None:
                session.add(StoreMeta(key=EMBEDDING_META_KEY, value=current))
            else:
                meta.value, meta.updated_at = current, utc_now()

    def _reembed(self, session: Session, embedder: BaseEmbedder) -> None:
        """Runs inside the caller's transaction: all chunks change, or none do."""
        rows = session.execute(
            select(DocumentChunkRow.id, DocumentChunkRow.content).order_by(DocumentChunkRow.id)
        ).all()
        for start in range(0, len(rows), _REEMBED_BATCH):
            batch = rows[start : start + _REEMBED_BATCH]
            try:
                vectors = embedder.embed_documents([r.content for r in batch])
            except Exception as exc:
                raise EmbeddingError("Re-embedding the stored chunks failed.") from exc
            session.execute(
                update(DocumentChunkRow),
                [{"id": r.id, "embedding": v} for r, v in zip(batch, vectors, strict=True)],
            )

    # --- documents ---------------------------------------------------------------
    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._session() as session:
            row = session.get(DocumentRow, doc_id)
            return _to_record(row) if row else None

    def list_documents(self, status: str | None = None) -> list[DocumentRecord]:
        query = select(DocumentRow).order_by(DocumentRow.created_at, DocumentRow.id)
        if status is not None:
            query = query.where(DocumentRow.status == str(status))
        with self._session() as session:
            return [_to_record(row) for row in session.scalars(query)]

    def _upsert(self, session: Session, record: DocumentRecord) -> None:
        record.updated_at = utc_now()
        session.merge(DocumentRow(**_row_values(record)))

    def save_document(self, record: DocumentRecord) -> None:
        with self._begin() as session:
            self._upsert(session, record)

    def add_document(
        self, record: DocumentRecord, chunks: list[Chunk], vectors: np.ndarray
    ) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        if len(vectors) and vectors.shape[1] != EMBEDDING_DIM:
            raise ValueError(f"expected {EMBEDDING_DIM}-dim vectors, got {vectors.shape[1]}")
        # One transaction: the record turns ready together with all of its chunks.
        with self._begin() as session:
            self._upsert(session, record)
            session.flush()
            session.execute(
                delete(DocumentChunkRow).where(DocumentChunkRow.document_id == record.doc_id)
            )
            if chunks:
                session.execute(
                    insert(DocumentChunkRow),
                    [
                        {
                            "document_id": record.doc_id,
                            "chunk_index": c.chunk_index,
                            "content": c.text,
                            "page_number": c.page,
                            "char_start": c.char_start,
                            "char_end": c.char_end,
                            "token_count": c.token_count,
                            "language": c.language,
                            "section": c.section,
                            "embedding": v,
                        }
                        for c, v in zip(chunks, vectors, strict=True)
                    ],
                )

    def delete_document(self, doc_id: str) -> bool:
        # ON DELETE CASCADE removes the chunks in the same statement.
        with self._begin() as session:
            result = session.execute(delete(DocumentRow).where(DocumentRow.id == doc_id))
            return bool(result.rowcount)

    def clear(self) -> list[str]:
        with self._begin() as session:
            return list(session.scalars(delete(DocumentRow).returning(DocumentRow.id)))

    def chunk_count(self) -> int:
        with self._session() as session:
            return session.scalar(select(func.count()).select_from(DocumentChunkRow)) or 0

    # --- search ------------------------------------------------------------------
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        min_score: float | None = None,
        document_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0 or document_ids == []:
            return []
        query_vector = np.asarray(query_vector, dtype=np.float32)
        distance = DocumentChunkRow.embedding.cosine_distance(query_vector)
        query = (
            select(DocumentChunkRow, DocumentRow.filename, distance.label("distance"))
            .join(DocumentRow, DocumentRow.id == DocumentChunkRow.document_id)
            .where(DocumentRow.status == DocumentStatus.READY.value)
            .order_by(distance)
            .limit(top_k)
        )
        if document_ids is not None:
            query = query.where(DocumentChunkRow.document_id.in_(document_ids))
        if min_score is not None:
            query = query.where(distance <= 1.0 - min_score)
        with self._begin() as session:
            # Keep scanning the HNSW graph until LIMIT rows pass the filters, in
            # exact distance order (pgvector >= 0.8; SET LOCAL ends with the transaction).
            session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
            session.execute(text(f"SET LOCAL hnsw.ef_search = {max(40, int(top_k) * 4)}"))
            rows = session.execute(query).all()
        results = []
        for rank, (row, filename, dist) in enumerate(rows, 1):
            chunk = Chunk(
                row.document_id,
                filename,
                row.page_number,
                row.chunk_index,
                row.char_start,
                row.char_end,
                row.content,
                section=row.section,
                language=row.language,
                token_count=row.token_count,
            )
            results.append(SearchResult(chunk, float(1.0 - dist), rank))
        return results

    # --- health ------------------------------------------------------------------
    def check(self) -> None:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    def close(self) -> None:
        self.engine.dispose()
