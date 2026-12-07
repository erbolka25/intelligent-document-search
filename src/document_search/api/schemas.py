"""Request and response models."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from document_search.retrieval import SearchResult
from document_search.storage import DocumentStatus

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class LoginRequest(BaseModel):
    password: Annotated[str, StringConstraints(min_length=1, max_length=256)]


class OkResponse(BaseModel):
    ok: bool


class DeleteResponse(BaseModel):
    deleted: int


class SearchRequest(BaseModel):
    query: QueryText
    top_k: int = Field(default=5, ge=1, le=20)


class AskRequest(BaseModel):
    question: QueryText
    top_k: int = Field(default=5, ge=1, le=20)


class ChunkOut(BaseModel):
    rank: int = Field(description="Position in the results; also the [n] source number in answers")
    score: float
    doc_id: str
    filename: str
    page: int | None
    chunk_index: int
    char_start: int
    char_end: int
    text: str

    @classmethod
    def from_result(cls, result: SearchResult) -> ChunkOut:
        return cls(rank=result.rank, score=round(result.score, 4), **result.chunk.to_dict())


class SearchResponse(BaseModel):
    query: str
    results: list[ChunkOut]


class AskResponse(BaseModel):
    question: str
    mode: Literal["rag", "retrieval_only"]
    answer: str | None
    answer_found: bool
    citations: list[ChunkOut]
    results: list[ChunkOut]
    notice: str | None = Field(
        default=None, description="Why there is no generated answer, as a stable code"
    )
    notice_message: str | None = Field(default=None, description="The notice, localized")


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    duplicate: bool
    skipped_pages: list[int] = Field(
        default_factory=list, description="1-based PDF pages that could not be read"
    )


class DocumentOut(BaseModel):
    doc_id: str
    filename: str
    chunks: int


class HealthResponse(BaseModel):
    status: Literal["ok"]


class StatsResponse(BaseModel):
    documents: int
    max_documents: int
    chunks: int
    index_backend: str
    llm_enabled: bool
    llm_provider: str | None = None
    llm_model: str | None = None


class ErrorResponse(BaseModel):
    error: str = Field(description="Stable error code")
    message: str = Field(description="Localized, user-facing message")
    fields: list[str] | None = Field(default=None, description="Invalid fields (422 only)")


# --- API v1 ---------------------------------------------------------------------------

DocId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}$")]


class HealthV1(BaseModel):
    status: Literal["ok", "error"]
    storage: Literal["file", "postgres"]
    database: Literal["ok", "unavailable"] | None = Field(
        default=None, description="Postgres reachability; null with file storage"
    )


class DocumentV1(BaseModel):
    id: str
    filename: str
    original_filename: str
    mime_type: str | None
    file_size: int | None
    language: str | None = Field(description='"ky", "ru" or "en": most of the text')
    status: DocumentStatus
    total_pages: int | None
    total_chunks: int
    processing_error: str | None = Field(description="Stable code when status is failed")
    processing_error_message: str | None = None
    created_at: datetime | None
    updated_at: datetime | None
    duplicate: bool = Field(default=False, description="The same file was uploaded before")


class DocumentStatusOut(BaseModel):
    id: str
    status: DocumentStatus
    processing_error: str | None
    processing_error_message: str | None = None
    updated_at: datetime | None


class ChatAskRequest(BaseModel):
    question: QueryText
    document_ids: list[DocId] | None = Field(
        default=None,
        max_length=50,
        description="Search only these ready documents; all ready documents when omitted",
    )
    answer_language: Literal["ky", "ru", "en"] | None = Field(
        default=None, description="Answer language; the question's language when omitted"
    )
    top_k: int = Field(default=5, ge=1, le=20)


class CitationOut(BaseModel):
    source: int = Field(description="The [n] number used in the answer")
    document_id: str
    filename: str
    page: int | None
    chunk_index: int
    score: float
    text: str

    @classmethod
    def from_result(cls, result: SearchResult) -> CitationOut:
        chunk = result.chunk
        return cls(
            source=result.rank,
            document_id=chunk.doc_id,
            filename=chunk.filename,
            page=chunk.page,
            chunk_index=chunk.chunk_index,
            score=round(result.score, 4),
            text=chunk.text,
        )


class ChatAskResponse(BaseModel):
    question: str
    answer: str | None
    citations: list[CitationOut]
    insufficient_evidence: bool = Field(
        description="True when the documents do not support an answer (nothing is shown)"
    )
    mode: Literal["rag", "retrieval_only"]
    notice: str | None = None
    notice_message: str | None = None
