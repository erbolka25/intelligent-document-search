"""API v1: versioned routes for health, documents with processing status, and chat.

Uploads are processed in the background: POST returns 202 with status "uploaded",
and GET /api/v1/documents/{id}/status follows it to "ready" or "failed"."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, Request, UploadFile
from fastapi.responses import JSONResponse

from document_search.api.common import DOC_ID, ApiError, read_upload
from document_search.api.schemas import (
    ChatAskRequest,
    ChatAskResponse,
    CitationOut,
    DeleteResponse,
    DocumentStatusOut,
    DocumentV1,
    HealthV1,
)
from document_search.config import Settings
from document_search.i18n import request_language, translate
from document_search.service import RagService
from document_search.storage import DocumentRecord, DocumentStatus

logger = logging.getLogger("document_search.api")

ANSWER_LANGUAGES = {"ky": "Kyrgyz", "ru": "Russian", "en": "English"}


def _document_out(request: Request, record: DocumentRecord, **extra: object) -> DocumentV1:
    error = record.processing_error
    message = translate(request_language(request), f"errors.{error}") if error else None
    return DocumentV1(
        id=record.doc_id,
        filename=record.filename,
        original_filename=record.original_filename or record.filename,
        mime_type=record.mime_type,
        file_size=record.file_size,
        language=record.language,
        status=record.status,
        total_pages=record.total_pages,
        total_chunks=record.total_chunks,
        processing_error=error,
        processing_error_message=message,
        created_at=record.created_at,
        updated_at=record.updated_at,
        **extra,
    )


def build_v1_router(
    settings: Settings,
    get_service: Callable[[Request], RagService],
    limit_uploads: Callable[[Request], None],
    limit_asks: Callable[[Request], None],
) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["v1"])

    def _get(request: Request, doc_id: str) -> DocumentRecord:
        record = get_service(request).get_document(doc_id) if DOC_ID.match(doc_id) else None
        if record is None:
            raise ApiError(404, "not_found")
        return record

    @router.get("/health", response_model=HealthV1, responses={503: {"model": HealthV1}})
    def health(request: Request):
        storage = settings.storage_backend
        if storage != "postgres":
            return HealthV1(status="ok", storage=storage, database=None)
        try:
            get_service(request).store.check()
        except Exception:
            logger.exception("Database health check failed")
            body = HealthV1(status="error", storage=storage, database="unavailable")
            return JSONResponse(status_code=503, content=body.model_dump())
        return HealthV1(status="ok", storage=storage, database="ok")

    @router.get("/documents", response_model=list[DocumentV1])
    def list_documents(request: Request, status: DocumentStatus | None = None):
        records = get_service(request).list_documents(status)
        return [_document_out(request, r) for r in records]

    @router.post(
        "/documents",
        response_model=DocumentV1,
        status_code=202,
        responses={200: {"model": DocumentV1, "description": "Already uploaded"}},
    )
    def upload_document(
        request: Request,
        background: BackgroundTasks,
        file: Annotated[UploadFile, File()],
    ):
        limit_uploads(request)
        data, filename = read_upload(file, settings)
        service = get_service(request)
        record, needs_processing = service.register_upload(data, filename)
        if not needs_processing:
            body = _document_out(request, record, duplicate=True)
            return JSONResponse(status_code=200, content=body.model_dump(mode="json"))
        background.add_task(_process, service, record.doc_id)
        return _document_out(request, record)

    @router.get("/documents/{doc_id}", response_model=DocumentV1)
    def get_document(request: Request, doc_id: str):
        return _document_out(request, _get(request, doc_id))

    @router.get("/documents/{doc_id}/status", response_model=DocumentStatusOut)
    def get_status(request: Request, doc_id: str):
        record = _get(request, doc_id)
        out = _document_out(request, record)
        return DocumentStatusOut(
            id=out.id,
            status=out.status,
            processing_error=out.processing_error,
            processing_error_message=out.processing_error_message,
            updated_at=out.updated_at,
        )

    @router.delete("/documents/{doc_id}", response_model=DeleteResponse)
    def delete_document(request: Request, doc_id: str):
        limit_uploads(request)
        if not DOC_ID.match(doc_id) or not get_service(request).delete_document(doc_id):
            raise ApiError(404, "not_found")
        return DeleteResponse(deleted=1)

    @router.post("/chat/ask", response_model=ChatAskResponse)
    def chat_ask(request: Request, body: ChatAskRequest):
        limit_asks(request)
        service = get_service(request)
        if body.document_ids is not None:
            for doc_id in body.document_ids:
                record = _get(request, doc_id)
                if record.status != DocumentStatus.READY:
                    raise ApiError(409, "document_not_ready", doc_status=record.status)
        language = ANSWER_LANGUAGES.get(body.answer_language) if body.answer_language else None
        result = service.ask(body.question, body.top_k, body.document_ids, language)
        lang = request_language(request)
        return ChatAskResponse(
            question=body.question,
            answer=result.answer,
            citations=[CitationOut.from_result(r) for r in result.citations],
            insufficient_evidence=not result.answer_found,
            mode=result.mode,
            notice=result.notice,
            notice_message=translate(lang, f"notices.{result.notice}") if result.notice else None,
        )

    return router


def _process(service: RagService, doc_id: str) -> None:
    """Background task: the outcome is recorded in the document's status."""
    try:
        service.process_document(doc_id)
    except Exception as exc:  # noqa: BLE001 - recorded in the status
        logger.warning(
            "Processing %s failed", doc_id, extra={"fields": {"error": type(exc).__name__}}
        )
