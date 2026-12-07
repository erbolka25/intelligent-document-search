"""Pieces shared by the legacy routes and API v1: errors and upload validation."""

from __future__ import annotations

import re
from pathlib import PurePath

from fastapi import UploadFile

from document_search.config import Settings
from document_search.ingestion import DOCX_MAGIC, SUPPORTED_EXTENSIONS, file_extension

_UNSAFE_FILENAME_CHARS = re.compile(r"[^\w\-. ()]+")
# compute_doc_id: the first 16 hex digits of the file's SHA-256.
DOC_ID = re.compile(r"^[0-9a-f]{16}$")


class ApiError(Exception):
    """An expected failure with a stable code; the message is translated per request."""

    def __init__(self, status: int, code: str, **params: object) -> None:
        super().__init__(code)
        self.status, self.code, self.params = status, code, params


def sanitize_filename(raw: str | None) -> str:
    """Keep only the base name and a safe character set; never used as a disk path."""
    name = PurePath((raw or "").replace("\\", "/")).name
    name = _UNSAFE_FILENAME_CHARS.sub("_", name).strip(" .")
    stem, ext = PurePath(name).stem[:100], PurePath(name).suffix.lower()[:10]
    return f"{stem or 'document'}{ext}"


def check_content(data: bytes, ext: str) -> None:
    """Reject files whose bytes do not match their extension."""
    if ext == ".pdf" and b"%PDF-" not in data[:1024]:
        raise ApiError(400, "not_a_pdf")
    if ext == ".docx" and not data.startswith(DOCX_MAGIC):
        raise ApiError(400, "not_a_docx")
    if ext in (".txt", ".md") and b"\x00" in data[:8192]:
        raise ApiError(400, "not_text")


def read_upload(file: UploadFile, settings: Settings) -> tuple[bytes, str]:
    """(content, safe filename) of an uploaded file, or ApiError if it is not acceptable."""
    filename = sanitize_filename(file.filename)
    ext = file_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise ApiError(415, "unsupported_type")
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise ApiError(413, "file_too_large", max_mb=settings.max_upload_mb)
    if not data:
        raise ApiError(400, "empty_file")
    check_content(data, ext)
    return data, filename
