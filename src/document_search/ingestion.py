"""Document parsing and sentence-aware chunking."""

from __future__ import annotations

import hashlib
import io
import logging
import re
import unicodedata
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import PurePath

from document_search.language import detect_language_code

logger = logging.getLogger(__name__)


def clean_text(raw_text: str) -> str:
    """Collapse runs of whitespace (spaces, tabs, line breaks) into single spaces
    and strip leading/trailing whitespace. Letter case is preserved."""
    return " ".join(raw_text.split())


# .docx only: macro-enabled .docm is deliberately not accepted.
SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".md"}
DOCX_MAGIC = b"PK\x03\x04"  # every .docx is a ZIP archive
DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 500
_MAX_ZIP_ENTRIES = 10_000

# A boundary is a paragraph break, or whitespace after terminal punctuation followed
# by something that looks like the start of a new sentence (capital, digit, quote).
_SENTENCE_BOUNDARY = re.compile(r"\n|(?<=[.!?…]) (?=[\"'«(\[]?[A-ZА-ЯЁҢӨҮ0-9])")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


class IngestionError(ValueError):
    """Raised when a document cannot be parsed into usable text.

    ``code`` is a stable reason the API translates for the user: unsupported_type,
    empty_file, bad_encoding, corrupted_pdf, pdf_too_many_pages, corrupted_docx,
    docx_too_large or no_text.
    ``params`` fill placeholders in the translated message (e.g. ``max_mb``).
    """

    def __init__(self, code: str, message: str, **params: object) -> None:
        super().__init__(message)
        self.code = code
        self.params = params


@dataclass(frozen=True)
class Chunk:
    """A piece of a document plus the metadata needed to cite it."""

    doc_id: str
    filename: str
    page: int | None  # 1-based page for PDFs, None for plain text
    chunk_index: int  # position of the chunk within its document
    char_start: int  # offsets into the cleaned page text
    char_end: int
    text: str
    # Nearest heading above the chunk (DOCX and Markdown), so a citation without a
    # page number stays traceable. None for PDF/TXT and text before the first heading.
    section: str | None = None
    # "ky", "ru" or "en" from the script/word detector in language.py; None if unclear.
    language: str | None = None
    # Approximate token count: words plus punctuation marks (see count_tokens). Chunks
    # saved before these fields existed load with None.
    token_count: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ParsedDocument:
    pages: list[tuple[int | None, str]]  # (page_number, raw_text) of readable pages
    skipped_pages: list[int] = field(default_factory=list)  # 1-based, unreadable PDF pages
    # Heading per entry of ``pages`` (DOCX/Markdown split at headings); None: no headings.
    sections: list[str | None] | None = None


@dataclass
class IngestResult:
    chunks: list[Chunk]
    skipped_pages: list[int] = field(default_factory=list)


_TOKEN = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    """Approximate token count: each word (run of letters/digits) and each punctuation
    mark counts as one. Not a model tokenizer: subword tokenizers (embeddings, LLMs)
    split long or rare words further, so they report more tokens than this."""
    return len(_TOKEN.findall(text))


def compute_doc_id(data: bytes) -> str:
    """Content hash, so re-uploading the same file maps to the same document."""
    return hashlib.sha256(data).hexdigest()[:16]


def file_extension(filename: str) -> str:
    return PurePath(filename).suffix.lower()


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise IngestionError("bad_encoding", "Text file is not valid UTF-8 or Windows-1251.")


# Glyphs PDF extractors emit when a font has no usable Unicode mapping.
_GARBAGE_CHARS = {"�", "■", "□", "▪", "▫"}
_MIN_LETTERS = 10


def _is_garbage_char(ch: str) -> bool:
    if ch in _GARBAGE_CHARS:
        return True
    category = unicodedata.category(ch)
    # Control (except whitespace), private-use and unassigned code points.
    return (category == "Cc" and ch not in "\n\r\t") or category in {"Co", "Cn"}


def is_readable_text(text: str) -> bool:
    """Heuristic: does extracted page text look like real language?

    Broken font mappings show up as replacement characters and squares, or as one
    glyph repeated for every letter (e.g. Cyrillic extracted as "IIIII IIII").
    """
    visible = [ch for ch in text if not ch.isspace()]
    if sum(ch.isalpha() for ch in visible) < _MIN_LETTERS:
        return False
    if sum(_is_garbage_char(ch) for ch in visible) / len(visible) > 0.05:
        return False
    words = re.findall(r"[^\W\d_]{3,}", text)
    repeated = sum(len(set(w)) == 1 for w in words)
    return not words or repeated / len(words) <= 0.3


def clean_unicode(text: str) -> str:
    """NFKC-normalize (ligatures, full-width forms) and drop soft hyphens and control chars."""
    text = unicodedata.normalize("NFKC", text).replace("­", "")
    return "".join(" " if _is_garbage_char(ch) else ch for ch in text)


def _parse_pdf(data: bytes, max_pages: int = DEFAULT_MAX_PDF_PAGES) -> ParsedDocument:
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        raise IngestionError("corrupted_pdf", "PDF file is corrupted or cannot be read.") from exc
    pages: list[tuple[int | None, str]] = []
    skipped: list[int] = []
    with doc:
        if doc.needs_pass:
            raise IngestionError("corrupted_pdf", "PDF file is password-protected.")
        # Checked from the page tree before any page is rendered or its text extracted.
        if doc.page_count > max_pages:
            raise IngestionError(
                "pdf_too_many_pages",
                f"PDF has {doc.page_count} pages (limit {max_pages}).",
                max_pages=max_pages,
            )
        for number, page in enumerate(doc, 1):
            text = page.get_text("text")
            if is_readable_text(text):
                pages.append((number, clean_unicode(text)))
            elif text.strip() or page.get_images():
                skipped.append(number)  # has content we could not read (scan or broken font)
    return ParsedDocument(pages, skipped)


def _sections_document(sections: list[tuple[str | None, list[str]]]) -> ParsedDocument:
    """One entry per heading section; paragraphs are separated by blank lines."""
    pages: list[tuple[int | None, str]] = []
    headings: list[str | None] = []
    for heading, paragraphs in sections:
        text = "\n\n".join(p for p in paragraphs if p.strip())
        if text.strip():
            pages.append((None, clean_unicode(text)))
            headings.append(" ".join(heading.split()) if heading else None)
    return ParsedDocument(pages, sections=headings)


def check_docx_archive(data: bytes, max_uncompressed_bytes: int) -> None:
    """Zip-bomb guard, run before python-docx touches the file.

    Sums the uncompressed sizes declared in the ZIP directory. A lying header does not
    help an attacker: zipfile stops reading an entry at its declared size (and then
    fails the CRC check), so the declared total bounds what parsing can inflate."""
    if not data.startswith(DOCX_MAGIC):
        raise IngestionError("corrupted_docx", "DOCX file is not a ZIP archive.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        raise IngestionError("corrupted_docx", "DOCX archive cannot be read.") from exc
    total = sum(entry.file_size for entry in entries)
    if len(entries) > _MAX_ZIP_ENTRIES or total > max_uncompressed_bytes:
        raise IngestionError(
            "docx_too_large",
            f"DOCX unpacks to {total} bytes in {len(entries)} entries.",
            max_mb=max_uncompressed_bytes // (1024 * 1024),
        )


def _is_heading(paragraph) -> bool:
    try:
        name = (paragraph.style.name or "") if paragraph.style is not None else ""
    except (KeyError, ValueError, AttributeError):
        return False
    return name.lower().startswith(("heading", "title"))


def _table_rows(table) -> list[str]:
    """One line per row, cells joined with " | "; merged cells are listed once."""
    rows = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            text = " ".join(cell.text.split())
            if text and (not cells or cells[-1] != text):
                cells.append(text)
        if cells:
            rows.append(" | ".join(cells))
    return rows


def _parse_docx(data: bytes, max_uncompressed_bytes: int) -> ParsedDocument:
    check_docx_archive(data, max_uncompressed_bytes)
    import docx
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(io.BytesIO(data))
        sections: list[tuple[str | None, list[str]]] = [(None, [])]
        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                if _is_heading(block) and block.text.strip():
                    sections.append((block.text, [block.text]))
                else:
                    sections[-1][1].append(block.text)
            else:  # Table: rows go into the current section, in document order
                sections[-1][1].extend(_table_rows(block))
    except IngestionError:
        raise
    except Exception as exc:  # python-docx raises KeyError, lxml errors, PackageNotFoundError...
        raise IngestionError("corrupted_docx", "DOCX file cannot be parsed.") from exc
    return _sections_document(sections)


# --- Markdown ------------------------------------------------------------------

_MD_FENCE = re.compile(r"^ {0,3}(```|~~~)")
_MD_HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.*?)(?:\s+#+)?\s*$")
_MD_RULE = re.compile(r"^ {0,3}([-*_])(?:\s*\1){2,}\s*$")
_MD_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")
_MD_REFERENCE_DEFINITION = re.compile(r"^ {0,3}\[[^\]]+\]:\s+\S+")
_MD_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_MD_QUOTE = re.compile(r"^\s*(?:>\s?)+")
_MD_INLINE = [
    (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),  # image -> alt text
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),  # [text](url) -> text
    (re.compile(r"\[([^\]]+)\]\[[^\]]*\]"), r"\1"),  # [text][ref] -> text
    (re.compile(r"<((?:https?|mailto):[^>\s]+)>"), r"\1"),  # <https://...> -> url
    (re.compile(r"`([^`]+)`"), r"\1"),  # inline code -> code text
    (re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1"), r"\2"),  # bold
    (re.compile(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])"), r"\1"),  # *italic*
    (re.compile(r"(?<![\w_])_(?=\S)(.+?)(?<=\S)_(?![\w_])"), r"\1"),  # _italic_
    (re.compile(r"~~(?=\S)(.+?)(?<=\S)~~"), r"\1"),  # strikethrough
]


def _md_inline(line: str) -> str:
    for pattern, replacement in _MD_INLINE:
        line = pattern.sub(replacement, line)
    return line


def markdown_sections(text: str) -> list[tuple[str | None, list[str]]]:
    """Plain text of a Markdown document, split at headings.

    Headings stay as text (and name their section), links become their text, emphasis
    and quote/list markers are dropped. Fenced code is kept verbatim as text; only the
    fence lines go. Every list item and table row becomes its own paragraph."""
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    in_fence = False
    for line in text.replace("\r\n", "\n").split("\n"):
        lines = sections[-1][1]
        if _MD_FENCE.match(line):
            in_fence = not in_fence
            lines.append("")
            continue
        if in_fence:
            lines.append(line)
            continue
        heading = _MD_HEADING.match(line)
        if heading:
            title = _md_inline(heading.group(1)).strip()
            if title:
                sections.append((title, [title, ""]))
            continue
        if (
            _MD_RULE.match(line)
            or _MD_TABLE_SEPARATOR.match(line)
            or _MD_REFERENCE_DEFINITION.match(line)
        ):
            lines.append("")
            continue
        line = _MD_QUOTE.sub("", line)
        if _MD_LIST_ITEM.match(line) or line.lstrip().startswith("|"):
            lines.append("")  # a paragraph break keeps list items and table rows apart
            line = _MD_LIST_ITEM.sub("", line)
        lines.append(_md_inline(line))
    # Lines of a paragraph stay single-newline joined; normalize_text merges them.
    return [(heading, ["\n".join(lines)]) for heading, lines in sections]


def parse_pages(
    data: bytes,
    filename: str,
    *,
    max_docx_uncompressed_bytes: int = DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
) -> ParsedDocument:
    """Extract readable pages from a .txt, .md, .pdf or .docx file."""
    ext = file_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError("unsupported_type", f"Unsupported file type '{ext}'.")
    if not data:
        raise IngestionError("empty_file", "File is empty.")
    if ext == ".txt":
        return ParsedDocument([(None, clean_unicode(_decode_text(data)))])
    if ext == ".md":
        return _sections_document(markdown_sections(_decode_text(data)))
    if ext == ".docx":
        return _parse_docx(data, max_docx_uncompressed_bytes)
    return _parse_pdf(data, max_pdf_pages)


def normalize_text(raw: str) -> str:
    """Clean each paragraph and join paragraphs with a single newline.

    Blank lines mark paragraph breaks; single line breaks (hard wraps, PDF lines)
    are collapsed into spaces.
    """
    paragraphs = (clean_text(p) for p in _PARAGRAPH_BREAK.split(raw.replace("\r\n", "\n")))
    return "\n".join(p for p in paragraphs if p)


def split_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split text into sentences, returning (start, end) offsets."""
    spans = []
    start = 0
    for match in _SENTENCE_BOUNDARY.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if s < e]


def _split_long_span(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Break a single over-long sentence on word boundaries."""
    pieces = []
    while end - start > max_chars:
        cut = text.rfind(" ", start, start + max_chars)
        if cut <= start:
            cut = start + max_chars
        pieces.append((start, cut))
        start = cut + 1 if text[cut : cut + 1] == " " else cut
    pieces.append((start, end))
    return pieces


def chunk_text(text: str, max_chars: int = 500, overlap_chars: int = 100) -> list[tuple[int, int]]:
    """Group whole sentences into chunks of at most ``max_chars`` characters.

    Consecutive chunks share trailing sentences totalling at most
    ``overlap_chars`` characters, so context is not lost at chunk edges.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be in [0, max_chars)")

    spans = []
    for start, end in split_sentence_spans(text):
        spans.extend(_split_long_span(text, start, end, max_chars))

    chunks = []
    i, n = 0, len(spans)
    while i < n:
        j = i
        while j + 1 < n and spans[j + 1][1] - spans[i][0] <= max_chars:
            j += 1
        chunks.append((spans[i][0], spans[j][1]))
        if j == n - 1:
            break
        # Step back over trailing sentences to form the overlap, always moving forward.
        k = j + 1
        while k - 1 > i and spans[j][1] - spans[k - 1][0] <= overlap_chars:
            k -= 1
        i = k
    return chunks


def ingest_document(
    data: bytes,
    filename: str,
    *,
    max_chars: int = 500,
    overlap_chars: int = 100,
    max_docx_uncompressed_bytes: int = DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
) -> IngestResult:
    """Parse, clean and chunk a document. Raises IngestionError on bad input."""
    doc_id = compute_doc_id(data)
    parsed = parse_pages(
        data,
        filename,
        max_docx_uncompressed_bytes=max_docx_uncompressed_bytes,
        max_pdf_pages=max_pdf_pages,
    )
    chunks: list[Chunk] = []
    sections = parsed.sections or [None] * len(parsed.pages)
    for (page, raw), section in zip(parsed.pages, sections, strict=True):
        text = normalize_text(raw)
        for start, end in chunk_text(text, max_chars, overlap_chars):
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    filename=filename,
                    page=page,
                    chunk_index=len(chunks),
                    char_start=start,
                    char_end=end,
                    text=text[start:end],
                    section=section,
                    language=detect_language_code(text[start:end]),
                    token_count=count_tokens(text[start:end]),
                )
            )
    if not chunks:
        raise IngestionError(
            "no_text", "No extractable text found (scanned PDFs are not supported)."
        )
    logger.info(
        "Ingested %s: %d chunks, %d skipped pages", filename, len(chunks), len(parsed.skipped_pages)
    )
    return IngestResult(chunks, parsed.skipped_pages)
