"""DOCX and Markdown ingestion. DOCX files are generated with python-docx in the test."""

import io
import zipfile

import docx
import pytest

from document_search.ingestion import (
    IngestionError,
    check_docx_archive,
    ingest_document,
    markdown_sections,
    parse_pages,
)
from tests.test_api import make_client, upload

MB = 1024 * 1024


def make_docx() -> bytes:
    document = docx.Document()
    document.add_paragraph("Вступление без заголовка.")
    document.add_heading("Отпуск", level=1)
    document.add_paragraph("Ежегодный отпуск составляет 28 календарных дней.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Должность", "Дней"
    table.cell(1, 0).text, table.cell(1, 1).text = "Инженер", "31"
    document.add_paragraph("После таблицы.")
    document.add_heading("Контакты", level=2)
    document.add_paragraph("Пишите на hr@example.com.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def with_extra_entry(data: bytes, name: str, payload: bytes) -> bytes:
    """Copy of a .docx with one more (highly compressible) file inside."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(out, "w") as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item.filename))
        dst.writestr(name, payload, compress_type=zipfile.ZIP_DEFLATED)
    return out.getvalue()


def test_docx_keeps_order_headings_and_table_cells():
    chunks = ingest_document(make_docx(), "policy.docx").chunks
    assert [c.section for c in chunks] == [None, "Отпуск", "Контакты"]
    assert all(c.page is None for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    body = chunks[1].text
    assert body.startswith("Отпуск")  # the heading stays in the text
    order = ["Отпуск", "28 календарных дней", "Должность | Дней", "Инженер | 31", "После таблицы"]
    positions = [body.index(part) for part in order]
    assert positions == sorted(positions)
    assert "hr@example.com" in chunks[2].text


def test_docx_merged_cells_are_listed_once():
    document = docx.Document()
    table = document.add_table(rows=1, cols=3)
    merged = table.cell(0, 0).merge(table.cell(0, 1))
    merged.text, table.cell(0, 2).text = "Объединённая ячейка", "Третья ячейка таблицы"
    buffer = io.BytesIO()
    document.save(buffer)
    text = ingest_document(buffer.getvalue(), "t.docx").chunks[0].text
    assert text == "Объединённая ячейка | Третья ячейка таблицы"


def test_zip_bomb_is_rejected_before_parsing(monkeypatch):
    bomb = with_extra_entry(make_docx(), "word/media/zeros.bin", b"\0" * (2 * MB))
    assert len(bomb) < MB // 10  # tiny on disk, 2 MB unpacked

    def must_not_parse(*args, **kwargs):
        raise AssertionError("python-docx must not open an oversized archive")

    monkeypatch.setattr(docx, "Document", must_not_parse)
    with pytest.raises(IngestionError) as info:
        ingest_document(bomb, "bomb.docx", max_docx_uncompressed_bytes=1 * MB)
    assert info.value.code == "docx_too_large" and info.value.params == {"max_mb": 1}


def test_docx_within_the_limit_is_parsed():
    data = with_extra_entry(make_docx(), "word/media/zeros.bin", b"\0" * 1000)
    assert ingest_document(data, "ok.docx", max_docx_uncompressed_bytes=1 * MB).chunks


@pytest.mark.parametrize(
    "data",
    [
        b"PK\x03\x04 truncated garbage",  # ZIP magic, broken archive
        b"%PDF-1.4 not a zip",
    ],
)
def test_broken_docx_is_corrupted(data):
    with pytest.raises(IngestionError) as info:
        ingest_document(data, "bad.docx")
    assert info.value.code == "corrupted_docx"


def test_zip_that_is_not_a_word_document_is_corrupted():
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("notes.txt", "hello")
    check_docx_archive(out.getvalue(), MB)  # small and well-formed: passes the guard
    with pytest.raises(IngestionError) as info:
        ingest_document(out.getvalue(), "notes.docx")
    assert info.value.code == "corrupted_docx"


def test_docm_is_not_supported():
    with pytest.raises(IngestionError) as info:
        parse_pages(make_docx(), "macro.docm")
    assert info.value.code == "unsupported_type"


MARKDOWN = """Intro with *emphasis*, **bold**, `code` and [a link](https://example.com/x).

# Отпуск

Сотрудник получает __28__ дней. ![схема](img.png) См. [правила][1].

- пункт один
- пункт _два_
1. первый шаг

```python
total_days = 28  # **not bold**
```

---

## Contacts ##

> e-mail: hr@example.com, <https://example.com/hr>

| Должность | Дней |
|---|:---:|
| Инженер | 31 |

[1]: https://example.com/rules
"""


def test_markdown_strips_markup_and_splits_at_headings():
    chunks = ingest_document(MARKDOWN.encode("utf-8"), "policy.md").chunks
    assert [c.section for c in chunks] == [None, "Отпуск", "Contacts"]
    intro, leave, contacts = (c.text for c in chunks)
    assert intro == "Intro with emphasis, bold, code and a link."
    assert leave.split("\n")[:2] == ["Отпуск", "Сотрудник получает 28 дней. схема См. правила."]
    assert "пункт один\nпункт два\nпервый шаг" in leave
    assert "total_days = 28 # **not bold**" in leave  # code is kept verbatim (spaces collapse)
    assert "#" not in contacts.split("\n")[0] and contacts.startswith("Contacts")
    assert "e-mail: hr@example.com, https://example.com/hr" in contacts
    assert "| Должность | Дней |\n| Инженер | 31 |" in contacts
    assert "---" not in leave + contacts and "example.com/rules" not in contacts


def test_markdown_keeps_underscores_and_lone_asterisks_inside_words():
    sections = markdown_sections("Use snake_case_names and 2 * 3 * 4 = 24.")
    assert sections == [(None, ["Use snake_case_names and 2 * 3 * 4 = 24."])]


def test_markdown_accepts_cp1251():
    chunks = ingest_document("# Заголовок\n\nТекст документа.".encode("cp1251"), "a.md").chunks
    assert chunks[0].section == "Заголовок"


def test_api_accepts_docx_and_md(tmp_path, embedder):
    client = make_client(tmp_path, embedder)
    assert upload(client, "policy.docx", make_docx()).status_code == 201
    assert upload(client, "policy.md", MARKDOWN.encode()).status_code == 201


@pytest.mark.parametrize(
    "name, data, status, code",
    [
        ("macro.docm", b"PK\x03\x04", 415, "unsupported_type"),
        ("fake.docx", b"MZ not a zip", 400, "not_a_docx"),
        ("broken.docx", b"PK\x03\x04 garbage", 400, "corrupted_docx"),
        ("binary.md", b"# x\x00\x01", 400, "not_text"),
    ],
)
def test_api_rejects_bad_docx_and_md(tmp_path, embedder, name, data, status, code):
    resp = upload(make_client(tmp_path, embedder), name, data)
    assert (resp.status_code, resp.json()["error"]) == (status, code)


def test_api_zip_bomb_message_names_the_limit(tmp_path, embedder):
    client = make_client(tmp_path, embedder, max_docx_uncompressed_mb=1)
    bomb = with_extra_entry(make_docx(), "word/media/zeros.bin", b"\0" * (2 * MB))
    resp = upload(client, "bomb.docx", bomb)
    assert (resp.status_code, resp.json()["error"]) == (400, "docx_too_large")
    assert "1" in resp.json()["message"]
