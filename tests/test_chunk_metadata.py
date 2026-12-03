"""Per-chunk language and approximate token count."""

import json

from document_search.ingestion import Chunk, count_tokens, ingest_document
from document_search.language import detect_language_code
from document_search.retrieval import create_index


def test_count_tokens_counts_words_and_punctuation():
    assert count_tokens("Отпуск — 28 дней.") == 5  # Отпуск, —, 28, дней, .
    assert count_tokens("hr@example.com") == 5  # hr @ example . com
    assert count_tokens("   ") == 0


def test_detect_language_code():
    assert detect_language_code("Эмгек өргүүсү канча күн?") == "ky"
    assert detect_language_code("Сколько дней отпуска?") == "ru"
    assert detect_language_code("How many vacation days?") == "en"
    assert detect_language_code("2024 — 28") is None


def test_ingested_chunks_carry_language_and_token_count():
    text = "Ежегодный отпуск составляет 28 календарных дней.\n\nVacation is 28 days."
    ru, en = ingest_document(text.encode(), "a.txt", max_chars=60, overlap_chars=0).chunks
    assert (ru.language, en.language) == ("ru", "en")
    assert ru.token_count == count_tokens(ru.text) == 7
    assert en.token_count == 5


def test_old_chunks_json_without_new_fields_still_loads(tmp_path, embedder):
    index = create_index("numpy")
    chunk = ingest_document("Пароль менять каждые 90 дней.".encode(), "it.txt").chunks[0]
    index.add(embedder.embed_documents([chunk.text]), [chunk])
    index.save(tmp_path)
    # Rewrite chunks.json the way it looked before section/language/token_count existed.
    path = tmp_path / "chunks.json"
    old = [
        {k: v for k, v in d.items() if k not in {"section", "language", "token_count"}}
        for d in json.loads(path.read_text(encoding="utf-8"))
    ]
    path.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")

    loaded = create_index("numpy")
    loaded.load(tmp_path)
    (result,) = loaded.search(embedder.embed_query("пароль"), 1)
    assert result.chunk.text == chunk.text
    assert (result.chunk.section, result.chunk.language, result.chunk.token_count) == (
        None,
        None,
        None,
    )


def test_chunk_to_dict_includes_the_new_fields():
    chunk = Chunk("d", "f.txt", None, 0, 0, 4, "text", language="en", token_count=1)
    assert {"section", "language", "token_count"} <= chunk.to_dict().keys()
