"""The same behaviour from every DocumentStore backend.

The memory store always runs. The Postgres store runs only when TEST_DATABASE_URL
points at a disposable database (never the main one): every test starts by clearing it.
"""

from __future__ import annotations

import os

import pytest

from document_search.ingestion import Chunk
from document_search.retrieval import create_index
from document_search.storage import DocumentRecord, DocumentStatus, MemoryStore
from tests.conftest import HashingEmbedder

DIM = 768  # the Postgres column is vector(768)


def _memory_store(tmp_path):
    return MemoryStore(create_index("numpy"), tmp_path / "index")


@pytest.fixture(scope="session")
def pg_store():
    """One store (and connection pool) for the whole run; migrations applied once."""
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    from document_search.storage.pgvector import PgVectorStore

    store = PgVectorStore(url, pool_size=2, create_schema=True)
    yield store
    store.clear()
    store.close()


@pytest.fixture(params=["memory", "postgres"])
def store(request, tmp_path):
    if request.param == "memory":
        store = _memory_store(tmp_path)
    else:
        store = request.getfixturevalue("pg_store")
        store.clear()
    store.ensure_embedder(EMBEDDER)
    yield store
    store.clear()


EMBEDDER = HashingEmbedder(DIM)

TEXTS = {
    "hr": ["Annual leave is 28 calendar days.", "Sick leave needs a doctor's note."],
    "it": ["Passwords must have 12 characters.", "Report phishing to the security team."],
}


def _chunks(doc_id: str) -> list[Chunk]:
    texts = TEXTS[doc_id]
    return [
        Chunk(doc_id, f"{doc_id}.txt", None, i, 0, len(t), t, language="en", token_count=6)
        for i, t in enumerate(texts)
    ]


def _add(store, doc_id: str) -> DocumentRecord:
    chunks = _chunks(doc_id)
    record = DocumentRecord(
        doc_id,
        f"{doc_id}.txt",
        original_filename=f"{doc_id}.txt",
        mime_type="text/plain",
        file_size=100,
        storage_path=f"{doc_id}.txt",
        language="en",
        status=DocumentStatus.READY,
        total_chunks=len(chunks),
    )
    store.add_document(record, chunks, EMBEDDER.embed_documents([c.text for c in chunks]))
    return record


def _search(store, query: str, top_k: int = 5, document_ids=None):
    return store.search(EMBEDDER.embed_query(query), top_k, document_ids=document_ids)


def test_added_document_is_listed_and_searchable(store):
    _add(store, "hr")
    record = store.get_document("hr")
    assert record is not None
    assert (record.filename, record.status, record.total_chunks) == ("hr.txt", "ready", 2)
    assert record.created_at is not None and record.updated_at is not None
    assert [r.doc_id for r in store.list_documents()] == ["hr"]
    assert store.chunk_count() == 2
    top = _search(store, "how many days of annual leave")[0]
    assert top.chunk.doc_id == "hr" and top.chunk.text == TEXTS["hr"][0]
    assert top.rank == 1 and 0 < top.score <= 1.0001
    assert top.chunk.language == "en" and top.chunk.token_count == 6


def test_search_is_ranked_by_cosine_similarity(store):
    _add(store, "hr")
    _add(store, "it")
    results = _search(store, "passwords must have 12 characters", top_k=4)
    assert results[0].chunk.text == TEXTS["it"][0]
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert [r.rank for r in results] == list(range(1, len(results) + 1))


def test_document_ids_filter(store):
    _add(store, "hr")
    _add(store, "it")
    results = _search(store, "passwords must have 12 characters", document_ids=["hr"])
    assert results and {r.chunk.doc_id for r in results} == {"hr"}
    assert _search(store, "leave", document_ids=[]) == []
    assert _search(store, "leave", document_ids=["missing"]) == []


def test_min_score_drops_weak_matches(store):
    _add(store, "hr")
    vector = EMBEDDER.embed_query("annual leave")  # shares 2 of 6 words with chunk 0
    scores = [r.score for r in store.search(vector, 5)]
    assert scores[0] < 0.9
    assert store.search(vector, 5, min_score=0.9) == []
    assert len(store.search(vector, 5, min_score=scores[0] - 0.01)) == 1


def test_status_updates_without_chunks(store):
    record = DocumentRecord("up", "up.pdf", status=DocumentStatus.PROCESSING)
    store.save_document(record)
    assert store.get_document("up").status == "processing"
    record.status, record.processing_error = DocumentStatus.FAILED, "no_text"
    store.save_document(record)
    saved = store.get_document("up")
    assert (saved.status, saved.processing_error) == ("failed", "no_text")
    assert [r.doc_id for r in store.list_documents(DocumentStatus.FAILED)] == ["up"]
    assert store.list_documents(DocumentStatus.READY) == []
    assert store.chunk_count() == 0


def test_delete_removes_record_and_chunks(store):
    _add(store, "hr")
    _add(store, "it")
    assert store.delete_document("hr") is True
    assert store.get_document("hr") is None
    assert store.chunk_count() == 2
    assert {r.chunk.doc_id for r in _search(store, "leave days")} == {"it"}
    assert store.delete_document("hr") is False


def test_clear_returns_the_removed_ids(store):
    _add(store, "hr")
    _add(store, "it")
    assert sorted(store.clear()) == ["hr", "it"]
    assert store.list_documents() == [] and store.chunk_count() == 0


def test_unknown_document_is_none(store):
    assert store.get_document("nope") is None


def test_only_ready_documents_are_searched(store):
    record = _add(store, "hr")
    record.status = DocumentStatus.PROCESSING
    store.save_document(record)
    assert _search(store, "annual leave") == []
    record.status = DocumentStatus.READY
    store.save_document(record)
    assert _search(store, "annual leave")


def test_re_adding_a_document_replaces_its_chunks(store):
    _add(store, "hr")
    _add(store, "hr")
    assert store.chunk_count() == 2
    assert store.get_document("hr").total_chunks == 2


# --- memory-store specifics ---------------------------------------------------------


def test_memory_store_reloads_records_from_disk(tmp_path):
    from document_search.retrieval import load_index

    store = _memory_store(tmp_path)
    store.ensure_embedder(EMBEDDER)
    _add(store, "hr")
    store.save_document(DocumentRecord("bad", "bad.pdf", status=DocumentStatus.FAILED))
    reloaded = MemoryStore(load_index("numpy", tmp_path / "index"), tmp_path / "index")
    assert reloaded.get_document("hr").file_size == 100
    assert reloaded.get_document("bad").status == "failed"


def test_memory_store_derives_records_for_an_old_index(tmp_path):
    """An index saved before documents.json existed still lists its documents."""
    from document_search.retrieval import load_index

    store = _memory_store(tmp_path)
    store.ensure_embedder(EMBEDDER)
    _add(store, "hr")
    (tmp_path / "index" / "documents.json").unlink()
    reloaded = MemoryStore(load_index("numpy", tmp_path / "index"), tmp_path / "index")
    record = reloaded.get_document("hr")
    assert (record.filename, record.status, record.total_chunks) == ("hr.txt", "ready", 2)


# --- postgres specifics -------------------------------------------------------------


def test_postgres_delete_cascades_to_chunks(pg_store):
    from sqlalchemy import func, select

    from document_search.db import DocumentChunkRow

    pg_store.clear()
    pg_store.ensure_embedder(EMBEDDER)
    _add(pg_store, "hr")
    _add(pg_store, "it")
    count = select(func.count()).select_from(DocumentChunkRow)
    assert pg_store.delete_document("hr")
    with pg_store.engine.connect() as conn:
        assert conn.scalar(count.where(DocumentChunkRow.document_id == "hr")) == 0
        assert conn.scalar(count) == 2
    pg_store.clear()


def test_postgres_re_embeds_when_the_model_changes(pg_store):
    from document_search.db import StoreMeta

    pg_store.clear()
    pg_store.ensure_embedder(EMBEDDER)
    _add(pg_store, "hr")

    class OtherModel(HashingEmbedder):
        @property
        def identity(self):
            return {**super().identity, "model": "other-768"}

        def _vector(self, text):  # different, but still comparable to its own queries
            return super()._vector(text[::-1])

    other = OtherModel(DIM)
    pg_store.ensure_embedder(other)
    with pg_store._session() as session:
        assert session.get(StoreMeta, "embedding").value["model"] == "other-768"
    top = pg_store.search(other.embed_query("annual leave is 28 calendar days."), 1)[0]
    assert top.score > 0.999  # vectors were rebuilt with the new model
    pg_store.ensure_embedder(EMBEDDER)  # and back, for the other tests
    pg_store.clear()


def test_postgres_rejects_a_model_with_another_dimension(pg_store):
    with pytest.raises(ValueError, match="vector\\(768\\)"):
        pg_store.ensure_embedder(HashingEmbedder(256))
