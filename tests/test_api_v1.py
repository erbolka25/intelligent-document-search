"""API v1: health, documents with processing status, chat/ask."""

import pytest

from document_search.ingestion import compute_doc_id
from document_search.retrieval import create_index, load_index
from document_search.service import RagService
from document_search.storage import DocumentStatus
from tests.test_api import HR_TEXT, make_client
from tests.test_generation import FakeLLM

IT_TEXT = (
    "Пароль должен содержать не менее 12 символов. "
    "О фишинговых письмах сообщайте в службу безопасности."
)
KY_TEXT = "Жылдык эмгек өргүүсү 28 календардык күн. Ооруп калсаңыз, дарыгердин кагазы керек."


def post(client, name, text):
    data = text.encode() if isinstance(text, str) else text
    return client.post("/api/v1/documents", files={"file": (name, data, "text/plain")})


@pytest.fixture
def client(tmp_path, embedder):
    return make_client(tmp_path, embedder)


def service_of(client) -> RagService:
    return client.app.state.service


# --- health -------------------------------------------------------------------------


def test_health_is_public_with_file_storage(tmp_path, embedder):
    resp = make_client(tmp_path, embedder, login=False).get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "storage": "file", "database": None}


def test_health_checks_the_database_when_postgres(tmp_path, embedder, monkeypatch):
    client = make_client(tmp_path, embedder, login=False, storage_backend="postgres")
    store = service_of(client).store
    assert client.get("/api/v1/health").json()["database"] == "ok"

    def down():
        raise ConnectionError("database is asleep")

    monkeypatch.setattr(store, "check", down)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 503
    assert resp.json() == {"status": "error", "storage": "postgres", "database": "unavailable"}


def test_v1_routes_need_a_session(tmp_path, embedder):
    client = make_client(tmp_path, embedder, login=False)
    assert client.get("/api/v1/documents").status_code == 401
    assert client.post("/api/v1/chat/ask", json={"question": "q"}).status_code == 401


# --- documents ----------------------------------------------------------------------


def test_upload_goes_from_uploaded_to_ready(client):
    resp = post(client, "hr.txt", HR_TEXT)
    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "uploaded" and body["duplicate"] is False
    assert body["id"] == compute_doc_id(HR_TEXT.encode())
    # TestClient runs the background task before returning, so processing is done.
    status = client.get(f"/api/v1/documents/{body['id']}/status").json()
    assert status["status"] == "ready" and status["processing_error"] is None
    doc = client.get(f"/api/v1/documents/{body['id']}").json()
    assert doc["filename"] == "hr.txt" and doc["original_filename"] == "hr.txt"
    assert doc["mime_type"] == "text/plain" and doc["file_size"] == len(HR_TEXT.encode())
    assert doc["language"] == "ru" and doc["total_chunks"] >= 1
    assert doc["created_at"] and doc["updated_at"] >= doc["created_at"]
    assert [d["id"] for d in client.get("/api/v1/documents").json()] == [body["id"]]


def test_statuses_seen_by_the_store_during_processing(client, monkeypatch):
    service = service_of(client)
    seen = []
    real_save = service.store.save_document

    def spy(record):
        seen.append(str(record.status))
        real_save(record)

    monkeypatch.setattr(service.store, "save_document", spy)
    post(client, "hr.txt", HR_TEXT)
    assert seen[:2] == ["uploaded", "processing"]
    assert service.get_document(compute_doc_id(HR_TEXT.encode())).status == "ready"


def test_duplicate_upload_returns_the_existing_document(client):
    first = post(client, "hr.txt", HR_TEXT).json()
    resp = post(client, "copy.txt", HR_TEXT)
    assert resp.status_code == 200
    assert resp.json()["id"] == first["id"] and resp.json()["duplicate"] is True
    assert resp.json()["filename"] == "hr.txt"


def test_unreadable_document_fails_with_a_code(client, tmp_path):
    resp = post(client, "blank.txt", "   \n\n  ")
    doc_id = resp.json()["id"]
    status = client.get(f"/api/v1/documents/{doc_id}/status").json()
    assert status["status"] == "failed"
    assert status["processing_error"] == "no_text"
    assert status["processing_error_message"]
    failed = client.get("/api/v1/documents", params={"status": "failed"}).json()
    assert [d["id"] for d in failed] == [doc_id]
    assert client.get("/api/v1/documents", params={"status": "ready"}).json() == []
    assert list((tmp_path / "uploads").iterdir()) == []  # the file is not kept
    assert client.get("/documents").json() == []  # legacy list: ready documents only


def test_embedding_failure_marks_the_document_failed(client, monkeypatch):
    service = service_of(client)

    def broken(texts):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(service.embedder, "embed_documents", broken)
    doc_id = post(client, "hr.txt", HR_TEXT).json()["id"]
    record = service.get_document(doc_id)
    assert (record.status, record.processing_error) == ("failed", "embedding_unavailable")
    assert service.store.chunk_count() == 0


def test_failed_upload_can_be_retried(client, monkeypatch):
    service = service_of(client)
    real = service.embedder.embed_documents
    monkeypatch.setattr(
        service.embedder, "embed_documents", lambda t: (_ for _ in ()).throw(RuntimeError())
    )
    doc_id = post(client, "hr.txt", HR_TEXT).json()["id"]
    assert service.get_document(doc_id).status == "failed"
    monkeypatch.setattr(service.embedder, "embed_documents", real)
    assert post(client, "hr.txt", HR_TEXT).status_code == 202
    record = service.get_document(doc_id)
    assert (record.status, record.processing_error) == ("ready", None)


def test_upload_validation_is_shared_with_the_legacy_route(client):
    assert post(client, "x.exe", "MZ").status_code == 415
    assert post(client, "empty.txt", "").json()["error"] == "empty_file"
    resp = post(client, "fake.pdf", "not a pdf")
    assert (resp.status_code, resp.json()["error"]) == (400, "not_a_pdf")


def test_document_limit_counts_documents_in_progress(tmp_path, embedder):
    client = make_client(tmp_path, embedder, max_documents=1)
    assert post(client, "hr.txt", HR_TEXT).status_code == 202
    resp = post(client, "it.txt", IT_TEXT)
    assert (resp.status_code, resp.json()["error"]) == (409, "too_many_documents")


def test_delete_removes_document_chunks_and_file(client, tmp_path):
    hr = post(client, "hr.txt", HR_TEXT).json()["id"]
    it = post(client, "it.txt", IT_TEXT).json()["id"]
    service = service_of(client)
    before = service.store.chunk_count()
    hr_chunks = service.get_document(hr).total_chunks
    assert client.delete(f"/api/v1/documents/{hr}").json() == {"deleted": 1}
    assert client.get(f"/api/v1/documents/{hr}").status_code == 404
    assert service.store.chunk_count() == before - hr_chunks
    assert [p.name.split(".")[0] for p in (tmp_path / "uploads").iterdir()] == [it]
    assert client.delete(f"/api/v1/documents/{hr}").status_code == 404


def test_unknown_or_malformed_ids_are_404(client):
    assert client.get("/api/v1/documents/0123456789abcdef").status_code == 404
    assert client.get("/api/v1/documents/../../etc").status_code == 404
    assert client.get("/api/v1/documents/NOT-AN-ID/status").status_code == 404
    assert client.delete("/api/v1/documents/zzz").status_code == 404


def test_interrupted_uploads_are_failed_at_startup(tmp_path, embedder):
    client = make_client(tmp_path, embedder)
    service = service_of(client)
    record, _ = service.register_upload(HR_TEXT.encode(), "hr.txt")  # never processed
    service.store.save_document(record)
    restarted = RagService(
        service.settings, embedder, load_index("numpy", service.settings.index_dir)
    )
    recovered = restarted.get_document(record.doc_id)
    assert (recovered.status, recovered.processing_error) == ("failed", "interrupted")


# --- chat/ask -----------------------------------------------------------------------


def test_chat_ask_answers_with_citations(tmp_path, embedder):
    llm = FakeLLM("Отпуск составляет 28 календарных дней [1].")
    client = make_client(tmp_path, embedder, llm)
    doc_id = post(client, "hr.txt", HR_TEXT).json()["id"]
    resp = client.post("/api/v1/chat/ask", json={"question": "Сколько дней отпуска?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Отпуск составляет 28 календарных дней [1]."
    assert body["insufficient_evidence"] is False and body["mode"] == "rag"
    (citation,) = body["citations"]
    assert citation["source"] == 1 and citation["document_id"] == doc_id
    assert citation["filename"] == "hr.txt" and "28" in citation["text"]


def test_chat_ask_reports_insufficient_evidence(tmp_path, embedder):
    llm = FakeLLM("NO_ANSWER: в документах нет сведений о парковке.")
    client = make_client(tmp_path, embedder, llm)
    post(client, "hr.txt", HR_TEXT)
    body = client.post("/api/v1/chat/ask", json={"question": "Где парковка?"}).json()
    assert body["insufficient_evidence"] is True and body["citations"] == []


def test_chat_ask_without_documents_has_insufficient_evidence(tmp_path, embedder):
    client = make_client(tmp_path, embedder, FakeLLM("never called"))
    body = client.post("/api/v1/chat/ask", json={"question": "Сколько дней отпуска?"}).json()
    assert body["insufficient_evidence"] is True and body["answer"] is None


def test_chat_ask_document_ids_limit_the_sources(tmp_path, embedder):
    llm = FakeLLM("Ответ [1].")
    client = make_client(tmp_path, embedder, llm)
    hr = post(client, "hr.txt", HR_TEXT).json()["id"]
    it = post(client, "it.txt", IT_TEXT).json()["id"]
    body = client.post(
        "/api/v1/chat/ask", json={"question": "Пароль и отпуск", "document_ids": [it]}
    ).json()
    assert {c["document_id"] for c in body["citations"]} == {it}
    prompt = llm.calls[-1][1]
    assert "12 символов" in prompt and "28 календарных" not in prompt
    assert hr not in prompt


def test_chat_ask_rejects_unknown_and_unready_documents(tmp_path, embedder):
    client = make_client(tmp_path, embedder, FakeLLM("x"))
    resp = client.post(
        "/api/v1/chat/ask", json={"question": "q", "document_ids": ["0123456789abcdef"]}
    )
    assert resp.status_code == 404
    service = service_of(client)
    record, _ = service.register_upload(HR_TEXT.encode(), "hr.txt")
    resp = client.post("/api/v1/chat/ask", json={"question": "q", "document_ids": [record.doc_id]})
    assert (resp.status_code, resp.json()["error"]) == (409, "document_not_ready")
    bad = client.post("/api/v1/chat/ask", json={"question": "q", "document_ids": ["../x"]})
    assert bad.status_code == 422


@pytest.mark.parametrize(("code", "name"), [("ky", "Kyrgyz"), ("ru", "Russian"), ("en", "English")])
def test_chat_ask_answer_language_overrides_detection(tmp_path, embedder, code, name):
    llm = FakeLLM("Ответ [1].")
    client = make_client(tmp_path, embedder, llm)
    post(client, "hr.txt", HR_TEXT)
    client.post(
        "/api/v1/chat/ask", json={"question": "Сколько дней отпуска?", "answer_language": code}
    )
    assert f"Write the entire answer in {name}" in llm.calls[-1][1]
    assert (
        client.post("/api/v1/chat/ask", json={"question": "q", "answer_language": "de"}).status_code
        == 422
    )


def test_chat_ask_detects_the_language_when_not_given(tmp_path, embedder):
    llm = FakeLLM("Жооп [1].")
    client = make_client(tmp_path, embedder, llm)
    post(client, "ky.txt", KY_TEXT)
    client.post("/api/v1/chat/ask", json={"question": "Иш куну саат канчада башталат?"})
    assert "The question is in Kyrgyz" in llm.calls[-1][1]


def test_chat_ask_without_llm_is_retrieval_only(client):
    post(client, "hr.txt", HR_TEXT)
    body = client.post("/api/v1/chat/ask", json={"question": "Сколько дней отпуска?"}).json()
    assert body["mode"] == "retrieval_only" and body["notice"] == "llm_disabled"
    assert body["answer"] is None


def test_legacy_routes_see_v1_uploads(client):
    doc_id = post(client, "hr.txt", HR_TEXT).json()["id"]
    assert [d["doc_id"] for d in client.get("/documents").json()] == [doc_id]
    assert client.get("/stats").json()["documents"] == 1
    assert client.delete(f"/documents/{doc_id}").json() == {"deleted": 1}
    assert client.get("/api/v1/documents").json() == []


def test_memory_store_type_for_file_backend(client):
    assert service_of(client).store.name == "numpy"
    assert DocumentStatus.READY == "ready"
    assert isinstance(service_of(client).index, type(create_index("numpy")))
