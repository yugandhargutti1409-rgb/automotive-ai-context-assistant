import pytest
from fastapi.testclient import TestClient

from autocontext.api.app import RateLimiter, create_app


@pytest.fixture
def client(assistant):
    return TestClient(create_app(assistant, max_requests_per_minute=1000), raise_server_exceptions=False)


def test_health_reports_index_and_generator(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["documents"] == 4
    assert body["generator"].startswith("extractive")


def test_chat_round_trip_with_session_memory(client):
    first = client.post("/v1/chat", json={"question": "What limits battery charging speed?"}).json()
    assert first["answer"]["status"] == "answered" and first["answer"]["sources"]
    assert first["answer"]["generated_by_language_model"] is False
    sid = first["session_id"]
    second = client.post("/v1/chat", json={"question": "How does summer heat change it?", "session_id": sid}).json()
    assert second["session_id"] == sid and second["context"]["is_follow_up"]
    assert len(second["memory"]) == 2 and second["session_renewed"] is False

    session = client.get(f"/v1/sessions/{sid}").json()
    assert [t["question"] for t in session["turns"]] == [first["question"], second["question"]]
    assert client.post(f"/v1/sessions/{sid}/reset").json()["turns"] == []
    assert client.delete(f"/v1/sessions/{sid}").status_code == 204
    assert client.get(f"/v1/sessions/{sid}").status_code == 404
    assert client.delete(f"/v1/sessions/{sid}").status_code == 404


def test_expired_session_id_starts_a_new_session(client):
    body = client.post("/v1/chat", json={"question": "What is lane centring?", "session_id": "a" * 32}).json()
    assert body["session_id"] != "a" * 32 and body["session_renewed"] is True


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "x" * 4001},
        {"question": "ok", "method": "magic"},
        {"question": "ok", "top_k": 0},
        {"question": "ok", "session_id": "../../etc/passwd"},
    ],
)
def test_chat_rejects_invalid_input(client, payload):
    r = client.post("/v1/chat", json=payload)
    assert r.status_code == 422 and r.json()["detail"] == "Invalid request."


def test_whitespace_or_too_long_question_after_cleanup_is_422(client):
    assert client.post("/v1/chat", json={"question": "     "}).status_code == 422
    r = client.post("/v1/chat", json={"question": "y" * 600})
    assert r.status_code == 422 and "longer than" in r.json()["detail"]


def test_search_and_documents(client):
    hits = client.post("/v1/search", json={"query": "heat pump", "method": "bm25", "top_k": 2}).json()["hits"]
    assert hits[0]["doc_id"] == "cold-weather" and len(hits) <= 2
    docs = client.get("/v1/documents").json()
    assert {d["id"] for d in docs} == {"charging-speed", "cold-weather", "hot-weather", "lane-assist"}
    assert all(d["chunks"] >= 1 and d["references"] for d in docs)
    assert client.post("/v1/search", json={"query": "   "}).status_code == 422


def test_security_headers_and_generic_errors(assistant):
    def boom(*args, **kwargs):
        raise RuntimeError("secret internal detail")

    assistant.ask = boom
    client = TestClient(create_app(assistant), raise_server_exceptions=False)
    r = client.post("/v1/chat", json={"question": "anything"})
    assert r.status_code == 500 and r.json() == {"detail": "Internal error."}
    assert "secret" not in r.text
    ok = client.get("/health")
    assert ok.headers["X-Content-Type-Options"] == "nosniff" and ok.headers["X-Frame-Options"] == "DENY"


def test_rate_limit_returns_429(assistant):
    client = TestClient(create_app(assistant, max_requests_per_minute=2))
    codes = [client.post("/v1/search", json={"query": "battery"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert client.get("/health").status_code == 200  # health is not limited


def test_rate_limiter_window():
    now = [100.0]
    limiter = RateLimiter(1, window_seconds=60, clock=lambda: now[0])
    assert limiter.allow("a") and not limiter.allow("a")
    now[0] += 61
    assert limiter.allow("a")  # the earlier hit left the window
    strict = RateLimiter(1, 60)
    assert strict.allow("a") and not strict.allow("a") and strict.allow("b")
