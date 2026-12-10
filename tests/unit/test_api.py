"""Tests for the FastAPI REST and SSE streaming service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from tests.conftest import FakeClaude, response, text_block, tool_block

from research_pilot.api import SessionStore, create_app


@pytest.fixture
def demo_client(kb, settings, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    api_settings = settings.model_copy(update={"trace_dir": tmp_path / "api_traces"})
    app = create_app(settings=api_settings, kb=kb)
    return TestClient(app)


def test_health_and_ready_with_request_id(demo_client):
    r = demo_client.get("/health", headers={"X-Request-ID": "req-123"})
    assert r.status_code == 200
    assert r.headers["X-Request-ID"] == "req-123"
    assert "X-Process-Time-Ms" in r.headers
    body = r.json()
    assert body["status"] == "ok"
    assert body["mode"] == "demo"
    assert body["documents"] == 24
    assert "hybrid" in body["retrieval_modes"]
    assert demo_client.get("/ready").status_code == 200


def test_documents_and_chunks_endpoints(demo_client, kb):
    from urllib.parse import quote

    docs = demo_client.get("/v1/documents")
    assert docs.status_code == 200
    assert len(docs.json()) == 24

    cid = kb.chunks[1].chunk_id
    single = demo_client.get("/v1/chunks", params={"chunk_id": cid})
    assert single.status_code == 200
    assert len(single.json()) == 1 and single.json()[0]["chunk_id"] == cid

    encoded = demo_client.get(f"/v1/chunks/{quote(cid, safe='/')}")
    assert encoded.status_code == 200
    assert encoded.json()[0]["chunk_id"] == cid

    with_neighbors = demo_client.get("/v1/chunks", params={"chunk_id": cid, "include_neighbors": True})
    assert with_neighbors.status_code == 200
    assert len(with_neighbors.json()) >= 2

    missing = demo_client.get("/v1/chunks", params={"chunk_id": "does-not-exist.md#99"})
    assert missing.status_code == 404


def test_search_endpoint_and_errors(demo_client):
    r = demo_client.post("/v1/search", json={"query": "lot B-2207 battery", "top_k": 3, "mode": "hybrid"})
    assert r.status_code == 200
    data = r.json()
    assert data["mode"] == "hybrid"
    assert data["total"] == 3
    assert data["hits"][0]["chunk"]["doc_id"] == "incidents/IR-2025-11_battery_recall.pdf"

    bad_doc = demo_client.post("/v1/search", json={"query": "price", "doc_filter": "missing.md"})
    assert bad_doc.status_code == 404

    bad_mode = demo_client.post("/v1/search", json={"query": "price", "mode": "invalid"})
    assert bad_mode.status_code == 400


def test_ask_demo_mode_sessions_and_traces(demo_client):
    r = demo_client.post(
        "/v1/ask",
        json={"question": "How long does a Courier C3 run on one charge?", "session_id": "s1"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["demo_mode"] is True
    assert body["status"] == "completed"
    assert body["session_id"] == "s1"
    assert body["citations"] and not body["invalid_citations"]
    trace_id = body["trace_id"]

    traces = demo_client.get("/v1/traces")
    assert traces.status_code == 200
    assert traces.json()["total"] >= 1

    one = demo_client.get(f"/v1/traces/{trace_id}")
    assert one.status_code == 200
    assert one.json()["trace_id"] == trace_id

    assert demo_client.get("/v1/traces/no-such-trace").status_code == 404
    assert demo_client.delete("/v1/sessions/s1").status_code == 204


def test_ask_live_mode_rejected_without_key(demo_client):
    r = demo_client.post("/v1/ask", json={"question": "hello", "demo": False})
    assert r.status_code == 503


def test_ask_and_sse_stream_with_injected_client(kb, settings, tmp_path):
    cid = kb.search("Courier C3 battery", k=1)[0].chunk.chunk_id
    fake = FakeClaude(
        [
            response([tool_block("t1", "search_knowledge_base", {"query": "Courier C3 battery"})], "tool_use"),
            response([text_block(f"About 12 hours [{cid}].")], "end_turn"),
        ]
    )
    app = create_app(settings=settings.model_copy(update={"trace_dir": tmp_path / "live_traces"}), kb=kb, client=fake)
    client = TestClient(app)

    r = client.post("/v1/ask/stream", json={"question": "Courier C3 battery?"})
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    payload = r.text
    assert "event: tool_call" in payload
    assert "event: tool_result" in payload
    assert "event: text_delta" in payload
    assert "event: completed" in payload
    assert cid in payload


def test_session_store_evicts_lru():
    store = SessionStore(max_sessions=2)
    c1 = store.get_or_create("a")
    store.get_or_create("b")
    assert store.get_or_create("a") is c1  # refresh "a"
    store.get_or_create("c")  # evicts "b"
    assert store.delete("b") is False
    assert store.delete("a") is True
