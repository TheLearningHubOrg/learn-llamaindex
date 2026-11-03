from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:  # runs the lifespan, which builds the index
        yield test_client


def test_health_reports_node_count(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["nodes"] >= 5


def test_query_returns_answer_and_sources(client: TestClient) -> None:
    res = client.post("/query", json={"question": "When are deploys frozen?", "top_k": 2})
    assert res.status_code == 200
    body = res.json()
    assert body["sources"][0]["file_name"] == "deployments.md"
    assert isinstance(body["answer"], str) and body["answer"]


def test_query_validates_input(client: TestClient) -> None:
    res = client.post("/query", json={"question": "hi", "top_k": 50})
    assert res.status_code == 422


def test_query_accepts_hybrid_retrieval(client: TestClient) -> None:
    body = {"question": "unconfirmed permissions", "top_k": 2, "retrieval": "hybrid"}
    res = client.post("/query", json=body)
    assert res.status_code == 200
    assert res.json()["sources"][0]["file_name"] == "access-control.md"


def test_query_rejects_unknown_retrieval_mode(client: TestClient) -> None:
    res = client.post("/query", json={"question": "leave days", "retrieval": "graph"})
    assert res.status_code == 422
