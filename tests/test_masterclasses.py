from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.corrective import CorrectiveRag, Trace
from app.experiments import sweep_chunk_size, sweep_top_k
from app.graph import build_graph_index, dependencies_of, graph_retriever
from app.service import RagService
from app.tenant_api import app as tenant_app


def _corrective(rag: RagService, question: str) -> tuple[dict, list[str]]:
    async def go() -> tuple[dict, list[str]]:
        workflow = CorrectiveRag(rag.index.as_retriever(similarity_top_k=3), timeout=30)
        handler = workflow.run(question=question)
        trace = [e.message async for e in handler.stream_events() if isinstance(e, Trace)]
        return await handler, trace

    return asyncio.run(go())


def test_corrective_rag_rewrites_weak_queries(rag: RagService) -> None:
    result, trace = _corrective(rag, "Do I get vacation days?")
    assert result["attempts"] == 2
    assert result["top_file"] == "leave-policy.md"
    assert "annual leave" in trace[1]


def test_corrective_rag_gives_up_after_max_attempts(rag: RagService) -> None:
    result, trace = _corrective(rag, "quantum zebra")
    assert result == {"attempts": 2, "answer": "Not found.", "top_file": None}
    assert len(trace) == 2


def test_hybrid_beats_vector_at_k1_on_small_chunks() -> None:
    rows = {(r["k"], r["retriever"]): r for r in sweep_top_k(ks=(1,))}
    assert rows[(1, "hybrid")]["hit_rate"] >= rows[(1, "vector")]["hit_rate"]
    assert rows[(1, "hybrid")]["hit_rate"] == 1.0


def test_chunk_size_sweep_reports_one_row_per_setting() -> None:
    rows = sweep_chunk_size(settings=((32, 0), (128, 16)))
    assert [r["chunk_size"] for r in rows] == [32, 128]
    assert rows[0]["nodes"] > rows[1]["nodes"]


@pytest.fixture(scope="module")
def tenant_client() -> Iterator[TestClient]:
    with TestClient(tenant_app) as client:
        yield client


def test_tenant_api_scopes_retrieval_to_the_callers_tenant(tenant_client: TestClient) -> None:
    question = {"question": "When are deploys frozen?"}
    eng = tenant_client.post("/ask", json=question, headers={"x-api-key": "key-eng"}).json()
    hr = tenant_client.post("/ask", json=question, headers={"x-api-key": "key-hr"}).json()
    assert eng["sources"][0] == "deployments.md"
    assert "deployments.md" not in hr["sources"]


def test_tenant_api_rejects_unknown_keys(tenant_client: TestClient) -> None:
    res = tenant_client.post("/ask", json={"question": "leave"}, headers={"x-api-key": "nope"})
    assert res.status_code == 401


def test_tenant_api_metrics_count_retrievals(tenant_client: TestClient) -> None:
    tenant_client.post("/ask", json={"question": "sick days"}, headers={"x-api-key": "key-hr"})
    assert tenant_client.get("/metrics").json()["retrievals"] >= 1


def test_graph_extractor_builds_triplets() -> None:
    graph_index = build_graph_index()
    assert dependencies_of(graph_index, "billing-api") == ["ledger-db", "sso-gateway"]


def test_graph_retriever_follows_two_hops() -> None:
    graph_index = build_graph_index()
    paths = [
        h.node.get_content()
        for h in graph_retriever(graph_index, depth=2).retrieve("what does billing-api depend on")
    ]
    assert "billing-api -> DEPENDS_ON -> ledger-db" in paths
    # Two hops away from billing-api: reachable only by walking the graph.
    assert "ledger-db -> DEPENDS_ON -> backup-vault" in paths
