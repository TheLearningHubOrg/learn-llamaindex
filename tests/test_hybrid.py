from __future__ import annotations

from app.hybrid import KeywordRetriever, build_hybrid_retriever
from app.service import RagService


def _files(hits: list) -> list[str]:
    return [h.node.metadata["file_name"] for h in hits]


def test_bm25_only_returns_nodes_that_share_a_term(rag: RagService) -> None:
    nodes = list(rag.index.docstore.docs.values())
    hits = KeywordRetriever(nodes, similarity_top_k=5).retrieve("unconfirmed permissions")
    assert _files(hits) == ["access-control.md"]


def test_bm25_respects_the_category_filter(rag: RagService) -> None:
    nodes = list(rag.index.docstore.docs.values())
    hits = KeywordRetriever(nodes, category="engineering").retrieve("leave days")
    assert hits and {h.node.metadata["category"] for h in hits} == {"engineering"}


def test_hybrid_fuses_both_lists_with_rrf(rag: RagService) -> None:
    hits = build_hybrid_retriever(rag.index, top_k=3).retrieve("canary rollback error rate")
    assert _files(hits)[0] == "deployments.md"
    # RRF scores are sums of 1 / (60 + rank) with rank starting at 0, so the
    # maximum for two retrievers is 2 / 60 (first place in both lists).
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 2 / 60
    assert all(0 < s <= 2 / 60 for s in scores)


def test_service_hybrid_mode(rag: RagService) -> None:
    result = rag.ask("hardware security key", top_k=2, retrieval="hybrid")
    assert result.sources[0].file_name == "access-control.md"
