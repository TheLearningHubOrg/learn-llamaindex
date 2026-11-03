from __future__ import annotations

from app.evaluation import evaluate_retriever, load_golden
from app.hybrid import build_hybrid_retriever
from app.observability import UsageCounter, attach, detach
from app.service import RagService

# The CI gate: a pull request that drops retrieval quality below these fails.
MIN_HIT_RATE = 0.9
MIN_MRR = 0.8


def test_vector_retrieval_meets_the_quality_gate(rag: RagService) -> None:
    nodes = list(rag.index.docstore.docs.values())
    metrics = evaluate_retriever(rag.index.as_retriever(similarity_top_k=3), nodes, load_golden())
    assert metrics["hit_rate"] >= MIN_HIT_RATE
    assert metrics["mrr"] >= MIN_MRR


def test_hybrid_retrieval_meets_the_quality_gate(rag: RagService) -> None:
    nodes = list(rag.index.docstore.docs.values())
    metrics = evaluate_retriever(build_hybrid_retriever(rag.index, top_k=3), nodes, load_golden())
    assert metrics["hit_rate"] >= MIN_HIT_RATE
    assert metrics["mrr"] >= MIN_MRR


def test_gate_catches_a_broken_retriever(rag: RagService) -> None:
    # Restricting every query to one folder is the kind of bug the gate exists for.
    nodes = list(rag.index.docstore.docs.values())
    broken = build_hybrid_retriever(rag.index, top_k=3, category="security")
    metrics = evaluate_retriever(broken, nodes, load_golden())
    assert metrics["hit_rate"] < MIN_HIT_RATE


def test_instrumentation_sees_retrieval_and_llm_events(rag: RagService) -> None:
    counter = UsageCounter()
    attach(counter)
    try:
        rag.ask("expense claim deadline", top_k=1)
    finally:
        detach(counter)
    assert counter.counts["RetrievalEndEvent"] >= 1
    assert counter.counts["LLMCompletionEndEvent"] >= 1
    assert counter.retrieval_ms and all(ms >= 0 for ms in counter.retrieval_ms)
