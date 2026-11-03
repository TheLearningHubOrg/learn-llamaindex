from __future__ import annotations

from pathlib import Path

from app import index
from app.service import RagService


def test_top_hit_comes_from_the_right_file(rag: RagService) -> None:
    result = rag.ask("How many paid sick days per year?", top_k=2)
    assert result.sources, "expected at least one source"
    assert result.sources[0].file_name == "leave-policy.md"


def test_scores_are_sorted_and_above_cutoff(rag: RagService) -> None:
    result = rag.ask("canary error rate rollback", top_k=3)
    scores = [s.score for s in result.sources]
    assert scores == sorted(scores, reverse=True)
    assert all(score >= 0.05 for score in scores)


def test_category_filter_restricts_sources(rag: RagService) -> None:
    result = rag.ask("leave days", top_k=5, category="engineering")
    assert result.sources
    assert {s.category for s in result.sources} == {"engineering"}


def test_mock_llm_answer_contains_retrieved_context(rag: RagService) -> None:
    # MockLLM echoes its prompt, so the answer holds the context the
    # synthesizer packed into the prompt template.
    result = rag.ask("expense claim deadline", top_k=1)
    assert "30 days" in result.answer


def test_persist_and_reload_round_trip(rag: RagService, tmp_path: Path) -> None:
    index.persist(rag.index, tmp_path)
    assert (tmp_path / "docstore.json").exists()

    reloaded = RagService(index.load(tmp_path))
    assert reloaded.node_count == rag.node_count
    before = rag.ask("hardware security key", top_k=1).sources[0].node_id
    after = reloaded.ask("hardware security key", top_k=1).sources[0].node_id
    assert before == after
