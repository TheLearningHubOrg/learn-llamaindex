from __future__ import annotations

import math

from app.embeddings import HashingEmbedding, tokens


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_vectors_are_unit_length_and_sized() -> None:
    model = HashingEmbedding(dim=64)
    vec = model.get_text_embedding("Canary deploys roll back automatically")
    assert len(vec) == 64
    assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-9)


def test_embedding_is_deterministic() -> None:
    a = HashingEmbedding().get_query_embedding("sick leave")
    b = HashingEmbedding().get_query_embedding("sick leave")
    assert a == b


def test_related_text_scores_higher_than_unrelated() -> None:
    model = HashingEmbedding()
    query = model.get_query_embedding("how many sick days")
    related = model.get_text_embedding("Employees may take 10 paid sick days per year.")
    unrelated = model.get_text_embedding("Deploys use a canary at 5 percent of traffic.")
    assert cosine(query, related) > cosine(query, unrelated)


def test_stopwords_are_dropped() -> None:
    assert tokens("What is the leave policy?") == ["leave", "policy"]


def test_empty_text_gives_zero_vector() -> None:
    assert set(HashingEmbedding(dim=8).get_text_embedding("the of and")) == {0.0}
