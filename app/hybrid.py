"""Hybrid retrieval: a BM25 keyword retriever fused with vector search.

The keyword side is written by hand on top of BaseRetriever so the starter
stays dependency-free. In a real project use llama-index-retrievers-bm25 or
the native hybrid mode of your vector store (Qdrant, Weaviate, pgvector with
full-text search, Elasticsearch).
"""

from __future__ import annotations

import math
from collections import Counter

from llama_index.core import QueryBundle, VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import BaseNode, NodeWithScore

from app.embeddings import tokens
from app.index import category_filter


class KeywordRetriever(BaseRetriever):
    """Okapi BM25 over the nodes held in memory."""

    def __init__(
        self,
        nodes: list[BaseNode],
        similarity_top_k: int = 5,
        category: str | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        super().__init__()
        if category:
            nodes = [n for n in nodes if n.metadata.get("category") == category]
        self._nodes = nodes
        self._top_k = similarity_top_k
        self._k1 = k1
        self._b = b
        self._tf = [Counter(tokens(n.get_content())) for n in nodes]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg_len = (sum(self._len) / len(self._len)) if self._len else 0.0
        doc_freq: Counter[str] = Counter()
        for tf in self._tf:
            doc_freq.update(tf.keys())
        n_docs = len(nodes)
        # BM25 idf with the +1 that keeps it positive for very common terms.
        self._idf = {
            term: math.log(1 + (n_docs - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def _score(self, i: int, query_terms: list[str]) -> float:
        tf, length = self._tf[i], self._len[i]
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            norm = self._k1 * (1 - self._b + self._b * length / self._avg_len)
            score += self._idf[term] * freq * (self._k1 + 1) / (freq + norm)
        return score

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query_terms = tokens(query_bundle.query_str)
        scored = [(self._score(i, query_terms), node) for i, node in enumerate(self._nodes)]
        scored = [pair for pair in scored if pair[0] > 0]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [NodeWithScore(node=node, score=score) for score, node in scored[: self._top_k]]


def build_hybrid_retriever(
    vector_index: VectorStoreIndex,
    top_k: int = 3,
    category: str | None = None,
    candidates: int = 10,
) -> QueryFusionRetriever:
    """Fuse vector and keyword results with reciprocal rank fusion (RRF)."""
    vector = vector_index.as_retriever(
        similarity_top_k=candidates, filters=category_filter(category)
    )
    keyword = KeywordRetriever(
        list(vector_index.docstore.docs.values()),
        similarity_top_k=candidates,
        category=category,
    )
    return QueryFusionRetriever(
        [vector, keyword],
        mode="reciprocal_rerank",
        similarity_top_k=top_k,
        num_queries=1,  # 1 = no LLM-generated query variants, so no LLM call here
        use_async=False,
    )
