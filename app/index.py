"""Index construction, persistence and query engines."""

from __future__ import annotations

from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.base.base_query_engine import BaseQueryEngine
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import BaseNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters


def build_index(nodes: list[BaseNode]) -> VectorStoreIndex:
    # The nodes already carry embeddings from the ingestion pipeline,
    # so VectorStoreIndex stores them without calling the embed model again.
    return VectorStoreIndex(nodes=nodes)


def persist(vector_index: VectorStoreIndex, persist_dir: Path) -> None:
    vector_index.storage_context.persist(persist_dir=str(persist_dir))


def load(persist_dir: Path) -> VectorStoreIndex:
    storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
    loaded = load_index_from_storage(storage_context)
    if not isinstance(loaded, VectorStoreIndex):
        raise TypeError(f"expected a VectorStoreIndex, got {type(loaded).__name__}")
    return loaded


def category_filter(category: str | None) -> MetadataFilters | None:
    if not category:
        return None
    return MetadataFilters(
        filters=[MetadataFilter(key="category", value=category, operator=FilterOperator.EQ)]
    )


def make_query_engine(
    vector_index: VectorStoreIndex,
    top_k: int = 3,
    category: str | None = None,
    cutoff: float = 0.05,
) -> BaseQueryEngine:
    return vector_index.as_query_engine(
        similarity_top_k=top_k,
        filters=category_filter(category),
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=cutoff)],
        response_mode="compact",
    )
