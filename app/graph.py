"""Property graph (M2): a rule-based extractor, a PropertyGraphIndex and graph retrieval.

LLM extractors (SimpleLLMPathExtractor, SchemaLLMPathExtractor) do the same job on
free text. The rule-based one here keeps the example offline and deterministic.

Run it with:  python -m app.graph
"""

from __future__ import annotations

import re
from typing import Any

from llama_index.core import Document, PropertyGraphIndex, Settings
from llama_index.core.graph_stores import SimplePropertyGraphStore
from llama_index.core.graph_stores.types import KG_NODES_KEY, KG_RELATIONS_KEY, EntityNode, Relation
from llama_index.core.indices.property_graph import VectorContextRetriever
from llama_index.core.schema import BaseNode, TransformComponent

SERVICE_CATALOG = [
    "The Payments team owns billing-api. The billing-api depends on ledger-db.",
    "The Platform team owns ledger-db. The ledger-db depends on backup-vault.",
    "The Identity team owns sso-gateway. The billing-api depends on sso-gateway.",
]

OWNS = re.compile(r"The (?P<team>[A-Z][a-z]+) team owns (?P<svc>[a-z-]+)")
DEPENDS = re.compile(r"The (?P<a>[a-z-]+) depends on (?P<b>[a-z-]+)")


class CatalogExtractor(TransformComponent):
    """Writes entities and relations into node metadata, where PropertyGraphIndex reads them."""

    def __call__(self, nodes: list[BaseNode], **kwargs: Any) -> list[BaseNode]:
        for node in nodes:
            entities = list(node.metadata.pop(KG_NODES_KEY, []))
            relations = list(node.metadata.pop(KG_RELATIONS_KEY, []))
            text = node.get_content()
            for m in OWNS.finditer(text):
                team = EntityNode(name=m["team"], label="TEAM")
                service = EntityNode(name=m["svc"], label="SERVICE")
                entities += [team, service]
                relations.append(Relation(label="OWNS", source_id=team.id, target_id=service.id))
            for m in DEPENDS.finditer(text):
                a = EntityNode(name=m["a"], label="SERVICE")
                b = EntityNode(name=m["b"], label="SERVICE")
                entities += [a, b]
                relations.append(Relation(label="DEPENDS_ON", source_id=a.id, target_id=b.id))
            node.metadata[KG_NODES_KEY] = entities
            node.metadata[KG_RELATIONS_KEY] = relations
        return nodes


def build_graph_index(texts: list[str] = SERVICE_CATALOG) -> PropertyGraphIndex:
    return PropertyGraphIndex.from_documents(
        [Document(text=t) for t in texts],
        kg_extractors=[CatalogExtractor()],
        property_graph_store=SimplePropertyGraphStore(),
    )


def graph_retriever(graph_index: PropertyGraphIndex, depth: int = 2) -> Any:
    # SimplePropertyGraphStore cannot run vector queries itself, so pass the
    # index's vector store; without it the retriever silently returns nothing.
    return graph_index.as_retriever(
        sub_retrievers=[
            VectorContextRetriever(
                graph_index.property_graph_store,
                embed_model=Settings.embed_model,
                vector_store=graph_index.vector_store,
                similarity_top_k=2,
                path_depth=depth,
                include_text=False,
            )
        ]
    )


def dependencies_of(graph_index: PropertyGraphIndex, service: str) -> list[str]:
    """Direct graph query, no embeddings: what does `service` depend on?"""
    triplets = graph_index.property_graph_store.get_triplets(entity_names=[service])
    return sorted(o.name for s, r, o in triplets if s.name == service and r.label == "DEPENDS_ON")


def main() -> None:
    from app import config

    config.configure()
    graph_index = build_graph_index()
    for hit in graph_retriever(graph_index).retrieve("what does billing-api depend on"):
        print(f"{hit.score or 0:.2f}  {hit.node.get_content()}")
    print(dependencies_of(graph_index, "billing-api"))


if __name__ == "__main__":
    main()
