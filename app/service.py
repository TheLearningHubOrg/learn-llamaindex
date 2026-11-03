"""Glue that turns the pieces into one object the API and CLI can share."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from llama_index.core import VectorStoreIndex

from app import config, index, ingest


@dataclass
class Source:
    node_id: str
    score: float
    file_name: str
    category: str
    text: str


@dataclass
class Answer:
    answer: str
    sources: list[Source]


class RagService:
    def __init__(self, vector_index: VectorStoreIndex) -> None:
        self.index = vector_index

    @classmethod
    def from_directory(cls, data_dir: Path = ingest.DATA_DIR) -> RagService:
        config.configure()
        documents = ingest.load_documents(data_dir)
        nodes = ingest.ingest(documents, ingest.build_pipeline())
        return cls(index.build_index(nodes))

    @property
    def node_count(self) -> int:
        return len(self.index.docstore.docs)

    def ask(self, question: str, top_k: int = 3, category: str | None = None) -> Answer:
        engine = index.make_query_engine(self.index, top_k=top_k, category=category)
        response = engine.query(question)
        sources = [
            Source(
                node_id=hit.node.node_id,
                score=round(hit.score or 0.0, 4),
                file_name=hit.node.metadata.get("file_name", ""),
                category=hit.node.metadata.get("category", ""),
                text=hit.node.get_content(),
            )
            for hit in response.source_nodes
        ]
        return Answer(answer=str(response), sources=sources)
