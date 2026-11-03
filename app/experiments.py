"""Retrieval experiments (M3, M4): sweep top_k and chunk size against the golden set.

Run it with:  python -m app.experiments
"""

from __future__ import annotations

from llama_index.core import Settings

from app import config, index, ingest
from app.evaluation import evaluate_retriever, load_golden
from app.hybrid import KeywordRetriever, build_hybrid_retriever


def sweep_top_k(chunk_size: int = 32, ks: tuple[int, ...] = (1, 2, 3, 5)) -> list[dict]:
    """Hit rate and MRR per retriever and k, on an index with small chunks."""
    config.configure()
    Settings.chunk_size, Settings.chunk_overlap = chunk_size, 0
    nodes = ingest.ingest(ingest.load_documents(), ingest.build_pipeline())
    vector_index = index.build_index(nodes)
    golden = load_golden()
    rows = []
    for k in ks:
        retrievers = {
            "vector": vector_index.as_retriever(similarity_top_k=k),
            "bm25": KeywordRetriever(nodes, similarity_top_k=k),
            "hybrid": build_hybrid_retriever(vector_index, top_k=k),
        }
        for name, retriever in retrievers.items():
            rows.append({"k": k, "retriever": name, **evaluate_retriever(retriever, nodes, golden)})
    config.configure()  # restore the defaults from the environment
    return rows


def sweep_chunk_size(
    settings: tuple[tuple[int, int], ...] = ((32, 0), (64, 8), (128, 16), (256, 32)),
    top_k: int = 1,
) -> list[dict]:
    """Rebuild the index per chunk size and measure vector retrieval at a fixed k."""
    config.configure()
    documents = ingest.load_documents()
    golden = load_golden()
    rows = []
    for chunk_size, overlap in settings:
        Settings.chunk_size, Settings.chunk_overlap = chunk_size, overlap
        nodes = ingest.ingest(documents, ingest.build_pipeline())
        retriever = index.build_index(nodes).as_retriever(similarity_top_k=top_k)
        rows.append(
            {
                "chunk_size": chunk_size,
                "nodes": len(nodes),
                **evaluate_retriever(retriever, nodes, golden),
            }
        )
    config.configure()  # restore the defaults from the environment
    return rows


def main() -> None:
    for row in sweep_top_k():
        print(row)
    for row in sweep_chunk_size():
        print(row)


if __name__ == "__main__":
    main()
