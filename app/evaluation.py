"""Retrieval evaluation against a hand-written golden set (hit rate and MRR).

Run it with:  python -m app.evaluation
"""

from __future__ import annotations

import json
from pathlib import Path

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.evaluation import RetrieverEvaluator
from llama_index.core.schema import BaseNode

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "evals" / "golden.json"


def load_golden(path: Path = GOLDEN_PATH) -> list[dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))


def expected_node_ids(nodes: list[BaseNode], file_name: str) -> list[str]:
    """Node ids are random UUIDs, so the golden set names files and we map them here."""
    return [n.node_id for n in nodes if n.metadata.get("file_name") == file_name]


def evaluate_retriever(
    retriever: BaseRetriever,
    nodes: list[BaseNode],
    golden: list[dict[str, str]],
) -> dict[str, float]:
    evaluator = RetrieverEvaluator.from_metric_names(["hit_rate", "mrr"], retriever=retriever)
    totals = {"hit_rate": 0.0, "mrr": 0.0}
    for case in golden:
        result = evaluator.evaluate(
            query=case["question"],
            expected_ids=expected_node_ids(nodes, case["expected_file"]),
        )
        for name, value in result.metric_vals_dict.items():
            totals[name] += value
    return {name: round(total / len(golden), 3) for name, total in totals.items()}


def main() -> None:
    from app.hybrid import build_hybrid_retriever
    from app.service import RagService

    rag = RagService.from_directory()
    nodes = list(rag.index.docstore.docs.values())
    golden = load_golden()
    retrievers = {
        "vector": rag.index.as_retriever(similarity_top_k=3),
        "hybrid": build_hybrid_retriever(rag.index, top_k=3),
    }
    for name, retriever in retrievers.items():
        print(f"{name:7s} {evaluate_retriever(retriever, nodes, golden)}")


if __name__ == "__main__":
    main()
