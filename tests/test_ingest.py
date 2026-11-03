from __future__ import annotations

from llama_index.core import Document
from llama_index.core.storage.docstore import SimpleDocumentStore

from app import ingest


def test_loader_reads_every_markdown_file_with_metadata() -> None:
    docs = ingest.load_documents()
    names = sorted(d.metadata["file_name"] for d in docs)
    assert names == [
        "access-control.md",
        "deployments.md",
        "expenses.md",
        "leave-policy.md",
        "on-call.md",
    ]
    categories = {d.metadata["file_name"]: d.metadata["category"] for d in docs}
    assert categories["deployments.md"] == "engineering"
    assert categories["leave-policy.md"] == "handbook"


def test_pipeline_produces_embedded_nodes_linked_to_their_source() -> None:
    docs = ingest.load_documents()
    nodes = ingest.ingest(docs, ingest.build_pipeline())
    assert len(nodes) >= len(docs)
    doc_ids = {d.doc_id for d in docs}
    for node in nodes:
        assert node.embedding is not None
        assert node.ref_doc_id in doc_ids
        assert node.metadata["category"] in {"handbook", "engineering", "security"}


def test_docstore_skips_unchanged_documents_on_rerun() -> None:
    docstore = SimpleDocumentStore()
    pipeline = ingest.build_pipeline(docstore)
    doc = Document(text="Version one of the text.", doc_id="policy.md")

    first = ingest.ingest([doc], pipeline)
    again = ingest.ingest([doc], pipeline)
    changed = ingest.ingest([Document(text="Version two, edited.", doc_id="policy.md")], pipeline)

    assert len(first) == 1
    assert again == []
    assert len(changed) == 1
