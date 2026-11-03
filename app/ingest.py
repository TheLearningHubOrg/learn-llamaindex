"""Loading and ingestion: files -> Documents -> Nodes (with embeddings)."""

from __future__ import annotations

from pathlib import Path

from llama_index.core import Document, Settings, SimpleDirectoryReader
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.core.storage.docstore import SimpleDocumentStore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def category_metadata(file_path: str) -> dict[str, str]:
    """Per-file metadata: the parent folder becomes the 'category' field."""
    path = Path(file_path)
    return {"file_name": path.name, "category": path.parent.name}


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    reader = SimpleDirectoryReader(
        input_dir=str(data_dir),
        recursive=True,
        required_exts=[".md"],
        file_metadata=category_metadata,
        filename_as_id=True,
    )
    return reader.load_data()


def build_pipeline(docstore: SimpleDocumentStore | None = None) -> IngestionPipeline:
    """Split into sentence-aware chunks, then embed. The docstore enables dedup."""
    return IngestionPipeline(
        transformations=[
            SentenceSplitter(
                chunk_size=Settings.chunk_size,
                chunk_overlap=Settings.chunk_overlap,
            ),
            Settings.embed_model,
        ],
        docstore=docstore if docstore is not None else SimpleDocumentStore(),
        # Without a vector store attached, only hash-based duplicate skipping applies.
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )


def ingest(documents: list[Document], pipeline: IngestionPipeline) -> list[BaseNode]:
    return pipeline.run(documents=documents)
