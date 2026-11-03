"""Global LlamaIndex configuration through the Settings singleton."""

from __future__ import annotations

import os

from llama_index.core import Settings
from llama_index.core.llms import LLM, MockLLM

from app.embeddings import HashingEmbedding

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "128"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "16"))


def build_llm() -> LLM:
    """Return the LLM selected by the LLM_BACKEND environment variable.

    "mock" (the default) needs no key and echoes the prompt it receives, which
    makes the assembled context visible. "openai" needs the optional
    llama-index-llms-openai package and OPENAI_API_KEY.
    """
    backend = os.getenv("LLM_BACKEND", "mock").lower()
    if backend == "openai":
        from llama_index.llms.openai import OpenAI  # optional dependency

        return OpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    return MockLLM()


def configure() -> None:
    """Set the process-wide defaults that every index and engine falls back to."""
    Settings.llm = build_llm()
    Settings.embed_model = HashingEmbedding()
    Settings.chunk_size = CHUNK_SIZE
    Settings.chunk_overlap = CHUNK_OVERLAP
