"""FastAPI front end for the RAG service. Run with: uvicorn app.main:app"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from app import __version__
from app.service import RagService


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Build the index once per process, not once per request.
    app.state.rag = RagService.from_directory()
    yield


app = FastAPI(title="learn-llamaindex starter", version=__version__, lifespan=lifespan)


class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    category: str | None = None
    retrieval: Literal["vector", "hybrid"] = "vector"


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    rag: RagService = request.app.state.rag
    return {"status": "ok", "nodes": rag.node_count}


@app.post("/query")
def query(body: QueryIn, request: Request) -> dict[str, object]:
    rag: RagService = request.app.state.rag
    return asdict(
        rag.ask(body.question, top_k=body.top_k, category=body.category, retrieval=body.retrieval)
    )
