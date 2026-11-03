"""Flagship blueprint (M5), in-memory edition: tenant-scoped hybrid RAG behind FastAPI.

Run it with:  uvicorn app.tenant_api:app --port 8000
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from app.hybrid import build_hybrid_retriever
from app.observability import UsageCounter, attach
from app.service import RagService
from app.workflow import ProgressEvent, RagWorkflow

# In production this comes from a verified token (OIDC claims), not a lookup table.
API_KEYS = {"key-hr": "handbook", "key-eng": "engineering", "key-sec": "security"}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.rag = RagService.from_directory()
    app.state.usage = UsageCounter()
    attach(app.state.usage)  # once per process, not per request
    yield


app = FastAPI(title="tenant-rag", lifespan=lifespan)


def tenant_of(x_api_key: str = Header()) -> str:
    tenant = API_KEYS.get(x_api_key)
    if tenant is None:
        raise HTTPException(status_code=401, detail="unknown API key")
    return tenant


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


@app.post("/ask")
async def ask(body: Ask, request: Request, tenant: str = Depends(tenant_of)) -> dict:
    rag: RagService = request.app.state.rag
    # The tenant filter is applied on both the vector and the BM25 side.
    retriever = build_hybrid_retriever(rag.index, top_k=body.top_k, category=tenant)
    workflow = RagWorkflow(retriever, min_score=0.0, timeout=30)
    handler = workflow.run(question=body.question)
    trace = [e.message async for e in handler.stream_events() if isinstance(e, ProgressEvent)]
    result = await handler
    return {"tenant": tenant, "trace": trace, **result}


@app.get("/metrics")
def metrics(request: Request) -> dict:
    usage: UsageCounter = request.app.state.usage
    return {"events": dict(usage.counts), "retrievals": len(usage.retrieval_ms)}
