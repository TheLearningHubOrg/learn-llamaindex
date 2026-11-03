from __future__ import annotations

import asyncio

from llama_index.core.workflow import Context, JsonSerializer

from app.review import ApprovalRequest, ApprovalResponse, ReviewedAnswerWorkflow
from app.service import RagService
from app.workflow import NOT_FOUND, ProgressEvent, RagWorkflow


def _run_rag(rag: RagService, question: str) -> tuple[dict, list[str]]:
    async def go() -> tuple[dict, list[str]]:
        workflow = RagWorkflow(rag.index.as_retriever(similarity_top_k=3), timeout=30)
        handler = workflow.run(question=question)
        progress = [
            e.message async for e in handler.stream_events() if isinstance(e, ProgressEvent)
        ]
        return await handler, progress

    return asyncio.run(go())


def test_workflow_answers_from_retrieved_nodes(rag: RagService) -> None:
    result, progress = _run_rag(rag, "How many paid sick days per year?")
    assert result["sources"][0] == "leave-policy.md"
    assert "10 paid sick" in result["answer"]  # MockLLM echoes the packed context
    assert progress and progress[0].startswith("retrieved ")


def test_workflow_refuses_without_calling_the_llm(rag: RagService) -> None:
    result, progress = _run_rag(rag, "quantum chromodynamics zebra")
    assert result == {"answer": NOT_FOUND, "sources": []}
    assert progress == ["retrieved 0 nodes"]


def test_review_workflow_pauses_serialises_and_resumes() -> None:
    async def go() -> dict:
        workflow = ReviewedAnswerWorkflow(timeout=10)
        handler = workflow.run(question="Can I expense a chair?")
        saved: dict = {}
        async for event in handler.stream_events():
            if isinstance(event, ApprovalRequest):
                # Persist the paused run, for example in a database row.
                saved = handler.ctx.to_dict(serializer=JsonSerializer())
                break
        await handler.cancel_run()

        # Later, possibly in another process: rebuild the context and answer.
        ctx = Context.from_dict(workflow, saved, serializer=JsonSerializer())
        resumed = workflow.run(ctx=ctx)
        resumed.ctx.send_event(ApprovalResponse(approved=True))
        return await resumed

    result = asyncio.run(go())
    assert result == {"status": "published", "answer": "Draft answer to 'Can I expense a chair?'"}
