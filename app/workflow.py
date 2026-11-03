"""RAG as an event-driven Workflow: retrieve, then refuse or synthesize.

Run it with:  python -m app.workflow "How many sick days do I get?"
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.response_synthesizers import BaseSynthesizer, get_response_synthesizer
from llama_index.core.schema import NodeWithScore
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step

NOT_FOUND = "I could not find this in the indexed documents."


class RetrievedEvent(Event):
    nodes: list[NodeWithScore]


class ProgressEvent(Event):
    message: str


class RagWorkflow(Workflow):
    def __init__(
        self,
        retriever: BaseRetriever,
        synthesizer: BaseSynthesizer | None = None,
        min_score: float = 0.05,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.retriever = retriever
        self.synthesizer = synthesizer or get_response_synthesizer(response_mode="compact")
        self.min_score = min_score

    @step
    async def retrieve(self, ctx: Context, ev: StartEvent) -> RetrievedEvent | StopEvent:
        question: str = ev.question
        await ctx.store.set("question", question)
        hits = await self.retriever.aretrieve(question)
        hits = [h for h in hits if (h.score or 0.0) >= self.min_score]
        ctx.write_event_to_stream(ProgressEvent(message=f"retrieved {len(hits)} nodes"))
        if not hits:
            # Refusing here saves an LLM call and stops the model from guessing.
            return StopEvent(result={"answer": NOT_FOUND, "sources": []})
        return RetrievedEvent(nodes=hits)

    @step
    async def synthesize(self, ctx: Context, ev: RetrievedEvent) -> StopEvent:
        question = await ctx.store.get("question")
        response = await self.synthesizer.asynthesize(question, nodes=ev.nodes)
        sources = [h.node.metadata.get("file_name", "") for h in ev.nodes]
        return StopEvent(result={"answer": str(response), "sources": sources})


async def _main(question: str) -> None:
    from app.service import RagService

    rag = RagService.from_directory()
    workflow = RagWorkflow(rag.index.as_retriever(similarity_top_k=3), timeout=30)
    handler = workflow.run(question=question)
    async for event in handler.stream_events():
        if isinstance(event, ProgressEvent):
            print(f"[progress] {event.message}")
    result = await handler
    print(result["sources"])
    print(result["answer"])


if __name__ == "__main__":
    asyncio.run(_main(" ".join(sys.argv[1:]) or "How many sick days do I get?"))
