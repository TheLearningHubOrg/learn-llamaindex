"""Corrective RAG (M1): retrieve, grade, rewrite and retry, then answer.

Run it with:  python -m app.corrective "Do I get vacation days?"
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.schema import NodeWithScore
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step

from app.embeddings import tokens


class Query(Event):
    text: str
    attempt: int


class Graded(Event):
    query: Query
    nodes: list[NodeWithScore]
    good: bool


class Trace(Event):
    message: str


SYNONYMS = {
    "ill": "sick",
    "holiday": "annual leave",
    "vacation": "annual leave",
    "laptop": "hardware",
}


class CorrectiveRag(Workflow):
    """Retrieve, grade the context, rewrite and retry once if it is weak, then answer."""

    def __init__(
        self,
        retriever: BaseRetriever,
        min_score: float = 0.25,
        max_attempts: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.retriever = retriever
        self.min_score = min_score
        self.max_attempts = max_attempts
        self.synth = get_response_synthesizer(response_mode="compact")

    @step
    async def start(self, ctx: Context, ev: StartEvent) -> Query:
        await ctx.store.set("question", ev.question)
        return Query(text=ev.question, attempt=1)

    @step
    async def retrieve_and_grade(self, ctx: Context, ev: Query) -> Graded:
        nodes = await self.retriever.aretrieve(ev.text)
        best = max((n.score or 0.0 for n in nodes), default=0.0)
        ctx.write_event_to_stream(
            Trace(message=f"attempt {ev.attempt}: {ev.text!r} best={best:.2f}")
        )
        return Graded(query=ev, nodes=nodes, good=best >= self.min_score)

    @step
    async def decide(self, ctx: Context, ev: Graded) -> Query | StopEvent:
        if ev.good:
            question = await ctx.store.get("question")
            answer = await self.synth.asynthesize(question, nodes=ev.nodes)
            return StopEvent(
                result={
                    "attempts": ev.query.attempt,
                    "answer": str(answer),
                    "top_file": ev.nodes[0].node.metadata["file_name"],
                }
            )
        if ev.query.attempt >= self.max_attempts:
            return StopEvent(
                result={"attempts": ev.query.attempt, "answer": "Not found.", "top_file": None}
            )
        # Rewrite: a rule-based stand-in for an LLM rewrite prompt.
        words = [SYNONYMS.get(t, t) for t in tokens(ev.query.text)]
        return Query(text=" ".join(words), attempt=ev.query.attempt + 1)


async def _main(question: str) -> None:
    from app.service import RagService

    rag = RagService.from_directory()
    workflow = CorrectiveRag(rag.index.as_retriever(similarity_top_k=3), timeout=30)
    handler = workflow.run(question=question)
    async for event in handler.stream_events():
        if isinstance(event, Trace):
            print(event.message)
    result = await handler
    print(result["attempts"], result["top_file"])
    print(result["answer"])


if __name__ == "__main__":
    asyncio.run(_main(" ".join(sys.argv[1:]) or "Do I get vacation days?"))
