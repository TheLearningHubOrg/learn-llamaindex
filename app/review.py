"""Human-in-the-loop: a Workflow that pauses for approval before it answers.

The run emits an InputRequiredEvent, waits for a HumanResponseEvent and can be
serialised while it waits, so another process can resume it later.
"""

from __future__ import annotations

from llama_index.core.workflow import (
    Context,
    HumanResponseEvent,
    InputRequiredEvent,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)


class ApprovalRequest(InputRequiredEvent):
    draft: str


class ApprovalResponse(HumanResponseEvent):
    approved: bool
    comment: str = ""


class ReviewedAnswerWorkflow(Workflow):
    @step
    async def draft(self, ctx: Context, ev: StartEvent) -> ApprovalRequest:
        draft = f"Draft answer to {ev.question!r}"
        await ctx.store.set("draft", draft)
        # A returned InputRequiredEvent is written to the event stream for the caller.
        return ApprovalRequest(draft=draft)

    @step
    async def finish(self, ctx: Context, ev: ApprovalResponse) -> StopEvent:
        draft = await ctx.store.get("draft")
        if ev.approved:
            return StopEvent(result={"status": "published", "answer": draft})
        return StopEvent(result={"status": "rejected", "comment": ev.comment})
