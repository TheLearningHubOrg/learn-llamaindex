from __future__ import annotations

import asyncio
from typing import Any

import pytest
from llama_index.core.agent.workflow import ToolCallResult
from llama_index.core.base.llms.types import ChatMessage, MessageRole, ToolCallBlock
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool

from app.agent import accrued_leave, build_agent, build_tools
from app.service import RagService


def scripted_llm(tool_name: str, tool_kwargs: dict[str, Any]) -> MockFunctionCallingLLM:
    """A fake tool-calling model: first turn calls one tool, second turn answers."""

    def respond(messages: list[ChatMessage], **_: Any) -> ChatMessage:
        tool_results = [m for m in messages if m.role == MessageRole.TOOL]
        if tool_results:
            return ChatMessage(
                role=MessageRole.ASSISTANT, content=f"Answer: {tool_results[-1].content}"
            )
        call = ToolCallBlock(tool_call_id="call-1", tool_name=tool_name, tool_kwargs=tool_kwargs)
        return ChatMessage(role=MessageRole.ASSISTANT, blocks=[call])

    return MockFunctionCallingLLM(response_generator=respond)


def _run(agent: Any, msg: str) -> tuple[str, list[ToolCallResult]]:
    async def go() -> tuple[str, list[ToolCallResult]]:
        handler = agent.run(user_msg=msg)
        calls = [e async for e in handler.stream_events() if isinstance(e, ToolCallResult)]
        return str(await handler), calls

    return asyncio.run(go())


def test_function_tool_schema_comes_from_the_signature() -> None:
    tool = FunctionTool.from_defaults(fn=accrued_leave)
    schema = tool.metadata.get_parameters_dict()
    assert schema["properties"]["months_worked"]["type"] == "integer"
    assert schema["required"] == ["months_worked"]
    # The docstring becomes the description the LLM reads when choosing a tool.
    assert "paid annual leave" in tool.metadata.description


def test_tools_cover_every_folder(rag: RagService) -> None:
    names = [t.metadata.name for t in build_tools(rag)]
    assert names == ["search_handbook", "search_engineering", "search_security", "accrued_leave"]


def test_agent_calls_the_calculator(rag: RagService) -> None:
    agent = build_agent(rag, llm=scripted_llm("accrued_leave", {"months_worked": 6}))
    answer, calls = _run(agent, "How much leave do I have after six months?")
    assert [(c.tool_name, c.tool_output.content) for c in calls] == [("accrued_leave", "10.5")]
    assert answer == "Answer: 10.5"


def test_agent_searches_a_folder(rag: RagService) -> None:
    agent = build_agent(rag, llm=scripted_llm("search_engineering", {"input": "deploy freeze"}))
    _, calls = _run(agent, "When can't we deploy?")
    assert calls[0].tool_name == "search_engineering"
    assert "Friday 15:00" in calls[0].tool_output.content


def test_tool_errors_are_returned_to_the_model_not_raised(rag: RagService) -> None:
    agent = build_agent(rag, llm=scripted_llm("accrued_leave", {"months_worked": -1}))
    _, calls = _run(agent, "leave after -1 months")
    assert calls[0].tool_output.is_error
    assert "zero or positive" in calls[0].tool_output.content


def test_accrued_leave_rejects_negative_months() -> None:
    with pytest.raises(ValueError):
        accrued_leave(-3)
