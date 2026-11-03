"""Tools and a FunctionAgent that routes questions across the three folders."""

from __future__ import annotations

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.llms import LLM
from llama_index.core.tools import BaseTool, FunctionTool, QueryEngineTool

from app.index import make_query_engine
from app.service import RagService

DAYS_PER_MONTH = 1.75  # from data/handbook/leave-policy.md

SYSTEM_PROMPT = (
    "You answer employee questions. Use the search tools to look facts up and the "
    "calculator tools for arithmetic. Name the folder you used. If no tool returns "
    "the answer, say you do not know."
)

FOLDERS = {
    "handbook": "leave, sick days, parental leave and expense rules for employees.",
    "engineering": "deploy freezes, canary rollouts, on-call rotation and incidents.",
    "security": "single sign-on, security keys, production access and access reviews.",
}


def accrued_leave(months_worked: int) -> float:
    """Return the paid annual leave, in days, accrued after `months_worked` full months."""
    if months_worked < 0:
        raise ValueError("months_worked must be zero or positive")
    return round(months_worked * DAYS_PER_MONTH, 2)


def build_tools(rag: RagService) -> list[BaseTool]:
    tools: list[BaseTool] = [
        QueryEngineTool.from_defaults(
            query_engine=make_query_engine(rag.index, top_k=2, category=folder),
            name=f"search_{folder}",
            description=f"Search the {folder} documents. Covers {description}",
        )
        for folder, description in FOLDERS.items()
    ]
    tools.append(FunctionTool.from_defaults(fn=accrued_leave))
    return tools


def build_agent(rag: RagService, llm: LLM | None = None) -> FunctionAgent:
    # FunctionAgent needs an LLM with native tool calling (OpenAI, Anthropic,
    # Gemini, Mistral, Ollama with a tool-capable model). ReActAgent works
    # with any LLM because it parses tool calls out of plain text.
    return FunctionAgent(
        name="employee_helper",
        description="Answers questions about company policies.",
        system_prompt=SYSTEM_PROMPT,
        tools=build_tools(rag),
        llm=llm,
    )
