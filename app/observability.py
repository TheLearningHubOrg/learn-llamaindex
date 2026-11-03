"""Instrumentation: count events and time retrievals with LlamaIndex's dispatcher."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.instrumentation.event_handlers import BaseEventHandler
from llama_index.core.instrumentation.events import BaseEvent
from llama_index.core.instrumentation.events.retrieval import (
    RetrievalEndEvent,
    RetrievalStartEvent,
)
from pydantic import Field, PrivateAttr


class UsageCounter(BaseEventHandler):
    """Counts every event by class name and measures retrieval latency."""

    counts: Counter[str] = Field(default_factory=Counter)
    retrieval_ms: list[float] = Field(default_factory=list)
    _started: dict[str, float] = PrivateAttr(default_factory=dict)

    @classmethod
    def class_name(cls) -> str:
        return "UsageCounter"

    def handle(self, event: BaseEvent, **kwargs: Any) -> None:
        self.counts[event.class_name()] += 1
        if isinstance(event, RetrievalStartEvent):
            self._started[event.span_id or ""] = time.perf_counter()
        elif isinstance(event, RetrievalEndEvent):
            start = self._started.pop(event.span_id or "", None)
            if start is not None:
                self.retrieval_ms.append((time.perf_counter() - start) * 1000)


def attach(handler: BaseEventHandler) -> None:
    """Register on the root dispatcher so events from every module reach it."""
    get_dispatcher().add_event_handler(handler)


def detach(handler: BaseEventHandler) -> None:
    root = get_dispatcher()
    root.event_handlers = [h for h in root.event_handlers if h is not handler]
