from __future__ import annotations

import pytest

from app import config
from app.service import RagService


@pytest.fixture(autouse=True)
def _offline_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test runs with the mock LLM and the hashing embedding."""
    monkeypatch.setenv("LLM_BACKEND", "mock")
    config.configure()


@pytest.fixture(scope="session")
def rag() -> RagService:
    return RagService.from_directory()
