"""Shared test setup: safe settings, no network, and a way to load the agent."""
import importlib.util
import socket
from pathlib import Path
from types import ModuleType

import pytest

AGENT = Path(__file__).parent.parent / "functions" / "agent" / "main.py"
OPTIONAL_SETTINGS = ("SEARCH", "LLM_BACKEND", "TOP_K", "MIN_FIT", "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2")


def _refuse(*args: object) -> None:
    raise RuntimeError("tests must not use the network")


@pytest.fixture(autouse=True)
def safe_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts with a fake project, default settings and network connections blocked."""
    monkeypatch.setenv("PROJECT", "test-project")
    for name in OPTIONAL_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse)


@pytest.fixture
def agent(safe_environment: None) -> ModuleType:
    """A fresh copy of functions/agent/main.py."""
    spec = importlib.util.spec_from_file_location("agent_main", AGENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
