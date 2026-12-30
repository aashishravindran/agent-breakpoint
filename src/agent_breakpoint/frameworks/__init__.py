"""Framework adapters: read an agent framework's own graph and tap its state, with no changes to
the app.

An adapter answers three questions about its framework: what are the steps and links, when does a
step run, and where is state saved? It answers them through ``hooks()``: callbacks that run right
after a framework module is first imported, inside the agent's process. An app that never imports
the framework pays nothing.

Third-party adapters are named in the config, ``frameworks: [auto, my_pkg.adapter:MyAdapter]``, or
registered under the ``agent_breakpoint.frameworks`` entry point group in the agent's environment.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable
from importlib.metadata import entry_points
from types import ModuleType
from typing import Any, Protocol

from agent_breakpoint.frameworks.imports import after_import
from agent_breakpoint.frameworks.recorder import Recorder

# "module:Class" rather than classes, so listing adapters imports none of them.
BUILTIN = [f"agent_breakpoint.frameworks.{ref}" for ref in (
    "langgraph:LangGraphAdapter", "openai_agents:OpenAIAgentsAdapter", "strands:StrandsAdapter",
    "pydantic_ai:PydanticAIAdapter", "claude_agent_sdk:ClaudeAgentSDKAdapter", "otel:OpenTelemetryAdapter")]


class Adapter(Protocol):
    name: str  # shown in reports, e.g. "LangGraph"
    distribution: str  # the installed package whose version is reported, e.g. "langgraph"

    def hooks(self, rec: Recorder) -> dict[str, Callable[[ModuleType], None]]:
        """Module name -> callback, run once that module has been imported."""
        ...


def _load(ref: str) -> Any:
    module, _, attr = ref.partition(":")
    return getattr(importlib.import_module(module), attr)


def _refs(enabled: str | Iterable[str]) -> list[Any]:
    names = [enabled] if isinstance(enabled, str) else list(enabled)
    refs: list[Any] = []
    for n in names:
        if n == "off":
            return []
        if n == "auto":
            refs += [*BUILTIN, *entry_points(group="agent_breakpoint.frameworks")]
        else:
            refs.append(n)
    return refs


def attach(enabled: str | Iterable[str] = "auto") -> None:
    """Install every enabled adapter's import hooks. Call before the app is imported."""
    for ref in _refs(enabled):
        adapter = (_load(ref) if isinstance(ref, str) else ref.load())()
        rec = Recorder(adapter.name, adapter.distribution)
        for module, callback in adapter.hooks(rec).items():
            after_import(module, _guarded(rec, module, callback))


def _guarded(rec: Recorder, module: str, callback: Callable[[ModuleType], None]
             ) -> Callable[[ModuleType], None]:
    """A hook that doesn't fit this framework version must not break the app, or pass unnoticed."""
    def run(mod: ModuleType) -> None:
        rec.attached()
        try:
            callback(mod)
        except Exception as exc:
            rec.problem(f"couldn't hook {module}: {exc!r}")
    return run


__all__ = ["Adapter", "Recorder", "attach"]
