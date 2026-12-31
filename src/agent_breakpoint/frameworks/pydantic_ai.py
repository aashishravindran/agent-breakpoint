"""Pydantic AI adapter (1.0 and later).

* Each agent is a small graph: the agent and its function tools. MCP tools are left to the MCP proxy.
* An agent without a name takes the name of the module variable that holds it, as Pydantic AI does. One
  held only in a local variable is listed once it runs.
* No state is tapped: apps keep the message history themselves. ``tap()`` whatever stores it.
"""

from __future__ import annotations

import contextvars
import functools
import sys
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any

from agent_breakpoint.frameworks.recorder import Recorder

_LABEL = "_agent_breakpoint_label"
_RUNNING: contextvars.ContextVar[Any] = contextvars.ContextVar("agent_breakpoint_pydantic_agent", default=None)


class PydanticAIAdapter:
    name = "Pydantic AI"
    distribution = "pydantic-ai-slim"

    def hooks(self, rec: Recorder) -> dict[str, Callable[[ModuleType], None]]:
        built: list[tuple[Any, str]] = []  # agents not reported yet, and the module that made each

        def flush() -> None:
            waiting, built[:] = list(built), []
            for agent, module in waiting:
                held = vars(sys.modules.get(module, sys)).items()
                label = agent.name or next((k for k, v in list(held) if v is agent), None)
                if label:
                    setattr(agent, _LABEL, label)
                    _declare(agent, rec)

        def agents(mod: ModuleType) -> None:
            if not hasattr(mod, "AbstractAgent"):
                rec.problem("versions before 1.0 aren't supported, so its agents and tools aren't listed")
                return
            rec.check(mod.Agent, "iter", "infer_name", "toolsets")
            init, iterate = mod.Agent.__init__, mod.Agent.iter

            @functools.wraps(init)
            def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
                init(self, *args, **kwargs)
                built.append((self, sys._getframe(1).f_globals.get("__name__", "")))

            @functools.wraps(iterate)
            def iter(self: Any, *args: Any, **kwargs: Any) -> Any:
                if self.name is None and kwargs.get("infer_name", True):
                    try:  # from here, because our wrapper would hide the caller
                        self._infer_name(sys._getframe())
                    except Exception:
                        pass
                return _Run(self, iterate(self, *args, **kwargs), rec, flush)

            mod.Agent.__init__, mod.Agent.iter = __init__, iter

        def tools(mod: ModuleType) -> None:
            if not hasattr(mod, "FunctionToolset"):
                return
            rec.check(mod.FunctionToolset, "call_tool", "name")
            call = mod.FunctionToolset.call_tool

            @functools.wraps(call)
            async def call_tool(self: Any, name: str, *args: Any, **kwargs: Any) -> Any:
                agent = _RUNNING.get()
                if agent is None:
                    return await call(self, name, *args, **kwargs)
                return await rec.around(_declare(agent, rec, name), name, call, self, name, *args, **kwargs)

            mod.FunctionToolset.call_tool = call_tool

        def conversations(mod: ModuleType) -> None:
            save = mod.ConversationStore.save

            @functools.wraps(save)
            def saving(self: Any, *args: Any, **kwargs: Any) -> Any:
                rec.problem("conversation stores aren't tapped, so their state gets no faults")
                return save(self, *args, **kwargs)

            mod.ConversationStore.save = saving

        return {"pydantic_ai.agent": agents, "pydantic_ai.toolsets.function": tools,
                "pydantic_ai.conversation_store": conversations}


class _Run:
    """``agent.iter(...)``, reporting the visit when it is entered."""

    def __init__(self, agent: Any, inner: Any, rec: Recorder, flush: Callable[[], None]) -> None:
        self.agent, self.inner, self.rec, self.flush = agent, inner, rec, flush

    async def __aenter__(self) -> Any:
        self.flush()
        gid = _declare(self.agent, self.rec)
        self.token = _RUNNING.set(self.agent)
        self.rec.visit(gid, _label(self.agent))
        return await self.inner.__aenter__()

    async def __aexit__(self, *exc: Any) -> Any:
        try:
            return await self.inner.__aexit__(*exc)
        finally:
            try:
                _RUNNING.reset(self.token)
            except ValueError:  # closed from another task, whose context never had it
                pass


def _label(agent: Any) -> str:
    return getattr(agent, _LABEL, None) or agent.name or "agent"


def _leaves(toolset: Any) -> Iterator[Any]:
    inner = [toolset.wrapped] if hasattr(toolset, "wrapped") else getattr(toolset, "toolsets", None)
    if inner is None:
        yield toolset
    for t in inner or []:
        yield from _leaves(t)


def _declare(agent: Any, rec: Recorder, *extra: str) -> str:
    tools = list(extra)  # tools given to one run only
    for toolset in agent.toolsets:
        for leaf in _leaves(toolset):
            own = getattr(leaf, "tools", None)
            if isinstance(own, dict):
                tools += own
    label = _label(agent)
    return rec.declare(label, [label, *tools], [(label, t, True) for t in tools], tools=tools, grows=True)
