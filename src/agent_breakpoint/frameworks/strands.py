"""Strands Agents adapter.

* Each agent is a small graph: the agent and its tools. ``Graph`` and ``Swarm`` are graphs of their
  nodes and edges. MCP tools are left to the MCP proxy.
* Visits come from Strands' hooks for agents and tools, and from node execution for graphs.
* State is tapped on session repositories (file, S3 and custom ones).
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from types import ModuleType
from typing import Any

from agent_breakpoint.frameworks.recorder import Recorder
from agent_breakpoint.taps.hooked import hook_class, hook_subclasses

NOT_STEPS = ("strands.tools.mcp", "strands.tools.structured_output")
HANDOFF = "handoff_to_agent"  # a swarm adds this to every agent; the handoff itself is a node visit


def _role(message: dict[str, Any]) -> str | None:
    """Tool results are saved as user messages too; only a real user message starts a turn."""
    content = message.get("content") or []
    return None if any("toolResult" in b for b in content if isinstance(b, dict)) else message.get("role")


class _TappedRepository:
    def __init__(self, inner: Any, ctl: Any) -> None:
        self.inner, self.ctl = inner, ctl

    def list_messages(self, *args: Any, **kwargs: Any) -> Any:
        from agent_breakpoint.taps.common import OpScope
        from agent_breakpoint.taps.history import fault_read

        with OpScope(self.ctl, "session", "read", tags=("versioned",)) as s:
            saved = list(self.inner.list_messages(*args, **kwargs))
            read = fault_read(s, [m.message for m in saved], _role)
            return [dataclasses.replace(m, message=r) for m, r in zip(saved, read, strict=False)]

    def create_message(self, session_id: str, agent_id: str, session_message: Any, **kwargs: Any) -> Any:
        from agent_breakpoint.taps.common import OpScope
        from agent_breakpoint.taps.history import fault_write

        with OpScope(self.ctl, "session", "write") as s:
            for message in fault_write(s, [session_message.message]):
                self.inner.create_message(session_id, agent_id,
                                          dataclasses.replace(session_message, message=message), **kwargs)


def _step_tool() -> type:
    from strands.types.tools import AgentTool  # type: ignore[import-not-found]

    class StepTool(AgentTool):
        """The selected tool, with its call reported as a step. Strands lets hooks swap the tool."""

        def __init__(self, inner: Any, rec: Recorder, gid: str, step: str) -> None:
            super().__init__()
            self._inner, self._report = inner, (rec, gid, step)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.__dict__["_inner"], name)

        tool_name = property(lambda self: self._inner.tool_name)
        tool_spec = property(lambda self: self._inner.tool_spec)
        tool_type = property(lambda self: self._inner.tool_type)

        def stream(self, *args: Any, **kwargs: Any) -> Any:
            rec, gid, step = self._report
            return rec.around(gid, step, self._inner.stream, *args, **kwargs)

    return StepTool


class StrandsAdapter:
    name = "Strands"
    distribution = "strands-agents"

    def hooks(self, rec: Recorder) -> dict[str, Callable[[ModuleType], None]]:
        def agents(mod: ModuleType) -> None:
            from strands.hooks import BeforeInvocationEvent  # type: ignore[import-not-found]

            try:
                from strands.hooks import BeforeToolCallEvent
            except ImportError:
                from strands.experimental.hooks import (  # type: ignore[import-not-found]
                    BeforeToolInvocationEvent as BeforeToolCallEvent,
                )

            _StepTool = _step_tool()

            def on_agent(event: Any) -> None:
                rec.visit(_declare(event.agent, rec), event.agent.name)

            def on_tool(event: Any) -> None:
                step = event.tool_use.get("name")
                if event.selected_tool is not None and step in _tools(event.agent):
                    event.selected_tool = _StepTool(event.selected_tool, rec, _declare(event.agent, rec), step)

            original = mod.Agent.__init__

            @functools.wraps(original)
            def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
                original(self, *args, **kwargs)
                try:
                    _declare(self, rec)
                    self.hooks.add_callback(BeforeInvocationEvent, on_agent)
                    self.hooks.add_callback(BeforeToolCallEvent, on_tool)
                except Exception as exc:
                    rec.problem(f"couldn't watch an agent: {exc!r}")

            mod.Agent.__init__ = __init__

        def orchestrator(cls_name: str) -> Callable[[ModuleType], None]:
            def hook(mod: ModuleType) -> None:
                rec.check(getattr(mod, cls_name), "_execute_node", "node")
                _watch_nodes(getattr(mod, cls_name), cls_name.lower(), rec)
            return hook

        def repositories(mod: ModuleType) -> None:
            rec.check(mod.SessionRepository, "list_messages", "session_id", "agent_id")
            rec.check(mod.SessionRepository, "create_message", "session_id", "agent_id", "session_message")
            hook_subclasses(mod.SessionRepository, lambda cls: hook_class(
                cls, ("list_messages", "create_message"), _TappedRepository))

        def snapshots(mod: ModuleType) -> None:
            original = mod.SnapshotSessionManager.__init__

            @functools.wraps(original)
            def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
                rec.problem("SnapshotSessionManager isn't tapped, so its state gets no faults")
                original(self, *args, **kwargs)

            mod.SnapshotSessionManager.__init__ = __init__

        return {"strands.agent.agent": agents, "strands.multiagent.graph": orchestrator("Graph"),
                "strands.multiagent.swarm": orchestrator("Swarm"),
                "strands.session.session_repository": repositories,
                "strands.session.snapshot_session_manager": snapshots}


def _tools(agent: Any) -> list[str]:
    return [name for name, tool in agent.tool_registry.registry.items()
            if name != HANDOFF and not type(tool).__module__.startswith(NOT_STEPS)]


def _declare(agent: Any, rec: Recorder) -> str:
    tools = _tools(agent)
    return rec.declare(agent.name, [agent.name, *tools], [(agent.name, t, True) for t in tools],
                       tools=tools, grows=True)


def _watch_nodes(cls: Any, kind: str, rec: Recorder) -> None:
    init, execute = cls.__init__, cls._execute_node

    @functools.wraps(init)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        try:
            names = list(self.nodes)
            if hasattr(self, "edges"):
                links = [(e.from_node.node_id, e.to_node.node_id, e.condition is not None)
                         for e in self.edges]
            else:  # a swarm: any agent may hand off to any other
                links = [(a, b, True) for a in names for b in names if a != b]
            self._agent_breakpoint_graph = rec.declare(str(getattr(self, "id", None) or kind), names, links)
        except Exception as exc:
            rec.problem(f"couldn't read a {kind}: {exc!r}")

    @functools.wraps(execute)
    def _execute_node(self: Any, node: Any, *args: Any, **kwargs: Any) -> Any:
        gid = getattr(self, "_agent_breakpoint_graph", None)
        if not gid:
            return execute(self, node, *args, **kwargs)
        # a coroutine or an async generator, by version
        return rec.around(gid, node.node_id, execute, self, node, *args, **kwargs)

    cls.__init__ = __init__
    cls._execute_node = _execute_node
