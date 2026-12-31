"""OpenAI Agents SDK adapter.

* Each agent is a small graph: the agent, its function tools, and links to them and its handoffs.
  Agents are noted when they are constructed, so one that is only reachable from inside a custom
  tool is still listed, and an agent that never runs is reported as never reached.
* Visits come from the SDK's own run hooks. The app's hooks keep working.
* State is tapped on the session classes.

Hosted tools (web search, ...) run at the provider and MCP tools behind the MCP proxy, so neither
is listed as a step here. Realtime and voice agents aren't mapped.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from types import ModuleType
from typing import Any

from agent_breakpoint.frameworks.recorder import Recorder
from agent_breakpoint.taps.hooked import hook_class, hook_subclasses

SESSION_METHODS = ("get_items", "add_items")


class _TappedSession:
    def __init__(self, inner: Any, ctl: Any) -> None:
        self.inner, self.ctl = inner, ctl

    async def get_items(self, *args: Any, **kwargs: Any) -> Any:
        from agent_breakpoint.taps.common import OpScope
        from agent_breakpoint.taps.history import fault_read

        with OpScope(self.ctl, "session", "read", tags=("versioned",)) as s:
            return fault_read(s, list(await self.inner.get_items(*args, **kwargs)))

    async def add_items(self, items: Any, *args: Any, **kwargs: Any) -> Any:
        from agent_breakpoint.taps.common import OpScope
        from agent_breakpoint.taps.history import fault_write

        with OpScope(self.ctl, "session", "write") as s:
            kept = fault_write(s, list(items))
            return await self.inner.add_items(kept, *args, **kwargs) if kept else None


def _hook_session(cls: type) -> None:
    hook_class(cls, SESSION_METHODS, _TappedSession)


class OpenAIAgentsAdapter:
    name = "OpenAI Agents SDK"
    distribution = "openai-agents"

    def hooks(self, rec: Recorder) -> dict[str, Callable[[ModuleType], None]]:
        built: list[Any] = []  # agents not reported yet: their tools may still be added

        def tools(mod: ModuleType) -> None:
            rec.check(mod, "function_tool", "func", "name_override")
            original = mod.function_tool

            @functools.wraps(original)
            def function_tool(func: Any = None, **kwargs: Any) -> Any:
                if func is None:
                    return lambda f: function_tool(f, **kwargs)
                step = kwargs.get("name_override") or func.__name__
                # Inside the function, so an error reaches the model the way the tool's own would.
                return original(_in_agent(func, rec, step), **kwargs)

            mod.function_tool = function_tool

        def agents(mod: ModuleType) -> None:
            rec.check(mod.Agent, "__post_init__")
            original = mod.Agent.__post_init__

            @functools.wraps(original)
            def __post_init__(self: Any) -> None:
                original(self)
                built.append(self)

            mod.Agent.__post_init__ = __post_init__

        def sessions(mod: ModuleType) -> None:
            rec.check(mod.SessionABC, "get_items")
            rec.check(mod.SessionABC, "add_items", "items")
            hook_subclasses(mod.SessionABC, _hook_session)

        def runner(mod: ModuleType) -> None:
            from agents.lifecycle import RunHooks  # type: ignore[import-not-found]

            rec.check(mod.AgentRunner, "run", "hooks", "session")
            rec.check(mod.AgentRunner, "run_streamed", "hooks", "session")
            rec.check(RunHooks, "on_agent_start", "context", "agent")
            rec.check(RunHooks, "on_tool_start", "context", "agent", "tool")
            watch = _watcher(RunHooks, rec)

            def prepare(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                agents, built[:] = list(built), []
                for agent in agents:
                    _declare(agent, rec)
                kwargs["hooks"] = watch(kwargs.get("hooks"))
                session = kwargs.get("session")
                if session is not None:  # one that only follows the protocol has no base to hook
                    for cls in type(session).__mro__:
                        _hook_session(cls)

            for method in ("run", "run_streamed"):  # run_sync goes through run
                setattr(mod.AgentRunner, method, _before(getattr(mod.AgentRunner, method), prepare, rec))

        return {"agents.tool": tools, "agents.agent": agents, "agents.memory.session": sessions,
                "agents.run": runner}


def _in_agent(func: Callable[..., Any], rec: Recorder, step: str) -> Callable[..., Any]:
    """``func`` as a step of whichever agent is calling it."""
    rec.wrapped.setdefault(step, "")

    if inspect.iscoroutinefunction(func):
        @functools.wraps(func)
        async def arun(*args: Any, **kwargs: Any) -> Any:
            gid = rec.wrapped[step]
            return await (rec.around(gid, step, func, *args, **kwargs) if gid else func(*args, **kwargs))
        return arun

    @functools.wraps(func)
    def run(*args: Any, **kwargs: Any) -> Any:
        gid = rec.wrapped[step]
        return rec.around(gid, step, func, *args, **kwargs) if gid else func(*args, **kwargs)
    return run


def _before(original: Callable[..., Any], prepare: Callable[..., None], rec: Recorder) -> Callable[..., Any]:
    def ready(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        try:
            prepare(args, kwargs)
        except Exception as exc:  # the app still runs
            rec.problem(f"couldn't watch a run: {exc!r}")

    if inspect.iscoroutinefunction(original):
        @functools.wraps(original)
        async def arun(*args: Any, **kwargs: Any) -> Any:
            ready(args, kwargs)
            return await original(*args, **kwargs)
        return arun

    @functools.wraps(original)
    def run(*args: Any, **kwargs: Any) -> Any:
        ready(args, kwargs)
        return original(*args, **kwargs)
    return run


def _declare(agent: Any, rec: Recorder) -> str:
    tools = [t.name for t in agent.tools if hasattr(t, "on_invoke_tool")]
    others = [getattr(h, "agent_name", None) or getattr(h, "name", "?") for h in agent.handoffs]
    links = [(agent.name, x, True) for x in [*tools, *others]]
    return rec.declare(agent.name, [agent.name, *tools], links, tools=tools, grows=True)


def _watcher(base: Any, rec: Recorder) -> Callable[[Any], Any]:
    """A function that adds visit reporting to the app's run hooks (or to none)."""

    class Watch(base):  # type: ignore[misc,valid-type]
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        async def on_agent_start(self, context: Any, agent: Any) -> None:
            rec.visit(_declare(agent, rec), agent.name)
            if self.inner is not None:
                await self.inner.on_agent_start(context, agent)

        async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
            if hasattr(tool, "on_invoke_tool") and tool.name in [t.name for t in agent.tools]:
                gid = _declare(agent, rec)
                if tool.name in rec.wrapped:
                    rec.wrapped[tool.name] = gid  # the function reports the visit; it can't see the agent
                else:
                    rec.visit(gid, tool.name)
            if self.inner is not None:
                await self.inner.on_tool_start(context, agent, tool)

    def forward(name: str) -> Callable[..., Any]:
        async def method(self: Any, *args: Any, **kwargs: Any) -> None:
            if self.inner is not None:
                await getattr(self.inner, name)(*args, **kwargs)
        return method

    for name in dir(base):  # every other callback, including ones added in later versions
        if name.startswith("on_") and name not in vars(Watch):
            setattr(Watch, name, forward(name))

    def watch(hooks: Any) -> Any:
        if isinstance(hooks, Watch) or (hooks is not None and not isinstance(hooks, _origin(base))):
            return hooks  # already watched, or something the SDK will reject itself
        return Watch(hooks)
    return watch


def _origin(generic: Any) -> type:
    return getattr(generic, "__origin__", generic)
