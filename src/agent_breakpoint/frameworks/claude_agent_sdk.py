"""Claude Agent SDK adapter.

The agent loop runs inside the Claude Code process, so the steps are what the app gives it: the
subagents and in-process tools in ``ClaudeAgentOptions``. Built-in tools (Bash, Read, ...) and
built-in subagents are "observed" when they are used. External MCP servers are left to the MCP proxy.
State is tapped on ``session_store``, if the app sets one.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from types import ModuleType
from typing import Any

from agent_breakpoint.frameworks.recorder import Recorder
from agent_breakpoint.taps.hooked import hook_class

GRAPH = "Claude agent"
DELEGATE = ("Agent", "Task")  # the tool that starts a subagent: its new and its old name


class _TappedStore:
    def __init__(self, inner: Any, ctl: Any) -> None:
        self.inner, self.ctl = inner, ctl

    async def load(self, *args: Any, **kwargs: Any) -> Any:
        from agent_breakpoint.taps.common import OpScope
        from agent_breakpoint.taps.history import fault_read

        with OpScope(self.ctl, "session", "read", tags=("versioned",)) as s:
            saved = await self.inner.load(*args, **kwargs)
            return None if saved is None else fault_read(s, list(saved), lambda e: e.get("type"))

    async def append(self, key: Any, entries: Any, *args: Any, **kwargs: Any) -> None:
        from agent_breakpoint.taps.common import OpScope
        from agent_breakpoint.taps.history import fault_write

        with OpScope(self.ctl, "session", "write") as s:
            kept = fault_write(s, list(entries))
            if kept:
                await self.inner.append(key, kept, *args, **kwargs)


class ClaudeAgentSDKAdapter:
    name = "Claude Agent SDK"
    distribution = "claude-agent-sdk"

    def hooks(self, rec: Recorder) -> dict[str, Callable[[ModuleType], None]]:
        servers: dict[int, tuple[Any, list[str]]] = {}  # in-process MCP servers and their tools
        subagents: set[str] = set()

        def declare(steps: list[str], tools: list[str]) -> str:
            return rec.declare(GRAPH, steps, [], tools=tools, grows=True)

        def starting(options: Any) -> None:
            try:
                agents = list(getattr(options, "agents", None) or {})
                subagents.update(agents)
                given = getattr(options, "mcp_servers", None)
                own, seen_as = [], []  # the model sees a tool as mcp__<server>__<tool>
                for server, config in (given.items() if isinstance(given, dict) else ()):
                    if isinstance(config, dict) and config.get("type") == "sdk":
                        tools = servers.get(id(config.get("instance")), (None, []))[1]
                        own += tools
                        seen_as += [f"mcp__{server}__{t}" for t in tools]
                if agents or own:
                    declare([*agents, *own], [*own, *seen_as])
                store = getattr(options, "session_store", None)
                for cls in type(store).__mro__ if store is not None else ():
                    hook_class(cls, ("load", "append"), _TappedStore)
            except Exception as exc:
                rec.problem(f"couldn't read the agent's options: {exc!r}")

        def package(mod: ModuleType) -> None:
            rec.check(mod.SdkMcpTool, "__init__", "name", "handler")
            rec.check(mod, "create_sdk_mcp_server", "name", "version", "tools")
            init, create = mod.SdkMcpTool.__init__, mod.create_sdk_mcp_server

            @functools.wraps(init)
            def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
                init(self, *args, **kwargs)
                handler, step = self.handler, self.name

                @functools.wraps(handler)
                async def visited(*a: Any, **k: Any) -> Any:
                    return await rec.around(declare([step], [step]), step, handler, *a, **k)

                self.handler = visited

            @functools.wraps(create)
            def create_sdk_mcp_server(*args: Any, **kwargs: Any) -> Any:
                config = create(*args, **kwargs)
                tools = kwargs.get("tools") or (args[2] if len(args) > 2 else None) or []
                servers[id(config["instance"])] = (config["instance"], [t.name for t in tools])
                return config

            mod.SdkMcpTool.__init__ = __init__
            mod.create_sdk_mcp_server = create_sdk_mcp_server

        def one_shot(mod: ModuleType) -> None:
            rec.check(mod.InternalClient, "process_query", "options")
            process = mod.InternalClient.process_query

            @functools.wraps(process)
            def process_query(self: Any, *args: Any, **kwargs: Any) -> Any:
                starting(kwargs.get("options") or (args[1] if len(args) > 1 else None))
                return process(self, *args, **kwargs)

            mod.InternalClient.process_query = process_query

        def session(mod: ModuleType) -> None:
            rec.check(mod.ClaudeSDKClient, "connect")
            connect = mod.ClaudeSDKClient.connect

            @functools.wraps(connect)
            async def connecting(self: Any, *args: Any, **kwargs: Any) -> Any:
                starting(self.options)
                return await connect(self, *args, **kwargs)

            mod.ClaudeSDKClient.connect = connecting

        def messages(mod: ModuleType) -> None:
            rec.check(mod, "parse_message", "data")
            parse = mod.parse_message

            @functools.wraps(parse)
            def parse_message(data: Any) -> Any:
                message = parse(data)
                if type(message).__name__ == "AssistantMessage":
                    for block in message.content:
                        if type(block).__name__ == "ToolUseBlock":
                            used(block.name, block.input or {})
                return message

            def used(tool: str, given: dict[str, Any]) -> None:
                who = given.get("subagent_type") if tool in DELEGATE else None
                if who in subagents:
                    rec.visit(declare([who], []), who, stoppable=False)  # already started elsewhere
                elif who:
                    rec.observed("agents", str(who))
                else:
                    rec.observed("tools", tool)

            mod.parse_message = parse_message

        return {"claude_agent_sdk": package, "claude_agent_sdk._internal.client": one_shot,
                "claude_agent_sdk.client": session, "claude_agent_sdk._internal.message_parser": messages}
