"""A tiny Claude Agent SDK app for the adapter tests. ``Wire`` stands in for the Claude Code process:
it speaks the SDK's control protocol, calls one in-process tool and starts one subagent."""

import asyncio
import json

from claude_agent_sdk import (
    AgentDefinition,
    ClaudeAgentOptions,
    ResultMessage,
    Transport,
    create_sdk_mcp_server,
    query,
    tool,
)


@tool("lookup", "Look something up", {"q": str})
async def lookup(args):
    return {"content": [{"type": "text", "text": "42"}]}


@tool("cancel", "Cancel it", {"q": str})
async def cancel(args):
    return {"content": [{"type": "text", "text": "ok"}]}


class Wire(Transport):
    def __init__(self):
        self.out = asyncio.Queue()
        self.tool_result = None

    async def connect(self): ...
    async def close(self): ...
    async def end_input(self): ...

    def is_ready(self):
        return True

    async def write(self, data):
        msg = json.loads(data)
        if msg["type"] == "control_request":
            await self.out.put({"type": "control_response", "response": {
                "subtype": "success", "request_id": msg["request_id"], "response": {}}})
        elif msg["type"] == "user":
            await self.say("tool_use", id="1", name="Read", input={"file_path": "x"})
            await self.say("tool_use", id="2", name="Agent", input={"subagent_type": "researcher"})
            await self.say("tool_use", id="3", name="mcp__desk__lookup", input={"q": "x"})
            await self.mcp("initialize", id=1, params={
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "x", "version": "1"}})
        elif msg["type"] == "control_response":
            reply = msg["response"]
            if reply["request_id"] == "initialize":
                await self.mcp("notifications/initialized")
                await self.mcp("tools/call", id=2, params={"name": "lookup", "arguments": {"q": "x"}})
            elif reply["request_id"] == "tools/call":
                result = reply.get("response", {}).get("mcp_response", {}).get("result")
                text = result["content"][0]["text"] if result else json.dumps(reply)
                await self.out.put({"type": "result", "subtype": "success", "result": text, "num_turns": 1,
                                    "is_error": False, "duration_ms": 1, "duration_api_ms": 1,
                                    "session_id": "s"})
                await self.out.put(None)

    async def mcp(self, method, **rest):
        await self.out.put({"type": "control_request", "request_id": method, "request": {
            "subtype": "mcp_message", "server_name": "desk",
            "message": {"jsonrpc": "2.0", "method": method, **rest}}})

    async def say(self, kind, **block):
        await self.out.put({"type": "assistant", "parent_tool_use_id": None, "session_id": "s", "message": {
            "role": "assistant", "model": "x", "content": [{"type": kind, **block}]}})

    async def read_messages(self):
        while (msg := await self.out.get()) is not None:
            yield msg


def options(**extra):
    server = create_sdk_mcp_server("desk", tools=[lookup, cancel])
    return ClaudeAgentOptions(
        mcp_servers={"desk": server}, **extra,
        agents={n: AgentDefinition(description=n, prompt=n) for n in ("researcher", "legal")})


async def ask(prompt):
    async def prompts():
        yield {"type": "user", "message": {"role": "user", "content": prompt}}

    async for m in query(prompt=prompts(), options=options(), transport=Wire()):
        if isinstance(m, ResultMessage):
            return m.result


def answer(prompt):
    return asyncio.run(ask(prompt))
