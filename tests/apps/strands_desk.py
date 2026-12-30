"""A tiny Strands app for the adapter tests, with a scripted model."""

import asyncio

from strands import Agent, tool
from strands.models.model import Model
from strands.multiagent import GraphBuilder
from strands.session.file_session_manager import FileSessionManager


class Script(Model):
    def __init__(self, *tools):
        self.todo = list(tools)

    def update_config(self, **kwargs): ...

    def get_config(self):
        return {}

    async def structured_output(self, *args, **kwargs):
        yield {}

    async def stream(self, messages, *args, **kwargs):
        yield {"messageStart": {"role": "assistant"}}
        if self.todo:
            name = self.todo.pop(0)
            yield {"contentBlockStart": {"start": {"toolUse": {"name": name, "toolUseId": name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"q": "x"}'}}}}
            reason = "tool_use"
        else:
            asked = sum(1 for m in messages if m["role"] == "user" and "text" in m["content"][0])
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": f"saw {asked} questions"}}}
            reason = "end_turn"
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": reason}}


@tool
def lookup(q: str) -> str:
    """Look something up."""
    return "42"


@tool
def cancel(q: str) -> str:
    """Cancel it."""
    return "ok"


def agent(name, *script, tools=(), **kwargs):
    return Agent(name=name, model=Script(*script), tools=list(tools), callback_handler=None, **kwargs)


def answer(prompt, data):
    manager = FileSessionManager(session_id="s", storage_dir=str(data))
    return str(agent("desk", "lookup", tools=[lookup, cancel], session_manager=manager)(prompt)).strip()


def triage(prompt):
    g = GraphBuilder()
    for name in ("intake", "refund", "legal"):
        g.add_node(agent(name), name)
    g.add_edge("intake", "refund")
    g.add_edge("intake", "legal", condition=lambda state: False)
    g.set_entry_point("intake")
    return str(asyncio.run(g.build().invoke_async(prompt)).status)
