"""A tiny Pydantic AI app for the adapter tests. ``researcher`` and ``legal`` have no explicit name."""

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset

researcher = Agent(TestModel())
legal = Agent(TestModel())


@researcher.tool_plain
def lookup(q: str) -> str:
    return "42"


async def ask_researcher(q: str) -> str:
    return (await researcher.run(q)).output


def cancel(q: str) -> str:
    return "ok"


desk = Agent(TestModel(call_tools=["ask_researcher"]), name="desk", tools=[ask_researcher],
             toolsets=[FunctionToolset([cancel]).prefixed("order")])


def answer(prompt):
    return desk.run_sync(prompt).output
