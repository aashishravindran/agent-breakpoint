"""A tiny OpenAI Agents SDK app for the adapter tests. It never mentions agent-breakpoint, and its
model is scripted: call the listed tools in order, then answer with the size of the input."""

import asyncio

from agents import Agent, ModelResponse, Runner, SQLiteSession, Usage, function_tool, set_tracing_disabled
from agents.models.interface import Model
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

set_tracing_disabled(True)


class Script(Model):
    def __init__(self, *tools):
        self.todo = list(tools)

    async def get_response(self, system_instructions, input, *args, **kwargs):
        if self.todo:
            name, arguments = self.todo.pop(0)
            out = ResponseFunctionToolCall(type="function_call", call_id=f"c{len(self.todo)}", name=name,
                                           arguments=arguments)
        else:
            seen = [i for i in input if isinstance(i, dict)] if isinstance(input, list) else [input]
            users = sum(1 for i in seen if i == input or i.get("role") == "user")
            text = ResponseOutputText(type="output_text", text=f"saw {users} questions", annotations=[])
            out = ResponseOutputMessage(id="m", type="message", role="assistant", status="completed",
                                        content=[text])
        return ModelResponse(output=[out], usage=Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


@function_tool
def lookup(q: str) -> str:
    """Look something up."""
    return "42"


@function_tool
def cancel(q: str) -> str:
    """Cancel it."""
    return "ok"


def build():
    hidden = Agent(name="researcher", model=Script(("lookup", '{"q": "x"}')), tools=[lookup])

    @function_tool
    async def ask_researcher(q: str) -> str:  # a custom wrapper: nothing links it to the agent
        """Ask the researcher."""
        return str((await Runner.run(hidden, q)).final_output)

    billing = Agent(name="billing", model=Script(), tools=[cancel])
    unused = Agent(name="legal", model=Script())
    return Agent(name="desk", handoffs=[billing, unused], tools=[ask_researcher, cancel],
                 model=Script(("ask_researcher", '{"q": "x"}'), ("transfer_to_billing", "{}")))


def answer(prompt, data, hooks=None):
    session = SQLiteSession("s", f"{data}/s.db")
    return Runner.run_sync(build(), prompt, session=session, hooks=hooks).final_output


async def aanswer(prompt, data):
    return (await Runner.run(build(), prompt, session=SQLiteSession("s", f"{data}/s.db"))).final_output


if __name__ == "__main__":
    print(asyncio.run(aanswer("hi", ".")))
