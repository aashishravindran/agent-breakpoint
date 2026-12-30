"""Every framework adapter against a tiny app that never mentions agent-breakpoint. Each test is
skipped when its framework isn't installed; CI runs them on a fixed and on the latest version."""

import importlib.util

import pytest

from agent_breakpoint.agentgraph import build_agent_graph, coverage
from agent_breakpoint.controller import FaultSpec, Plan
from agent_breakpoint.trace import read_trace
from tests.conftest import ROOT
from tests.test_agentgraph import counts, in_child


def needs(module: str):
    try:
        found = importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # the package it would be in is missing too
        found = False
    return pytest.mark.skipif(not found, reason=f"{module} not installed")


def run_app(code: str, tmp_path, *faults: FaultSpec, frameworks="auto") -> str:
    from agent_breakpoint.controller import ENV_PLAN

    return in_child(f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
                    f"from agent_breakpoint.frameworks import attach; attach({frameworks!r})\n{code}",
                    tmp_path, **{ENV_PLAN: Plan(faults=list(faults)).to_env()})


def visits(tmp_path) -> dict[str, int]:
    g = build_agent_graph(read_trace(tmp_path))
    assert not g.problems
    return {g.label(s): s.visits for s in g.steps}


# --- OpenAI Agents SDK ----------------------------------------------------------------------------

DESK = "from tests.apps.openai_desk import *\nprint(answer('hi', DATA))\n"


@needs("agents")
def test_openai_agents_map(tmp_path):
    out = run_app(DESK.replace("DATA", repr(str(tmp_path))), tmp_path)
    assert out == "saw 1 questions"
    assert visits(tmp_path) == {
        "desk": 1, "ask_researcher": 1, "desk.cancel": 0, "billing": 1, "billing.cancel": 0,
        "legal": 0, "researcher": 1, "lookup": 1}
    g = build_agent_graph(read_trace(tmp_path))
    c = coverage(g, g, ["a"], ["a"], 1.0, "warn")
    assert sorted(c["never_reached"]) == ["billing.cancel", "desk.cancel", "legal"] and c["tools"] == 0
    assert ["desk", "billing", True] in next(x for x in g.graphs if x.name == "desk").links


@needs("agents")
def test_openai_agents_keeps_the_apps_own_hooks(tmp_path):
    out = run_app(f"""
from tests.apps.openai_desk import *
from agents import RunHooks
seen = []
class Mine(RunHooks):
    async def on_agent_start(self, context, agent): seen.append(agent.name)
    async def on_handoff(self, context, from_agent, to_agent): seen.append("->" + to_agent.name)
    async def on_tool_end(self, context, agent, tool, result): seen.append(tool.name)
answer("hi", {str(tmp_path)!r}, hooks=Mine())
print(seen)
""", tmp_path)
    assert out == "['desk', 'ask_researcher', '->billing', 'billing']"


@needs("agents")
def test_openai_agents_session_faults(tmp_path):
    twice = (DESK + "print(asyncio.run(aanswer('again', DATA)))").replace("DATA", repr(str(tmp_path)))
    assert run_app(twice, tmp_path) == "saw 1 questions\nsaw 2 questions"
    state = counts(tmp_path)
    assert state["state:session.read"] >= 2 and state["state:session.write"] >= 2
    stale = tmp_path / "stale"
    stale.mkdir()
    out = run_app(twice.replace(str(tmp_path), str(stale)), stale,
                  FaultSpec("state:session.read", "state.stale_read", at_call=state["state:session.read"]))
    assert out == "saw 1 questions\nsaw 1 questions"


@needs("agents")
def test_openai_agents_off(tmp_path):
    assert run_app(DESK.replace("DATA", repr(str(tmp_path))), tmp_path, frameworks="off") == "saw 1 questions"
    assert read_trace(tmp_path) == []


# --- Strands --------------------------------------------------------------------------------------


@needs("strands")
def test_strands_map(tmp_path):
    code = "from tests.apps.strands_desk import *\nprint(answer('hi', DATA))"
    out = run_app(code.replace("DATA", repr(str(tmp_path / "s"))), tmp_path)
    assert out == "saw 1 questions"
    assert visits(tmp_path) == {"desk": 1, "lookup": 1, "cancel": 0}


@needs("strands")
def test_strands_graph_map(tmp_path):
    out = run_app("from tests.apps.strands_desk import *\nprint(triage('hi'))", tmp_path)
    assert "COMPLETED" in out
    g = build_agent_graph(read_trace(tmp_path))
    graph = next(x for x in g.graphs if len(x.links) == 2)
    assert {s.name: s.visits for s in g.steps if s.graph == graph.id} == {"intake": 1, "refund": 1, "legal": 0}
    assert sorted(graph.links) == [["intake", "legal", True], ["intake", "refund", False]]
    # the node and the agent in it have the same name; only the node's is qualified
    assert {f"{graph.name}.legal", "legal"} <= {g.label(s) for s in g.steps}


@needs("strands")
def test_strands_session_faults(tmp_path):
    def two(folder, *faults):
        folder.mkdir()
        s = str(folder / "s")
        return run_app(f"from tests.apps.strands_desk import *\nprint(answer('hi', {s!r}))\n"
                       f"print(answer('again', {s!r}))", folder, *faults)

    assert two(tmp_path / "plain") == "saw 1 questions\nsaw 2 questions"
    state = counts(tmp_path / "plain")
    assert state["state:session.write"] == 8 and state["state:session.read"] >= 1
    for fault in ("state.stale_read", "state.lost_write"):
        op = "read" if fault == "state.stale_read" else "write"
        out = two(tmp_path / fault, FaultSpec(f"state:session.{op}", fault, at_call=1))
        assert out == "saw 1 questions\nsaw 1 questions", fault


# --- Pydantic AI ----------------------------------------------------------------------------------


@needs("pydantic_ai")
def test_pydantic_ai_map(tmp_path):
    out = run_app("from tests.apps.pydantic_desk import *\nprint(answer('hi'), '|', desk.name)", tmp_path)
    assert "42" in out and out.endswith("| desk")
    assert visits(tmp_path) == {"desk": 1, "ask_researcher": 1, "cancel": 0, "researcher": 1, "lookup": 1,
                                "legal": 0}


@needs("pydantic_ai")
def test_pydantic_ai_iter_still_works(tmp_path):
    out = run_app("""
import asyncio
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
async def main():
    local = Agent(TestModel())
    async with local.iter("hi") as run:
        nodes = [type(n).__name__ async for n in run]
    print(nodes[-1], run.result.output, local.name)
asyncio.run(main())
""", tmp_path)
    assert out == "End success (no tool calls) local"
    assert visits(tmp_path) == {"local": 1}


def test_pydantic_ai_before_1_warns(tmp_path):
    pkg = tmp_path / "pydantic_ai"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "agent.py").write_text("class Agent: pass\n")
    in_child(f"""
import sys; sys.path.insert(0, {str(tmp_path)!r})
from agent_breakpoint.frameworks import attach; attach()
import pydantic_ai.agent
""", tmp_path)
    problems = build_agent_graph(read_trace(tmp_path)).problems
    assert len(problems) == 1 and "before 1.0" in problems[0]


# --- Claude Agent SDK -----------------------------------------------------------------------------


@needs("claude_agent_sdk")
def test_claude_agent_sdk_map(tmp_path):
    assert run_app("from tests.apps.claude_desk import *\nprint(answer('hi'))", tmp_path) == "42"
    assert visits(tmp_path) == {"researcher": 1, "legal": 0, "lookup": 1, "cancel": 0, "Read": 1}


@needs("claude_agent_sdk")
def test_claude_agent_sdk_session_store_faults(tmp_path):
    if importlib.util.find_spec("claude_agent_sdk._internal.session_store") is None:
        pytest.skip("this version has no session stores")
    code = """
from tests.apps.claude_desk import *
from claude_agent_sdk import InMemorySessionStore
store = InMemorySessionStore()
key = {"project_key": "p", "session_id": "s"}
async def main():
    async for _ in query(prompt="hi", options=options(session_store=store), transport=Wire()): pass
    for turn in "ab":
        await store.append(key, [{"type": "user", "uuid": turn}, {"type": "assistant", "uuid": turn * 2}])
    print([e["uuid"] for e in await store.load(key)])
asyncio.run(main())
"""
    assert run_app(code, tmp_path) == "['a', 'aa', 'b', 'bb']"
    assert counts(tmp_path) == {"state:session.write": 2, "state:session.read": 1}
    stale = tmp_path / "stale"
    stale.mkdir()
    assert run_app(code, stale, FaultSpec("state:session.read", "state.stale_read", at_call=1)) == "['a', 'aa']"


# --- OpenTelemetry --------------------------------------------------------------------------------


@needs("opentelemetry.sdk")
def test_opentelemetry_spans_give_an_observed_map(tmp_path):
    run_app("""
from opentelemetry.sdk.trace import TracerProvider
t = TracerProvider().get_tracer("some-framework")
agent = {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "helper"}
tool = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "find"}
with t.start_as_current_span("a", attributes=agent):
    with t.start_as_current_span("t", attributes=tool): pass
    with t.start_as_current_span("other"): pass
""", tmp_path)
    assert visits(tmp_path) == {"helper": 1, "find": 1}
    g = build_agent_graph(read_trace(tmp_path))
    c = coverage(g, g, ["a"], ["a"], 1.0, "fail")
    assert c["agents_seen"] == ["helper"] and c["share"] is None and not c["failed"]
