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
    return pytest.mark.skipif(importlib.util.find_spec(module) is None, reason=f"{module} not installed")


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
