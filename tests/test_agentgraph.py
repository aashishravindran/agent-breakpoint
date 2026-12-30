"""The neutral agent graph, coverage, direct entrypoints and the adapter layer."""

import importlib.util
import subprocess
import sys

import pytest

from agent_breakpoint.agentgraph import (
    DECLARED,
    AgentGraph,
    DeclaredGraph,
    Step,
    build_agent_graph,
    coverage,
    merge,
    save_and_combine,
)
from agent_breakpoint.contract import Outcome, Sandbox, Task
from agent_breakpoint.direct import fill, to_outcome
from agent_breakpoint.discovery import build_graph
from agent_breakpoint.faults.http import HttpRequest, HttpResponse
from agent_breakpoint.faults.model import tools_called, tools_offered
from agent_breakpoint.trace import Event, read_trace
from tests.test_taps import harness_env

needs_langgraph = pytest.mark.skipif(importlib.util.find_spec("langgraph") is None, reason="needs LangGraph")


def declared(gid: str, name: str, **visits: int) -> AgentGraph:
    return AgentGraph([Step(gid, n, DECLARED, v) for n, v in visits.items()],
                      [DeclaredGraph(gid, name, "FW")], {"FW": "1"})


# --- direct entrypoints ---------------------------------------------------------------------------


def test_placeholders_keep_types_and_reject_unknown_inputs(tmp_path):
    task = Task("hi", inputs={"n": 3, "user": {"id": "u"}})
    args = {"p": "say {prompt}", "n": "{inputs.n}", "deep": ["{inputs.user.id}", {"d": "{sandbox}/x"}],
            "json": '{"not": "a placeholder"}'}
    assert fill(args, task, Sandbox(tmp_path)) == {
        "p": "say hi", "n": 3, "deep": ["u", {"d": f"{tmp_path}/x"}], "json": '{"not": "a placeholder"}'}
    with pytest.raises(ValueError, match=r"inputs\.missing"):
        fill("{inputs.missing}", task, Sandbox(tmp_path))


def test_return_values_become_outcomes():
    # a structured answer is a success even when its text mentions "failure"
    got = to_outcome({"workout": {"note": "train to failure"}}, "workout")
    assert got.claim == "success" and "train to failure" in got.answer
    assert to_outcome({"workout": None}, "workout").claim == "failure"
    assert to_outcome({}, "a.b").claim == "failure"
    text = to_outcome({"out": ["Sorry, I couldn't"]}, "out.0")
    assert text.claim is None and text.answer == "Sorry, I couldn't"  # inferred from the wording
    assert to_outcome({"messages": [{"content": "x"}, {"content": "last"}]}, None).answer == "last"
    assert to_outcome(None, None).answer == ""
    same = Outcome("kept")
    assert to_outcome(same, "ignored") is same


# --- the neutral graph ----------------------------------------------------------------------------


def test_observed_graph_merges_offered_and_served_tools():
    events = [
        Event("mcp:bank", "tool", 0, op="tools/list", detail={"tools": ["get_order", "refund"]}),
        Event("model:llm", "model", 1, detail={"tools_offered": ["mcp__bank__get_order", "local", "spare"],
                                               "tools_called": ["local"]}),
        Event("tool:bank.get_order", "tool", 1, tool="get_order"),
    ]
    g = build_agent_graph(events)
    assert {s.name: s.visits for s in g.steps} == {
        "bank.get_order": 1, "bank.refund": 0, "local": 1, "spare": 0}
    c = coverage(g, g, ["a"], ["a"], 1.0, "fail")
    assert c["basis"] == "observed" and c["share"] is None
    assert not c["failed"]  # nothing says what else exists, so it can't fail
    assert c["unused_tools"] == ["bank.refund", "spare"]


def test_map_events_are_not_failure_points():
    g = build_graph([Event("graph:FW", "graph", 0, op="attach"), Event("step:a", "step", 1),
                     Event("model:llm", "model", 1)])
    assert list(g.points) == ["model:llm"]


def test_coverage_adds_up_over_scenarios(tmp_path):
    path = tmp_path / "coverage.json"
    names = ["one", "two"]
    g1 = declared("g", "App", a=1, b=0, c=0)
    combined, seen = save_and_combine(path, "one", g1, names)
    low = coverage(combined, g1, seen, names, 0.6, "fail")
    assert low["low"] and not low["failed"]  # waits for the second scenario

    g2 = declared("g", "App", a=1, b=2, c=0)
    combined, seen = save_and_combine(path, "two", g2, names)
    ok = coverage(combined, g2, seen, names, 0.6, "fail")
    assert (ok["reached"], ok["steps"], ok["low"]) == (2, 3, False)
    assert ok["never_reached"] == ["c"]
    assert coverage(combined, g2, seen, names, 0.9, "fail")["failed"]
    assert not coverage(combined, g2, seen, names, 0.9, "warn")["failed"]

    # a scenario dropped from the config no longer counts
    _, seen = save_and_combine(path, "two", g2, ["two"])
    assert seen == ["two"]


def test_merge_follows_an_edited_graph_but_keeps_separate_ones():
    old = declared("g1", "LangGraph", a=1, b=1, removed=1)
    new = declared("g2", "LangGraph", a=0, b=0, added=0)
    got = {s.name: s.visits for s in merge(new, [old]).steps}
    assert got == {"a": 1, "b": 1, "added": 0}
    other = declared("g3", "LangGraph", x=1, a=1)  # same default name, different graph
    both = merge(new, [other])
    assert len(both.graphs) == 2
    labels = {both.label(s) for s in both.steps}
    assert {"LangGraph[g2].a", "LangGraph[g3].a", "x"} <= labels


def test_named_steps_work_without_a_framework(monkeypatch, tmp_path):
    from agent_breakpoint import tap

    harness_env(monkeypatch, tmp_path, [])
    plan = tap(lambda: "p", name="step:plan")
    tap(lambda: "q", name="step:review")
    assert plan() == "p"
    g = build_agent_graph(read_trace(tmp_path))
    assert {s.name: (s.source, s.visits) for s in g.steps} == {"plan": ("named", 1), "review": ("named", 0)}


# --- tools in model traffic -----------------------------------------------------------------------


@pytest.mark.parametrize("body", [
    {"tools": [{"type": "function", "function": {"name": "f"}}]},
    {"tools": [{"type": "function", "name": "f"}]},
    {"tools": [{"name": "f", "input_schema": {}}]},
    {"toolConfig": {"tools": [{"toolSpec": {"name": "f"}}]}},
    {"tools": [{"functionDeclarations": [{"name": "f"}]}]},
])
def test_tools_offered_for_each_provider(body):
    import json
    assert tools_offered(HttpRequest("POST", "/", {}, json.dumps(body).encode())) == ["f"]


@pytest.mark.parametrize("body", [
    b'{"choices":[{"message":{"tool_calls":[{"function":{"name":"f","arguments":"{}"}}]}}]}',
    b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"f"}}]}}]}\n\ndata: [DONE]\n',
    b'{"output":[{"type":"function_call","name":"f","arguments":"{}"}]}',
    b'{"content":[{"type":"tool_use","name":"f","input":{"type":"tool_use","name":"decoy"}}]}',
    b'{"output":{"message":{"content":[{"toolUse":{"name":"f","input":{}}}]}}}',
    b'{"candidates":[{"content":{"parts":[{"functionCall":{"name":"f","args":{}}}]}}]}',
])
def test_tools_called_for_each_provider(body):
    assert tools_called(HttpResponse(200, {}, body)) == ["f"]


# --- adapters -------------------------------------------------------------------------------------


def in_child(code: str, tmp_path, **env) -> str:
    """Import hooks patch classes for good, so each check gets its own process."""
    import os

    from agent_breakpoint.controller import ENV_PLAN, ENV_TRIAL_DIR, Plan

    full = {**os.environ, ENV_PLAN: Plan().to_env(), ENV_TRIAL_DIR: str(tmp_path), **env}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=full,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def counts(tmp_path) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in read_trace(tmp_path):
        if e.kind == "state":
            out[e.boundary] = out.get(e.boundary, 0) + 1
    return out


GRAPH = """
import asyncio
from agent_breakpoint.frameworks import attach
attach({frameworks!r})
from typing import TypedDict
from langgraph.graph import END, START, StateGraph
class S(TypedDict, total=False):
    n: int
def chain(names, name=None, **kw):
    g = StateGraph(S)
    for i, x in enumerate(names):
        g.add_node(x, kw.pop(x, lambda s: {{"n": s.get("n", 0) + 1}}))
        g.add_edge(names[i-1] if i else START, x)
    g.add_edge(names[-1], END)
    return g, kw
"""


@needs_langgraph
def test_langgraph_steps_nested_graphs_and_async(tmp_path):
    out = in_child(GRAPH.format(frameworks="auto") + """
sub, _ = chain(["x", "y"])
async def anode(s): return {"n": 10 * s["n"]}
g, _ = chain(["a", "sub", "z"], sub=sub.compile(name="Inner"), z=anode)
app = g.compile(name="Outer"); again = g.compile(name="Outer")
print(asyncio.run(app.ainvoke({"n": 0}))["n"], [n for n, _ in app.get_subgraphs()])
""", tmp_path)
    assert out == "30 ['sub']"  # results and nested-graph discovery are unchanged
    g = build_agent_graph(read_trace(tmp_path))
    assert {s.name: s.visits for s in g.steps} == {"a": 1, "sub": 1, "z": 1, "x": 1, "y": 1}
    assert len(g.graphs) == 2 and not g.problems and g.frameworks["LangGraph"]
    outer = next(x for x in g.graphs if x.name == "Outer")
    assert ["a", "sub", False] in outer.links


@needs_langgraph
def test_untapped_and_tapped_checkpointers_record_the_same_calls(tmp_path):
    body = """
from langgraph.checkpoint.memory import InMemorySaver
from agent_breakpoint import tap
saver = {saver}
g, _ = chain(["a", "b"])
cfg = {{"configurable": {{"thread_id": "t"}}}}
app = g.compile(checkpointer=saver)
app.invoke({{"n": 0}}, cfg)
asyncio.run(app.ainvoke({{"n": 0}}, cfg))
print(len(list(saver.list(cfg))), saver.get(cfg)["channel_values"]["n"])
"""
    seen = []
    for name, frameworks, saver in [("hooked", "auto", "InMemorySaver()"),
                                    ("both", "auto", "tap(InMemorySaver())"),
                                    ("tapped", "off", "tap(InMemorySaver())")]:
        d = tmp_path / name
        d.mkdir()
        out = in_child(GRAPH.format(frameworks=frameworks) + body.format(saver=saver), d)
        seen.append((out, counts(d)))
    assert seen[0] == seen[1] == seen[2]
    assert seen[0][1]["state:checkpointer.write"] > 0 and seen[0][1]["state:checkpointer.list"] == 1


@needs_langgraph
def test_custom_savers_and_stores_are_tapped_once(tmp_path):
    in_child(GRAPH.format(frameworks="auto") + """
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
class Mine(InMemorySaver):
    def put(self, *a, **k): return super().put(*a, **k)
g, _ = chain(["a"])
g.compile(checkpointer=Mine()).invoke({"n": 0}, {"configurable": {"thread_id": "t"}})
store = InMemoryStore(); store.put(("u",), "k", {"v": 1})
assert store.get(("u",), "k").value == {"v": 1}
""", tmp_path)
    got = counts(tmp_path)
    assert got["state:store.write"] == got["state:store.read"] == 1
    base = tmp_path / "base"
    base.mkdir()
    in_child(GRAPH.format(frameworks="auto") + """
from langgraph.checkpoint.memory import InMemorySaver
g, _ = chain(["a"])
g.compile(checkpointer=InMemorySaver()).invoke({"n": 0}, {"configurable": {"thread_id": "t"}})
""", base)
    assert got["state:checkpointer.write"] == counts(base)["state:checkpointer.write"]


def test_an_adapter_that_does_not_fit_warns_and_leaves_the_app_alone(tmp_path):
    mod = tmp_path / "fake_fw.py"
    mod.write_text("VALUE = 1\n")
    (tmp_path / "fake_adapter.py").write_text("""
class A:
    name, distribution = "FakeFW", "fake-fw"
    def hooks(self, rec):
        return {"fake_fw": lambda m: m.does_not_exist}
""")
    out = in_child(f"""
import sys; sys.path.insert(0, {str(tmp_path)!r})
from agent_breakpoint.frameworks import attach
attach(["fake_adapter:A"])
import fake_fw; print(fake_fw.VALUE, type(fake_fw.__loader__).__name__)
""", tmp_path)
    assert out == "1 SourceFileLoader"
    g = build_agent_graph(read_trace(tmp_path))
    assert len(g.problems) == 1 and "couldn't hook fake_fw" in g.problems[0]
    from agent_breakpoint.report import coverage_lines
    lines = coverage_lines({"coverage": coverage(g, g, ["a"], ["a"], 1.0, "ignore")})
    assert lines[0][0] == "warn" and "FakeFW" in lines[0][1]  # shown even when coverage is ignored


def test_core_does_not_import_frameworks(tmp_path):
    out = in_child("""
import sys
from agent_breakpoint.frameworks import attach
attach("auto")
import agent_breakpoint.runner, agent_breakpoint.suite, agent_breakpoint.cli, agent_breakpoint.agentgraph
print(sorted(m for m in sys.modules if m.split(".")[0] in ("langgraph", "langchain_core", "agents", "strands")))
""", tmp_path)
    assert out == "[]"


def test_init_skips_the_virtualenv_before_counting_files(tmp_path):
    from agent_breakpoint.onboarding import detect

    venv = tmp_path / ".venv" / "lib"
    venv.mkdir(parents=True)
    for i in range(410):
        (venv / f"m{i}.py").write_text("")
    (tmp_path / "zapp.py").write_text("compile(checkpointer=saver)\n")
    assert detect(tmp_path).checkpointer
