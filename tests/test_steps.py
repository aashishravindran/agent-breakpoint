"""Faults at the agent's own steps, ``expect: {visits: ...}``, and scenario drafts."""

import importlib.util
import os
import subprocess
import sys

import pytest
import yaml

from agent_breakpoint.agentgraph import build_agent_graph, check_visits
from agent_breakpoint.config import Tier, load_config
from agent_breakpoint.controller import ENV_PLAN, ENV_RESTART, ENV_TRIAL_DIR, FaultSpec, Plan
from agent_breakpoint.discovery import build_graph
from agent_breakpoint.faults import registry
from agent_breakpoint.planner import plan_single
from agent_breakpoint.trace import read_trace
from tests.conftest import ROOT, _copy_example

NAMED = """
import asyncio
from agent_breakpoint import tap
ran = []
def plan(x): ran.append(x); return x
async def aplan(x): ran.append(x); return x
async def agen(x):
    ran.append(x); yield x
plan, aplan, agen = (tap(f, name="step:" + n) for f, n in ((plan, "plan"), (aplan, "aplan"), (agen, "agen")))
async def drain(x): return [i async for i in agen(x)][-1]
CALLS = {"plan": lambda: plan(1), "aplan": lambda: asyncio.run(aplan(1)), "agen": lambda: asyncio.run(drain(1))}
"""
# framework -> how to start its test app, a step whose whole call we hold, a step we can only stop
APPS = {
    "langgraph": ("from examples.toy_coach.app import *\n"
                  "print(plan_session('u', DATA, injured=False)['plan'])", "train", None),
    "agents": ("from tests.apps.openai_desk import *\nprint(answer('hi', DATA))", "lookup", "billing"),
    "strands": ("from tests.apps.strands_desk import *\nprint(answer('hi', DATA))", "lookup", "desk"),
    "strands.multiagent": ("from tests.apps.strands_desk import *\nprint(triage('hi'))", "refund", None),
    "pydantic_ai": ("from tests.apps.pydantic_desk import *\nprint(answer('hi'))", "lookup", "researcher"),
    "claude_agent_sdk": ("from tests.apps.claude_desk import *\nprint(answer('hi'))", "lookup", None),
}


def child(code: str, trial, *faults: FaultSpec, restart: bool = False) -> subprocess.CompletedProcess:
    (trial / "data").mkdir(parents=True, exist_ok=True)
    env = {**os.environ, ENV_PLAN: Plan(faults=list(faults)).to_env(), ENV_TRIAL_DIR: str(trial)}
    if restart:
        env[ENV_RESTART] = "1"
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
            f"from agent_breakpoint.frameworks import attach; attach()\nDATA = {str(trial / 'data')!r}\n{code}")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)


def at(step: str, fault: str) -> FaultSpec:
    return FaultSpec(f"step:{step}", fault)


def runs(trial, step: str) -> list:
    return [e for e in read_trace(trial) if e.boundary == f"step:{step}"]


@pytest.mark.parametrize("name", ["plan", "aplan", "agen"])
def test_the_four_faults_on_a_named_step(name, tmp_path):
    call = NAMED + f"print(CALLS[{name!r}](), ran)"
    assert child(call, tmp_path / "ok").stdout == "1 [1]\n"
    failed = child(call, tmp_path / "e", at(name, "step.error"))
    assert "StepFailure" in failed.stderr and failed.returncode == 1
    assert child(call, tmp_path / "t", at(name, "step.runs_twice")).stdout == "1 [1, 1]\n"
    loud = NAMED.replace("ran.append(x)", "print('worked', flush=True)") + f"CALLS[{name!r}](); print('after')"
    before = child(loud, tmp_path / "b", at(name, "step.crash_before"))
    after = child(loud, tmp_path / "a", at(name, "step.crash_after"))
    assert (before.returncode, before.stdout) == (-9, "")
    assert (after.returncode, after.stdout) == (-9, "worked\n")
    assert child(loud, tmp_path / "r", at(name, "step.crash_after"), restart=True).stdout == "worked\nafter\n"


@pytest.mark.parametrize("framework", APPS)
def test_step_faults_in_every_framework(framework, tmp_path):
    if importlib.util.find_spec(framework.split(".")[0]) is None:
        pytest.skip(f"{framework} not installed")
    code, held, stoppable = APPS[framework]
    plain = child(code, tmp_path / "ok")
    assert plain.returncode == 0, plain.stderr
    assert set(runs(tmp_path / "ok", held)[0].tags) == {"can_stop", "can_wrap"}

    twice = child(code, tmp_path / "twice", at(held, "step.runs_twice"))
    assert twice.stdout == plain.stdout, twice.stderr  # these tools are safe to repeat
    assert runs(tmp_path / "twice", held)[0].faults == ["step.runs_twice"]

    child(code, tmp_path / "error", at(held, "step.error"))  # the framework decides what an error does
    assert runs(tmp_path / "error", held)[0].faults == ["step.error"]
    assert child(code, tmp_path / "crash", at(held, "step.crash_after")).returncode == -9

    if stoppable:
        assert [e.tags for e in runs(tmp_path / "ok", stoppable)] == [["can_stop"]]
        stopped = child(code, tmp_path / "stop", at(stoppable, "step.error"))
        assert runs(tmp_path / "stop", stoppable)[0].faults == ["step.error"]
        assert stopped.stdout != plain.stdout


def test_cells_match_what_a_step_allows(tmp_path):
    child(NAMED + "plan(1)", tmp_path / "t")
    graph = build_graph(read_trace(tmp_path / "t"))
    assert list(graph.steps) == ["step:plan"] and not graph.points
    graph.steps["step:plan"].calls[0].tags = ["can_stop"]
    keys = [c.key for c in plan_single(graph, registry(), Tier(steps=True))]
    assert keys == ["step:plan|step.crash_before|1", "step:plan|step.error|1"]
    assert plan_single(graph, registry(), Tier()) == []  # off unless the tier or the caller asks


def test_a_draft_says_when_the_run_paused_before_the_step():
    from agent_breakpoint.agentgraph import DECLARED, AgentGraph, DeclaredGraph, Step
    from agent_breakpoint.drafts import _leads_here

    links = [["ask", "save", False], ["other", "save", False]]
    g = AgentGraph([Step("g", "ask", DECLARED, 1), Step("g", "other", DECLARED), Step("g", "save", DECLARED)],
                   [DeclaredGraph("g", "App", "FW", links)])
    assert _leads_here(g, g.steps[2]) == (
        "next after ask (reached, but the run stopped or paused before this step); "
        "next after other (not reached either)")


def test_expect_visits(tmp_path):
    child(NAMED + "plan(1)", tmp_path / "t")
    g = build_agent_graph(read_trace(tmp_path / "t"))
    ok, never, unknown = check_visits(g, ["pl*", "aplan", "nope"])
    assert ok["ok"] and not never["ok"] and "never visited; visited plan" in never["message"]
    assert "no such step" in unknown["message"] and "aplan" in unknown["message"]


@pytest.mark.skipif(importlib.util.find_spec("langgraph") is None, reason="needs LangGraph")
def test_steps_expectations_and_drafts_end_to_end(tmp_path, capsys):
    from agent_breakpoint.cli import main

    path = _copy_example("toy_coach", tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["scenarios"][0]["expect"] = {"visits": "rest"}
    raw["scenarios"][0]["invariants"] = []  # the path alone must catch the bug
    path.write_text(yaml.safe_dump(raw))
    out = tmp_path / "m.json"
    cli = ["-c", str(path)]
    cells = "step:rest*,*list|state.stale_read*"
    main([*cli, "quick", "-s", "injured", "-q", "--json", str(out), "--cells", cells])
    grades = {c["key"]: c for c in yaml.safe_load(out.read_text())["cells"]}
    assert set(grades) == {"state:checkpointer.list|state.stale_read|1", *(
        f"step:rest|step.{f}|1" for f in ("crash_before", "crash_after", "error", "runs_twice"))}
    stale = grades["state:checkpointer.list|state.stale_read|1"]
    assert stale["stats"]["worst"] == "failed_silently"
    assert "never visited" in str(stale["trials"][0]["reasons"])
    assert grades["step:rest|step.runs_twice|1"]["stats"]["worst"] == "tolerated"
    assert grades["step:rest|step.crash_after|1"]["trials"][0]["restarts"] == 1
    failed = grades["step:rest|step.error|1"]
    assert failed["stats"]["worst"] == "failed_loudly"
    assert failed["trials"][0]["root_cause"]["fault_at"] == "step:rest call 1"

    assert main([*cli, "scenarios"]) == 0
    drafts = path.parent / "agent-breakpoint.drafts.yaml"
    made = {s["name"]: s for s in yaml.safe_load(drafts.read_text())["scenarios"]}
    assert set(made) == {"reach-answer", "reach-train"} and made["reach-train"]["expect"] == {"visits": "train"}
    assert "one choice of triage (reached)" in drafts.read_text()
    drafts.write_text(drafts.read_text().replace("TODO: an input", "Edited:"))
    capsys.readouterr()
    main([*cli, "scenarios"])  # what the user wrote is kept
    assert "0new,2alreadythere" in "".join(capsys.readouterr().out.split())  # wherever lines wrap
    assert "Edited:" in drafts.read_text()
    load_config(path)
