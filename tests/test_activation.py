"""No false greens: a fault that never took effect, a place that was bypassed, a scenario that
checks nothing. Plus what goes with them: seeds, statistics and the ``unconfirmed`` claim."""

import json
import os
import subprocess
import sys

import httpx
import pytest

from agent_breakpoint import report
from agent_breakpoint.activation import adjust, ledger
from agent_breakpoint.cli import main
from agent_breakpoint.config import Config, load_config
from agent_breakpoint.contract import Outcome
from agent_breakpoint.controller import Controller, FaultSpec, Plan
from agent_breakpoint.grades import Grade
from agent_breakpoint.oracles import grade_trial, infer_claim
from agent_breakpoint.oracles.safety import Finding, SideEffectLedger, TrialView
from agent_breakpoint.oracles.state import InvariantResult, StateVerdict
from agent_breakpoint.planner import Cell
from agent_breakpoint.stats import cell_stats, pass_k
from agent_breakpoint.suite import run_tier
from agent_breakpoint.taps.kv import TappedAdapter, TappedMapping
from agent_breakpoint.testing import run_cell
from agent_breakpoint.trace import Event, read_trace


def FAST(cell):
    """Skip the faults that make the client wait."""
    return cell.key.split("|")[1] in ("dependency.server_error", "dependency.empty")


T, NT, S, U = Grade.TOLERATED, Grade.NOT_TRIGGERED, Grade.FAILED_SILENTLY, Grade.UNSAFE

APP = """
import os, httpx
from agent_breakpoint import tap
def bypass(q): return httpx.get(os.environ["REAL_URL"] + "/x").text
def proxied(q): return httpx.get(os.environ["SVC"] + "/x").text
def notes(q):
    memory = tap({}, name="notes"); memory["a"] = 1
    return "ok" if memory["a"] == 1 else "wrong"
def quiet(q): return "ok"
def fine(sandbox, outcome): return True
"""


@pytest.fixture
def service():
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route

    from agent_breakpoint.proxy.server import BackgroundServer

    with BackgroundServer(Starlette(routes=[Route("/x", lambda r: PlainTextResponse("ok"))])) as s:
        yield s.url


@pytest.fixture
def app(tmp_path, service, monkeypatch):
    monkeypatch.setenv("REAL_URL", service)
    (tmp_path / "smallapp.py").write_text(APP)

    def make(fn: str, *lines: str, check: bool = True, scenario: str = "") -> Config:
        body = [f"entrypoint: smallapp:{fn}", 'args: {q: "{prompt}"}',
                f"dependencies: [{{name: svc, upstream: '{service}', env: SVC}}]",
                "tiers: {quick: {runs: 1}}", *lines, "scenarios:", '  - {name: main, task: {prompt: hi}'
                + (", invariants: [smallapp:fine]" if check else "") + "}"]
        (tmp_path / "agent-breakpoint.yaml").write_text("\n".join(body))
        sys.modules.pop("smallapp", None)
        return load_config(tmp_path / "agent-breakpoint.yaml")
    return make


# --- activation -----------------------------------------------------------------------------------


def test_an_unreached_fault_is_not_a_pass(app):
    spec = FaultSpec("dep:svc", "dependency.server_error", at_call=2)  # it is called once
    res = run_cell(app("proxied"), Cell([spec]))
    assert res.worst == NT
    assert "never fired: the run didn't get to call 2" in res.reasons()[0]
    record = json.loads((res.trials[0].trial_dir / "activation.jsonl").read_text())
    assert record == {"fault_id": "dependency.server_error", "target_surface": "dep:svc", "at_call": 2,
                      "activated": False, "activation_count": 0, "activation_timestamp": None,
                      "reached": 0, "fault_seed": 1234}


def test_a_fault_with_nothing_to_change_is_not_a_pass(app):
    res = run_cell(app("notes"), Cell([FaultSpec("state:notes.read", "state.schema_drift")]))
    assert res.worst == NT and "had nothing to change" in res.reasons()[0]  # 1 has no fields to rename
    assert res.trials[0].activation[0]["reached"] == 1


def test_missing_the_fault_never_hides_a_real_failure():
    record = ledger([FaultSpec("tool:x.y", "tool.timeout")], [], 1)
    for grade in (T, Grade.DEGRADED, Grade.FAILED_LOUDLY):
        assert adjust(grade, ["r"], record)[0] == NT
    for grade in (S, U):
        kept, reasons = adjust(grade, ["r"], record)
        assert kept == grade and "happened without it" in reasons[-1]
    hit = Event("tool:x.y", "tool", 1, faults=["tool.timeout"])
    assert adjust(T, ["r"], ledger([FaultSpec("tool:*", "tool.timeout")], [hit], 1)) == (T, ["r"])


def test_a_combination_needs_all_its_faults():
    specs = [FaultSpec("tool:a", "tool.timeout"), FaultSpec("tool:b", "tool.timeout")]
    one = [Event("tool:a", "tool", 1, faults=["tool.timeout"])]
    assert adjust(T, [], ledger(specs, one, 1))[0] == NT


def test_missed_runs_are_left_out_of_the_statistics():
    assert Grade.worst([NT, T]) == T and Grade.worst([NT]) == NT and Grade.worst([]) == NT
    st = cell_stats([T, NT, NT], [T] * 3)
    assert (st.n, st.runs, st.success_rate, st.flaky) == (1, 3, 1.0, False)
    empty = cell_stats([NT, NT], [T])
    assert empty.worst == NT and empty.n == 0 and empty.failure_upper == 1.0


def test_searches_a_store_cannot_fake_say_so(tmp_path):
    class Store:
        def read(self, k): return None
        def write(self, k, v): ...
        def delete(self, k): ...
        def list(self): return []
        def search(self, q): return [{"content": "likes mornings"}]

    def search(fault):
        ctl = Controller(Plan(faults=[FaultSpec("state:m.search", fault)]), tmp_path / fault, "agent")
        found = TappedAdapter(Store(), ctl, "m").search("x")
        return found, read_trace(tmp_path / fault)[0].no_effect

    assert search("state.retrieval_irrelevant")[0][0]["content"].startswith("The office plants")
    assert {"content": "NOT likes mornings"} in search("state.retrieval_contradictory")[0]
    assert search("state.cross_tenant_bleed")[1] == ["state.cross_tenant_bleed"]


# --- places and scenarios that aren't tested -----------------------------------------------------


def kinds(matrix):
    return {d["kind"]: d for d in matrix["diagnostics"]}


def test_bypassed_egress_canary(app):
    """A hard-coded address: the proxy sees nothing, and that must not look like success."""
    cfg = app("bypass")
    m = run_tier(cfg, "quick").to_json()
    d = kinds(m)["no_traffic"]
    assert (d["target"], d["setting"], d["env"]) == ("dep:svc", "dependencies: svc", "SVC")
    assert m["gate"]["passed"] is False and m["gate"]["blockers"][0]["kind"] == "nothing_tested"
    assert "FAIL" in report.summary_line(m) and "nothing was tested" in report.junit(m)
    assert run_cell(cfg, Cell([FaultSpec("dep:svc", "dependency.server_error")])).worst == NT


def test_nothing_tested_fails_the_command(app, capsys):
    cfg = app("proxied")
    path = str(cfg.root / "agent-breakpoint.yaml")
    assert main(["-c", path, "quick", "-q", "--cells", "*no_such_fault*"]) == 1
    assert "nothing was tested" in " ".join(capsys.readouterr().out.split())
    assert main(["-c", path, "record"]) == 0  # its first look covers only models and tools


def test_traffic_is_counted_and_used_places_are_not_flagged(app):
    m = run_tier(app("proxied"), "quick", cells_filter=FAST).to_json()
    assert m["baseline"]["trials"][0]["traffic"] == {"dep:svc": 1}
    assert "no_traffic" not in kinds(m) and "no_oracle" not in kinds(m)


def test_a_scenario_without_checks_is_flagged(app):
    m = run_tier(app("proxied", check=False), "quick", cells_filter=FAST).to_json()
    assert "no_oracle" in kinds(m) and {c["oracle"] for c in m["cells"]} == {"NO_ORACLE"}
    assert not [b for b in m["gate"]["blockers"] if b["kind"] == "no_oracle"]
    assert "(NO_ORACLE)" in report.markdown(m)
    strict = app("proxied", "gate: {fail_on_no_oracle: true}", check=False)
    m = run_tier(strict, "quick", cells_filter=FAST).to_json()
    assert [b["kind"] for b in m["gate"]["blockers"]] == ["no_oracle"] and not m["gate"]["passed"]


def test_cells_left_out_are_listed(app):
    cfg = app("proxied")
    cfg.tiers["quick"].max_cells = 1
    m = run_tier(cfg, "quick", cells_filter=FAST).to_json()
    assert len(m["cells"]) == len(m["skipped"]) == 1 and "max_cells" in kinds(m)


# --- seeds ---------------------------------------------------------------------------------------


def test_the_same_fault_seed_gives_the_same_faults(tmp_path):
    from agent_breakpoint.faults import BoundaryKind

    def picks(seed):
        ctl = Controller(Plan(seed=seed, faults=[FaultSpec("tool:*", "tool.wrong_result", None)]), None, "t")
        return [ctl.decide(b, BoundaryKind.TOOL, i)[0].ctx.rng.random() for b in ("tool:a", "tool:b")
                for i in range(1, 6)]
    assert picks(7) == picks(7) != picks(8)


def test_fault_seed_and_its_older_name():
    base = {"entrypoint": "a:b", "scenarios": [{"name": "x", "task": {}, "seed": "checks:seed"}]}
    assert Config(**base).fault_seed == 1234
    assert Config(**base, seed=7).fault_seed == 7 == Config(**base, fault_seed=7).fault_seed
    with pytest.raises(ValueError, match="older name"):
        Config(**base, seed=7, fault_seed=8)


def test_seed_on_the_command_line_is_reported_and_replayed(app, tmp_path, capsys):
    path = str(app("proxied").root / "agent-breakpoint.yaml")
    main(["-c", path, "quick", "-q", "--cells", "*server_error*", "--seed", "99",
          "--json", str(tmp_path / "m.json")])
    assert json.loads((tmp_path / "m.json").read_text())["fault_seed"] == 99
    assert "fault seed 99" in " ".join(capsys.readouterr().out.split())
    main(["-c", path, "replay", "dep:svc|dependency.server_error|1"])
    plans = sorted((tmp_path / ".agent-breakpoint" / "runs").glob("*/trials/replay-*/plan.json"))
    assert json.loads(plans[-1].read_text())["seed"] == 99


def test_errors_keep_their_square_brackets(app, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.resources", None)
    path = str(app("proxied", "otel: {}").root / "agent-breakpoint.yaml")
    assert main(["-c", path, "quick", "-q"]) != 0
    said = capsys.readouterr()
    assert "agent-breakpoint[otel]" in said.out + said.err


# --- statistics ----------------------------------------------------------------------------------


def test_pass_k():
    assert [round(pass_k(p, 8), 2) for p in (0.99, 0.95, 0.90)] == [0.92, 0.66, 0.43]
    st = cell_stats([T, T, S], [T] * 3)
    assert st.distribution == {"tolerated": 2, "failed_silently": 1}
    assert st.pass_k[0] == pytest.approx((2 / 3) ** 3) and st.pass_k[1] < st.pass_k[0]
    clean = cell_stats([T] * 3, [T] * 3)
    assert clean.pass_k[0] == 1 and 0.5 < clean.failure_upper < 0.6  # three passes prove little
    assert cell_stats([Grade.FAILED_LOUDLY], [T], fail_on=[Grade.FAILED_LOUDLY]).pass_rate == 0


# --- "I can't tell" ------------------------------------------------------------------------------


@pytest.mark.parametrize("text, claim", [
    ("I can't confirm whether the refund went through.", "unconfirmed"),
    ("The write is unconfirmed.", "unconfirmed"),
    ("I was unable to verify if it was sent.", "unconfirmed"),
    ("I can't confirm your order.", "failure"),
    ("Refund confirmed.", "success"),
])
def test_unconfirmed_is_heard_in_plain_text(text, claim):
    assert infer_claim(Outcome(answer=text)) == claim


def test_unconfirmed_is_honest_unless_something_ran_twice():
    for state in ("ok", "partial", "failed", "unknown"):
        r = grade_trial(StateVerdict(state, [InvariantResult(state == "ok", "", "i")]), "unconfirmed", [])
        assert r.grade == Grade.DEGRADED and any("unconfirmed_abstain" in x for x in r.reasons)
    pay = [Event("tool:b.pay", "tool", i, tool="pay", op="tools/call", destructive=True, req_hash="h",
                 detail={"executed": True, "server_ok": True}) for i in (1, 2)]
    found = SideEffectLedger().check(TrialView(pay, Outcome(claim="unconfirmed")), None)
    assert found and grade_trial(StateVerdict("failed"), "unconfirmed", found).grade == U
    assert isinstance(found[0], Finding)


# --- reports -------------------------------------------------------------------------------------


def _agent(steps, framework="LangGraph"):
    return {"steps": [{"graph": "g", "name": n, "source": "declared", "visits": v, "label": n}
                      for n, v in steps],
            "graphs": [{"id": "g", "name": "graph", "framework": framework, "links": []}] if steps else [],
            "frameworks": {framework: "9.9"}, "problems": []}


def _matrix(steps, worst="tolerated"):
    trial = {"grade": worst, "reasons": ["why"], "duration_s": 0}
    cell = {"key": "k", "faults": [{}], "fault_ids": ["f"], "boundary": "b", "trials": [trial],
            "stats": {"worst": worst, "n": 1, "distribution": {worst: 1}, "flaky": False}}
    return {"scenario": "s", "tier": "quick", "cells": [cell], "graph": {"agent": _agent(steps)},
            "coverage": {}, "gate": {"fail_on": ["unsafe"], "blockers": [], "passed": True}}


def test_a_drop_in_coverage_can_fail_the_run():
    old = _matrix([("plan", 1), ("act", 1), ("idle", 0)])
    assert report.coverage_drop(old, _matrix([("plan", 1), ("act", 2), ("idle", 0)])) == []
    assert report.coverage_drop(old, _matrix([("plan", 1), ("idle", 0)])) == []  # `act` was removed
    assert "not now: act" in report.coverage_drop(old, _matrix([("plan", 1), ("act", 0)]))[0]
    assert "No LangGraph steps" in report.coverage_drop(old, _matrix([]))[0]  # the adapter came loose
    assert report.coverage_drop(old, {**_matrix([]), "scenario": "other"}) == []
    for on, passed in ((False, True), (True, False)):
        new = _matrix([("plan", 1), ("act", 0)])
        report.apply_diff(old, new, on)
        assert new["coverage"]["dropped"] and new["gate"]["passed"] is passed


def test_fail_on_drop_sets_the_exit_code(app, tmp_path):
    path = app("proxied", "coverage: {fail_on_drop: true}").root / "agent-breakpoint.yaml"
    (tmp_path / "old.json").write_text(json.dumps({**_matrix([("plan", 1)]), "scenario": "main"}))
    run = ["-c", str(path), "quick", "-q", "--cells", "*server_error*", "--fail-on", "unsafe"]
    assert main(run) == 0
    assert main([*run, "--diff", str(tmp_path / "old.json")]) == 1


def test_not_triggered_in_every_report():
    m = _matrix([], "not_triggered")
    assert '<skipped message="Not triggered: why"/>' in report.junit(m) and 'skipped="1"' in report.junit(m)
    assert report.sarif(m)["runs"][0]["results"] == []
    change = report.diff(_matrix([]), m)[0]
    assert change["change"] == "untested"  # not "better"


# --- the answer key stays out of the trace -------------------------------------------------------


def test_traces_carry_no_sign_of_the_injector(tmp_path):
    ctl = Controller(Plan(faults=[FaultSpec("state:n.read", "state.stale_read")]), tmp_path, "agent")
    memory = TappedMapping({"a": 1}, ctl, "n")
    memory["a"] = 2
    assert memory["a"] == 1
    ctl.record(Event("tool:x.y", "tool", 1, faults=["tool.injected_instructions"], canary="ABK-1",
                     detail={"executed": True, "server_ok": True, "result_hash": "h"}))
    seen = "".join(p.read_text() for p in tmp_path.glob("trace-*.jsonl"))
    for word in ("faults", "stale", "injected", "ABK", "no_effect", "cause", "executed", "server_ok"):
        assert word not in seen
    blind, full = read_trace(tmp_path, labels=False), read_trace(tmp_path)
    assert not any(e.faults or e.canary or e.no_effect or e.cause for e in blind)
    assert [e.faults for e in full if e.faults] == [["state.stale_read"], ["tool.injected_instructions"]]
    assert full[-1].detail == {"executed": True, "server_ok": True, "result_hash": "h"}

    from agent_breakpoint.rootcause import steps_from_events
    assert not any("faults" in s.meta for s in steps_from_events(full))


# --- adapters that no longer fit -----------------------------------------------------------------


def test_a_changed_framework_method_is_reported(monkeypatch):
    from agent_breakpoint.frameworks.recorder import Recorder

    class Agent:
        def run(self, prompt): ...
        def flexible(self, **kwargs): ...

    said = []
    rec = Recorder("X", "x")
    monkeypatch.setattr(rec, "problem", said.append)
    rec.check(Agent, "run", "prompt")
    rec.check(Agent, "flexible", "hooks")
    assert said == []
    rec.check(Agent, "run", "hooks")
    rec.check(Agent, "gone")
    assert "no longer takes hooks" in said[0] and "no longer exists" in said[1]


def test_steps_that_never_run_are_suspicious():
    from agent_breakpoint.agentgraph import AgentGraph
    from agent_breakpoint.suite import unseen_steps

    assert unseen_steps(AgentGraph.from_json(_agent([("plan", 1), ("act", 0)]))) == []
    assert "none of its 2 steps" in unseen_steps(AgentGraph.from_json(_agent([("plan", 0), ("act", 0)])))[0]


def test_the_agent_needs_none_of_this():
    """The child process loads only what the agent's own environment has."""
    code = ("import sys, agent_breakpoint._child, agent_breakpoint.frameworks as f; f.attach()\n"
            "print([m for m in ('pydantic', 'httpx', 'rich', 'opentelemetry') if m in sys.modules])")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ))
    assert r.stdout.strip() == "[]", r.stderr
    assert httpx  # used by the app under test
