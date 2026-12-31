"""What a matrix of green cells would not tell you: things that were never really tested."""

from __future__ import annotations

from typing import Any

from agent_breakpoint.config import Config, Scenario
from agent_breakpoint.grades import Grade
from agent_breakpoint.runner import Harness, TrialResult
from agent_breakpoint.stats import wilson

FEW_RUNS = 5


def has_oracle(scenario: Scenario) -> bool:
    return bool(scenario.invariants or scenario.expect.visits)


def note(kind: str, message: str, **more: Any) -> dict[str, Any]:
    return {"kind": kind, "message": message, **more}


def of_baseline(cfg: Config, h: Harness, scenario: Scenario, baseline: TrialResult) -> list[dict[str, Any]]:
    """What the normal run already shows, before anything is broken."""
    out = []
    for target, key, env in h.targets():
        if baseline.traffic.get(target):
            continue
        where = f"Does the agent read its address from {env}, or is it hard-coded?" if env else (
            "Does the agent use the proxy's address?")
        out.append(note("no_traffic", f"`{key}` got no requests in the normal run, so faults there were "
                        f"not tested. {where}", target=target, setting=key, env=env))
    if not has_oracle(scenario):
        out.append(note("no_oracle", f"Scenario `{scenario.name}` checks nothing but what the agent says, and "
                        "agents sound just as sure when they are wrong. Add `invariants` or `expect`."))
    if baseline.grade != Grade.TOLERATED:
        why = "; ".join(r for r in baseline.result.reasons if not r.startswith("state="))
        out.append(note("baseline", "The normal run, with nothing broken, was graded "
                        f"{baseline.grade.label.lower()} ({why}). Fix that first: it colours every cell."))
    return out


def few_runs(cfg: Config, runs: int, confidence: float, baseline: TrialResult) -> list[dict[str, Any]]:
    """Only for live models: without one, every run is the same."""
    if runs >= FEW_RUNS or not any(e.kind == "model" for e in baseline.events):
        return []
    upper = 1 - wilson(runs, runs, confidence)[0]
    times = "once" if runs == 1 else f"{runs} times"
    return [note("few_runs", f"Each cell ran {times}. One that never failed could still fail up to "
                 f"{upper:.0%} of the time ({confidence:.0%} confidence). Set `runs` to {FEW_RUNS} or more to "
                 "narrow that down.", runs=runs, failure_upper=round(upper, 4))]
