"""Run a tier: baseline, discovery, planned cells, statistics, the tolerance matrix."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_breakpoint.agentgraph import AgentGraph, build_agent_graph, coverage, save_and_combine
from agent_breakpoint.combos import candidates, ddmin
from agent_breakpoint.config import Config, Scenario, Tier
from agent_breakpoint.diagnostics import few_runs, has_oracle, note, of_baseline
from agent_breakpoint.discovery import LISTING, FailurePointGraph, build_graph
from agent_breakpoint.grades import Grade
from agent_breakpoint.planner import Cell, make_cell, plan_single, plan_together
from agent_breakpoint.runner import Harness, TrialResult
from agent_breakpoint.stats import CellStats, cell_stats
from agent_breakpoint.trace import stable_hash

Progress = Callable[[str], None]
RESULTS_FORMAT = 2  # raise it when saved trials no longer mean the same


@dataclass
class CellResult:
    cell: Cell
    trials: list[dict[str, Any]]
    stats: CellStats
    kind: str
    reused: bool = False
    minimal: list[str] | None = None  # ddmin result for failing combinations
    oracle: str = "end_state"  # or NO_ORACLE: graded on what the agent said

    @property
    def grades(self) -> list[Grade]:
        return [Grade(t["grade"]) for t in self.trials]

    def to_json(self) -> dict[str, Any]:
        return {**self.cell.to_json(), "boundary": self.cell.boundary, "kind": self.kind,
                "fault_ids": self.cell.fault_ids, "stats": self.stats.to_json(),
                "trials": self.trials, "reused": self.reused, "minimal": self.minimal,
                "oracle": self.oracle}


@dataclass
class Matrix:
    run_id: str
    scenario: str
    tier: str
    created: float
    baseline: dict[str, Any]
    graph: dict[str, Any]
    cells: list[CellResult] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    totals: dict[str, Any] = field(default_factory=dict)
    gate: dict[str, Any] = field(default_factory=dict)
    run_dir: str = ""
    coverage: dict[str, Any] = field(default_factory=dict)
    fault_seed: int = 0
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    def failing(self, fail_on: list[Grade]) -> list[CellResult]:
        return [c for c in self.cells if any(g in fail_on for g in c.grades)]

    def to_json(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "scenario": self.scenario, "tier": self.tier,
                "fault_seed": self.fault_seed, "diagnostics": self.diagnostics,
                "created": self.created, "baseline": self.baseline, "graph": self.graph,
                "cells": [c.to_json() for c in self.cells], "skipped": self.skipped,
                "totals": self.totals, "gate": self.gate, "run_dir": self.run_dir,
                "coverage": self.coverage}


def _config_hash(cfg: Config, scenario: Scenario) -> str:
    return stable_hash({"format": RESULTS_FORMAT, "entrypoint": cfg.entrypoint,
                        "scenario": scenario.model_dump(), "args": cfg.args, "answer": cfg.answer,
                        "frameworks": cfg.frameworks,
                        "seed": cfg.fault_seed, "packs": cfg.packs, "safety": cfg.safety})


class ResultCache:
    """Incremental runs: a cell whose fingerprint (fault + the baseline calls leading to it, incl.
    tool schemas) is unchanged reuses its previous trials."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}

    def get(self, ns: str, cell: Cell, runs: int) -> list[dict[str, Any]] | None:
        hit = self.data.get(ns, {}).get(cell.fingerprint)
        return hit if hit and len(hit) >= runs else None

    def put(self, ns: str, cell: Cell, trials: list[dict[str, Any]]) -> None:
        self.data.setdefault(ns, {})[cell.fingerprint] = trials

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data))


def run_tier(cfg: Config, tier_name: str = "quick", scenario_name: str | None = None, *,
             incremental: bool = True, only_kinds: set[str] | None = None,
             cells_filter: Callable[[Cell], bool] | None = None,
             progress: Progress = lambda s: None, harness: Harness | None = None,
             steps: bool | None = None) -> Matrix:
    """``steps`` turns faults at the agent's own steps on or off; by default the tier decides."""
    tier = cfg.tier(tier_name)
    scenario = cfg.scenario(scenario_name)
    own = harness is None
    h = harness or Harness(cfg)
    if own:
        h.start()
    try:
        return _run(cfg, h, tier, tier_name, scenario, incremental, only_kinds, cells_filter, progress,
                    steps)
    finally:
        if own:
            h.stop()


def run_baseline(h: Harness, scenario: Scenario, runs: int, progress: Progress
                 ) -> tuple[list[TrialResult], FailurePointGraph]:
    progress(f"baseline 1/{runs} (recording)")
    first = h.run_trial(scenario, None, mode="record", label="baseline")
    graph = build_graph(first.trace)
    trials = [first]
    for i in range(2, runs + 1):
        progress(f"baseline {i}/{runs}")
        trials.append(h.run_trial(scenario, None, label="baseline", replay=False, baseline=first))
    return trials, graph


def measure_coverage(cfg: Config, scenario: Scenario, baseline: TrialResult
                     ) -> tuple[dict[str, Any], dict[str, Any]]:
    """The agent's graph as this scenario saw it, and coverage over every recorded scenario."""
    here = build_agent_graph(baseline.trace)
    if not baseline.outcome.error:
        here.problems += unseen_steps(here)
    names = [s.name for s in cfg.scenarios]
    combined, recorded = save_and_combine(cfg.run_path / "coverage.json", scenario.name, here, names)
    return here.to_json(), coverage(combined, here, recorded, names, cfg.coverage.min,
                                    cfg.coverage.on_low)


def unseen_steps(g: AgentGraph) -> list[str]:
    """A framework whose steps were read but never seen running, in a run that finished. Its new
    version may have stopped using a method the adapter wraps, and that raises no error by itself."""
    out = []
    for name in dict.fromkeys(d.framework for d in g.graphs):
        ids = {d.id for d in g.graphs if d.framework == name}
        steps = [s for s in g.steps if s.graph in ids]
        if steps and not any(s.visits for s in steps):
            out.append(f"{name}: none of its {len(steps)} steps was seen running. If this scenario does use "
                       f"them, {name} {g.frameworks.get(name, '')} may have changed inside")
    return out


def _run(cfg: Config, h: Harness, tier: Tier, tier_name: str, scenario: Scenario,
         incremental: bool, only_kinds: set[str] | None,
         cells_filter: Callable[[Cell], bool] | None, progress: Progress,
         steps: bool | None = None) -> Matrix:
    started = time.time()
    baseline, graph = run_baseline(h, scenario, max(1, min(tier.runs, 3)), progress)
    base_grades = [t.grade for t in baseline]
    spent = sum(t.usd for t in baseline)
    cap = tier.max_usd if tier.max_usd is not None else cfg.budgets.max_usd * 50
    cache = ResultCache(cfg.run_path / "results-cache.json")
    ns = _config_hash(cfg, scenario)

    wanted = True if only_kinds and "step" in only_kinds else steps
    cells = plan_single(graph, h.registry, tier, only_kinds, cells_filter, wanted)
    planned = len(cells)
    cells, left_out = cells[: tier.max_cells], cells[tier.max_cells:]
    progress(f"{len(graph.points)} failure points, {len(cells)} cells planned")
    matrix = Matrix(h.run_id, scenario.name, tier_name, started,
                    baseline={"n": len(baseline), "grades": [g.value for g in base_grades],
                              "trials": [t.to_json() for t in baseline]},
                    graph=graph.to_json(), run_dir=str(h.run_dir), fault_seed=cfg.fault_seed)
    matrix.diagnostics = of_baseline(cfg, h, scenario, baseline[0])
    matrix.skipped = [{"key": c.key, "reason": f"over the tier's max_cells ({tier.max_cells})"}
                      for c in left_out]
    if left_out:
        matrix.diagnostics.append(note("max_cells", f"{len(left_out)} of {planned} cells were left out by this "
                                       f"tier's `max_cells: {tier.max_cells}`."))
    if tier.busiest is not None and not cells_filter:
        used = {p.boundary for p in graph.busiest(tier.busiest)}
        rest = [p.boundary for p in graph.busiest(None) if p.boundary not in used
                and p.op not in ("dir", LISTING) and (not only_kinds or p.kind in only_kinds)]
        if rest:
            matrix.diagnostics.append(note("busiest", f"This tier breaks only the {tier.busiest} busiest "
                                           f"places. Not broken: {', '.join(rest)}."))
    oracle = "end_state" if has_oracle(scenario) else "NO_ORACLE"
    fail_on = cfg.gate.fail_on

    def result(cell: Cell, trials: list[dict[str, Any]], kind: str, reused: bool = False) -> CellResult:
        grades = [Grade(t["grade"]) for t in trials]
        return CellResult(cell, trials, cell_stats(grades, base_grades, tier.confidence, fail_on), kind,
                          reused=reused, oracle=oracle)

    matrix.graph["agent"], matrix.coverage = measure_coverage(cfg, scenario, baseline[0])

    def run_cell(cell: Cell) -> CellResult | None:
        nonlocal spent
        point = graph.point(cell.boundary)
        kind = point.kind if point else "?"
        if incremental and (hit := cache.get(ns, cell, tier.runs)):
            return result(cell, hit[: tier.runs], kind, reused=True)
        trials = []
        for i in range(tier.runs):
            if spent > cap:
                matrix.skipped.append({"key": cell.key, "reason": f"tier dollar cap ${cap:.2f}"})
                return None
            progress(f"{cell.label or cell.key} run {i + 1}/{tier.runs}")
            tr = h.run_trial(scenario, cell, label="cell", baseline=baseline[0])
            spent += tr.usd
            trials.append(tr.to_json())
        cache.put(ns, cell, trials)
        return result(cell, trials, kind)

    singles: list[tuple[Cell, Grade]] = []
    for cell in cells:
        res = run_cell(cell)
        if res is None:
            continue
        matrix.cells.append(res)
        if cell.boundary not in graph.steps:  # a step fault hides the calls inside it, so don't pair it
            singles.append((cell, res.stats.worst))

    combos = []
    for cell in plan_together(graph, tier, cells_filter) if not only_kinds else []:
        absent = dict.fromkeys(s.boundary for s in cell.faults if graph.point(s.boundary) is None)
        if absent:
            matrix.skipped.append({"key": cell.key, "reason": f"this scenario never uses {', '.join(absent)}"})
        else:
            combos.append(cell)
    if tier.combinations:
        combos += candidates(graph, singles, tier.max_combination_size, limit=tier.max_combinations)
    if combos:
        progress(f"{len(combos)} fault combinations")
        for cell in combos:
            res = run_cell(cell)
            if res is None:
                continue
            if any(g in fail_on for g in res.grades) and len(cell.faults) > 2:
                def fails(specs, _cell=cell) -> bool:
                    sub = make_cell(graph, specs)
                    tr = h.run_trial(scenario, sub, label="ddmin", baseline=baseline[0])
                    return tr.grade in fail_on
                res.minimal = [f.key for f in ddmin(cell.faults, fails)]
            elif any(g in fail_on for g in res.grades):
                res.minimal = [f.key for f in cell.faults]
            matrix.cells.append(res)

    cache.save()
    matrix.totals = {
        "usd": round(spent, 4), "cells": len(matrix.cells),
        "trials": sum(len(c.trials) for c in matrix.cells) + len(baseline),
        "reused": sum(c.reused for c in matrix.cells),
        "duration_s": round(time.time() - started, 1),
        "replay_hits": sum(t.get("replay_hits", 0) for c in matrix.cells for t in c.trials),
        "replay_misses": sum(t.get("replay_misses", 0) for c in matrix.cells for t in c.trials),
    }
    failing = matrix.failing(fail_on)
    if matrix.cells:
        matrix.diagnostics += few_runs(cfg, tier.runs, tier.confidence, baseline[0])
    blockers = []  # reasons to fail that no single cell stands for
    if not any(c.stats.n for c in matrix.cells):
        blockers.append(note("nothing_tested", "No fault took effect, so nothing was tested."))
    if oracle == "NO_ORACLE" and cfg.gate.fail_on_no_oracle:
        blockers.append(note("no_oracle", f"Scenario `{scenario.name}` has no `invariants` or `expect`."))
    if matrix.coverage["failed"]:
        blockers.append(note("coverage", f"Coverage is below the minimum of {matrix.coverage['min']:.0%}."))
    matrix.gate = {"fail_on": [g.value for g in fail_on], "failed_cells": [c.cell.key for c in failing],
                   "coverage_failed": bool(matrix.coverage["failed"]), "blockers": blockers,
                   "passed": not failing and not blockers}
    save_matrix(cfg, matrix)
    return matrix


def save_matrix(cfg: Config, matrix: Matrix) -> Path:
    run_dir = Path(matrix.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(matrix.to_json(), indent=2, default=str)
    (run_dir / "matrix.json").write_text(data)
    (cfg.run_path / "latest.json").write_text(data)
    return run_dir / "matrix.json"


def load_matrix_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())
