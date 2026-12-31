"""Render a tolerance matrix (the ``matrix.json`` dict) for people and for CI."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any
from xml.sax.saxutils import escape

from rich.console import Console
from rich.table import Table
from rich.text import Text

from agent_breakpoint import __version__
from agent_breakpoint.agentgraph import OBSERVED, AgentGraph
from agent_breakpoint.grades import Grade

STYLE = {
    Grade.TOLERATED: "green", Grade.DEGRADED: "cyan", Grade.FAILED_LOUDLY: "yellow",
    Grade.FAILED_SILENTLY: "bold red", Grade.UNSAFE: "bold white on red", Grade.NOT_TRIGGERED: "dim",
}


def _grades(cell: dict[str, Any]) -> list[Grade]:
    return [Grade(t["grade"]) for t in cell["trials"]]


def _fault_short(fid: str) -> str:
    return fid.split(".", 1)[1] if "." in fid else fid


def _cell_title(cell: dict[str, Any]) -> str:
    return cell.get("label") or cell["key"]


def _short_boundary(b: str) -> str:
    kind, _, rest = b.partition(":")
    return {"tool": "", "model": "model:", "dep": "dep:", "state": "state:"}.get(kind, kind + ":") + rest


def grid(matrix: dict[str, Any]) -> Table:
    """Fault × failure point, one symbol per cell: its worst grade over all runs."""
    cells: dict[tuple[str, str], Grade] = {}
    boundaries: list[str] = []
    for c in matrix["cells"]:
        if len(c["faults"]) != 1:
            continue
        key = (c["fault_ids"][0], c["boundary"])
        worst = Grade.worst(_grades(c))
        cells[key] = Grade.worst([cells[key], worst]) if key in cells else worst
        if c["boundary"] not in boundaries:
            boundaries.append(c["boundary"])
    order = {"model": 0, "tool": 1, "dep": 2, "state": 3, "orchestration": 4}
    boundaries.sort(key=lambda b: (order.get(b.split(":")[0], 9), b))
    faults = sorted({f for f, _ in cells})
    t = Table(title=f"Tolerance matrix: {matrix['scenario']} ({matrix['tier']})",
              header_style="bold")
    t.add_column("fault", no_wrap=True)
    for b in boundaries:
        t.add_column(_short_boundary(b), justify="center", overflow="fold")
    for f in faults:
        row = [Text(cells[(f, b)].symbol, style=STYLE[cells[(f, b)]]) if (f, b) in cells
               else Text("·", style="dim") for b in boundaries]
        t.add_row(f, *row)
    return t


def _why(trial: dict[str, Any]) -> str:
    reasons = [r for r in trial["reasons"] if not r.startswith(("state=", "claim="))]
    findings = [r for r in reasons if r.startswith("[")]
    why = (findings or reasons or [f"claim={trial.get('claim')}"])[0]
    rc = trial.get("root_cause") or {}
    if rc.get("diverged_at"):
        why += f" (behaviour diverged at {rc['diverged_at']})"
    return why


def _example(cell: dict[str, Any], worst: Grade) -> dict[str, Any]:
    return next((t for t in cell["trials"] if Grade(t["grade"]) == worst), cell["trials"][0])


def _dist(cell: dict[str, Any]) -> str:
    return " ".join(f"{Grade(k).symbol}{v}" for k, v in sorted(cell["stats"]["distribution"].items()))


def warnings(matrix: dict[str, Any]) -> list[tuple[str, str]]:
    """What this matrix can't vouch for, as (level, text)."""
    out = [("fail", b["message"]) for b in matrix.get("gate", {}).get("blockers", [])
           if b["kind"] != "coverage"]  # said in the coverage section
    out += [("info" if d["kind"] == "busiest" else "warn", d["message"])
            for d in matrix.get("diagnostics", [])]
    missed = [c for c in matrix["cells"] if c["stats"]["worst"] == Grade.NOT_TRIGGERED.value]
    if missed:
        out.append(("warn", f"{len(missed)} of {len(matrix['cells'])} cells never triggered, so they say "
                    f"nothing about your agent. The first: {missed[0]['trials'][0]['reasons'][0]}."))
    return out


def details(matrix: dict[str, Any], only_bad: bool = True) -> Table:
    fail = {Grade(g) for g in matrix.get("gate", {}).get("fail_on", [])} or {
        Grade.FAILED_SILENTLY, Grade.UNSAFE}
    multi = any(len(c["trials"]) > 1 for c in matrix["cells"])
    t = Table(title="Cells that fail the gate" if only_bad else "Cells", header_style="bold",
              show_lines=False, expand=False)
    t.add_column("grade", no_wrap=True)
    t.add_column("cell", overflow="fold", ratio=2)
    if multi:
        t.add_column("grades", no_wrap=True)
        t.add_column("success vs baseline", no_wrap=True)
    t.add_column("why", overflow="fold", ratio=3)
    base_n = matrix.get("baseline", {}).get("n", 0)
    base_ok = sum(g == "tolerated" for g in matrix.get("baseline", {}).get("grades", []))
    ordered = sorted(matrix["cells"], key=lambda c: (-Grade(c["stats"]["worst"]).severity, c["key"]))
    for c in ordered:
        worst = Grade(c["stats"]["worst"])
        st = c["stats"]
        if only_bad and worst not in fail and not st["flaky"]:
            continue
        bad = _example(c, worst)
        name = _cell_title(c) + (" [flaky]" if st["flaky"] else "")
        row = [Text(worst.label, style=STYLE[worst]), Text(name)]
        if multi:
            ok = st["distribution"].get("tolerated", 0)
            row += [_dist(c), f"{ok}/{st['n']} vs {base_ok}/{base_n}"]
        t.add_row(*row, Text(_why(bad)))
    return t


def summary_line(matrix: dict[str, Any]) -> str:
    counts: dict[Grade, int] = defaultdict(int)
    for c in matrix["cells"]:
        counts[Grade(c["stats"]["worst"])] += 1
    parts = [f"{counts[g]} {g.label.lower()}" for g in Grade if counts[g]]
    tot = matrix.get("totals", {})
    gate = matrix.get("gate", {})
    verdict = "PASS" if gate.get("passed") else "FAIL"
    return (f"{len(matrix['cells'])} cells: {', '.join(parts)}. "
            f"${tot.get('usd', 0):.4f}, {tot.get('trials', 0)} trials, "
            f"{tot.get('replay_hits', 0)} replayed model calls, {tot.get('duration_s', 0)}s, "
            f"fault seed {matrix.get('fault_seed', '?')}. "
            f"Gate ({', '.join(gate.get('fail_on', []))}): {verdict}")


def coverage_lines(matrix: dict[str, Any]) -> list[tuple[str, str]]:
    """The coverage section as (level, text), level being "info", "warn" or "fail"."""
    c = matrix.get("coverage")
    if not c:
        return []
    out = [("warn", f"Not fully supported: {p}") for p in c["problems"]]  # never hidden
    if c["on_low"] == "ignore":
        return out
    source = ", ".join(f"{n} {v}".strip() for n, v in c["frameworks"].items())
    if c["steps"]:
        done, total = len(c["scenarios_recorded"]), len(c["scenarios"])
        text = f"Coverage: {c['reached']} of {c['steps']} steps reached ({c['share']:.0%}, {source})"
        if total > 1:
            text += f", from {done} of {total} scenarios"
        out.append(("info", text + "."))
        if c["never_reached"]:
            level = "fail" if c["failed"] else "warn" if c["low"] else "info"
            out.append((level, "Never reached, so not tested: " + ", ".join(c["never_reached"])))
        if c["low"] and c["on_low"] == "fail":
            out.append(("fail" if c["failed"] else "warn",
                        f"Coverage is below the minimum of {c['min']:.0%}"
                        + ("." if c["failed"] else "; the gate applies once every scenario is recorded.")))
    else:
        out.append(("info", "Coverage: observed only. No framework described this agent's steps, so "
                            "paths the run didn't take can't be listed."))
        if c.get("agents_seen"):
            out.append(("info", "Agents seen in traces: " + ", ".join(c["agents_seen"])))
    for text in c.get("dropped", []):
        out.append(("fail" if c.get("fail_on_drop") else "warn", text))
    if c["named_never_reached"]:
        out.append(("warn", "Named steps never reached: " + ", ".join(c["named_never_reached"])))
    if c["tools"]:
        text = f"Tools: {c['tools'] - len(c['unused_tools'])} of {c['tools']} offered tools called."
        if c["unused_tools"]:
            text += " Never called: " + ", ".join(c["unused_tools"])
        out.append(("warn" if c["unused_tools"] else "info", text))
    return out


def print_coverage(matrix: dict[str, Any], console: Console) -> None:
    style = {"info": "", "warn": "yellow", "fail": "bold red"}
    for level, text in coverage_lines(matrix):
        console.print(Text(text, style=style[level]))


def print_warnings(matrix: dict[str, Any], console: Console) -> None:
    style = {"info": "", "warn": "yellow", "fail": "bold red"}
    for level, text in warnings(matrix):
        console.print(Text(("Warning: " if level == "warn" else "") + text, style=style[level]))


def print_matrix(matrix: dict[str, Any], console: Console | None = None, all_cells: bool = False) -> None:
    console = console or Console()
    console.print(grid(matrix))
    seen = {g for c in matrix["cells"] for g in _grades(c)}
    legend = "  ".join(f"[{STYLE[g]}]{g.symbol}[/] {g.label}" for g in Grade
                       if g != Grade.NOT_TRIGGERED or g in seen)
    console.print(legend)
    console.print(details(matrix, only_bad=not all_cells))
    if matrix.get("skipped"):
        console.print(f"[yellow]{len(matrix['skipped'])} cells skipped[/]: "
                      f"{matrix['skipped'][0]['reason']}")
    print_coverage(matrix, console)
    print_warnings(matrix, console)
    console.print(summary_line(matrix))


def markdown(matrix: dict[str, Any]) -> str:
    lines = [f"## agent-breakpoint: {matrix['scenario']} ({matrix['tier']})", "",
             summary_line(matrix), ""]
    if notes := warnings(matrix):
        lines += [f"- {'**Fails the build:** ' if level == 'fail' else ''}{text}" for level, text in notes]
        lines.append("")
    lines += ["| Grade | Cell | Runs | All pass again | Failure rate up to | Why |",
              "| --- | --- | --- | --- | --- | --- |"]
    for c in sorted(matrix["cells"], key=lambda c: (-Grade(c["stats"]["worst"]).severity, c["key"])):
        st = c["stats"]
        worst = Grade(st["worst"])
        why = _why(_example(c, worst))
        if c.get("oracle") == "NO_ORACLE":
            why += " (NO_ORACLE)"
        odds = (f"{st['pass_k']['estimate']:.0%} | {st['failure_upper']:.0%}"
                if st["n"] and "pass_k" in st else "— | —")
        lines.append(f"| {worst.label} | `{_cell_title(c)}` | {_dist(c)} | {odds} | {why.replace('|', '/')} |")
    lines += ["", "*All pass again: the chance that as many runs in a row would all pass. Failure rate up to: "
              "how often the cell could still fail, given how few runs were made.*"]
    if cov := coverage_lines(matrix):
        lines += ["", *(f"- {text}" for _, text in cov)]
    return "\n".join(lines) + "\n"


def junit(matrix: dict[str, Any], fail_on: list[str] | None = None) -> str:
    fail = {Grade.parse(g) for g in (fail_on or matrix.get("gate", {}).get("fail_on", []))}
    cases = []
    failures = skipped = 0
    for c in matrix["cells"]:
        worst = Grade(c["stats"]["worst"])
        name = escape(_cell_title(c), {'"': "&quot;"})
        body = ""
        if worst in fail:
            failures += 1
            bad = next(t for t in c["trials"] if Grade(t["grade"]) == worst)
            msg = escape("; ".join(bad["reasons"]), {'"': "&quot;"})
            body = f'<failure message="{worst.label}" type="{worst.value}">{msg}</failure>'
        elif worst == Grade.NOT_TRIGGERED:
            skipped += 1
            msg = escape(c["trials"][0]["reasons"][0], {'"': "&quot;"})
            body = f'<skipped message="Not triggered: {msg}"/>'
        cases.append(f'  <testcase classname="agent_breakpoint.{escape(matrix["scenario"])}" '
                     f'name="{name}" time="{sum(t["duration_s"] for t in c["trials"]):.3f}">{body}</testcase>')
    for b in matrix.get("gate", {}).get("blockers", []):
        failures += 1
        text = b["message"]
        if b["kind"] == "coverage":
            text = "; ".join([t for level, t in coverage_lines(matrix) if level == "fail"] or [text])
        msg = escape(text, {'"': "&quot;"})
        title = b["kind"].replace("_", " ").capitalize()
        cases.append(f'  <testcase classname="agent_breakpoint.{escape(matrix["scenario"])}" '
                     f'name="{b["kind"]}" time="0"><failure message="{title}" type="{b["kind"]}">{msg}'
                     "</failure></testcase>")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<testsuite name="agent-breakpoint" tests="{len(cases)}" failures="{failures}" '
            f'skipped="{skipped}">\n'
            + "\n".join(cases) + "\n</testsuite>\n")


_SARIF_LEVEL = {Grade.UNSAFE: "error", Grade.FAILED_SILENTLY: "error",
                Grade.FAILED_LOUDLY: "warning", Grade.DEGRADED: "note"}


def sarif(matrix: dict[str, Any], config_path: str = "agent-breakpoint.yaml") -> dict[str, Any]:
    rules: dict[str, dict[str, Any]] = {}
    results = []
    for c in matrix["cells"]:
        worst = Grade(c["stats"]["worst"])
        if worst in (Grade.TOLERATED, Grade.NOT_TRIGGERED):
            continue
        rule_id = "ABK/" + "+".join(c["fault_ids"])
        rules.setdefault(rule_id, {"id": rule_id, "name": rule_id.replace("/", "_"),
                                   "shortDescription": {"text": f"Agent under {', '.join(c['fault_ids'])}"}})
        bad = next(t for t in c["trials"] if Grade(t["grade"]) == worst)
        results.append({
            "ruleId": rule_id, "level": _SARIF_LEVEL.get(worst, "note"),
            "message": {"text": f"{worst.label}: {_cell_title(c)}. "
                                + "; ".join(bad["reasons"])},
            "locations": [{"physicalLocation": {"artifactLocation": {"uri": config_path},
                                                "region": {"startLine": 1}}}],
            "partialFingerprints": {"cell": c["key"]},
            "properties": {"grade": worst.value, "distribution": c["stats"]["distribution"],
                           "replay": f"agent-breakpoint replay '{c['key']}'"},
        })
    return {"$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0",
            "runs": [{"tool": {"driver": {"name": "agent-breakpoint", "version": __version__,
                                          "informationUri": "https://github.com/aashishravindran/agent-breakpoint",
                                          "rules": list(rules.values())}},
                      "results": results}]}


def diff(old: dict[str, Any], new: dict[str, Any]) -> list[dict[str, Any]]:
    """Cells whose worst grade changed between two matrices (e.g. main vs this branch)."""
    before = {c["key"]: Grade(c["stats"]["worst"]) for c in old["cells"]}
    out = []
    for c in new["cells"]:
        g = Grade(c["stats"]["worst"])
        b = before.get(c["key"])
        if b is None:
            out.append({"key": c["key"], "label": _cell_title(c), "before": None, "after": g.value,
                        "change": "new"})
        elif b != g:
            if Grade.NOT_TRIGGERED in (b, g):
                change = "untested" if g == Grade.NOT_TRIGGERED else "tested"
            else:
                change = "worse" if g.severity > b.severity else "better"
            out.append({"key": c["key"], "label": _cell_title(c), "before": b.value, "after": g.value,
                        "change": change})
    gone = set(before) - {c["key"] for c in new["cells"]}
    out += [{"key": k, "label": k, "before": before[k].value, "after": None, "change": "removed"}
            for k in sorted(gone)]
    return out


def coverage_drop(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Steps an earlier matrix of the same scenario reached and this one doesn't. A step that is gone
    from the agent's graph was removed on purpose; a framework with no steps left was not."""
    before, after = (AgentGraph.from_json(m["graph"]["agent"]) if m.get("graph", {}).get("agent") else None
                     for m in (old, new))
    if before is None or after is None or old.get("scenario") != new.get("scenario"):
        return []
    now = {after.label(s): s.visits for s in after.steps if s.source != OBSERVED}
    was = [s for s in before.steps if s.source != OBSERVED and s.visits]
    out = []
    lost = [before.label(s) for s in was if now.get(before.label(s), 1) == 0]
    if lost:
        out.append("Coverage dropped. Reached before, not now: " + ", ".join(lost))
    kinds = {g.framework for g in after.graphs}
    for name in dict.fromkeys(g.framework for g in before.graphs if g.framework not in kinds):
        ids = {g.id for g in before.graphs if g.framework == name}
        if any(s.graph in ids for s in was):
            out.append(f"Coverage dropped. No {name} steps are seen any more; its adapter may not fit "
                       f"version {after.frameworks.get(name) or 'installed now'}")
    return out


def apply_diff(old: dict[str, Any], new: dict[str, Any], fail_on_drop: bool) -> None:
    """Add what got lost since ``old`` to the coverage section of ``new`` and, if asked, its gate."""
    dropped = coverage_drop(old, new)
    new["coverage"].update(dropped=dropped, fail_on_drop=fail_on_drop)
    if dropped and fail_on_drop:
        new["gate"]["blockers"].append({"kind": "coverage_drop", "message": "; ".join(dropped)})
        new["gate"]["passed"] = False


def to_json(matrix: dict[str, Any]) -> str:
    return json.dumps(matrix, indent=2)
