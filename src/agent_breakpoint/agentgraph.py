"""The agent's own graph, in terms no framework owns: steps, links, and how we know about them.

* **declared**: read from the framework by an adapter. The total is known, so coverage is a
  fraction and can gate CI.
* **named**: labelled by the developer with ``tap(fn, name="step:plan")``.
* **observed**: tools the agent was offered or called in the recorded run. Nothing says what else
  exists, so this can point at unused tools but never claim full coverage.

Coverage adds up over scenarios: each ``record``, ``quick`` or ``full`` run saves its map to
``coverage.json``, and the threshold is judged on all of them together.
"""

from __future__ import annotations

import fnmatch
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agent_breakpoint.trace import Event

DECLARED, NAMED, OBSERVED = "declared", "named", "observed"


@dataclass
class Step:
    graph: str  # id of the graph it belongs to; "tools" or "agents" when observed
    name: str
    source: str
    visits: int = 0


@dataclass
class DeclaredGraph:
    id: str
    name: str
    framework: str
    links: list[list[Any]] = field(default_factory=list)  # [from, to, conditional]


@dataclass
class AgentGraph:
    steps: list[Step] = field(default_factory=list)
    graphs: list[DeclaredGraph] = field(default_factory=list)
    frameworks: dict[str, str] = field(default_factory=dict)  # name -> version
    problems: list[str] = field(default_factory=list)

    def of(self, source: str) -> list[Step]:
        return [s for s in self.steps if s.source == source]

    def label(self, step: Step) -> str:
        """The step's name, qualified by its graph only when another graph has the same one."""
        if any(g.id == step.graph and g.name == step.name for g in self.graphs):
            return step.name  # an agent, in the graph named after it
        twins = {s.graph for s in self.steps if s.name == step.name and s.source == step.source}
        if len(twins) < 2:
            return step.name
        names = {g.id: g.name for g in self.graphs}
        if step.name in names.values():  # one is an agent, which goes by its plain name
            twins -= {i for i, n in names.items() if n == step.name}
        name = names.get(step.graph, step.graph)
        same = [g for g in twins if names.get(g) == name]
        return f"{name}[{step.graph}].{step.name}" if len(same) > 1 else f"{name}.{step.name}"

    def to_json(self) -> dict[str, Any]:
        return {"steps": [{**asdict(s), "label": self.label(s)} for s in self.steps],
                "graphs": [asdict(g) for g in self.graphs],
                "frameworks": self.frameworks, "problems": self.problems}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> AgentGraph:
        return cls([Step(s["graph"], s["name"], s["source"], s["visits"]) for s in data["steps"]],
                   [DeclaredGraph(**g) for g in data["graphs"]], dict(data["frameworks"]),
                   list(data["problems"]))


def _same_tool(offered: str, server: str, tool: str) -> bool:
    """Whether a tool name offered to the model is this MCP server's tool: clients add prefixes."""
    return offered in (tool, f"{server}.{tool}", f"{server}_{tool}", f"mcp__{server}__{tool}")


def build_agent_graph(events: Iterable[Event]) -> AgentGraph:
    g = AgentGraph()
    steps: dict[tuple[str, str], Step] = {}
    offered: dict[str, int] = {}  # tool name -> calls
    served: dict[tuple[str, str], int] = {}  # (MCP server, tool) -> calls
    own_tools: set[str] = set()  # tools that are declared steps
    traced: dict[tuple[str, str], int] = {}  # seen in OpenTelemetry spans: (group, name) -> times

    def step(graph: str, name: str, source: str) -> Step:
        return steps.setdefault((graph, name), Step(graph, name, source))

    for e in events:
        d = e.detail
        if e.op == "attach" and e.kind == "graph":
            g.frameworks[d["framework"]] = d.get("version", "")
        elif e.op == "problem" and e.kind == "graph":
            msg = f"{d['framework']}: {d['message']}"
            if msg not in g.problems:
                g.problems.append(msg)
        elif e.op == "declare" and e.kind == "graph":
            same = next((x for x in g.graphs if x.id == d["graph"]), None)
            if same is None:
                g.graphs.append(DeclaredGraph(d["graph"], d["name"], d["framework"], list(d["links"])))
            else:  # it grew, or a restarted process declared it again
                same.links += [link for link in d["links"] if link not in same.links]
            own_tools.update(d.get("tools", []))
            for name in d["steps"]:
                step(d["graph"], name, DECLARED)
        elif e.op == "observed" and e.kind == "graph":
            key = (d["group"], d["step"])
            traced[key] = traced.get(key, 0) + 1
        elif e.op == "named" and e.kind == "graph":
            step(d["graph"], d["step"], NAMED)
        elif e.kind == "step":  # already there, with its real source
            step(d["graph"], d["step"], NAMED).visits += e.status != "error"  # stopped by a fault: no visit
        elif e.op == "tools/list":
            for tool in d.get("tools", []):
                served.setdefault((e.boundary.split(":", 1)[1], tool), 0)
        elif e.kind == "tool" and e.tool and e.call_index > 0:
            server = e.boundary.split(":", 1)[1].removesuffix(f".{e.tool}")
            served[(server, e.tool)] = served.get((server, e.tool), 0) + 1
        elif e.kind == "model":
            for tool in d.get("tools_offered", []):
                offered.setdefault(tool, 0)
            for tool in d.get("tools_called", []):
                offered[tool] = offered.get(tool, 0) + 1

    for (server, tool), calls in served.items():
        step("tools", f"{server}.{tool}", OBSERVED).visits = calls
    for (group, name), times in traced.items():
        if group == "tools":  # the same call may also be in the model traffic
            offered[name] = max(times, offered.get(name, 0))
        elif not any(s.name == name for s in steps.values()):
            step(group, name, OBSERVED).visits = times
    for name, calls in offered.items():
        if name not in own_tools and not any(_same_tool(name, server, tool) for server, tool in served):
            step("tools", name, OBSERVED).visits = calls
    g.steps = list(steps.values())
    return g


def check_visits(g: AgentGraph, patterns: Iterable[str]) -> list[dict[str, Any]]:
    """``expect: {visits: ...}``: one pass or fail per step name or glob."""
    results = []
    for want in patterns:
        found = [s for s in g.steps if fnmatch.fnmatchcase(s.name, want)
                 or fnmatch.fnmatchcase(g.label(s), want)]
        if any(s.visits for s in found):
            message = "visited"
        elif found:
            message = "never visited; visited " + (", ".join(g.label(s) for s in g.steps if s.visits) or "none")
        else:
            message = "no such step; this agent has " + (", ".join(g.label(s) for s in g.steps) or "none")
        results.append({"name": f"visits {want}", "ok": any(s.visits for s in found), "message": message})
    return results


# --- coverage over scenarios ---------------------------------------------------------------------


def _same_graph(a: AgentGraph, ga: DeclaredGraph, b: AgentGraph, gb: DeclaredGraph) -> bool:
    """The same graph, possibly before and after an edit. Most graphs keep the framework's default
    name, so the name alone isn't enough: they must also share most of their steps."""
    if ga.id == gb.id:
        return True
    if (ga.framework, ga.name) != (gb.framework, gb.name):
        return False
    sa = {s.name for s in a.steps if s.graph == ga.id}
    sb = {s.name for s in b.steps if s.graph == gb.id}
    return len(sa & sb) >= 0.5 * max(1, len(sa | sb))


def merge(newest: AgentGraph, older: Iterable[AgentGraph]) -> AgentGraph:
    """Add up visits. ``newest`` decides which steps exist in the graphs it knows."""
    out = AgentGraph.from_json(newest.to_json())
    for old in older:
        alias = {}
        for go in old.graphs:
            match = next((gn for gn in out.graphs if _same_graph(old, go, out, gn)), None)
            if match is None:
                out.graphs.append(go)
            alias[go.id] = (match or go).id
        known = {g.id for g in newest.graphs}
        index = {(s.graph, s.name): s for s in out.steps}
        for s in old.steps:
            gid = alias.get(s.graph, s.graph)
            here = index.get((gid, s.name))
            if here is not None:
                here.visits += s.visits
            elif gid not in known:  # a step removed since then is not missing coverage
                out.steps.append(Step(gid, s.name, s.source, s.visits))
        out.frameworks = {**old.frameworks, **out.frameworks}
    return out


def _saved(path: Path, scenarios: list[str]) -> dict[str, Any]:
    try:
        return {k: v for k, v in json.loads(path.read_text()).items() if k in scenarios}
    except (FileNotFoundError, ValueError):
        return {}


def load_combined(path: Path, scenarios: list[str]) -> AgentGraph | None:
    """The map over all recorded scenarios, or None if nothing has been recorded."""
    graphs = [AgentGraph.from_json(v) for v in reversed(_saved(path, scenarios).values())]
    return merge(graphs[0], graphs[1:]) if graphs else None


def save_and_combine(path: Path, scenario: str, graph: AgentGraph, scenarios: list[str]
                     ) -> tuple[AgentGraph, list[str]]:
    """Store this scenario's map; return the map over all recorded scenarios, and their names."""
    saved = _saved(path, scenarios)
    saved.pop(scenario, None)
    older = [AgentGraph.from_json(v) for v in reversed(saved.values())]  # most recent first
    saved[scenario] = graph.to_json()
    path.write_text(json.dumps(saved, indent=1))
    return merge(graph, older), [s for s in scenarios if s in saved]


def coverage(combined: AgentGraph, here: AgentGraph, recorded: list[str], scenarios: list[str],
             minimum: float, on_low: str) -> dict[str, Any]:
    """The coverage section of a report. ``low`` drives the warning, ``failed`` the gate."""
    declared = combined.of(DECLARED)
    tools = [s for s in combined.of(OBSERVED) if s.graph == "tools"]
    sources = {g.framework for g in combined.graphs}
    reached = [s for s in declared if s.visits]
    share = len(reached) / len(declared) if declared else None
    low = share is not None and share < minimum
    complete = len(recorded) == len(scenarios)
    return {
        "basis": DECLARED if declared else OBSERVED,
        "frameworks": {n: v for n, v in combined.frameworks.items() if n in sources},
        "agents_seen": [s.name for s in combined.of(OBSERVED) if s.graph == "agents"],
        "steps": len(declared), "reached": len(reached), "share": share,
        "reached_here": sum(1 for s in here.of(DECLARED) if s.visits),
        "never_reached": [combined.label(s) for s in declared if not s.visits],
        "named_never_reached": [combined.label(s) for s in combined.of(NAMED) if not s.visits],
        "tools": len(tools), "unused_tools": [s.name for s in tools if not s.visits],
        "scenarios_recorded": recorded, "scenarios": scenarios,
        "min": minimum, "on_low": on_low, "low": low,
        # Judged only once every scenario has been recorded, or the first one run would always fail.
        "failed": low and on_low == "fail" and complete,
        "problems": combined.problems,
    }
