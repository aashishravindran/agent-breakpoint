"""``agent-breakpoint scenarios``: one draft per step that no scenario reaches.

A graph shows that a step exists and what leads to it. It doesn't show which input gets there, or
what the right outcome is, so drafts go to their own file and never run from it.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from agent_breakpoint.agentgraph import DECLARED, AgentGraph, Step
from agent_breakpoint.config import Config

HEADER = """\
# Drafts from `agent-breakpoint scenarios`: one for each step no scenario reaches yet.
# This file is never run. Fill in the TODOs, then move a draft under `scenarios:` in your config.
"""


def _leads_here(g: AgentGraph, step: Step) -> str:
    """The links into a step, in words."""
    graph = next((x for x in g.graphs if x.id == step.graph), None)
    visited = {(s.graph, s.name) for s in g.steps if s.visits}
    ways = []
    for source, target, conditional in graph.links if graph else []:
        if target == step.name and source != step.name:
            if source.startswith("__"):
                seen = ""
            elif (step.graph, source) not in visited:
                seen = " (not reached either)"
            elif conditional:
                seen = " (reached)"
            else:  # nothing chose another way, so the run ended or is waiting to be resumed
                seen = " (reached, but the run stopped or paused before this step)"
            ways.append(f"{'one choice of' if conditional else 'next after'} {source}{seen}")
    return "; ".join(ways)


def draft(g: AgentGraph, step: Step, cfg: Config) -> str:
    label = g.label(step)
    lines = [f"  - name: reach-{label}"]
    if ways := _leads_here(g, step):
        lines.append(f"    # {label} comes from: {ways}")
    lines.append(f"    task: {{prompt: {json.dumps(f'TODO: an input that makes the agent use {label}')}}}")
    if cfg.args:
        lines.append(f"    # args: {{...}}   # or change what it is called with: {', '.join(cfg.args)}")
    lines += [f"    expect: {{visits: {json.dumps(label)}}}",
              "    # TODO invariants: what must be true afterwards? Reaching a step doesn't make it right."]
    return "\n".join(lines) + "\n"


def write_drafts(path: Path, g: AgentGraph, cfg: Config) -> tuple[int, int]:
    """Add missing drafts to ``path``, leaving what is there as it is. Returns (added, already there)."""
    text = path.read_text() if path.exists() else ""
    existing = {s["name"] for s in (yaml.safe_load(text) or {}).get("scenarios") or []}
    existing |= {s.name for s in cfg.scenarios}
    todo = [s for s in g.of(DECLARED) if not s.visits]
    new = [s for s in todo if f"reach-{g.label(s)}" not in existing]
    if new:
        body = "\n".join(draft(g, s, cfg) for s in new)
        path.write_text(text.rstrip("\n") + "\n\n" + body if text else f"{HEADER}\nscenarios:\n{body}")
    return len(new), len(todo) - len(new)
