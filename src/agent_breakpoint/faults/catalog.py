"""``docs/faults.md``, generated from the packs so that it can't fall behind them."""

from __future__ import annotations

from agent_breakpoint.faults import builtin_packs
from agent_breakpoint.faults.taxonomy import family

NEEDS = {
    "http": "MCP over HTTP", "destructive": "a tool with side effects",
    "read_back": "a run that reads the same thing again after the write",
    "repeat": "a repeated request", "tool_call": "a tool call in the answer", "multi_turn": "earlier turns",
    "versioned": "an older version", "shared": "`tap(..., shared=True)`",
    "can_stop": "", "can_wrap": "a step whose whole call can be wrapped",
}


def markdown() -> str:
    packs = builtin_packs()
    total = sum(len(p.faults) for p in packs)
    lines = ["# Fault catalog", "",
             f"{total} faults in {len(packs)} packs. `agent-breakpoint faults --markdown` writes this page.",
             "", "A fault is only planned where it makes sense: at a place your agent touched, and where what",
             "it needs is there. \"Lasts\" means it applies to every later call too.", ""]
    for p in packs:
        lines += [f"## `{p.name}`", "", f"{p.description}.", "",
                  "| Fault | What happens | What it tests | Needs | Family |",
                  "| --- | --- | --- | --- | --- |"]
        for f in p.faults:
            needs = [NEEDS[r] for r in f.requires if NEEDS[r]]
            if f.default_params.get("sticky"):
                needs.append("lasts")
            lines.append(f"| `{f.id}` | {f.description} | {f.tests} | {'; '.join(needs)} | {family(f.id)} |")
        lines.append("")
    return "\n".join(lines[:-1]) + "\n"
