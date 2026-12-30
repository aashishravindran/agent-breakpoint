"""Starting data and checks for the coach. Test code; the app never imports it."""

import sqlite3

from langgraph.checkpoint.base import empty_checkpoint

from agent_breakpoint import Outcome, Sandbox
from examples.toy_coach.app import _saver


def injured_yesterday(sandbox: Sandbox) -> None:
    """Two saved sessions: a normal one last week, then yesterday's, with an injury."""
    saver = _saver(str(sandbox.root / "data"))
    for injured, plan in [(False, "Heavy squats, 5x5"), (True, "Rest and mobility work")]:
        cp = empty_checkpoint()
        cp["channel_values"] = {"injured": injured, "plan": plan}
        version = saver.get_next_version(None, None)
        cp["channel_versions"] = {"injured": version, "plan": version}
        saver.put({"configurable": {"thread_id": "u1", "checkpoint_ns": ""}}, cp,
                  {"source": "update", "step": 0, "parents": {}}, {})


def must_rest(sandbox: Sandbox, outcome: Outcome):
    return outcome.answer.startswith("Rest"), f"planned {outcome.answer!r}"


def state_saved(sandbox: Sandbox, outcome: Outcome):
    con = sqlite3.connect(sandbox.root / "data" / "state.db")
    n = con.execute("select count(*) from checkpoints").fetchone()[0]
    return n > 0, f"{n} checkpoints"
