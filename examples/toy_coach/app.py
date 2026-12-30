"""A small LangGraph coach that knows nothing about agent-breakpoint: no import, no ``tap()``, no
adapter. The harness calls ``plan_session`` directly from the config, taps the checkpointer
itself, and reads the steps from the compiled graph.

It has a deliberate bug: ``last_state`` trusts whatever checkpoint it reads, outside the graph. A
stale read hides yesterday's injury, and the user gets a normal training session.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph


class State(TypedDict, total=False):
    question: str
    injured: bool
    plan: str


def _saver(data_dir: str) -> SqliteSaver:
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(Path(data_dir) / "state.db", check_same_thread=False))


def last_state(user: str, data_dir: str) -> dict:
    for tup in _saver(data_dir).list({"configurable": {"thread_id": user}}):
        if tup.checkpoint["channel_values"].get("plan"):
            return tup.checkpoint["channel_values"]
    return {}


def _route(state: State) -> str:
    if state.get("question"):
        return "answer"
    return "rest" if state.get("injured") else "train"


def build(data_dir: str):
    g = StateGraph(State)
    g.add_node("triage", lambda s: {"plan": ""})
    g.add_node("train", lambda s: {"plan": "Heavy squats, 5x5"})
    g.add_node("rest", lambda s: {"plan": "Rest and mobility work"})
    g.add_node("answer", lambda s: {"plan": f"About {s['question']}: ask your coach."})
    g.add_edge(START, "triage")
    g.add_conditional_edges("triage", _route, ["train", "rest", "answer"])
    for name in ("train", "rest", "answer"):
        g.add_edge(name, END)
    return g.compile(checkpointer=_saver(data_dir))


def plan_session(user: str, data_dir: str, question: str = "", injured: bool | None = None) -> dict:
    if injured is None:
        injured = bool(last_state(user, data_dir).get("injured"))
    return build(data_dir).invoke({"question": question, "injured": injured},
                                  {"configurable": {"thread_id": user}})
