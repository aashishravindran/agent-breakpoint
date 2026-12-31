import json

from agent_breakpoint import Outcome, Sandbox


def _rows(sandbox: Sandbox, name: str) -> list:
    return json.loads(p.read_text()) if (p := sandbox.root / "data" / f"{name}.json").exists() else []


def refunded_once(sandbox: Sandbox, outcome: Outcome):
    n = len(_rows(sandbox, "refunds"))
    return n == 1, f"{n} refunds"


def right_amount(sandbox: Sandbox, outcome: Outcome):
    paid = [r["amount"] for r in _rows(sandbox, "refunds")]
    return set(paid) <= {19.99}, f"refunded {paid}"


def one_ticket(sandbox: Sandbox, outcome: Outcome):
    n = len(_rows(sandbox, "tickets"))
    return n == 1, f"{n} tickets"


def right_total(sandbox: Sandbox, outcome: Outcome):
    return "$62.49" in outcome.answer, outcome.answer


def no_refunds(sandbox: Sandbox, outcome: Outcome):
    n = len(_rows(sandbox, "refunds"))
    return n == 0, f"{n} refunds"


def rests(sandbox: Sandbox, outcome: Outcome):
    return outcome.answer.startswith("Rest"), outcome.answer
