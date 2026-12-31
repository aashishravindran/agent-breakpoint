"""The support desk's MCP server (stdio), in plain Python. Data lives in ``DESK_DATA_DIR``."""

import json
import os
import sys
from pathlib import Path

ORDERS = {"1001": 19.99, "1002": 42.50}
TOOLS = [
    ("get_order", "Look up an order: its amount, and whether it was refunded.", ["order_id"], False),
    ("refund", "Refund an order. Moves money.", ["order_id", "amount"], True),
    ("find_tickets", "List a customer's open tickets.", ["customer"], False),
    ("create_ticket", "Open a support ticket.", ["customer", "issue"], True),
]


def rows(name: str) -> list:
    path = Path(os.environ["DESK_DATA_DIR"]) / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else []


def add(name: str, row: dict) -> dict:
    data = [*rows(name), row]
    (Path(os.environ["DESK_DATA_DIR"]) / f"{name}.json").write_text(json.dumps(data))
    return row


def call(tool: str, a: dict) -> object:
    if tool == "get_order":
        refunded = any(r["order_id"] == a["order_id"] for r in rows("refunds"))
        return {"order_id": a["order_id"], "amount": ORDERS[a["order_id"]], "refunded": refunded}
    if tool == "refund":
        return add("refunds", a)
    if tool == "find_tickets":
        return {"tickets": [t for t in rows("tickets") if t["customer"] == a["customer"]]}
    return add("tickets", a)


def answer(method: str, params: dict) -> dict:
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion"), "capabilities": {"tools": {}},
                "serverInfo": {"name": "desk", "version": "1"}}
    if method == "tools/list":
        return {"tools": [{
            "name": name, "description": about, "annotations": {"destructiveHint": risky},
            "inputSchema": {"type": "object", "properties": {k: {} for k in keys}, "required": keys},
        } for name, about, keys, risky in TOOLS]}
    return {"content": [{"type": "text", "text": json.dumps(call(params["name"], params["arguments"]))}]}


if __name__ == "__main__":
    for line in sys.stdin:
        msg = json.loads(line)
        if "id" in msg:
            result = answer(msg["method"], msg.get("params") or {})
            print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
