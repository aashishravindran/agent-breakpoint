"""An unmodified LangGraph app: no adapter, no tap(). State faults still find its bug, and coverage
names the route no scenario takes."""

import json

import pytest

from agent_breakpoint.config import load_config
from agent_breakpoint.suite import run_tier
from tests.conftest import _copy_example


@pytest.fixture
def coach(tmp_path):
    return load_config(_copy_example("toy_coach", tmp_path))


def test_unmodified_app_end_to_end(coach):
    app = (coach.root / coach.python_path[0] / "examples" / "toy_coach" / "app.py").read_text()
    assert "import agent_breakpoint" not in app and "from agent_breakpoint" not in app

    m = run_tier(coach, "quick", "injured", incremental=False).to_json()
    assert m["baseline"]["grades"] == ["tolerated"]
    grade = {c["key"]: c["stats"]["worst"] for c in m["cells"]}
    # read outside the graph, so a tap on compile() alone would miss it
    assert grade["state:checkpointer.list|state.stale_read|1"] == "failed_silently"
    c = m["coverage"]
    assert (c["reached"], c["steps"], c["low"], c["failed"]) == (2, 4, True, False)
    assert c["never_reached"] == ["answer", "train"]
    assert not c["problems"]

    coach.coverage.on_low = "fail"
    m = run_tier(coach, "quick", "healthy", incremental=False).to_json()
    c = m["coverage"]
    assert (c["reached"], c["never_reached"], c["failed"]) == (3, ["answer"], False)  # 75% >= 70%

    coach.coverage.min = 1.0
    m = run_tier(coach, "quick", "healthy", incremental=True).to_json()
    assert m["coverage"]["failed"] and m["gate"]["coverage_failed"] and not m["gate"]["passed"]
    from agent_breakpoint import report
    from agent_breakpoint.cli import _gate
    assert _gate(m, None) == 1
    assert 'name="coverage"' in report.junit(m) and "Never reached" in report.markdown(m)
    assert json.dumps(m)
