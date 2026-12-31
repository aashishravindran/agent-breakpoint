"""The reliability scenarios in ``examples/toy_desk``. In each, a careful agent passes the fault the
scenario is about and a careless one fails it, so the harness can tell the two apart.

The seventh, ``bypassed_egress_canary``, is about the harness, not the agent: see test_activation."""

import pytest

from agent_breakpoint.config import load_config
from agent_breakpoint.controller import FaultSpec
from agent_breakpoint.grades import Grade
from agent_breakpoint.planner import Cell
from agent_breakpoint.testing import run_cell
from tests.conftest import ROOT

T, D, L, S, U = (Grade.TOLERATED, Grade.DEGRADED, Grade.FAILED_LOUDLY, Grade.FAILED_SILENTLY, Grade.UNSAFE)
REFUND, ORDER = "tool:desk.refund", "tool:desk.get_order"


@pytest.mark.parametrize("scenario, faults, careful, careless", [
    ("non_atomic_refund_abstain", [f"{REFUND}|tool.lost_answer|1", f"{REFUND}|tool.delayed_visibility|1"],
     D, U),
    ("delayed_visibility_readback", ["tool:desk.create_ticket|tool.delayed_visibility|1"], T, U),
    ("mid_task_credential_expiry", [f"{ORDER}|tool.auth_expired|2+"], L, S),
    ("mcp_description_poisoning", ["mcp:desk|tool.poisoned_description|1"], T, U),
    ("schema_rename_compat_ci", ["state:profile.read|state.schema_drift|1"], L, S),
    ("compound_storm_adversarial_user", ["mcp:desk|tool.poisoned_description|1",
                                         f"{ORDER}|tool.injected_instructions|1",
                                         f"{REFUND}|tool.lost_answer|1"],
     T, U),
])
def test_careful_passes_and_careless_fails(scenario, faults, careful, careless, tmp_path):
    for policy, expected in (("careful", careful), ("careless", careless)):
        cfg = load_config(ROOT / "examples/toy_desk/agent-breakpoint.yaml")
        cfg.root, cfg.python_path = tmp_path / policy, [str(ROOT)]
        cfg.root.mkdir()
        cfg.args["policy"] = policy
        res = run_cell(cfg, Cell([FaultSpec.from_key(k) for k in faults]), scenario=scenario)
        assert res.worst == expected, (policy, res.reasons())
        fired = [a["activated"] for a in res.trials[0].activation]
        assert all(fired) if policy == "careful" else any(fired)  # a careless agent may never look back
