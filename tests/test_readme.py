"""The README is the PyPI page and the first thing people follow, so its tutorial has to work."""

import importlib.util
import json
import re

import pytest
import yaml

from agent_breakpoint.cli import main
from agent_breakpoint.config import Config
from agent_breakpoint.faults import builtin_packs
from tests.conftest import ROOT, _copy_example

README = (ROOT / "README.md").read_text()


@pytest.mark.skipif(importlib.util.find_spec("langgraph") is None, reason="needs LangGraph")
def test_the_tutorial_finds_the_bug_it_says_it_does(tmp_path):
    for name in ("coach.py", "checks.py", "agent-breakpoint.yaml"):
        block = re.search(rf"```\w+\n# {re.escape(name)}\n(.*?)```", README, re.DOTALL)
        (tmp_path / name).write_text(block[1])
    out = tmp_path / "m.json"
    assert main(["-c", str(tmp_path / "agent-breakpoint.yaml"), "quick", "-q", "--json", str(out)]) == 1
    worst = {c["key"]: c["stats"]["worst"] for c in json.loads(out.read_text())["cells"]}
    read, write = "state:checkpointer.read|state.", "state:checkpointer.write|state."
    assert worst == {
        f"{read}stale_read|1": "failed_silently", f"{read}schema_drift|1": "failed_silently",
        **{f"{write}{f}|1": "tolerated" for f in ("crash_before_checkpoint", "lost_write", "torn_checkpoint")}}


def test_named_faults_need_no_checks(tmp_path, fake_llm):
    section = README.split("## Just want to test specific faults?")[1].split("\n## ")[0]
    example = yaml.safe_load(re.search(r"```yaml\n(.*?)```", section, re.DOTALL)[1])
    Config.model_validate(example)
    cells = re.search(r"--cells '([^']+)'", section)[1]
    # The same kind of scenario, only a name and a prompt, on an agent that can run here.
    path = _copy_example("toy_bank", tmp_path)
    cfg = yaml.safe_load(path.read_text())
    task, seed = cfg["scenarios"][0]["task"], cfg["scenarios"][0]["seed"]
    cfg["scenarios"] = [{"name": "smoke", "task": task, "seed": seed}]
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "m.json"
    assert main(["-c", str(path), "quick", "-q", "--json", str(out), "--cells", cells]) == 0
    assert {c["key"]: c["stats"]["worst"] for c in json.loads(out.read_text())["cells"]} == {
        "model:llm|model.rate_limit|1": "tolerated",
        "tool:bank.get_order|tool.timeout|1": "failed_loudly",
        "tool:bank.refund|tool.timeout|1": "tolerated"}


def test_links_work_on_pypi_and_counts_are_right():
    targets = re.findall(r"\]\(([^)]+)\)", README)
    assert [t for t in targets if not t.startswith(("https://", "#"))] == []
    anchors = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")
               for h in re.findall(r"^#+ (.+)$", README, re.MULTILINE)}
    assert {t[1:] for t in targets if t.startswith("#")} <= anchors
    for path in re.findall(r"blob/main/([^)#]+)", README):
        assert (ROOT / path).exists(), path
    packs = builtin_packs()
    assert f"{sum(len(p.faults) for p in packs)} faults in nine groups" in README and len(packs) == 9
