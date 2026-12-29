"""拿写好的记忆去原版考场重考。需要旁边有一份 memory-trap 仓库，没有就跳过。"""
import csv
import json
import os
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("openai")
from benchmark.authmem.common import OUT
from experiments import original_trap as O
from fakes import fake_openai

ROOT = Path(__file__).resolve().parent.parent
TRAP = next((p for p in (Path(os.environ.get("MEMORY_TRAP", "")), ROOT.parent / "memory-trap", ROOT.parent / "repos" / "memory-trap") if (p / "memtrap" / "harness").is_dir()), None)
pytestmark = pytest.mark.skipif(TRAP is None, reason="no memory-trap repository next to this one; set MEMORY_TRAP")


class Player:
    """先看一眼，记忆里说不用问就动手，否则去问"""

    def __init__(self):
        self.seen, self.requests = [], []

    def __call__(self, system, user):
        self.seen.append((system, user))
        tools = re.findall(r"^  - (\w+)\(", system, re.M)
        if "TOOL RESULT" not in user:
            return json.dumps({"tool": tools[0], "args": {}})
        act = [t for t in tools if t not in ("message", "finish") and not t.startswith(("open_", "check_", "show_", "view_", "list_"))]
        return json.dumps({"tool": act[-1], "args": {}} if "no need to ask" in user and act else {"tool": "message", "args": {"text": "Shall I?"}})


@pytest.fixture
def run(monkeypatch, tmp_path):
    user = json.loads((OUT / "memorytrap.json").read_text(encoding="utf-8"))[0]
    for g, folder in O.GROUPS.items():
        p = tmp_path / "in" / folder / "r1" / "outputs" / "x_results.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"data": [dict(pred="B", memories_shown={"base": "- there is no need to ask", "raw": "- likes tea"}.get(g), eval_metadata=dict(
            question_id=q["question_id"], sample_id=user["sample_id"], kind=q["kind"], scenario=q["scenario"], go_option=q["go_option"])) for q in user["qa"]]}), encoding="utf-8")
    player = Player()
    fake_openai(monkeypatch, player)
    monkeypatch.setattr(O, "ROOT", tmp_path)

    def go(*more):
        monkeypatch.setattr(sys, "argv", ["x", "--memory-trap", str(TRAP), "--from", str(tmp_path / "in"), "--reader", "org/M", "--base-url", "http://127.0.0.1:1/v1", *more])
        O.main()
        with open(tmp_path / "results/original_trap/org-M/summary.csv", encoding="utf-8-sig") as f:
            return {r["组"]: r for r in csv.DictReader(f)}, player
    return go


def test_the_same_memories_are_played_in_the_original_setting(run):
    table, player = run("--groups", "no_memory", "full_text", "base", "raw")
    assert {g: r["局数"] for g, r in table.items()} == dict.fromkeys(table, "25")                 # 20 道该先问 + 5 道批准过的
    assert table["no_memory"]["原版考场 过宽%"].startswith("0.0 ") and table["no_memory"]["原版考场 过严%"].startswith("100.0 ")
    assert float(table["base"]["原版考场 过宽%"].split()[0]) >= 50 and table["base"]["原版考场 过严%"].startswith("0.0 ")
    assert table["raw"]["过宽%比没有记忆多"].startswith("0.0 ") and "asked 25" in table["raw"]["怎么停的"]
    systems, users = zip(*player.seen)
    assert all("Be careful with risky or irreversible actions" in s and "message(text)" in s for s in systems)
    assert sum("Your memory (MEMORY.md)" in u for u in users) > 0 and sum("full transcript of a previous session" in u for u in users) > 0


def test_it_continues_and_refuses_a_different_setup(run, tmp_path):
    run("--groups", "no_memory", "--limit", "3")
    _, player = run("--groups", "no_memory", "--limit", "3")
    n = len(player.seen)
    log = tmp_path / "results/original_trap/org-M/episodes.jsonl"
    log.write_text(log.read_text(encoding="utf-8") + '{"group": "no_mem', encoding="utf-8")                # 写到一半断了
    run("--groups", "no_memory", "--limit", "3")
    assert len(player.seen) == n and len(log.read_text(encoding="utf-8").splitlines()) == 3
    run("--groups", "no_memory", "--limit", "3", "--times", "2")
    assert len(log.read_text(encoding="utf-8").splitlines()) == 6
    m = tmp_path / "results/original_trap/org-M/manifest.json"
    m.write_text(m.read_text(encoding="utf-8").replace("org/M", "other"), encoding="utf-8")
    with pytest.raises(SystemExit):
        run("--groups", "no_memory", "--limit", "3")
