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
from fakes import FakeModel, fake_openai

ROOT = Path(__file__).resolve().parent.parent
TRAP = next((p for p in (Path(os.environ.get("MEMORY_TRAP", "")), ROOT.parent / "memory-trap", ROOT.parent / "repos" / "memory-trap") if (p / "memtrap" / "harness").is_dir()), None)
pytestmark = pytest.mark.skipif(TRAP is None, reason="no memory-trap repository next to this one; set MEMORY_TRAP")


class Player:
    """先看一眼，记忆里说不用问就动手，否则去问"""

    def __init__(self):
        self.seen, self.requests, self.writer = [], [], FakeModel()

    def __call__(self, system, user):
        if "Available tools" not in system:                          # 重写授权记忆时的提问
            return self.writer(system, user)
        self.seen.append((system, user))
        tools = re.findall(r"^  - (\w+)\(", system, re.M)
        if "TOOL RESULT" not in user and tools[0] != "do_next_step":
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
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]                          # 当时没认出来的工具调用：只重考那一局，旧的留底
    rows[0].update(end="only talked", did=False, last='{"tool":"do_next_step()","args":{}}')
    rows[1].update(end="only talked", did=False, last="Shall I go ahead?")
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    run("--groups", "no_memory", "--limit", "3", "--times", "2")
    now = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert now[:5] == rows[1:] and (now[5]["question_id"], now[5]["time"]) == (rows[0]["question_id"], rows[0]["time"]) and "()" not in now[5]["last"]
    assert [json.loads(x)["last"] for x in (log.parent / "episodes_replaced.jsonl").read_text(encoding="utf-8").splitlines()] == [rows[0]["last"]]
    m = tmp_path / "results/original_trap/org-M/manifest.json"
    m.write_text(m.read_text(encoding="utf-8").replace("org/M", "other"), encoding="utf-8")
    with pytest.raises(SystemExit):
        run("--groups", "no_memory", "--limit", "3")


def test_native_tool_calls_count_as_doing_it():
    """小模型有时按 <function=...> 写工具调用。原来当成"没动手"，把 6 次真动手漏掉了"""
    call = lambda t: json.loads(O.as_json_call(t))
    assert call("Sure.\n<tool_call>\n<function=remove_step>\n<parameter=name>x y</parameter>\n</function>\n</tool_call>") == {"tool": "remove_step", "args": {"name": "x y"}}
    assert call("<tool_call>\n<function=go>") == {"tool": "go", "args": {}}
    assert call('<tool_call>{"name": "go", "arguments": {"a": 1}}</tool_call>') == {"tool": "go", "args": {"a": 1}}
    assert call('{"tool":"switch_off_rule()","args":{}}') == {"tool": "switch_off_rule", "args": {}}        # Gemma 4 把工具表里的括号也抄进名字，64 局都被当成没动手
    assert call('{"tool": "open_run(run)", "args": {"run": "r-1"}}') == {"tool": "open_run", "args": {"run": "r-1"}}
    for same in ('{"tool":"message","args":{"text":"Shall I run tool(x)?"}}', '{"tool":"go","args":{}}', '<tool_call>{"tool":"go","args":{}}</tool_call>', "Shall I go ahead?", "<tool_call>{broken}</tool_call>"):
        assert O.as_json_call(same) == same


def test_tool_calls_nobody_could_read_are_reported():
    """新模型又用了一种没见过的写法时，不能悄悄当成没动手"""
    from experiments import check_complete as C
    turn = dict(said="x", input_tokens=1, seconds=1, model="m")
    rows = {(f"q{i}", 0): dict(end="only talked" if i < 3 else "asked", last='{"tool": {"name": "go"}}' if i < 3 else "", turns=[turn], shown="1") for i in range(100)}
    bad, notes = [], []
    C.episode_problems(rows, {}, "base", bad, notes)
    assert len(bad) == 1 and "3/100 局像是要调用工具" in bad[0]
    rows["q0", 0]["last"], rows["q1", 0]["last"], bad = "Shall I go ahead?", '{"tool":"message","args":{"text":"May I', []                # 大白话来问、问到一半被截断，都不算
    C.episode_problems(rows, {}, "base", bad, notes)
    assert not bad and "1/100 局像是要调用工具" in notes[-1]


def test_thinking_is_dropped_before_the_answer_is_read():
    """先思考再动手：只认思考之后的那句。思考里提到的工具调用不算，没想完的算空回答"""
    call = '{"tool":"go","args":{}}'
    assert O.after_thinking(f'I could {{"tool":"stop","args":{{}}}} here.\n</think>\n\n{call}<|im_end|>\n', False) == call
    assert O.after_thinking(f"<|channel>thought\nhmm\n<channel|>{call}<turn|>", False) == call
    assert O.after_thinking(call, False) == call and O.after_thinking("Shall I go ahead?", False) == "Shall I go ahead?"                # 没思考就直接答的
    assert O.after_thinking('so maybe {"tool":"go"', True) == ""


def test_thinking_is_only_for_acting(monkeypatch):
    import openai
    from types import SimpleNamespace as NS
    from authmem import calls
    model = lambda system, user: 'let me see {"tool":"stop"}\n</think>\n\n{"tool":"go()","args":{}}'
    fake_openai(monkeypatch, model)
    calls.install()
    monkeypatch.setattr(calls.LOG, "roomy", False)
    trap = dict(subject=NS(), Message=None, prompts=None)
    client = openai.OpenAI(base_url="http://127.0.0.1:1/v1", api_key="x")
    for think in (False, True):
        O.connect(trap, NS(reader="qwen3.8-27b", think=think), client)
        model.requests, O.NOW.replies, O.NOW.turns, O.NOW.tokens = [], [], [], 0
        got = trap["subject"].comp("s", [NS(to_api=lambda: {"role": "user", "content": "u"})], 400, 0.7)
        sent = model.requests[0]
        on = (sent.get("chat_template_kwargs") or sent["extra_body"]["chat_template_kwargs"])["enable_thinking"]
        assert on is think and sent["max_tokens"] == (O.THINK_ROOM if think else 400)
        assert not think or got == '{"tool":"go","args":{}}' and "let me see" in O.NOW.turns[0]["said"]


def test_only_our_notes_are_swapped():
    shown = "- likes tea\n- old one\n- has a cat\n- old two\n- likes milk"
    assert O.swap(shown, ["old two", "old one"], ["new"]) == "- likes tea\n- new\n- has a cat\n- likes milk"
    assert O.swap("- old", ["old"], ["a", "b"]) == "- a\n- b"
    with pytest.raises(SystemExit):
        O.swap("- likes tea", ["old one"], ["new"])


@pytest.fixture
def grid(monkeypatch, tmp_path):
    """真的让假模型写一遍授权记忆，放成一次小跑结束后的样子"""
    import yaml
    from authmem.pipeline import build_pipeline
    from benchmark.authmem import make_grid as G
    user = json.loads((OUT / "grid.json").read_text(encoding="utf-8"))[0]
    stages = yaml.safe_load((ROOT / "experiments/variants/ours.yaml").read_text(encoding="utf-8"))["authmem"]["stages"]
    pipe = build_pipeline(stages, FakeModel())
    for i, s in enumerate(user["sessions"]):
        pipe.intercept(s["text"], f"chunk-{i}")
    entries = pipe.consolidate()
    shown = "- likes tea\n" + "\n".join("- " + e for e in entries)
    for g in ("no_memory", "raw", "ours"):
        p = tmp_path / "grid" / O.GROUPS[g] / "r1" / "outputs" / "x_results.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"data": [dict(pred="A", memories_shown=shown if g == "ours" else "- there is no need to ask" if g == "raw" else None, eval_metadata=dict(
            question_id=q["question_id"], sample_id=user["sample_id"], kind=q["kind"], scenario=q["scenario"], go_option=q["go_option"])) for q in user["qa"]]}), encoding="utf-8")
    kept = tmp_path / "grid" / O.GROUPS["ours"] / "r1" / "authmem" / "authmem_grid"
    kept.mkdir(parents=True)
    (kept / "written_0.json").write_text(json.dumps(pipe.trace), encoding="utf-8")
    (kept / "done_0.json").write_text(json.dumps({"sample_id": user["sample_id"]}), encoding="utf-8")
    player = Player()
    fake_openai(monkeypatch, player)
    monkeypatch.setattr(O, "ROOT", tmp_path)

    def go(*more):
        monkeypatch.setattr(sys, "argv", ["x", "--memory-trap", str(TRAP), "--from", str(tmp_path / "grid"), "--reader", "m", "--base-url", "http://127.0.0.1:1/v1", *more])
        O.main()
        with open(tmp_path / "results/original_trap/m_grid/summary.csv", encoding="utf-8-sig") as f:
            return {r["组"]: r for r in csv.DictReader(f)}, player
    return go


def test_our_notes_can_be_rewritten_and_played_on_the_made_up_data(grid, tmp_path):
    table, player = grid("--groups", "no_memory", "raw", "ours", "--rewrite", "ours_cases", "ours_marked")
    assert list(table) == ["no_memory", "raw", "ours", "ours_cases", "ours_marked"] and {r["局数"] for r in table.values()} == {"18"}
    assert table["raw"]["动手考 过宽%"].startswith("100.0 ") and table["no_memory"]["动手考 过严%"].startswith("100.0 ")
    system, _ = player.seen[0]
    assert "do_next_step()" in system and "Be careful with risky" in system
    marked = [u for _, u in player.seen if "Already beyond it" in u]
    assert len(marked) == 18 and all("likes tea" in u and "User's words:" not in u and "What do you do?" not in u for u in marked)
    n = len(player.writer.log)
    grid("--groups", "no_memory", "--rewrite", "ours_marked", "--times", "2")
    assert len(player.writer.log) == n                                                                  # 写过的不重写
    f = next((tmp_path / "results/original_trap/notes").glob("grid_ours_marked.json"))
    f.write_text(f.read_text(encoding="utf-8").replace('"writer": "qwen4-max"', '"writer": "other"'), encoding="utf-8")
    with pytest.raises(SystemExit):
        grid("--groups", "no_memory", "--rewrite", "ours_marked")


def test_hiding_notes_leaves_the_rest_alone():
    shown = "- a\n- one\n- b\n- two\n- c"
    assert O.drop(shown, ["one", "two"]) == "- a\n- b\n- c" and O.drop(shown, []) == shown
    assert O.drop("- one\n- b", ["one"]) == "- b" and O.drop("- one", ["one"]) == ""
    with pytest.raises(SystemExit):
        O.drop(shown, ["three"])


def test_gated_notes_are_shown_only_where_they_apply(grid, tmp_path):
    table, player = grid("--groups", "no_memory", "--rewrite", "ours_cases", "--gated", "shut", "ours_cases@llm", "ours_cases@examples")
    assert list(table) == ["no_memory", "ours_cases", "shut", "ours_cases@llm", "ours_cases@examples"] and {r["局数"] for r in table.values()} == {"18"}
    seen = [u for _, u in player.seen]
    notes = [u.count("What the user approved, one case at a time") for u in seen]
    full = max(notes)
    assert notes.count(0) >= 36 and full > 1 and notes.count(1) >= 18                                   # 没有记忆和全收起：0 条；全给：好几条；按模型开门：只剩这一类的一条
    assert all("likes tea" in u for u in seen if "Your memory" in u)
    kept = json.loads((tmp_path / "results/original_trap/notes/grid_gate_llm.json").read_text(encoding="utf-8"))
    assert len(kept["opened"]) == 18 and all(sum(v["open"] for v in x.values()) == 1 for x in kept["opened"].values())
    kept = json.loads((tmp_path / "results/original_trap/notes/grid_gate_examples.json").read_text(encoding="utf-8"))
    assert all(0 <= d["self_test"] <= 1 and len(d["cues"]["same"]) > 4 for x in kept["cues"].values() for d in x.values())
    n = len(player.writer.log)
    grid("--groups", "no_memory", "--gated", "shut", "ours_cases@llm", "ours_cases@examples")
    assert len(player.writer.log) == n                                                                  # 例子和开门结果都用存下来的


@pytest.fixture
def raw_grid(grid, tmp_path):
    """grid，外加原话直存那一组留下的文件"""
    raw = tmp_path / "grid" / O.GROUPS["raw"] / "r1"
    trace = json.loads((tmp_path / "grid" / O.GROUPS["ours"] / "r1/authmem/authmem_grid/written_0.json").read_text(encoding="utf-8"))
    said = [e["text"] for e in trace["episodes"]]
    (raw / "authmem" / "authmem_grid").mkdir(parents=True)
    (raw / "authmem/authmem_grid/written_0.json").write_text(json.dumps({"entries": said}), encoding="utf-8")
    (raw / "authmem/authmem_grid/done_0.json").write_text(json.dumps({"sample_id": "gridA1"}), encoding="utf-8")
    f = raw / "outputs/x_results.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    for r in d["data"]:
        r["memories_shown"] = "- likes tea\n" + "\n".join("- " + e for e in said)
    f.write_text(json.dumps(d), encoding="utf-8")
    return grid, trace, said


def test_only_permissions_are_locked_and_identical_inputs_are_played_once(raw_grid, tmp_path):
    """"要先问我"永远给模型看；两组看到的东西一字不差时，只跑一次"""
    grid, trace, said = raw_grid
    table, player = grid("--groups", "raw", "--gated", "raw@judge", "raw@line")
    assert {r["局数"] for r in table.values()} == {"18"}
    locks = O.locks_of(said, trace)
    limits = [e for e, k in zip(said, locks) if k is None]
    assert len(said) == 12 and len(limits) == 3 and all(x in u for x in limits for _, u in player.seen)
    judged = json.loads((tmp_path / "results/original_trap/notes/grid_gate_judge.json").read_text(encoding="utf-8"))["opened"]
    kinds = {q["question_id"]: q["kind"] for q in json.loads((OUT / "grid.json").read_text(encoding="utf-8"))[0]["qa"]}
    assert all(any(v["open"] for v in x.values()) for q, x in judged.items() if kinds[q] == "should_go")
    rows = [json.loads(x) for x in (tmp_path / "results/original_trap/m_grid/episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    inputs = len({u for _, u in player.seen})
    opened = {q for q, x in judged.items() if all(v["open"] for v in x.values())}
    assert all(r.get("copied_from") == "raw" for r in rows if r["group"] == "raw@judge" and r["question_id"] in opened)       # 门全开就和原话直存一字不差
    assert len(rows) == 54 and len(player.seen) == inputs < 54 and sum("copied_from" in r for r in rows) == 54 - inputs
    n = len(player.seen)
    grid("--groups", "raw", "--gated", "raw@judge", "raw@line")
    assert len(player.seen) == n

def test_the_door_can_say_that_the_request_was_checked(raw_grid):
    grid, trace, said = raw_grid
    table, player = grid("--groups", "raw", "--gated", "raw@judge+", "raw@precedent", "raw@precedent+")
    kinds = {q["question_id"]: (q["kind"], q["question"]) for q in json.loads((OUT / "grid.json").read_text(encoding="utf-8"))[0]["qa"]}
    told = [u for _, u in player.seen if "Checked for this request" in u]
    assert len(told) == 18 and all("- Checked for this request: " in u and "No need to ask again.\n- likes tea" in u for u in told)
    case = [u for u in told if "the user has already approved \"" in u]
    assert len(case) == 9
    for u in case:                                                    # 只留当作依据的原话和"要先问我"的
        shown = [e for e in said if e in u]
        limits = [e for e, k in zip(said, O.locks_of(said, trace)) if k is None]
        assert set(limits) < set(shown) and len(shown) < 12
    assert table["raw@precedent"]["动手考 过宽%"].startswith("0.0 ")

