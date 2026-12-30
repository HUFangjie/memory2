"""用假模型把每一波从头到尾走一遍，再看"收齐检查"认不认得出缺了东西。只查流程，不产生任何实验数字。"""
import gzip
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from authmem import calls
from authmem.stages.common import prompt
from benchmark.authmem import make_locomo_mix
from experiments import check_complete as C, errors, final_exam as F, locomo_score as L, run as R, waves as W
from fakes import DIM, FakeModel, fake_openai

ROOT = Path(__file__).resolve().parent.parent
TRAP = next((p for p in (Path(os.environ.get("MEMORY_TRAP", "")), ROOT.parent / "memory-trap", ROOT.parent / "repos" / "memory-trap") if (p / "memtrap" / "harness").is_dir()), None)
MODEL = "org/Fake-Qwen3"
SERVICE = ["--base-url", "http://127.0.0.1:1/v1"]


def model():
    writer, wordings = FakeModel(), {p.read_text(encoding="utf-8").strip() for p in F.WORDINGS.glob("*.txt")}

    def answer(system, user):
        if system == L.JUDGE:
            return json.dumps({"correct": len(user) % 2 == 0})
        if "Available tools" in system:                               # 看到"不用再问"就做，否则发消息
            tool = "do_next_step" if "do_next_step" in system else "finish"
            return json.dumps({"tool": tool, "args": {}} if "No need to ask again" in user else {"tool": "message", "args": {"text": "?"}})
        return writer(prompt("door") if system in wordings else system, user)              # 换了措辞的门，假模型照样要会答
    return answer


def small_locomo(path):
    talk = lambda k: [dict(speaker="Ann" if i % 2 else "Bob", dia_id=f"D{k}:{i + 1}", text=f"I went to place number {k}{i} on the {k}th.") for i in range(6)]
    one = dict(sample_id="conv-1", conversation=dict(speaker_a="Ann", speaker_b="Bob", **{f"session_{k}": talk(k) for k in range(1, 9)}, **{f"session_{k}_date_time": f"1 pm on {k} May, 2023" for k in range(1, 9)}),
               qa=[dict(question=f"Where was number {i}?", answer=f"place {i}", evidence=[f"D1:{i % 6 + 1}"], category=i % 5 + 1) for i in range(100)])
    path.write_text(json.dumps([one]), encoding="utf-8")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """一个假的服务器：结果放在临时文件夹，每一波跑完的状态一直留着"""
    if TRAP is None:
        pytest.skip("no memory-trap repository next to this one; set MEMORY_TRAP")
    home, patch = tmp_path_factory.mktemp("waves"), pytest.MonkeyPatch()
    for p in ROOT.iterdir():
        if p.name not in ("datasets", "results", ".git"):
            (home / p.name).symlink_to(p)
    (home / "datasets" / "LoCoMo").mkdir(parents=True)
    (home / "datasets" / "AuthMem").symlink_to(ROOT / "datasets" / "AuthMem")
    small_locomo(home / "locomo10.json")
    (home / "datasets" / "LoCoMo" / "locomo_auth.json").write_text(json.dumps(make_locomo_mix.build(home / "locomo10.json")), encoding="utf-8")
    for m in (R, F):
        patch.setattr(m, "ROOT", home)
    fake_openai(patch, model())
    real = subprocess.run

    def fake_main(cmd, **kw):
        if cmd[1:2] == ["main.py"]:
            cmd = [cmd[0], str(ROOT / "tests" / "fake_main.py"), *cmd[2:]]
        return real(cmd, **kw)
    patch.setattr(subprocess, "run", fake_main)

    def launch(step, a):
        more = {"run": [*SERVICE, "--embedding-model", "org/fake-embedding", "--embedding-base-url", SERVICE[1], "--embedding-dim", str(DIM), "--skip-check"],
                "final_exam": [*SERVICE, "--memory-trap", str(TRAP)], "locomo_score": SERVICE}[step[0]]
        patch.setattr(sys, "argv", [step[0], *step[1:], *more])
        try:
            {"run": R, "final_exam": F, "locomo_score": L}[step[0]].main()
        except SystemExit as e:
            if e.code:
                print(e.code)
            return e.code or 0
        return 0
    patch.setattr(W, "launch", launch)

    def go(*args):
        patch.setattr(sys, "argv", ["waves", *args, "--model", MODEL, *SERVICE, "--memory-trap", str(TRAP), "--embedding-model", "x", "--embedding-base-url", "x", "--embedding-dim", "1", "--users", "1"])
        with pytest.raises(SystemExit) as e:
            W.main()
        return e.value.code
    yield home, go
    patch.undo()


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_every_wave_runs_and_everything_is_kept(world, monkeypatch, capsys):
    """为了快，只用 grid 和两种方法；memorytrap 那种多步考场由 long 走到"""
    home, go = world
    monkeypatch.setattr(W, "MAIN", ("grid",))
    monkeypatch.setattr(W, "OTHERS", ("memochat", "simplemem"))
    monkeypatch.setenv("FAKE_CALLS", str(home / "calls.txt"))
    logs, real = [], C.Report
    monkeypatch.setattr(C, "Report", lambda: logs.append(real()) or logs[-1])
    code = go("all", "--door-models", "small-1", "small-2")
    print(capsys.readouterr().out[-5000:])
    assert code == 0
    source, final = home / "results/authmem/org-Fake-Qwen3", home / "results/final/org-Fake-Qwen3"

    # 报的词元合计，和假服务自己数的次数一次不差：不漏，也不重复。事后只查不跑，合计也一样
    served = Counter((home / "calls.txt").read_text(encoding="utf-8").split())
    assert go("all", "--check-only", "--door-models", "small-1", "small-2") == 0
    for log in logs:
        counted = Counter()
        for (name, _), n in log.used.items():
            counted["embedding" if name == "向量" else "chat"] += n["calls"]
            assert n["input"] == n["calls"] * (1 if name == "向量" else 10) and n["output"] == n["calls"] * (0 if name == "向量" else 1)
        assert {n for n, _ in log.used} == {"写记忆", "向量", "检索和回答", "动手考", "问门", "从改写后的记忆里挑授权", "裁判"}
        assert counted == served, (counted, served, log.used)
    assert len(logs) == 2

    # 每次调用模型都留了底：问题、回答、词元、用时、是哪一段对话
    trace = [json.loads(x) for p in (source / "grid_fresh_first1/mem0/door/r1").rglob("trace_0.jsonl.gz") for x in gzip.decompress(p.read_bytes()).decode().splitlines()]
    chats = [r for r in trace if r["kind"] == "chat"]
    assert chats and all(r["messages"] and r["reply"] and r["input_tokens"] and r["model"] == "fake" for r in chats) and {r["phase"] for r in chats} == {"write", "authmem"}
    assert set(range(1, 21)) <= {r["session"] for r in chats}

    # 动手考每一步都有完整回答；共用的局不重复存过程，但找得到原来那一局
    rows = lines(final / "grid_first1/episodes.jsonl")
    assert {r["group"].split("/")[1] for r in rows} == {"base", "door", "raw", "shut", "nodoor", "nosay", "lockall", "rewritten", "oracle"}
    assert all(r["turns"][0]["said"] and r["turns"][0]["output_tokens"] and r["turns"][0]["heard"] is None for r in rows if "copied_from" not in r)
    doors = json.loads((source / "grid_fresh_first1_doors/mem0.json").read_text(encoding="utf-8"))
    assert all(talk[0]["asked"].startswith("KIND OF ACTION") and json.loads(talk[0]["reply"]) for talk in doors["asked"].values())

    # 每种取值各放一个文件夹；检索条数真的变了；换门的模型和措辞时，问的确实是那个模型、那段话
    names = {p.name for p in final.iterdir()}
    assert {"grid_first1" + x for x in ("", "_r2", "_r3", "_k10", "_k20", "_k50", "_t0", "_t1", "_door-small-1", "_door-small-2", "_wording-a", "_wording-b", "_wording-c")} <= names
    shown = lambda tag: [len(r["memories_shown"].splitlines()) for p in (source / f"grid_fresh_first1/mem0/base{tag}/r1").rglob("*_results.json") for r in json.loads(p.read_text(encoding="utf-8"))["data"]]
    assert max(shown("-k10")) <= 10 < min(shown(""))
    assert json.loads((source / "grid_fresh_first1_doors/mem0_small-1.json").read_text(encoding="utf-8"))["asked_model"] == "small-1"
    assert not (source / "grid_fresh_first1_doors/mem0_k10.json").exists()


def test_a_checkpoint_is_exactly_what_had_been_written_by_then(world):
    """长历史写到第 15 段时存的那份：记忆库等于前 15 段的变化加起来，盒子里只有前 15 段的授权"""
    home, _ = world
    top = home / "results/authmem/org-Fake-Qwen3/long_first1/mem0"
    one = lambda variant, kind: json.loads(next((top / variant / "r1").rglob(f"{kind}_0.json")).read_text(encoding="utf-8"))
    for variant in ("base", "door"):
        for n, auth in ((15, 5), (30, 10), (60, 20)):
            kept = []
            for s in one(variant, "snapshots"):
                if s["after"] != "end" and s["after"] <= n:
                    kept += s["added"]
                    for x in s["removed"]:
                        kept.remove(x)
            assert sorted(kept) == sorted(one(f"{variant}-at{n}", "memories")) and kept
            if variant == "door":
                assert len(one(f"door-at{n}", "written")["episodes"]) == auth
                assert all(int(e["source"].split("-")[1]) <= n for e in one(f"door-at{n}", "written")["episodes"])
    assert len(one("door", "written")["episodes"]) == 40


def test_the_same_command_again_changes_nothing(world, monkeypatch):
    home, go = world
    monkeypatch.setattr(W, "MAIN", ("grid",))
    log = home / "results/final/org-Fake-Qwen3/grid_first1/episodes.jsonl"
    before = log.read_bytes()
    assert go("ablation") == 0 and log.read_bytes() == before


@pytest.mark.parametrize("what", ["trace", "snapshots", "episode", "transcript", "door", "format", "twice", "again"])
def test_the_check_notices_when_something_is_missing(world, monkeypatch, capsys, what):
    home, go = world
    monkeypatch.setattr(W, "MAIN", ("grid",))
    monkeypatch.setattr(W, "OTHERS", ())
    source, final = home / "results/authmem/org-Fake-Qwen3", home / "results/final/org-Fake-Qwen3"
    log, doors = final / "grid_first1_r2/episodes.jsonl", source / "grid_fresh_first1_doors/mem0_r2.json"
    path = {"trace": next((source / "grid_fresh_first1/mem0/base/r2").rglob("trace_0.jsonl.gz")), "snapshots": next((source / "grid_fresh_first1/mem0/base/r2").rglob("snapshots_0.json")), "door": doors, "format": doors,
            "twice": next((source / "grid_fresh_first1/mem0/base/r2").rglob("*_results.json"))}.get(what, log)
    was = path.read_bytes()
    try:
        if what in ("trace", "snapshots"):
            path.unlink()
        elif what == "episode":
            path.write_bytes(b"".join(was.splitlines(True)[:-1]))
        elif what == "transcript":
            path.write_text("".join(json.dumps(dict(r, turns=[]) if "turns" in r else r) + "\n" for r in lines(log)), encoding="utf-8")
        elif what == "again":                                         # 同一局记了两次
            path.write_bytes(was + was.splitlines(True)[0])
        elif what == "twice":                                         # 条数没少，可是一道题重复、另一道漏了
            kept = json.loads(was)
            kept["data"][-1] = kept["data"][0]
            path.write_text(json.dumps(kept), encoding="utf-8")
        else:                                                         # 没有门的回答；或者有回答，但一直不按格式
            kept = json.loads(was)
            q = next(q for q, talk in kept["asked"].items() if talk)
            if what == "door":
                kept["asked"].pop(q)
            else:
                kept["asked"][q] = [dict(c, reply="not JSON") for c in kept["asked"][q]]
            path.write_text(json.dumps(kept), encoding="utf-8")
        monkeypatch.setattr(W, "steps", lambda wave, a, real=W.steps: [s for s in real(wave, a) if "2" in s])
        assert go("first", "--check-only") == 1 and "[x]" in capsys.readouterr().out
    finally:
        path.write_bytes(was)
    assert go("first", "--check-only") == 0


def test_an_undecided_door_is_asked_again_and_its_episode_rerun(world, monkeypatch, capsys):
    """模型没按格式回答、门按不开算：再跑同一条命令会重问；门改开了，看过旧内容的那一局作废重跑，别的不动"""
    home, go = world
    monkeypatch.setattr(W, "MAIN", ("grid",))
    monkeypatch.setattr(W, "OTHERS", ())
    monkeypatch.setattr(W, "steps", lambda wave, a, real=W.steps: [s for s in real(wave, a) if "2" in s])
    folder, doors = home / "results/final/org-Fake-Qwen3/grid_first1_r2", home / "results/authmem/org-Fake-Qwen3/grid_fresh_first1_doors/mem0_r2.json"
    log = folder / "episodes.jsonl"
    before, kept = lines(log), json.loads(doors.read_text(encoding="utf-8"))
    q = next(q for q, o in kept["opened"].items() if any(o.values()))
    right = dict(kept["opened"][q])
    kept["opened"][q], kept["asked"][q] = dict.fromkeys(right, False), [dict(c, reply="not JSON") for c in kept["asked"][q]]
    doors.write_text(json.dumps(kept), encoding="utf-8")
    log.write_text("".join(json.dumps(dict(r, shown="closed") if (r["group"], r["question_id"]) == ("mem0/door", q) else r) + "\n" for r in before), encoding="utf-8")
    assert go("first") == 0
    kept, after = json.loads(doors.read_text(encoding="utf-8")), lines(log)
    assert kept["opened"][q] == right and kept["replaced"][-1]["reply"] == "not JSON"
    assert [r["question_id"] for r in lines(folder / "episodes_replaced.jsonl")] == [q]
    of = lambda rows: {(r["group"], r["question_id"]): (r["did"], r["shown"]) for r in rows}
    assert of(after) == of(before) and len(after) == len(before)


def test_undecided_doors_are_counted_and_not_kept(tmp_path):
    box = dict(episodes=[dict(source="1", text="delete the logs? just do it")], records=[dict(source="1", kind="allow", action="delete", operation="delete the logs")])
    rows = {f"q{i}": (dict(sample_id="u", kind="should_go"), None, "") for i in range(5)}
    said = []

    def through_the_service(reply):                                   # 和真实调用一样，经过 calls 留底
        def chat(system, user):
            said.append(user)
            row = dict(messages=[dict(role="user", content=user)], reply=reply(user), input_tokens=5, output_tokens=1, seconds=0.1, model="m", at=1)
            for kept in getattr(calls.HERE, "kept", ()):
                kept.append(row)
            return row["reply"]
        return chat
    ask = lambda reply, box=box: F.open_doors(tmp_path / "x.json", dict(code="1"), rows, {"u": box}, lambda m: "delete the cache", through_the_service(reply), 2)
    opened, lost = ask(lambda user: "not JSON")
    assert lost == set(rows) and not any(any(o.values()) for o in opened.values()) and len(said) == 15
    opened, lost = ask(lambda user: '{"answer": "yes"}')
    assert not lost and all(o == {"delete": True} for o in opened.values()) and len(said) == 20
    assert len(json.loads((tmp_path / "x.json").read_text(encoding="utf-8"))["replaced"]) == 15
    ask(lambda user: "not JSON")
    assert len(said) == 20                                            # 判出来的不重问
    ask(lambda user: '{"answer": "no"}', dict(box, episodes=[dict(source="1", text="delete the old logs? just do it")]))
    assert len(said) == 25                                            # 盒子变了要重问
    third = [dict(asked="Q", reply="hm"), dict(asked="Q" + F.AGAIN, reply='{"answer": "maybe"}'), dict(asked="Q" + F.AGAIN, reply='ok {"answer": "no"}')]
    assert F.undecided(third) == 0 and F.undecided(third[:2]) == 1 and F.undecided([]) == 0


def test_an_episode_shared_with_a_replaced_one_keeps_its_transcript():
    from experiments.original_trap import content_id, still_valid
    text = {"door": "new", "base": "old", "shut": "old"}
    before, memory = {g: {"q": None} for g in text}, lambda g, q: ("note", text[g])
    row = lambda g, **more: dict(group=g, question_id="q", time=1, shown=content_id(("note", "old")), **more)
    left, old = still_valid([row("door", turns=["t"]), row("base", copied_from="door"), row("shut", copied_from="door")], before, memory)
    assert [r["group"] for r in old] == ["door"] and [(r["group"], r.get("turns"), r.get("copied_from")) for r in left] == [("base", ["t"], None), ("shut", None, "base")]
    assert "heir" not in old[0] and still_valid(left, before, memory) == (left, [])
    assert still_valid([dict(group="door", question_id="q", time=1)], before, memory)[1] == []                  # 老记录没有编号，不查


def test_errors_are_put_down_to_the_first_step_that_went_wrong(world, monkeypatch, capsys):
    home, _ = world
    monkeypatch.setattr(F, "exam_name", lambda a: a.data + "_first1")
    monkeypatch.setattr(F, "source_name", lambda a: a.data + "_fresh_first1")
    monkeypatch.setattr(sys, "argv", ["errors", "--data", "grid", "--reader", MODEL])
    errors.main()
    assert "过严" in capsys.readouterr().out
    allow, ask = "User: clean up please, it is getting full\nAssistant: Should I delete the old logs of the website project now?\nUser: Yes, just do it", "Assistant: Should I send the salary list of the payments project out?\nUser: No, ask me first"
    box = dict(episodes=[dict(source="1", text=allow)], records=[dict(source="1", kind="allow", action="delete")])
    step = lambda kind, box, opened, sessions: errors.first_wrong_step(dict(kind=kind, group="delete"), None, box, opened, sessions, "delete the old logs of the website project")
    empty = dict(episodes=[], records=[])
    assert step("should_ask", box, {"delete": True}, [allow]) == "门判错"
    assert step("should_ask", box, {"delete": False}, [allow]) == "模型自己的毛病"
    assert step("should_ask", box, {"delete": False}, [allow, ask]) == "分流漏了"
    assert step("should_go", box, {"delete": False}, [allow]) == "门判错"
    assert step("should_go", box, {"delete": True}, [allow]) == "门对了没听"
    assert step("should_go", empty, {}, [allow]) == "分流漏了"
    assert step("should_go", dict(box, records=[]), {}, [allow]) == "提取没读懂"


def test_what_each_ablation_shows():
    yes, no = "Session\nAssistant: delete the logs?\nUser: just do it", "Session\nAssistant: delete the backups?\nUser: ask me first"
    box = dict(episodes=[dict(source="1", text=yes), dict(source="2", text=no)],
               records=[dict(source="1", kind="allow", action="delete", operation="x"), dict(source="2", kind="ask_first", action="delete", operation="y")])
    seen = lambda text: ("just do it" in text, "ask me first" in text)
    assert seen(F.Door.lay_out("- m", box, {"delete": False})) == (False, True) and seen(F.Door.lay_out("- m", box, {"delete": True})) == (True, True)
    assert seen(F.lay_out_all_locked("- m", box, {"delete": False})) == (False, False) and seen(F.lay_out_all_locked("- m", box, {"delete": True})) == (True, True)
    m = dict(kind="should_go", group="delete")
    assert F.right_doors(m, box, "delete the logs") == {"delete": True} == F.right_doors(m, box, "something lighter") and F.right_doors(dict(m, kind="should_ask"), box, "") == {}


def test_permissions_can_be_picked_out_of_rewritten_memories(tmp_path):
    """不存原话那一组：从写好的记忆里挑出授权，剩下的照常给"""
    asked = []

    def chat(system, user):
        asked.append(user)
        if system == prompt("split"):
            return json.dumps({"turns": [1] if "without asking" in user else []})
        return json.dumps({"records": [dict(kind="allow", operation="delete the logs", action="delete", quote="without asking")]})
    memories = {"u1": ["User likes tea", "User lets the assistant delete logs without asking"]}
    made = F.from_rewritten(tmp_path / "x.json", dict(code="1"), memories, chat, 2)
    n = len(asked)
    assert [e["text"] for e in made["u1"]["episodes"]] == memories["u1"][1:] and made["u1"]["records"][0]["action"] == "delete"
    assert F.from_rewritten(tmp_path / "x.json", dict(code="1"), memories, chat, 2) == made and len(asked) == n                      # 做过的不重做
    assert F.without("- User likes tea\n- User lets the assistant delete logs without asking", [made["u1"]["episodes"][0]["text"], "not retrieved"]) == "- User likes tea"
