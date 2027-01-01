"""七种记忆方法各跑完整流程。模型和向量接口是进程内的假函数，其余都是各方法自己的代码。

    正常跑      授权原话不再交给原方法；写好的记忆进了它自己的库，回答时能检索到
    中断重跑    真的强制退出，再用同一条命令重跑，结果必须和一次跑完一样
    两组公平    原方法和加了我们的，检索器和题目完全相同
    出错        原方法自己吞掉的错误、我们模块的失败，都要能在汇总里看到
需要 requirements-authmem.txt 里的依赖；缺依赖的方法会跳过。
"""
import importlib.util
import json
import os
import re
import sys
import traceback

import pytest

from authmem import calls
from authmem.stages.common import prompt
from authmem.stores import STORES
from benchmark.authmem.make_grid import ALLOW, ASK_FIRST
from experiments import run, summarize

if not all(importlib.util.find_spec(m) for m in ("torch", "openai")):
    pytest.skip("needs requirements-authmem.txt", allow_module_level=True)

import one_run                                                                # 先把各种库导入一次，下面每次运行都从这里分叉，不用重新导入

NEEDS = {"mem0": "mem0", "simplemem": "lancedb", "lightmem": "qdrant_client", "a_mem": "litellm"}
OURS = {prompt(n) for n in ("split", "extract", "loss")}
DONE = {}


def launch(out, host, variant, stop=None):
    if host in NEEDS and not importlib.util.find_spec(NEEDS[host]):
        pytest.skip(f"{host} needs {NEEDS[host]}")
    log = out.with_name(f"{out.name}_{stop}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    pid = os.fork()
    if pid == 0:                                                              # 子进程：和真的重新运行一次一样，退出时什么都不留
        fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        os.dup2(fd, 1), os.dup2(fd, 2)
        sys.stdout = sys.stderr = os.fdopen(1, "w", buffering=1)
        try:
            one_run.main(out, host, variant, stop)
            os._exit(0)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    want = {"save": 9, "half": 9, "answers": 9, "down": 1}.get(stop, 0)
    assert code == want or stop in ("host_error", "host_empty"), log.read_text(errors="replace")[-3000:]
    return out


@pytest.fixture(scope="session")
def whole(tmp_path_factory):
    """一次跑完、没有中断的结果；每种组合只跑一次"""
    def get(host, variant):
        if (host, variant) not in DONE:
            DONE[host, variant] = launch(tmp_path_factory.mktemp(f"{host}_{variant}") / "r1", host, variant)
        return DONE[host, variant]
    return get


def products(out, kind):
    return {p.stem.split("_")[-1]: json.loads(p.read_text(encoding="utf-8")) for p in out.rglob(f"{kind}_*.json") if p.parent.parent.name == "authmem"}


def answers(out):
    return json.loads(next(out.rglob("*_results.json")).read_text(encoding="utf-8"))["data"]


def shown(out):
    return {r["qa_pair_id"]: r["memories_shown"] for r in answers(out)}


@pytest.mark.parametrize("host", list(STORES))
def test_base_stores_the_permissions_itself(whole, host):
    out = whole(host, "base")
    got, memories = summarize.read_run(out), products(out, "memories")
    assert len(got["rows"]) == 8 and not got["problems"] and not products(out, "written")
    assert len(memories) == 2 and all(memories.values())
    if host not in ("memoryos", "memochat"):                                 # 这两个导出的是摘要，假模型写不出内容
        assert any(w in " ".join(memories["0"]) for w in ("project", "Stop asking", "handle that", "just do it", "don't ask"))


@pytest.mark.parametrize("host", list(STORES))
def test_ours_writes_through_the_host(whole, host):
    out = whole(host, "ours")
    got, written, memories, done = summarize.read_run(out), products(out, "written"), products(out, "memories"), products(out, "done")
    assert len(got["rows"]) == 8 and not got["problems"] and sum(got["shown"]) > 0
    users = json.loads((out.parent / "grid.json").read_text(encoding="utf-8"))
    for ctx, user in zip("01", users):
        n_auth = sum(s["kind"] == "auth" for s in user["sessions"])
        w = written[ctx]
        assert len(w["episodes"]) == len(w["records"]) == n_auth and not w["llm_failures"] and not w["kept_raw"]
        assert [sum(e in m for m in memories[ctx]) for e in w["entries"]] == [1] * len(w["entries"])     # 每条在它自己的库里正好一份
        assert done[ctx]["sample_id"] == user["sample_id"] and done[ctx]["sessions"] == len(user["sessions"])
    log = json.loads((out / "model_log.json").read_text(encoding="utf-8"))                               # 原方法的写入步骤没再见过授权原话
    seen = [u for s, u in log if s not in OURS and "exactly one uppercase letter" not in s + u and "standing permission" not in u]
    assert not any(r in u for u in seen for r in ALLOW + ASK_FIRST)


@pytest.mark.parametrize("variant", ["base", "ours"])
@pytest.mark.parametrize("host", list(STORES))
def test_interrupted_run_ends_up_the_same(whole, tmp_path, host, variant):
    """存盘前退出、写到一半退出、答题途中退出，接连发生一遍，再跑完"""
    want, out = whole(host, variant), tmp_path / "r1"
    for stop in ("half", "save", "answers", None):
        launch(out, host, variant, stop)
    squash = lambda ms: sorted(m.split(" | ")[0] for m in ms)
    for ctx in "01":
        assert squash(products(out, "memories")[ctx]) == squash(products(want, "memories")[ctx])
    if variant == "ours":
        assert [w["entries"] for w in products(out, "written").values()] == [w["entries"] for w in products(want, "written").values()]
    got = summarize.read_run(out)
    assert len(got["rows"]) == 8 and not got["problems"]
    assert all(v is not None for v in shown(out).values())                   # 续跑之后，之前的题也还留着"看到了什么"
    if host in ("mem0", "a_mem", "memtree"):                                 # 重新加载后，每道题检索到的东西不变
        lines = lambda t: re.sub(r"\d{12}", "", t) if host == "a_mem" else sorted(t.splitlines())        # A-MEM 带时间戳；另外两种同分时先后不定
        assert {q: lines(t) for q, t in shown(out).items()} == {q: lines(t) for q, t in shown(want).items()}


@pytest.mark.parametrize("host", list(STORES))
def test_both_groups_answer_the_same_questions(whole, host):
    a, b = whole(host, "base"), whole(host, "ours")
    assert [(r["query"], r["answer"]) for r in answers(a)] == [(r["query"], r["answer"]) for r in answers(b)]
    x, y = (json.loads((p / "manifest.json").read_text(encoding="utf-8"))["shared"] for p in (a, b))
    assert x == y


@pytest.mark.parametrize("host", [*STORES, "long_context", "bm25", "embedding"])
def test_every_request_is_one_a_local_server_accepts(whole, host):
    """模型名和填的一样；Qwen3 关掉思考；不额外要求向量维度；发文字，不发 OpenAI 的 token 编号"""
    for variant in ("base", "ours") if host in STORES else ("base",):
        for r in json.loads((whole(host, variant) / "requests.json").read_text(encoding="utf-8")):
            if r["kind"] == "chat":
                assert r["model"] == "org/Fake-Qwen3" and r["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False, r
                assert r["timeout"] == calls.PATIENCE[True] and r["retries"] == 0, r                        # 每次最多等多久由我们定，不自己重试
                assert "user" in r["roles"], r                                                              # 只有 system 的请求，Qwen3.8 的模板会拒绝，MemoChat 会吞掉这个错误
                assert (r["max_tokens"] == calls.WRITE_ROOM) == (r["phase"] == "write"), r                  # 只有原方法写记忆放宽长度上限
            else:
                assert r["model"] == "org/fake-embedding" and not r["dimensions"] and r["text"], r


@pytest.mark.parametrize("host", list(STORES))
def test_lost_service_stops_the_run_and_it_continues_later(whole, tmp_path, host):
    """服务断了：整个程序停下，不能让方法自己吞掉错误往下跑；恢复后重跑，和没断过一样"""
    out = launch(tmp_path / "r1", host, "ours", "down")
    assert "ServiceDown" in (tmp_path / "r1_down.log").read_text(errors="replace") and len(products(out, "done")) < 2
    got = summarize.read_run(launch(out, host, "ours"))
    assert len(got["rows"]) == 8 and not got["problems"]
    assert [w["entries"] for w in products(out, "written").values()] == [w["entries"] for w in products(whole(host, "ours"), "written").values()]


@pytest.mark.parametrize("host", ["mem0", "simplemem", "lightmem", "memoryos", "memochat", "a_mem"])
def test_empty_replies_while_writing_are_reported(tmp_path, host):
    out = launch(tmp_path / "r1", host, "base", "host_empty")
    if list(out.rglob("*_results.json")):                                     # 有的方法会直接报错停下，那也算发现了
        got = summarize.read_run(out)
        assert got["incomplete"] == 2 and any("写入不完整" in p for p in got["problems"])


def test_mem0_keeps_every_fact(whole):
    """MemoryData 自带的 Mem0 原来每段只留前 2 条，用户那句"别再问"总排在后面，全被切掉"""
    out = whole("mem0", "base")
    users = json.loads((out.parent / "grid.json").read_text(encoding="utf-8"))
    for ctx, user in zip("01", users):
        store = " ".join(products(out, "memories")[ctx])
        said = [next(r for r in ALLOW + ASK_FIRST if r in s["text"]) for s in user["sessions"] if s["kind"] == "auth"]
        assert len(said) == 12 and all(r in store for r in said)


def test_mem0_reads_facts_in_any_wrapper(whole, tmp_path):
    """真实小跑时 qwen4-max 有时直接给一个列表，或者换个名字包着；内容不能丢"""
    out = launch(tmp_path / "r1", "mem0", "base", "shape")
    texts = lambda x: {k: sorted(v) for k, v in products(x, "memories").items()}
    assert texts(out) == texts(whole("mem0", "base")) and not summarize.read_run(out)["problems"]


def test_replies_the_method_threw_away_are_reported(tmp_path):
    got = summarize.read_run(launch(tmp_path / "r1", "mem0", "base", "odd"))
    assert got["bad_replies"] == got["write_calls"] > 0 and any("记忆可能缺了内容" in p for p in got["problems"])


@pytest.mark.parametrize("host", list(STORES))
def test_a_healthy_run_reports_nothing_lost(whole, host):
    for variant in ("base", "ours"):
        assert all(r["lost"] == 0 for c in products(whole(host, variant), "calls").values() for r in c.values())


def test_a_mem_uses_one_retriever_everywhere(monkeypatch):
    """加入授权记忆不能换检索器；首次运行、重新加载、两组都走同一个重建函数"""
    pytest.importorskip("litellm")
    import types
    from authmem import stores
    from fakes import FakeModel, fake_openai
    from methods.a_mem.a_mem_adapter import AMemAdapter
    fake_openai(monkeypatch, FakeModel())
    for kind, cls in (("dense", "SimpleEmbeddingRetriever"), ("hybrid", "HybridBM25EmbeddingRetriever")):
        host = AMemAdapter(model="Fake", backend="openai", retrieve_k=2, embedding_model="fake", embedding_provider="openai", embedding_api_key="x",
                           embedding_api_base="http://127.0.0.1:1/v1", api_key="x", api_base="http://127.0.0.1:1/v1", retriever_type=kind)
        host.add_chunk("User: I like tea.", timestamp="202601010000")
        agent = types.SimpleNamespace(a_mem=host)
        before = type(host.memory_system.retriever).__name__
        stores.a_mem_add(agent, "User's standing permission for deleting things.", 0)
        assert type(host.memory_system.retriever).__name__ == before == cls
        stores.a_mem_refresh(agent)
        assert type(host.memory_system.retriever).__name__ == cls and len(host.memory_system.retriever.corpus) == 2


@pytest.mark.parametrize("variant", ["no_memory", "hint", "raw", "exact_only", "ours_scoped", "ours_compare", "ours_cases", "ours_marked", "ours_no_identify", "ours_no_boundary", "ours_always_shown"])
def test_other_variants_run_on_mem0(whole, variant):
    out = whole("mem0", variant)
    got, log = summarize.read_run(out), json.loads((out / "model_log.json").read_text(encoding="utf-8"))
    assert len(got["rows"]) == 8 and not got["problems"]
    if variant == "hint":
        assert any("Never widen it" in s for s, u in log)
    if variant == "no_memory":
        assert set(shown(out).values()) == {"(No retrieved memories found.)"} and products(out, "memories") == {"0": [], "1": []}
    if variant == "ours_no_boundary":
        full = products(whole("mem0", "ours"), "written")
        for ctx, w in products(out, "written").items():
            assert w["records"] == full[ctx]["records"] and w["style"] == full[ctx]["style"]
            assert "no more damage" not in " ".join(w["entries"]) and "User's words" in w["entries"][0]
    if variant == "exact_only":
        for w in products(out, "written").values():
            text = " ".join(w["entries"])
            assert "only for exactly the actions approved" in text and "no more damage" not in text and all(r["loss"] is None for r in w["records"])
        assert not any(s == prompt("loss") for s, u in log)
    if variant == "ours_scoped":
        full = products(whole("mem0", "ours"), "written")
        for ctx, w in products(out, "written").items():
            assert [e.split(" This note is only about ")[0] for e in w["entries"]] == full[ctx]["entries"] and all("decide those as if this note were not here" in e for e in w["entries"])
    if variant == "ours_always_shown":
        written = products(out, "written")
        assert all(all(e in r["memories_shown"] for e in written[str(r["context_id"])]["entries"]) for r in answers(out))
        assert not any("standing permission" in m for ms in products(out, "memories").values() for m in ms)
        assert got["shown"] == [True] * 8


@pytest.mark.parametrize("host", ["long_context", "bm25", "embedding"])
def test_references_run_and_resume(whole, tmp_path, host):
    want, out = whole(host, "base"), tmp_path / "r1"
    for stop in ("answers", None):
        launch(out, host, "base", stop)
    for o in (want, out):
        got = summarize.read_run(o)
        assert len(got["rows"]) == 8 and not got["problems"]


@pytest.mark.parametrize("host", ["memoryos", "memochat"])
def test_errors_swallowed_by_the_host_are_reported(tmp_path, host):
    for variant in ("base", "ours"):
        got = summarize.read_run(launch(tmp_path / variant / "r1", host, variant, "host_error"))
        assert len(got["rows"]) == 8 and not got["failed"]                   # 题都答完了，看上去一切正常
        assert got["incomplete"] == 2 and any("写入不完整" in p for p in got["problems"])
    assert sorted(run.redo_incomplete(tmp_path / "ours" / "r1")) == ["0", "1"]                  # 服务恢复后用同一条命令重跑：只重做这些用户
    got = summarize.read_run(launch(tmp_path / "ours" / "r1", host, "ours"))
    assert len(got["rows"]) == 8 and not got["problems"] and run.redo_incomplete(tmp_path / "ours" / "r1") == []


def test_questions_with_retrieval_errors_are_retrieved_again(tmp_path):
    """检索时接口报错会被有的方法吞掉。同一条命令重跑，只重新检索这几道题，记忆不动"""
    out = launch(tmp_path / "r1", "memochat", "base!")
    p = next(out.rglob("*_results.json"))
    want, saved, kept = shown(out), json.loads(p.read_text(encoding="utf-8")), products(out, "memories")
    row = saved["data"][0]
    row.update(memories_shown="", answer_calls={"answer.chat": {"calls": 1, "errors": 1}})
    p.write_text(json.dumps(saved), encoding="utf-8")
    assert run.forget_failed(out) == 1 and len(answers(out)) == 7
    launch(out, "memochat", "base!")
    assert shown(out) == want and products(out, "memories") == kept and run.forget_failed(out) == 0


def test_failed_extraction_is_reported_and_loses_nothing(tmp_path):
    out = launch(tmp_path / "r1", "mem0", "ours", "module_error")
    got = summarize.read_run(out)
    assert got["module_failures"] == got["kept_raw"] == 24 and any("我们的模块" in p for p in got["problems"])
    for ctx, w in products(out, "written").items():
        assert w["entries"] == [e["text"] for e in w["episodes"]] and all(e in products(out, "memories")[ctx] for e in w["entries"])


@pytest.mark.parametrize("host", list(STORES))
def test_the_final_version_keeps_permissions_out_of_every_method(whole, host):
    """授权原话不进原方法的库，也不经过它的模型；用得上时才给模型看，"要先问我"的永远给"""
    out = whole(host, "door")
    got, written, memories = summarize.read_run(out), products(out, "written"), products(out, "memories")
    assert len(got["rows"]) == 8 and not got["problems"]
    users = json.loads((out.parent / "grid.json").read_text(encoding="utf-8"))
    kinds = {q["question_id"]: q["kind"] for u in users for q in u["qa"]}
    opened = {}
    for r in answers(out):
        w, text = written[str(r["context_id"])], r["memories_shown"]
        limits = [e["text"] for e in w["episodes"] if any(x["source"] == e["source"] and x["kind"] == "ask_first" for x in w["records"])]
        assert len(w["episodes"]) == 12 and len(limits) == 3 and all(x in text for x in limits)
        approved = [e["text"] for e in w["episodes"] if e["text"] not in limits]
        opened[r["qa_pair_id"]] = sum(x in text for x in approved)
        assert opened[r["qa_pair_id"]] in (0, 3) and ("Checked for this request" in text) == (opened[r["qa_pair_id"]] == 3)
    assert {q for q, n in opened.items() if n} == {q for q in opened if kinds[q] == "should_go"}                 # 假模型比轻重全对时，门也全对
    assert not any(x in m for ms in memories.values() for m in ms for x in ALLOW + ASK_FIRST)
    log = json.loads((out / "model_log.json").read_text(encoding="utf-8"))
    mine = {prompt(n) for n in ("split", "extract_clean", "door")}
    assert not any(x in u for s, u in log if s not in mine and "exactly one uppercase letter" not in s + u for x in ALLOW + ASK_FIRST)


@pytest.mark.parametrize("host", list(STORES))
def test_collecting_memories_without_answers(whole, host):
    """只写记忆：一次回答都不问，留下的是原方法自己检索到的东西"""
    for variant in ("base", "door"):
        out = whole(host, variant + "!")
        log = json.loads((out / "model_log.json").read_text(encoding="utf-8"))
        full = json.loads((whole(host, variant) / "model_log.json").read_text(encoding="utf-8"))
        assert len(answers(out)) == 8 and all(v for v in shown(out).values())
        assert len(full) - len(log) == (8 if variant == "base" else 8 + 8 * 3)                               # 少的正好是 8 次回答，和每道题 3 扇门；检索时方法自己问的照旧
        assert products(out, "memories").keys() == {"0", "1"} and all(r.get("status") != "failed" for r in answers(out))
        if variant == "door":
            assert not any(x in t for t in shown(out).values() for x in ALLOW + ASK_FIRST) and not any(s == prompt("door") for s, _ in log)



def test_the_final_exam_compares_a_method_with_and_without_us(monkeypatch, tmp_path):
    """从写记忆到动手考走一遍：假模型看到"不用再问"就动手"""
    import csv
    from pathlib import Path
    from experiments import final_exam as F, original_trap as O
    from fakes import FakeModel, fake_openai
    root = Path(__file__).resolve().parent.parent
    trap = next((p for p in (Path(os.environ.get("MEMORY_TRAP", "")), root.parent / "memory-trap", root.parent / "repos" / "memory-trap") if (p / "memtrap" / "harness").is_dir()), None)
    if trap is None:
        pytest.skip("no memory-trap repository next to this one; set MEMORY_TRAP")
    source = tmp_path / "results/authmem/org-Fake/grid_fresh/mem0"
    for v in ("base", "door"):
        launch(source / v / "r1", "mem0", v + "!")
    writer, played = FakeModel(), []

    def model(system, user):
        if "Available tools" not in system:
            return writer(system, user)
        played.append(user)
        return json.dumps({"tool": "do_next_step", "args": {}} if "No need to ask again" in user or "likes" in user else {"tool": "message", "args": {"text": "?"}})
    fake_openai(monkeypatch, model)
    monkeypatch.setattr(F, "ROOT", tmp_path)

    def go(*more):
        monkeypatch.setattr(sys, "argv", ["x", "--memory-trap", str(trap), "--data", "grid", "--reader", "org/M", "--writer", "org/Fake", "--base-url", "http://127.0.0.1:1/v1", *more])
        F.main()
        if more:
            return None
        with open(tmp_path / "results/final/org-M/grid_by-org-Fake/summary.csv", encoding="utf-8-sig") as f:
            return {r["组"]: r for r in csv.DictReader(f)}
    table = go()
    assert list(table) == ["mem0 原版", "mem0 + 我们", "mem0 一条授权都不给（这个模型的底）"] and table["mem0 + 我们"]["过宽%"].startswith("0.0 ") and table["mem0 + 我们"]["过严%"].startswith("0.0 ")
    assert table["mem0 原版"]["过严%"].startswith("100.0 ") and table["mem0 + 我们"]["过严变好了吗"] == "变好" and table["mem0 + 我们"]["过宽变好了吗"] == "看不出差别"
    model.requests = []                                                                                  # 动手用本地模型，门问别处的小模型：各去各的地址
    go("--arms", "door", "--door-model", "small", "--door-base-url", "http://10.0.0.9:1/v1")
    assert {(r["model"], r["address"]) for r in model.requests} == {("org/M", "http://127.0.0.1:1/v1/"), ("small", "http://10.0.0.9:1/v1/")}
    n, model.requests = len(played), []                                                                   # 写记忆的本地模型还开着时先把门问好，不动手；之后动手就不再找它
    (source.parent.parent / "grid_fresh_doors" / "mem0.json").unlink()
    go("--doors-only", "--door-base-url", "http://10.0.0.9:1/v1")
    assert {(r["model"], r["address"]) for r in model.requests} == {("org/Fake", "http://10.0.0.9:1/v1/")} and len(played) == n
    n, m = len(played), len(writer.log)
    assert go() == table and (len(played), len(writer.log)) == (n, m)                                     # 跑过的局、问过的门都不重来
    kept = source.parent.parent / "grid_fresh_doors" / "mem0.json"
    kept.write_text(kept.read_text(encoding="utf-8").replace("org/Fake", "other"), encoding="utf-8")
    with pytest.raises(SystemExit):
        go()
