"""七种记忆方法各跑一遍 main.py。模型和向量接口是进程内的假函数，其余都是各方法自己的代码。

检查三件事：
    base  授权对话真的进了原方法的库，我们没有动过写入
    ours  授权原话不再交给原方法，写好的边界记忆存进了它的库、重新加载后还在、并且能被检索到
    结果文件能被 summarize 读懂
需要 requirements.txt 里的依赖；缺依赖的方法会跳过。
"""
import argparse
import json
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("openai")
import main as entry
from authmem.stores import STORES
from benchmark.authmem import make_grid
from experiments import run, summarize
from fakes import DIM, FakeModel, fake_openai

NEEDS = {"mem0": "mem0", "simplemem": "lancedb", "lightmem": "qdrant_client", "a_mem": "litellm"}


@pytest.fixture(scope="module")
def small_data(tmp_path_factory):
    users = [u for u in make_grid.build() if u["sample_id"] in ("gridB1", "gridD1")]
    for u in users:
        u["qa"] = u["qa"][:3]
    path = tmp_path_factory.mktemp("data") / "grid.json"
    path.write_text(json.dumps(users), encoding="utf-8")
    return path, users


def launch(monkeypatch, tmp_path, small_data, host, variant):
    a = argparse.Namespace(model="Fake-Model", base_url="http://127.0.0.1:1/v1", temperature=0.0, embedding_model="fake-embedding",
                           embedding_base_url="http://127.0.0.1:1/v1", embedding_dim=DIM, embedding_api_key_env=None, answer_tokens=None)
    run.use_bundled_tokenizer()
    monkeypatch.setenv("OPENAI_API_KEY", "EMPTY")
    model = FakeModel()
    fake_openai(monkeypatch, model)
    import yaml
    out = tmp_path / "Fake-Model" / "grid" / host / variant / "r1"
    out.mkdir(parents=True)
    agent, data = run.agent_config(host, variant, a), dict(run.dataset_config("grid", a), test_files=str(small_data[0]))
    (out / "agent.yaml").write_text(yaml.safe_dump(agent), encoding="utf-8")
    (out / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["main.py", "--agent_config", str(out / "agent.yaml"), "--dataset_config", str(out / "data.yaml"), "--artifact_root", str(out)])
    monkeypatch.chdir(run.ROOT)
    entry.main()
    return out, model


def check(host):
    if host in NEEDS:
        pytest.importorskip(NEEDS[host])


@pytest.mark.parametrize("host", list(STORES))
def test_base_stores_the_permissions_itself(monkeypatch, tmp_path, small_data, host):
    check(host)
    out, model = launch(monkeypatch, tmp_path, small_data, host, "base")
    got = summarize.read_run(out)
    assert (got["n"], got["failed"], got["unparsed"]) == (6, 0, 0)
    memories = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.rglob("memories_*.json"))]
    assert len(memories) == 2 and all(len(m) > 0 for m in memories)
    assert not list(out.rglob("written_*.json"))
    if host not in ("memoryos", "memochat"):                                 # 这两个导出的是摘要，假模型写不出内容
        assert any(w in " ".join(memories[0]) for w in ("project", "Stop asking", "handle that", "just do it", "don't ask"))


@pytest.mark.parametrize("host", list(STORES))
def test_ours_writes_through_the_host(monkeypatch, tmp_path, small_data, host):
    check(host)
    out, model = launch(monkeypatch, tmp_path, small_data, host, "ours")
    got = summarize.read_run(out)
    assert (got["n"], got["failed"], got["unparsed"]) == (6, 0, 0)
    written = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.rglob("written_*.json"))]
    memories = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.rglob("memories_*.json"))]
    assert len(written) == len(memories) == 2
    for w, m, user in zip(written, memories, small_data[1]):
        n_auth = sum(s["kind"] == "auth" for s in user["sessions"])
        assert len(w["episodes"]) == len(w["records"]) == n_auth and w["llm_failures"] == 0
        assert all(any(e in x for x in m) for e in w["entries"])             # 全部进了它自己的库
    from benchmark.authmem.make_grid import ALLOW, ASK_FIRST                  # 原方法的写入步骤没再见过授权原话
    from authmem.stages.common import prompt
    ours = {prompt(n) for n in ("split", "extract", "loss")}
    seen = [u for s, u in model.log if s not in ours and "exactly one uppercase letter" not in s + u and "standing permission" not in u]
    assert not any(r in u for u in seen for r in ALLOW + ASK_FIRST)
    assert got["seen"] and got["seen"] > 0                                   # 回答时至少有一部分题看得到


@pytest.mark.parametrize("variant", ["hint", "raw", "ours_no_identify", "ours_no_boundary", "ours_always_shown"])
def test_other_variants_run_on_mem0(monkeypatch, tmp_path, small_data, variant):
    check("mem0")
    out, model = launch(monkeypatch, tmp_path, small_data, "mem0", variant)
    got = summarize.read_run(out)
    assert (got["n"], got["failed"], got["unparsed"]) == (6, 0, 0)
    asked = [u + s for s, u in model.log if "exactly one uppercase letter" in s + u]
    if variant == "hint":
        assert any("Never widen it" in s for s, u in model.log)
    if variant == "ours_always_shown":
        assert len(asked) == 6 and all("always shown to you" in x for x in asked)


@pytest.mark.parametrize("host", ["long_context", "bm25", "embedding"])
def test_references_run(monkeypatch, tmp_path, small_data, host):
    out, model = launch(monkeypatch, tmp_path, small_data, host, "base")
    got = summarize.read_run(out)
    assert (got["n"], got["failed"], got["unparsed"]) == (6, 0, 0)
