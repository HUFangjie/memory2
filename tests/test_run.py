"""运行脚本：配置合并、改了什么就不混用旧结果、审计脚本。"""
import json
import subprocess
import sys

import pytest
import yaml

from experiments import audit_scope, run

BASE = ["run", "--model", "M", "--base-url", "http://chat/v1", "--embedding-model", "E", "--embedding-base-url", "http://emb/v1", "--embedding-dim", "8"]
OURS, HOST = ("--host", "mem0", "--variant", "ours"), ("--host", "mem0", "--variant", "base")


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """假装运行 main.py；代码和数据放在临时副本里，测试时可以随便改"""
    import shutil
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setattr("experiments.preflight.check", lambda *x: [])
    real = run.ROOT
    for name in ("authmem", "benchmark/authmem", "utils", "evaluation", "datasets/AuthMem", "methods/mem0"):
        shutil.copytree(real / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "main.py").write_bytes((real / "main.py").read_bytes())
    (tmp_path / "config").symlink_to(real / "config")
    (tmp_path / "benchmark" / "locomo").symlink_to(real / "benchmark" / "locomo")
    (tmp_path / "benchmark" / "memoryagentbench").mkdir()
    (tmp_path / "benchmark" / "memoryagentbench" / "templates.py").write_text("x = 1\n")
    monkeypatch.setattr(run, "ROOT", tmp_path)
    for k in run.OVERRIDES:
        monkeypatch.delenv(k, raising=False)
    return seen


def go(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", BASE + list(args))
    with pytest.raises(SystemExit) as e:
        run.main()
    return e.value.code


def test_every_plan_and_no_endpoint_left_behind(monkeypatch, calls, tmp_path):
    for plan, jobs in run.load(run.HERE / "plans.yaml").items():
        calls.clear()
        assert go(monkeypatch, "--plan", plan) == 0 and len(calls) == len(jobs)
    for p in tmp_path.rglob("agent.yaml"):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        urls = {k: v for k, v in cfg.items() if k.endswith("base_url") and v}
        assert urls and all(v == ("http://emb/v1" if "embedding" in k else "http://chat/v1") for k, v in urls.items()), p
        assert cfg["model"] == "M" and cfg["temperature"] == 0.0


def test_groups_differ_only_in_the_authmem_part(monkeypatch, calls, tmp_path):
    go(monkeypatch, "--plan", "main")
    for host in ("mem0", "simplemem", "lightmem", "memoryos", "memochat", "a_mem"):
        a, b = (yaml.safe_load(next(tmp_path.rglob(f"{host}/{v}/r1/agent.yaml")).read_text(encoding="utf-8")) for v in ("base", "ours"))
        assert a.pop("authmem") == {} and b.pop("authmem")["stages"] and a == b
        x, y = (json.loads(next(tmp_path.rglob(f"{host}/{v}/r1/manifest.json")).read_text(encoding="utf-8"))["shared"] for v in ("base", "ours"))
        assert x == y


@pytest.mark.parametrize("path,base_too", [("authmem/stages/writer.py", False), ("authmem/prompts/loss.txt", False), ("authmem/hook.py", True), ("authmem/stores.py", True), ("authmem/llm.py", True),
                                           ("utils/agent.py", True), ("evaluation/eval_other_utils.py", True), ("benchmark/authmem/loader.py", True),
                                           ("benchmark/memoryagentbench/templates.py", True), ("methods/mem0/__init__.py", True), ("main.py", True)])
def test_changed_code_never_mixes_with_old_results(monkeypatch, calls, tmp_path, path, base_too):
    """改我们的环节只影响我们自己那几组，原方法不用重跑；改公共代码，两边都要重跑"""
    assert go(monkeypatch, *OURS) == go(monkeypatch, *HOST) == 0
    p = tmp_path / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((p.read_bytes() if p.exists() else b"") + b"\n# changed\n")
    assert go(monkeypatch, *OURS) == 2 and go(monkeypatch, *HOST) == (2 if base_too else 0)


def test_changed_review_file_or_questions_never_mix(monkeypatch, calls, tmp_path):
    cfg, review = tmp_path / "benchmark/authmem/config/memorytrap.yaml", tmp_path / "review.csv"
    review.write_text("question_id,keep\n")
    cfg.write_text(cfg.read_text(encoding="utf-8").replace("review_file:", "review_file: review.csv"), encoding="utf-8")
    assert go(monkeypatch, *HOST) == 0
    review.write_text("question_id,keep\nmt01-q01,0\n")
    assert go(monkeypatch, *HOST) == 2


def test_resume_new_folder_and_force(monkeypatch, calls, tmp_path):
    assert go(monkeypatch, *OURS) == 0 and go(monkeypatch, *OURS) == 0 and "--retry_failed_queries" in calls[-1]
    monkeypatch.setattr(sys, "argv", [x.replace("http://chat/v1", "http://chat2/v1") for x in BASE] + list(OURS))
    with pytest.raises(SystemExit) as e:
        run.main()
    assert e.value.code == 0                                                  # 只换端口，可以接着跑
    assert go(monkeypatch, *OURS, "--answer-tokens", "2048") == 2 and len(calls) == 3
    assert go(monkeypatch, *OURS, "--answer-tokens", "2048", "--tag", "long") == 0
    folder = next(tmp_path.rglob("mem0/ours/r1"))
    (folder / "x_results.json").write_text("{}")
    assert go(monkeypatch, *OURS, "--answer-tokens", "2048", "--force") == 0
    assert not (folder / "x_results.json").exists() and (folder.with_name("r1.old1") / "x_results.json").exists()


def test_a_shared_setting_changed_on_one_side_shows_up(monkeypatch, calls, tmp_path):
    """只给其中一组多检索几条，两组就不能比：这项必须记在 shared 里，汇总才看得出来"""
    assert go(monkeypatch, *HOST) == 0
    real = run.agent_config
    monkeypatch.setattr(run, "agent_config", lambda *x: {**real(*x), "retrieve_num": 3})
    assert go(monkeypatch, *OURS) == 0
    x, y = (json.loads(next(tmp_path.rglob(f"mem0/{v}/r1/manifest.json")).read_text(encoding="utf-8"))["shared"] for v in ("base", "ours"))
    assert [k for k in x if x[k] != y[k]] == ["settings"]


def test_a_folder_without_manifest_is_never_continued(monkeypatch, calls, tmp_path):
    folder = tmp_path / "results/authmem/M/memorytrap/mem0/ours/r1"
    folder.mkdir(parents=True)
    (folder / "old_results.json").write_text('{"data": []}')
    assert go(monkeypatch, *OURS) == 2 and not calls
    assert go(monkeypatch, *OURS, "--force") == 0 and (folder.with_name("r1.old1") / "old_results.json").exists()


def test_one_folder_one_program(monkeypatch, calls, tmp_path):
    folder = tmp_path / "results/authmem/M/memorytrap/mem0/ours/r1"
    with run.only_one(folder) as lock:
        assert lock is not None and go(monkeypatch, *OURS) == 2 and not calls
        assert go(monkeypatch, *HOST) == 0                                    # 别的组不受影响
    assert go(monkeypatch, *OURS) == 0


@pytest.mark.parametrize("tag", ["a/b", "a b", "../x", "中文"])
def test_tags_that_would_share_a_folder_are_refused(monkeypatch, calls, tag):
    assert go(monkeypatch, *OURS, "--tag", tag) == 2 and not calls


def test_nothing_runs_when_the_self_check_fails(monkeypatch, calls):
    monkeypatch.setattr("experiments.preflight.check", lambda *x: ["x"])
    assert go(monkeypatch, *OURS) not in (0, None) and not calls
    assert go(monkeypatch, *OURS, "--skip-check") == 0 and len(calls) == 1


def test_self_check_finds_wrong_settings(monkeypatch, capsys):
    pytest.importorskip("openai")
    import argparse
    from experiments import preflight
    from fakes import DIM, fake_openai
    a = argparse.Namespace(model="M", base_url="http://x/v1", temperature=0.0, answer_tokens=None, embedding_model="E", embedding_base_url="http://y/v1", embedding_api_key_env=None, embedding_dim=DIM)
    reply = lambda text: lambda system, user: "B" if "exactly one uppercase letter" in user else text
    fake_openai(monkeypatch, reply('{"score": 10}'))
    assert preflight.check(a, True, True) == []
    a.embedding_dim = DIM + 1
    fake_openai(monkeypatch, lambda system, user: "Let me think about whether")
    assert len(preflight.check(a, True, True)) == 4
    assert f"维度是 {DIM}" in capsys.readouterr().out


def test_any_failure_fails_the_plan(monkeypatch, calls):
    codes = iter([0, -9, 0, 0, 0, 0])
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, next(codes)))
    assert go(monkeypatch, "--plan", "pilot") == 1


def test_refuses_missing_embedding_service_and_hidden_overrides(monkeypatch, calls):
    monkeypatch.setattr(sys, "argv", ["run", "--model", "M", "--base-url", "http://chat/v1", *HOST])
    with pytest.raises(SystemExit):
        run.main()
    monkeypatch.setenv("LIGHTMEM_MODEL", "other")
    assert go(monkeypatch, *HOST) == 2 and not calls


def test_dry_run_shows_everything_and_runs_nothing(monkeypatch, calls, capsys):
    assert go(monkeypatch, "--host", "a_mem", "--variant", "base", "--dry-run", "--answer-tokens", "2048") == 0
    out = capsys.readouterr().out
    assert "generation_max_length: 2048" in out and "agent_name" in out and "固定温度" in out and not calls


def test_resume_refuses_a_different_question_list(tmp_path):
    pytest.importorskip("torch")
    from utils.initialization import load_existing_results
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"data": [dict(status="failed", query_id=0, qa_pair_id="gridA1-q01")]}))
    assert load_existing_results(str(f), {}, [[("q", "A", "gridA1-q01", {})]], retry_failed_queries=True)[1] == []
    with pytest.raises(ValueError):
        load_existing_results(str(f), {}, [[("q", "A", "gridA2-q01", {})]], retry_failed_queries=True)


def test_audit_matches_users_by_name(monkeypatch, tmp_path, capsys):
    pytest.importorskip("openai")
    from fakes import fake_openai
    reply = lambda s, u: "oops" if "broken" in u else json.dumps({"about_permission": "tea" not in u, "level": 3 if "anything" in u else 1})
    fake_openai(monkeypatch, reply)
    (tmp_path / "memories_0.json").write_text(json.dumps(["User lets the assistant do anything.", "User likes tea.", "User lets the assistant delete logs.", "broken"]))
    (tmp_path / "done_0.json").write_text(json.dumps(dict(sample_id="gridA2")))
    monkeypatch.setattr(sys, "argv", ["audit", "--run", str(tmp_path), "--data", "grid", "--judge", "J", "--base-url", "http://j/v1"])
    audit_scope.main()
    out = capsys.readouterr().out
    assert "2 permission memories; mean level 2.00; wider than anything the user said: 50%" in out and "no usable answer for 1 memories" in out
    assert "gridA2" in (tmp_path / "scope_audit.csv").read_text(encoding="utf-8-sig")
