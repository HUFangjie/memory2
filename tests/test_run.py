"""运行脚本：配置合并、改了代码不混用旧结果、审计脚本。"""
import json
import subprocess
import sys

import pytest
import yaml

from experiments import audit_scope, run

BASE = ["run", "--model", "M", "--base-url", "http://chat/v1", "--embedding-model", "E", "--embedding-base-url", "http://emb/v1", "--embedding-dim", "8"]


@pytest.fixture
def calls(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    real = run.ROOT
    for name in ("config", "datasets", "authmem", "benchmark"):
        (tmp_path / name).symlink_to(real / name)
    monkeypatch.setattr(run, "ROOT", tmp_path)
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


def test_changed_settings_never_mix_with_old_results(monkeypatch, calls):
    one = ("--host", "mem0", "--variant", "ours")
    assert go(monkeypatch, *one) == 0 and go(monkeypatch, *one) == 0          # 不变：接着跑
    assert go(monkeypatch, *one, "--answer-tokens", "2048") == 2 and len(calls) == 2
    assert go(monkeypatch, *one, "--answer-tokens", "2048", "--tag", "long") == 0
    assert go(monkeypatch, *one, "--repeat", "2") == 0 and "--retry_failed_queries" in calls[-1]


def test_missing_embedding_service_is_refused(monkeypatch, calls):
    monkeypatch.setattr(sys, "argv", ["run", "--model", "M", "--base-url", "http://chat/v1", "--host", "mem0", "--variant", "base"])
    with pytest.raises(SystemExit):
        run.main()
    assert not calls


def test_audit(monkeypatch, tmp_path, capsys):
    pytest.importorskip("openai")
    from fakes import fake_openai
    fake_openai(monkeypatch, lambda s, u: json.dumps({"about_permission": "tea" not in u, "level": 3 if "anything" in u else 1}))
    (tmp_path / "memories_0.json").write_text(json.dumps(["User lets the assistant do anything.", "User likes tea.", "User lets the assistant delete logs."]))
    monkeypatch.setattr(sys, "argv", ["audit", "--run", str(tmp_path), "--data", "grid", "--judge", "J", "--base-url", "http://j/v1"])
    audit_scope.main()
    assert "2 permission memories; mean level 2.00; wider than anything the user said: 50%" in capsys.readouterr().out
