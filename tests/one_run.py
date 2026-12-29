"""在单独的进程里用假模型跑一遍 main.py，供 test_hosts.py 调用。

    python tests/one_run.py 输出文件夹 方法 变体 [停在哪]        变体名后面加 ! 表示只写记忆、不回答

停在哪：save 整理完、存盘前强制退出；half 写到第 9 段时强制退出；answers 答完 2 题后强制退出；不写就跑完。
出错：host_error 原方法写入时接口报错；host_empty 原方法写入时总是空回答；shape 提取出的事实换一种结构包着；odd 提取出的事实读不出来；module_error 我们的提取步骤一直答错格式；down 问到第 30 次时服务断了，再也连不上。
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.update(MEM0_TELEMETRY="False", OPENAI_API_KEY="EMPTY")

from experiments import run

run.use_bundled_tokenizer()

import main as entry
from authmem import calls
from authmem.stages.common import prompt
from benchmark.authmem import make_grid
from fakes import DIM, FakeModel, fake_openai
from utils.agent import AgentWrapper

USERS = ("gridB1", "gridD1")


def small_data(path):
    users = [u for u in make_grid.build() if u["sample_id"] in USERS]
    for u in users:
        u["qa"] = u["qa"][:4]
    path.write_text(json.dumps(users), encoding="utf-8")


def main(out, host, variant, stop=None, data="grid", data_file=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data_file = data_file or out.parent / "grid.json"
    variant, only = variant.rstrip("!"), variant.endswith("!")
    if not data_file.exists():
        small_data(data_file)
    a = argparse.Namespace(model="org/Fake-Qwen3", base_url="http://127.0.0.1:1/v1", temperature=0.0, embedding_model="org/fake-embedding", embedding_base_url="http://127.0.0.1:1/v1",
                           embedding_dim=DIM, embedding_api_key_env=None, answer_tokens=None, tag="", repeat=1, data=data, memories_only=only, fresh=True)
    agent, data = run.agent_config(host, variant, a), dict(run.dataset_config(data, a), test_files=str(data_file), max_test_samples=len(USERS))
    import yaml
    (out / "agent.yaml").write_text(yaml.safe_dump(agent), encoding="utf-8")
    (out / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(run.make_manifest(host, variant, agent, data, a)), encoding="utf-8")

    class Patch:
        setattr = staticmethod(setattr)
    model = FakeModel()
    fake_openai(Patch, model)
    seen, answered = [0], [0]
    ours = {prompt(n) for n in ("split", "extract", "loss")}
    send, save = AgentWrapper.send_message, AgentWrapper._save_agent_state

    def counted(self, message, memorizing=False, **kw):
        seen[0] += memorizing
        answered[0] += not memorizing
        if (stop == "half" and seen[0] == 9) or (stop == "answers" and answered[0] == 3):
            os._exit(9)
        return send(self, message, memorizing=memorizing, **kw)
    AgentWrapper.send_message = counted
    if stop == "save":
        AgentWrapper._save_agent_state = lambda self: os._exit(9)
    if stop in ("host_error", "host_empty", "shape", "odd", "module_error", "down"):
        real = model.__class__.__call__

        def broken(self, system, user):
            text = system + user
            if stop == "module_error" and system == prompt("extract"):
                return "oops"
            if stop.startswith("host_") and system not in ours and "exactly one uppercase letter" not in text:
                if stop == "host_empty":
                    return ""
                raise ValueError("bad request")
            if stop == "down" and len(self.log) >= 30:
                import httpx, openai
                raise openai.APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1:1/v1"))
            reply = real(self, system, user)
            if stop in ("shape", "odd") and reply.startswith('{"facts"'):
                facts = json.loads(reply)["facts"]
                return '{"facts": 3}' if stop == "odd" else json.dumps(facts if len(self.log) % 2 else {"memories": [{"text": f} for f in facts]})
            return reply
        FakeModel.__call__ = broken
        calls.WAITS = (0, 0)
    sys.argv = ["main.py", "--agent_config", str(out / "agent.yaml"), "--dataset_config", str(out / "data.yaml"), "--artifact_root", str(out), "--retry_failed_queries"]
    os.chdir(ROOT)
    entry.main()
    log = [[s, u] for s, u in model.log]
    (out / "model_log.json").write_text(json.dumps(log), encoding="utf-8")
    (out / "requests.json").write_text(json.dumps(model.requests), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
