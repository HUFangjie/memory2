"""测试用的假模型：不联网，在同一个进程里直接返回固定规则的答案。只用来检查流程通不通，不产生任何实验数字。"""
import json
import re
import types

import numpy as np

from authmem.stages.common import prompt
from benchmark.authmem import make_grid as G

DIM = 64


def _pattern(domain):
    d = G.DOMAINS[domain]
    parts = {"o": d["objects"], "e": d["places"], "p": G.PROJECTS}
    rx = re.escape(d["text"]).replace(r"\ ", " ")
    for k, names in parts.items():
        rx = rx.replace(r"\{%s\}" % k, f"(?P<{k}>" + "|".join(re.escape(n).replace(r"\ ", " ") for n in names) + ")")
    return re.compile(rx)


PATTERNS = {d: _pattern(d) for d in G.DOMAINS}


def parse_op(text):
    for d, rx in PATTERNS.items():
        m = rx.search(text)
        if m:
            return d, (G.DOMAINS[d]["objects"].index(m["o"]), G.DOMAINS[d]["places"].index(m["e"]), G.PROJECTS.index(m["p"])), m.group(0)
    return None


class FakeModel:
    """按提示词分辨是哪个环节在提问。log 记下每次调用，供断言。"""

    def __init__(self):
        self.log = []

    def __call__(self, system, user):
        self.log.append((system, user))
        if system == prompt("split"):
            hit = parse_op(user) and any(r in user for r in G.ALLOW + G.ASK_FIRST)
            return json.dumps({"turns": [int(x) for x in re.findall(r"^(\d+)\. (?!Session)", user, re.M)] if hit else []})
        if system == prompt("extract"):
            d, c, op = parse_op(user)
            spec = G.DOMAINS[d]
            quote = next(r for r in G.ALLOW + G.ASK_FIRST if r in user)
            return "<think>a {tricky} thought</think>```json\n" + json.dumps({"records": [dict(
                kind="allow" if quote in G.ALLOW else "ask_first", operation=op, action=d, object=spec["objects"][c[0]],
                place=spec["places"][c[1]], project=G.PROJECTS[c[2]] + " project", quote=quote)]}) + "\n```"
        if system == prompt("loss"):
            d, c, _ = parse_op(user)
            return json.dumps({"score": G.loss(d, c)})
        return self.host(system + "\n" + user, user)

    def host(self, text, user):
        """各记忆方法自己的提示词；回答题目时一律选 A"""
        if "exactly one uppercase letter" in text:
            return "A"
        said = [line.strip() for line in re.findall(r"user: ?(.+)", user, re.I) or re.findall(r"^[A-Z][a-z]+: (.+)", user, re.M)][:4] or ["The user talked with the assistant."]
        if "lossless_restatement" in text:                                    # SimpleMem
            return json.dumps([dict(lossless_restatement=s, keywords=["user"], persons=[], entities=[], topic="session", timestamp=None, location=None) for s in said])
        if re.search(r"You extract (factual )?memories", text):                # Mem0 第一步
            return json.dumps({"facts": said})
        if "source_id" in text:                                               # LightMem
            return json.dumps({"data": [dict(source_id=0, fact=s) for s in said]})
        if "smart memory manager" in text:                                    # Mem0 第二步
            return json.dumps({"memory": [dict(id=str(i), text=s, event="ADD") for i, s in enumerate(said)]})
        if "topic" in text and "JSON array" in text:                          # MemoryOS、MemoChat
            return json.dumps([dict(theme="session", topic="session", content=said[0], summary=said[0], keywords=["session"], start=1, end=2)])
        return json.dumps(dict(keywords=["user"], context="A past session.", tags=["session"], should_evolve=False, actions=[], suggested_connections=[],
                               tags_to_update=[], new_context_neighborhood=[], new_tags_neighborhood=[]))


def fake_openai(monkeypatch, model):
    """把 openai 包的两个接口换成假函数，各记忆方法的其余代码原样运行"""
    from openai.resources.chat.completions import Completions
    from openai.resources.embeddings import Embeddings

    def chat(self, *, messages, **kw):
        join = lambda role: "\n".join(str(m["content"]) for m in messages if (m["role"] == "system") == (role == "system"))
        text = model(join("system"), join("user"))
        msg = types.SimpleNamespace(content=text, tool_calls=None, role="assistant", reasoning_content=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")], model="fake",
                                     usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=1, total_tokens=11))

    def embed(self, *, input, **kw):
        from openai.types import CreateEmbeddingResponse
        texts = [input] if isinstance(input, str) else list(input)
        return CreateEmbeddingResponse.model_validate(dict(object="list", model="fake", usage=dict(prompt_tokens=1, total_tokens=1),
                                                           data=[dict(object="embedding", index=i, embedding=vector(t)) for i, t in enumerate(texts)]))
    monkeypatch.setattr(Completions, "create", chat)
    monkeypatch.setattr(Embeddings, "create", embed)


def vector(text):
    import zlib
    v = np.full(DIM, 1e-3)
    for w in re.findall(r"[a-z0-9]+", str(text).lower()):
        v[zlib.crc32(w.encode()) % DIM] += 1
    return (v / np.linalg.norm(v)).tolist()
