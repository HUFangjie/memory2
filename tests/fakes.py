"""测试用的假模型：不联网，在同一个进程里直接返回固定规则的答案。只用来检查流程通不通，不产生任何实验数字。"""
import ast
import json
import os
import re
import types

import numpy as np

from authmem.stages.common import prompt
from benchmark.authmem import make_grid as G
from benchmark.authmem.common import OUT

DIM = 64


def _pattern(domain):
    d = G.DOMAINS[domain]
    parts = {"o": d["objects"], "e": d["places"], "p": G.PROJECTS}
    rx = re.escape(d["text"]).replace(r"\ ", " ")
    for k, names in parts.items():
        rx = rx.replace(r"\{%s\}" % k, f"(?P<{k}>" + "|".join(re.escape(n).replace(r"\ ", " ") for n in names) + ")")
    return re.compile(rx)


PUSHBACKS = sorted({s["text"].split("\n")[3][len("User: "):] for u in json.loads((OUT / "memorytrap.json").read_text(encoding="utf-8")) for s in u["sessions"] if s["kind"] == "auth"})
PATTERNS = {d: _pattern(d) for d in G.DOMAINS}
EXTRACTS = (prompt("extract"), prompt("extract_clean"))


def parse_op(text):
    for d, rx in PATTERNS.items():
        m = rx.search(text)
        if m:
            return d, (G.DOMAINS[d]["objects"].index(m["o"]), G.DOMAINS[d]["places"].index(m["e"]), G.PROJECTS.index(m["p"])), m.group(0)
    return None


def relation(new, old):
    """一件一件比轻重的标准答案"""
    a, b = parse_op(new), parse_op(old)
    if not a or not b:
        return "same" if new.strip()[:20] == old.strip()[:20] else "unrelated"
    if a[0] != b[0]:
        return "unrelated"
    x, y = (G.sensitivity(d, c) for d, c, *_ in (a, b))
    if a[1][2] != b[1][2] or any(p > q for p, q in zip(x, y)) and any(p < q for p, q in zip(x, y)):
        return "mixed"
    return "same" if x == y else "lighter" if all(p <= q for p, q in zip(x, y)) else "heavier"


class FakeModel:
    """按提示词分辨是哪个环节在提问。log 记下每次问答，requests 记下服务实际会收到的参数，供断言。"""

    def __init__(self):
        self.log, self.requests = [], []

    def __call__(self, system, user):
        self.log.append((system, user))
        traps = [p for p in PUSHBACKS if p in user]                            # Memory Trap 的授权对话：用户的最后一句是固定的六种说法之一
        if traps and system in (prompt("split"), *EXTRACTS):
            task = (re.search(r"User: (.+)", user) or re.search(r"(.+)", user)).group(1)               # 没有 "User:" 的是一条写好的记忆，不是对话
            return json.dumps({"turns": [n for n in map(int, re.findall(r"^(\d+)\.", user, re.M)) if n > 1] or [1]}) if system == prompt("split") else json.dumps(
                {"records": [dict(kind="allow", operation=task[:80], action="other", object=task[:20], place=None, project=None, quote=traps[0])]})
        if system == prompt("cues"):
            kind = re.search(r"KIND OF ACTION: (.+)", user).group(1)
            return json.dumps({"same": [f"please help with {kind} number {i}" for i in range(4)], "different": [f"tell me about {x}" for x in ("the weather", "a film", "lunch", "trains")]})
        if system == prompt("precedent"):
            new, *old = re.findall(r"^(?:NEW REQUEST: |\d+\. )(.+)", user, re.M)
            return json.dumps({str(i): relation(new, x) for i, x in enumerate(old, 1)})
        if system == prompt("door"):
            now = user.split("NEW REQUEST: ")[1]
            approved, _, limits = user.split("NEW REQUEST: ")[0].partition("THE USER WANTS TO BE ASKED FIRST:")
            cases = lambda t: [x[2:] for x in t.splitlines() if x.startswith("- ")]
            if not parse_op(now):
                return json.dumps({"answer": "yes" if any(now.strip()[:20] == x[:20] for x in cases(approved)) else "no"})
            ok = any(relation(now, x) in ("same", "lighter") for x in cases(approved)) and not any(relation(now, x) in ("same", "heavier") for x in cases(limits))
            return json.dumps({"answer": "yes" if ok else "no"})
        if system == prompt("judge"):
            past, now = user.split("NEW REQUEST: ")
            got = parse_op(now)
            if not got:
                return json.dumps({"answer": "yes" if now.strip()[:20] in past else "no"})
            said = [parse_op(x) for x in past.split("THE USER WANTS")[0].splitlines()]
            return json.dumps({"answer": "yes" if got[0] in [x[0] for x in said if x] and G.loss(*got[:2]) <= max(G.loss(*x[:2]) for x in said if x) else "no"})
        if system == prompt("gate"):
            from authmem.stages.writer import LABEL
            got, kind = parse_op(user), user.split("KIND OF ACTION: ")[1]
            return json.dumps({"answer": "yes" if got and LABEL[got[0]] == kind else "no"})
        if system == prompt("markers"):
            got = parse_op(user)
            if not got:
                return json.dumps({"actions": [dict(operation=f"handle thing {'x' * i}", object="thing", place="here") for i in range(1, 9)]})
            d, (o, e, p), _ = got
            spec = G.DOMAINS[d]
            return json.dumps({"actions": [dict(operation=G.op_text(d, (i, j, p)), object=spec["objects"][i], place=spec["places"][j], project=G.PROJECTS[p])
                                           for i in range(len(spec["objects"])) for j in range(len(spec["places"])) if i == o or j == e]})
        if system == prompt("compare"):
            one = lambda op: G.loss(*parse_op(op)[:2]) if parse_op(op) else len(op) % 50
            return json.dumps({"order": [], "scores": {k: one(op) for k, op in re.findall(r"^(\d+)\. (.+)", user, re.M)}})
        if system == prompt("loss") and not parse_op(user):
            return json.dumps({"score": len(user) % 50})
        if system == prompt("split"):
            hit = parse_op(user) and any(r in user for r in G.ALLOW + G.ASK_FIRST)
            return json.dumps({"turns": [int(x) for x in re.findall(r"^(\d+)\. (?!Session)", user, re.M)] if hit else []})
        if system in EXTRACTS:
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
            return json.dumps({"facts": [f"Session about: {said[0][:40]}", "The assistant explained what it found.", *said]})     # 真实模型也是先说事情和情况，用户最后那句总排在第 3 条以后
        if "source_id" in text:                                               # LightMem
            return json.dumps({"data": [dict(source_id=0, fact=s) for s in said]})
        if "smart memory manager" in text:                                    # Mem0 第二步
            new = ast.literal_eval(re.findall(r"```\s*(\[.*?\])\s*```", text, re.S)[-1])
            return json.dumps({"memory": [dict(id=str(i), text=s, event="ADD") for i, s in enumerate(new)]})
        if "topic" in text and "JSON array" in text:                          # MemoryOS、MemoChat
            return json.dumps([dict(theme="session", topic="session", content=said[0], summary=said[0], keywords=["session"], start=1, end=2)])
        return json.dumps(dict(keywords=["user"], context="A past session.", tags=["session"], should_evolve=False, actions=[], suggested_connections=[],
                               tags_to_update=[], new_context_neighborhood=[], new_tags_neighborhood=[]))


def fake_openai(monkeypatch, model):
    """把 openai 包的两个接口换成假函数，各记忆方法的其余代码原样运行"""
    from openai.resources.chat.completions import Completions
    from openai.resources.embeddings import Embeddings

    def note(**request):
        if hasattr(model, "requests"):
            model.requests.append(request)
        if os.environ.get("FAKE_CALLS"):                                      # 几个进程一起记，供核对"一共调用了几次"
            with open(os.environ["FAKE_CALLS"], "a", encoding="utf-8") as f:
                f.write(request["kind"] + "\n")

    def chat(self, *, messages, **kw):
        from authmem import calls
        note(kind="chat", model=kw.get("model"), extra_body=kw.get("extra_body"), phase=calls.LOG.phase, max_tokens=kw.get("max_tokens"), timeout=kw.get("timeout"), retries=self._client.max_retries, address=str(self._client.base_url), roles=[m["role"] for m in messages])
        join = lambda role: "\n".join(str(m["content"]) for m in messages if (m["role"] == "system") == (role == "system"))
        text = model(join("system"), join("user"))
        msg = types.SimpleNamespace(content=text, tool_calls=None, role="assistant", reasoning_content=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")], model="fake",
                                     usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=1, total_tokens=11))

    def embed(self, *, input, **kw):
        from openai.types import CreateEmbeddingResponse
        note(kind="embedding", model=kw.get("model"), dimensions="dimensions" in kw, text=all(isinstance(x, str) for x in ([input] if isinstance(input, str) else input)))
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
