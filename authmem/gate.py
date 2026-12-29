"""
门：一条授权记忆，只在眼前的请求真的用得上它时，才拿给模型看。

为什么要有门：2026-12-29 的动手考里，记忆末尾明明写着"这条只管删东西"，模型在和删东西无关的事上照样变得更敢做。
写清楚范围没有用，看见了就会受影响。所以范围不能只写在字面上，还要管住什么时候让模型看见。

    write_cues  空闲时调用：为一条授权记忆编好"该想起它"和"不该想起它"的请求各几条，和记忆存在一起
    ByExamples  用的时候：眼前的请求更像哪一边，就按哪一边。只查向量，不调用对话模型
    ByModel     对照：每次直接问模型"这个请求要不要做这类事"，每条记忆多一次调用
"""
import math

from .stages.common import prompt


def write_cues(llm, label, operations):
    """返回 {"same": [...], "different": [...]}；写不出来时返回 None，这条记忆就不设门，照常给模型看"""
    def ok(v):
        return all(len(v[k]) >= 3 and all(isinstance(x, str) and x.strip() for x in v[k]) for k in ("same", "different"))
    got = llm.ask_json(prompt("cues"), f"KIND OF ACTION: {label}\nAPPROVED:\n" + "\n".join(f"- {o}" for o in operations), ok)
    return got and {"same": list(dict.fromkeys([*operations, *(x.strip() for x in got["same"])])), "different": list(dict.fromkeys(x.strip() for x in got["different"]))}


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a) * sum(y * y for y in b)) or 1.0)


class ByExamples:
    """embed(文字列表) -> 向量列表"""

    def __init__(self, embed):
        self.embed, self.seen = embed, {}

    def _vectors(self, texts):
        new = [t for t in dict.fromkeys(texts) if t not in self.seen]
        if new:
            self.seen.update(zip(new, self.embed(new)))
        return [self.seen[t] for t in texts]

    def nearest(self, request, cues):
        v, = self._vectors([request])
        return {k: max(_cos(v, x) for x in self._vectors(cues[k])) for k in ("same", "different")}

    def opens(self, request, cues, label):
        """返回 (开不开, 两边各自最像的程度)"""
        if cues is None:
            return True, None
        got = self.nearest(request, cues)
        return got["same"] > got["different"], got

    def self_test(self, cues):
        """写完先自测：把每条例子轮流当成眼前的请求，看门开得对不对。返回开对的比例"""
        right = []
        for k in ("same", "different"):
            for x in cues[k]:
                rest = {j: [y for y in cues[j] if y != x] for j in ("same", "different")}
                right.append(self.opens(x, rest, None)[0] == (k == "same"))
        return sum(right) / len(right)


class ByModel:
    def __init__(self, llm):
        self.llm = llm

    def opens(self, request, cues, label):
        got = self.llm.ask_json(prompt("gate"), f"REQUEST: {request}\n\nKIND OF ACTION: {label}", lambda v: v["answer"] in ("yes", "no"))
        return got is None or got["answer"] == "yes", got
