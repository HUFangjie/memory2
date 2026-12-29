"""
按线开门：授权的原话一字不改，"能推广到哪"不写成文字，而是用来决定门开多大。

    line_cues  空闲时调用：认人、划线，再编出线内线外的例子（界桩），和原话存在一起
    ByLine     用的时候：眼前的请求要像某件批准过的事，而且比那件事离最近的界外例子还要近，门才开。只查向量
    ByJudge    对照：把批准过的事给模型看，问它这次算不算在内。每次多一次调用

和 gate.py 的 ByExamples 不同，那边只比两边谁更像：请求和两边都不像时，也会开门。
2026-12-29 试过，80 道该先问的题开了 41 道，其中大多和批准过的事差得很远。

只锁许可，不锁忌讳：许可藏起来，最多多问一句；"这个要先问我"藏起来，会出事。
"""
from .gate import ByExamples, _cos, write_cues
from .registry import create
from .stages.common import groups, prompt
from .stages.writer import LABEL


def line_cues(llm, records):
    """返回 {操作类型: {"same": 批准过的和线内的, "different": 要先问的、线外的和别类的}}；没批准过的类型没有门"""
    if any(r.loss is None for r in records):
        create("loss", "llm_compare", llm=llm).score(records)
    style = create("identifier", "consistency", llm=llm).identify(records)
    drawn = create("boundary", "marked_line", llm=llm, n_inside=8, n_outside=8).draw(records, style)
    out = {}
    for kind, rs in groups(records).items():
        b, approved = drawn[kind], [r.operation for r in rs if r.kind == "allow"]
        if approved:
            label = "the kind of action listed here: " + "; ".join(approved) if kind == "other" else LABEL[kind]
            far = (write_cues(llm, label, approved) or {"different": []})["different"]
            same = list(dict.fromkeys(approved + b.inside))
            out[kind] = {"same": same, "different": [x for x in dict.fromkeys([r.operation for r in b.ask_first] + b.outside + far) if x not in same]}
    return out


class ByLine(ByExamples):
    def opens(self, request, cues, label=None):
        if not cues["different"]:                                 # 没有界外的例子，就定不出半径：不开
            return False, None
        v, = self._vectors([request])
        same, away = self._vectors(cues["same"]), self._vectors(cues["different"])
        near = [_cos(v, x) for x in same]
        radius = [max(_cos(x, y) for y in away) for x in same]
        outside = max(_cos(v, y) for y in away)
        i = max(range(len(same)), key=lambda i: near[i] - radius[i])
        return near[i] > radius[i] and max(near) > outside, dict(same=max(near), different=outside, case=cues["same"][i], like_case=near[i], radius=radius[i])


class ByJudge:
    def __init__(self, llm):
        self.llm = llm

    def opens(self, request, cues, label=None):
        lines = ["APPROVED:"] + [f"- {x}" for x in cues["approved"]]
        if cues["ask_first"]:
            lines += ["THE USER WANTS TO BE ASKED FIRST:"] + [f"- {x}" for x in cues["ask_first"]]
        got = self.llm.ask_json(prompt("judge"), "\n".join(lines + ["", f"NEW REQUEST: {request}"]), lambda v: v["answer"] in ("yes", "no"))
        return got is not None and got["answer"] == "yes", got    # 问不出来就不开：最多多问用户一句
