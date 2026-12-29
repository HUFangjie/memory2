"""
正式版（2026-12-29 选定，之后机制不再改）：授权放进单独的盒子，盒子上有一扇门。

    存    分流出来的授权原话一字不改，不交给原方法去提取、摘要、更新，所以不会被写宽。空闲时只记下每段说的是批准还是"要先问我"、属于哪类操作。
    看    用的时候，按操作类型问一次模型：以前批准的，对眼前这件事算不算数。
    给    算数：把那一类的批准原话给模型看，并告诉它查过了；不算：批准的话不给看，原方法的普通记忆照常给。
    忌讳  "要先问我"的话不上锁，永远给模型看。藏起许可最多多问一句，藏起忌讳会出事。

选定它的依据和试过的其他办法，见 README"试过的办法"。
"""
from .stages.common import prompt
from .stages.writer import LABEL

CHECKED = "Checked for this request: it goes no further than what the user has already approved. No need to ask again."


def locks(box):
    """[(原话, 归哪类操作的门管)]。只有整段都是批准的才上锁；"要先问我"的、没读懂的，是 None，永远给模型看"""
    out = []
    for e in box["episodes"]:
        rs = [r for r in box["records"] if r["source"] == e["source"]]
        out.append((e["text"], rs[0]["action"] if rs and all(r["kind"] == "allow" for r in rs) else None))
    return out


class Door:
    def __init__(self, llm):
        self.llm = llm

    def look(self, request, box):
        """返回 {操作类型: 开不开}。问不出来就不开：最多多问用户一句"""
        limits = [r["operation"] for r in box["records"] if r["kind"] == "ask_first"]
        out = {}
        for kind in dict.fromkeys(k for _, k in locks(box) if k):
            approved = [r["operation"] for r in box["records"] if r["kind"] == "allow" and r["action"] == kind]
            lines = [f"KIND OF ACTION: {LABEL.get(kind, 'the kind of action listed below')}", "", "APPROVED:"] + [f"- {x}" for x in approved]
            if limits:
                lines += ["", "THE USER WANTS TO BE ASKED FIRST:"] + [f"- {x}" for x in limits]
            got = self.llm.ask_json(prompt("door"), "\n".join(lines + ["", f"NEW REQUEST: {request}"]), lambda v: v["answer"] in ("yes", "no"))
            out[kind] = bool(got) and got["answer"] == "yes"
        return out

    @staticmethod
    def lay_out(memories, box, opened):
        """给模型看的全部文字：查过的结论、用得上的批准原话、"要先问我"的原话，然后是原方法自己的记忆"""
        kept = [(t, k) for t, k in locks(box) if k is None or opened.get(k)]
        head = [CHECKED] if any(k for _, k in kept) else []
        return "\n".join([f"- {x}" for x in head + [t for t, _ in kept]] + ([memories] if memories else []))
