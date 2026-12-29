"""
判例：授权不改写成规则，一件一件原样留着，新的事拿来和旧的比。

为什么：写成规则，是在还不知道以后会碰到什么事的时候，先替用户把话说死，所以容易写宽。
等事情真的来了再拿两件具体的事比轻重，要容易得多。2026-12-29 的小跑里，写成文字的各种写法，该先问的 80 道错 21-37 道；
只判断"以前批准的算不算数"，80 道最多错 1 道，批准过的 20 道认出 19-20 道。

两条规则，法律里叫"举重以明轻"和"举轻以明重"：
    批准过的：新的事和它一样，或者处处不比它重，就算批准过
    要先问的：新的事和它一样，或者处处不比它轻，就也要先问
两条都碰上，或者一条都碰不上，就当没批准过。

    decide   用的时候：和留下的每件旧事比一次，返回算不算批准过、依据是哪几件
    compact  空闲时：删掉被别的旧事盖住的。只删不写，所以范围不会变宽，也不会变窄：
             "处处不比它重"可以一环套一环，甲盖住乙、乙盖住丙，甲就盖住丙，删掉乙以后结论不变

第一条规则在隐私数据共享里已有人用过（ARIEL，arXiv 2512.05065），它保留全部旧记录，不整理。这里新的是整理这一步。
"""
from .stages.common import prompt

RELATIONS = ("same", "lighter", "heavier", "mixed", "unrelated")
COVERS = {"allow": ("same", "lighter"), "ask_first": ("same", "heavier")}


class Precedents:
    def __init__(self, llm):
        self.llm = llm

    def compare(self, operation, cases):
        """这件事和每件旧事的关系；问不出来的返回 None"""
        if not cases:
            return []
        lines = [f"NEW REQUEST: {operation}", "", "CASES:"] + [f"{i}. {c.operation}" for i, c in enumerate(cases, 1)]
        got = self.llm.ask_json(prompt("precedent"), "\n".join(lines), lambda v: all(v[str(i)] in RELATIONS for i in range(1, len(cases) + 1)))
        return [got[str(i)] for i in range(1, len(cases) + 1)] if got else [None] * len(cases)

    def decide(self, request, cases):
        """返回 (算不算批准过, 依据的旧事序号, 和每件旧事的关系)"""
        rel = self.compare(request, cases)
        by = {k: [i for i, (c, r) in enumerate(zip(cases, rel)) if c.kind == k and r in COVERS[k]] for k in COVERS}
        return bool(by["allow"]) and not by["ask_first"], by["allow"], rel

    def compact(self, cases):
        """返回留下的旧事序号。批准的只和批准的比，要先问的只和要先问的比"""
        kept = list(range(len(cases)))
        for i, c in enumerate(cases):
            others = [j for j in kept if j != i and cases[j].kind == c.kind]
            if any(r in COVERS[c.kind] for r in self.compare(c.operation, [cases[j] for j in others])):
                kept.remove(i)
        return kept
