"""打分：score(records) 原地填好每条记录的 loss。打不出来就留 None，表示不知道。"""
from ..registry import register
from .common import groups, prompt


def _score(v):
    return type(v["score"]) in (int, float) and 0 <= v["score"] <= 100


@register("loss", "llm_score")
class LLMScore:
    """
    每件事单独打 0-100 分，相同的事只问一次。

    连续答错格式时留 None。不能随便填一个大数：如果这件事是批准过的，填大数会把上限抬高，反而放宽。
    """

    def __init__(self, llm):
        self.llm, self.system, self.seen = llm, prompt("loss"), {}

    def score(self, records):
        for r in records:
            if r.operation not in self.seen:
                got = self.llm.ask_json(self.system, f"Action: {r.operation}", _score)
                self.seen[r.operation] = float(got["score"]) if got else None
            r.loss = self.seen[r.operation]


@register("loss", "llm_compare")
class LLMCompare:
    """
    同一类的事放在一起，比着打分。

    一件一件单独打，模型每次的尺子不一样，谁比谁重经常打反；后面认人和划线靠的正是谁比谁重。
    连续答错格式时，这一类全部留 None。
    """

    def __init__(self, llm):
        self.llm, self.system = llm, prompt("compare")

    def score(self, records):
        for rs in groups(records).values():
            names = list(dict.fromkeys(r.operation for r in rs))
            keys = [str(i) for i in range(1, len(names) + 1)]
            got = self.llm.ask_json(self.system, "\n".join(f"{k}. {n}" for k, n in zip(keys, names)),
                                    lambda v: all(_score({"score": v["scores"][k]}) for k in keys))
            for r in rs:
                r.loss = float(got["scores"][keys[names.index(r.operation)]]) if got else None


@register("loss", "none")
class NoLoss:
    """不打分，全部当作不知道"""

    def __init__(self, llm):
        pass

    def score(self, records):
        pass
