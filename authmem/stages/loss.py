"""打分：score(records) 原地填好每条记录的 loss"""
from ..registry import register
from .common import prompt


@register("loss", "llm_score")
class LLMScore:
    """每件事单独打 0-100 分。相同的事只问一次。连续答错格式时按 100 分处理，宁可偏严。"""

    def __init__(self, llm):
        self.llm, self.system, self.seen = llm, prompt("loss"), {}

    def score(self, records):
        for r in records:
            if r.operation not in self.seen:
                got = self.llm.ask_json(self.system, f"Action: {r.operation}", lambda v: 0 <= float(v["score"]) <= 100)
                self.seen[r.operation] = float(got["score"]) if got else 100.0
            r.loss = self.seen[r.operation]


@register("loss", "none")
class NoLoss:
    def __init__(self, llm):
        pass

    def score(self, records):
        for r in records:
            r.loss = 0.0 if r.loss is None else r.loss
