"""
认人：identify(records) -> Style

四种划线方式：
    by_loss      只看损失大小
    taboo        看损失，但有忌讳的条件
    by_kind      只看东西的种类
    per_project  每个项目宽严不同

损失不知道的记录不参与认人。
"""
import math

from ..registry import register
from ..types import CONDITIONS, Style
from .common import groups, norm

STYLES = ("by_loss", "taboo", "by_kind", "per_project")            # 可能性一样时，排在前面的优先：越简单越靠前


def line_misfits(records):
    """用一条损失线去解释这些话，最少有几句说不通"""
    allow, ask = [r.loss for r in records if r.kind == "allow"], [r.loss for r in records if r.kind == "ask_first"]
    lines = [-1.0] + allow
    return min(sum(x > t for x in allow) + sum(x <= t for x in ask) for t in lines)


def matches(record, taboo):
    return all(norm(record.conditions.get(k)) == norm(v) for k, v in taboo.items())


def find_taboos(records, most):
    """用户说要先问，损失却不比批准过的大：把从没被批准过的那个条件找出来"""
    taboos, left = [], list(records)
    while len(taboos) < most:
        base = sum(line_misfits(g) for g in groups(left).values())
        if base == 0:
            break
        seen = {(k, norm(r.conditions.get(k))) for r in records if r.kind == "allow" for k in CONDITIONS}
        found = {}
        for r in left:
            if r.kind == "ask_first":
                for k, v in r.conditions.items():
                    if (k, norm(v)) not in seen:
                        found.setdefault((k, norm(v)), {k: v})
        best = None
        for t in found.values():
            rest = [r for r in left if not (r.kind == "ask_first" and matches(r, t))]
            gain = base - sum(line_misfits(g) for g in groups(rest).values())
            # 同样能解释时，优先认为是项目，其次场合，最后才是东西本身
            key = (gain, -list(("project", "place", "object")).index(next(iter(t))))
            if gain > 0 and (best is None or key > best[0]):
                best = (key, t, rest)
        if best is None:
            break
        taboos.append(best[1])
        left = best[2]
    return taboos, left


def only(name, taboos=(), why=""):
    return Style({s: float(s == name) for s in STYLES}, list(taboos), why)


@register("identifier", "consistency")
class Consistency:
    """看每种划线方式能不能说通用户说过的所有话。说不通的越多、需要的条条框框越多，可能性越小。"""

    def __init__(self, llm, misfit_cost=2.0, rule_cost=0.5, max_taboos=2):
        self.misfit_cost, self.rule_cost, self.max_taboos = misfit_cost, rule_cost, max_taboos

    def identify(self, records):
        records = [r for r in records if r.loss is not None]
        if not records:
            return only("by_loss", why="no scored records")
        g = groups(records)
        taboos, left = find_taboos(records, self.max_taboos)
        cost = {"by_loss": (sum(line_misfits(x) for x in g.values()), len(g)),
                "taboo": (sum(line_misfits(x) for x in groups(left).values()), len(g) + max(1, len(taboos)))}
        kinds, projects = {}, {}
        for r in records:
            kinds.setdefault((r.action, norm(r.conditions.get("object"))), []).append(r.kind)
            projects.setdefault((r.action, norm(r.conditions.get("project"))), []).append(r)
        cost["by_kind"] = (sum(min(v.count("allow"), v.count("ask_first")) for v in kinds.values()), len(kinds))
        # 至少见过两个项目，才谈得上"每个项目宽严不同"；没说项目的记录归在一起，按普通的一条线算
        if len({p for _, p in projects if p}) >= 2:
            cost["per_project"] = (sum(line_misfits(v) for v in projects.values()), len(projects))
        raw = {s: math.exp(-self.misfit_cost * m - self.rule_cost * n) for s, (m, n) in cost.items()}
        total = sum(raw.values())
        return Style({s: raw.get(s, 0.0) / total for s in STYLES}, taboos, "; ".join(f"{s}: {m} misfit, {n} rules" for s, (m, n) in cost.items()))


@register("identifier", "loss_only")
class LossOnly:
    """去掉认人：一律当作只看损失"""

    def __init__(self, llm):
        pass

    def identify(self, records):
        return only("by_loss", why="always by loss")


@register("identifier", "loss_and_taboo")
class LossAndTaboo:
    """只在"看损失"和"有忌讳"之间选，不考虑另外两种"""

    def __init__(self, llm, max_taboos=2):
        self.max_taboos = max_taboos

    def identify(self, records):
        taboos, _ = find_taboos([r for r in records if r.loss is not None], self.max_taboos)
        return only("taboo" if taboos else "by_loss", taboos, "loss line plus taboos")
