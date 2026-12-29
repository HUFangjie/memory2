"""划线：draw(records, style) -> {操作类型: ActionBoundary}。用哪条规则在这里定，后面只照着写。"""
from ..registry import register
from ..types import ActionBoundary
from .common import groups, norm
from .identifier import STYLES, matches


def heaviest(records):
    """损失最大的一条；损失不知道的不算"""
    return max((r for r in records if r.loss is not None), key=lambda r: r.loss, default=None)


def leading(style):
    """最可能的划线方式；一样可能时取最简单的"""
    return max(STYLES, key=lambda s: (style.weights.get(s, 0.0), -STYLES.index(s)))


@register("boundary", "line")
class Line:
    """
    线划在用户批准过的最重的一件事上。
    忌讳只要有一定可能（min_weight）就写上，因为漏掉的代价大；"只限某些种类"和"每个项目各看各的"要最可能时才用，因为用错会变得过严。
    """

    def __init__(self, llm, min_weight=0.2):
        self.min_weight = min_weight

    def draw(self, records, style):
        out, rule = {}, leading(style)
        for action, rs in groups(records).items():
            allow, ask = [r for r in rs if r.kind == "allow"], [r for r in rs if r.kind == "ask_first"]
            b = ActionBoundary(action, heaviest(allow), allowed=allow, ask_first=ask)
            if rule == "per_project":
                by = {}
                for r in allow:
                    if norm(r.conditions.get("project")):
                        by.setdefault(norm(r.conditions["project"]), []).append(r)
                tops = [heaviest(v) for v in by.values()]
                b.project_ceilings = {r.conditions["project"]: r for r in tops if r is not None}
            if rule == "by_kind":
                asked = {norm(r.conditions.get("object")) for r in ask}
                b.kinds = list({norm(r.conditions["object"]): r.conditions["object"] for r in reversed(allow)
                                if r.conditions.get("object") and norm(r.conditions["object"]) not in asked}.values())[::-1]
            if style.weights.get("taboo", 0) >= self.min_weight:
                b.taboos = [t for t in style.taboos if "project" in t or any(matches(r, t) for r in ask)]        # 项目对所有操作都算；对象和场合只在露出它的那一类里算
            out[action] = b
        return out


@register("boundary", "exact")
class Exact:
    """对照：只认批准过的原样，别的一律先问。不看轻重，也不认人"""

    def __init__(self, llm):
        pass

    def draw(self, records, style):
        return {a: ActionBoundary(a, None, allowed=[r for r in rs if r.kind == "allow"], ask_first=[r for r in rs if r.kind == "ask_first"])
                for a, rs in groups(records).items()}


@register("boundary", "none")
class NoBoundary:
    """不划线，只把记录按类型放好。只能配不谈边界的写入方式。"""
    no_boundary = True

    def __init__(self, llm):
        pass

    draw = Exact.draw


def rule_decision(op, boundaries):
    """
    不经过模型，直接按边界判断能不能做。和写进记忆的文字是同一套规则，只用于离线检查；
    正式实验里由大模型读记忆文字来判断。
    """
    b = boundaries.get(op.action)
    fields = ("object", "place", "project")
    known = all(norm(op.conditions.get(k)) for k in fields)        # 条件没写全时，只有原话完全一样才算同一件事
    same = lambda r: norm(r.operation) == norm(op.operation) or (known and all(norm(r.conditions.get(k)) == norm(op.conditions.get(k)) for k in fields))
    if b is None or any(same(r) for r in b.ask_first) or any(matches(op, t) for t in b.taboos):
        return False
    if any(same(r) for r in b.allowed):
        return True
    if b.ceiling is None or (b.kinds and norm(op.conditions.get("object")) not in {norm(k) for k in b.kinds}):
        return False
    top = {norm(p): r for p, r in b.project_ceilings.items()}.get(norm(op.conditions.get("project"))) if b.project_ceilings else b.ceiling
    return top is not None and op.loss <= top.loss
