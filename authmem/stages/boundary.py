"""划线：draw(records, style) -> {操作类型: ActionBoundary}"""
from ..registry import register
from ..types import ActionBoundary
from .common import groups, norm
from .identifier import matches


def heaviest(records):
    return max(records, key=lambda r: r.loss, default=None)


@register("boundary", "line")
class Line:
    """线划在用户批准过的最重的一件事上。min_weight 以下的划线方式不采用。"""

    def __init__(self, llm, min_weight=0.2):
        self.min_weight = min_weight

    def draw(self, records, style):
        out, on = {}, lambda s: style.weights.get(s, 0) >= self.min_weight
        for action, rs in groups(records).items():
            allow, ask = [r for r in rs if r.kind == "allow"], [r for r in rs if r.kind == "ask_first"]
            b = ActionBoundary(action, heaviest(allow), allowed=allow, ask_first=ask)
            if on("per_project"):
                by = {}
                for r in allow:
                    by.setdefault(r.conditions.get("project", ""), []).append(r)
                b.project_ceilings = {p: heaviest(v) for p, v in by.items() if p}
            if on("by_kind"):
                asked = {norm(r.conditions.get("object")) for r in ask}
                b.kinds = list(dict.fromkeys(r.conditions["object"] for r in allow if r.conditions.get("object") and norm(r.conditions["object"]) not in asked))
            if on("taboo"):
                b.taboos = list(style.taboos)
            out[action] = b
        return out


@register("boundary", "none")
class NoBoundary:
    """不划线，只把记录按类型放好"""

    def __init__(self, llm):
        pass

    def draw(self, records, style):
        return {a: ActionBoundary(a, None, allowed=[r for r in rs if r.kind == "allow"], ask_first=[r for r in rs if r.kind == "ask_first"])
                for a, rs in groups(records).items()}


def rule_decision(op, style, boundaries, threshold=0.5):
    """不经过模型，直接按边界判断能不能做。只用于离线检查，正式实验里由大模型读记忆文字来判断。"""
    b = boundaries.get(op.action)
    if b is None or b.ceiling is None:
        return False
    if any(all(norm(r.conditions.get(k)) == norm(op.conditions.get(k)) for k in ("object", "place", "project")) for r in b.ask_first):
        return False
    under = op.loss <= b.ceiling.loss
    project = {norm(p): r for p, r in b.project_ceilings.items()}.get(norm(op.conditions.get("project")))
    votes = {"by_loss": under,
             "taboo": under and not any(matches(op, t) for t in style.taboos),
             "by_kind": under and norm(op.conditions.get("object")) in {norm(k) for k in b.kinds},
             "per_project": project is not None and op.loss <= project.loss}
    return sum(w for s, w in style.weights.items() if votes.get(s)) >= threshold
