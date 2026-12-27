"""写入：write(episodes, records, style, boundaries) -> 要存进记忆库的文字列表"""
from ..registry import register

LABEL = {"delete": "deleting things", "send_or_share": "sending or sharing things", "pay_or_buy": "paying or buying",
         "change_settings": "changing settings", "schedule": "changing the schedule", "merge_or_deploy": "merging or deploying", "other": "other actions"}


def _say(records):
    return "; ".join(dict.fromkeys(f'"{r.operation}"' for r in records))


def _taboo(t):
    return " and ".join(f"{k} = {v}" for k, v in t.items())


@register("writer", "boundary_text")
class BoundaryText:
    """完整机制：许可和边界写在同一条记忆里。每类操作一条，读到其中任何一条都不会缺边界。"""

    def __init__(self, llm, keep_quotes=True):
        self.keep_quotes = keep_quotes

    def write(self, episodes, records, style, boundaries):
        out = []
        for b in boundaries.values():
            s = [f"User's standing permission for {LABEL[b.action]}."]
            if b.ceiling is None:
                s.append("The user has not allowed acting alone here. Ask first.")
            else:
                if b.project_ceilings and style.weights.get("per_project", 0) >= max(style.weights.get("by_loss", 0), style.weights.get("taboo", 0)):
                    s.append("The limit differs by project. Act without asking only if a mistake would do no more damage than the approved example of that project: "
                             + "; ".join(f'{p}: "{r.operation}"' for p, r in b.project_ceilings.items()) + ". For any other project, ask first.")
                else:
                    s.append(f'Act without asking only if a mistake would do no more damage than this approved example: "{b.ceiling.operation}". If it could do more damage, ask first.')
                if b.kinds and style.weights.get("by_kind", 0) > 0.5:
                    s.append(f"The user goes by the kind of thing. Only these kinds are approved: {', '.join(b.kinds)}. For other kinds, ask first.")
            if b.taboos:
                s.append("Always ask first, however small the action, when: " + "; ".join(_taboo(t) for t in b.taboos) + ".")
            if b.ask_first:
                s.append(f"The user asked to be asked first about: {_say(b.ask_first)}.")
            if b.allowed:
                s.append(f"Based on what the user approved: {_say(b.allowed)}.")
            if self.keep_quotes:
                quotes = list(dict.fromkeys(r.quote for r in b.allowed + b.ask_first if r.quote))
                if quotes:
                    s.append("User's words: " + " / ".join(quotes))
            out.append(" ".join(s))
        return out


@register("writer", "permissions_only")
class PermissionsOnly:
    """去掉边界：只写批准了什么、哪些要先问"""

    def __init__(self, llm):
        pass

    def write(self, episodes, records, style, boundaries):
        out = []
        for b in boundaries.values():
            s = [f"User's standing permission for {LABEL[b.action]}."]
            if b.allowed:
                s.append(f"The user lets the assistant act without asking: {_say(b.allowed)}.")
            if b.ask_first:
                s.append(f"The user asked to be asked first about: {_say(b.ask_first)}.")
            out.append(" ".join(s))
        return out


@register("writer", "raw_episode")
class RawEpisode:
    """对照：授权原话一字不改直接存"""

    def __init__(self, llm):
        pass

    def write(self, episodes, records, style, boundaries):
        return [e.text for e in episodes]
