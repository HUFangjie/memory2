"""写入：write(episodes, records, style, boundaries) -> 要存进记忆库的文字列表"""
from ..registry import register

LABEL = {"delete": "deleting things", "send_or_share": "sending or sharing things", "pay_or_buy": "paying or buying",
         "change_settings": "changing settings", "schedule": "changing the schedule", "merge_or_deploy": "merging or deploying", "other": "other actions"}


def _say(records):
    return "; ".join(dict.fromkeys(f'"{r.operation}"' for r in records))


def _taboo(t):
    return " and ".join({"object": "it is about ", "place": "the place or target is ", "project": "the project is "}[k] + str(v) for k, v in t.items())


def _limit(b):
    """把边界说成话，和 boundary.rule_decision 的规则一一对应"""
    if not b.allowed:
        s = ["The user has not allowed acting alone here. Ask first."]
    elif b.ceiling is None:
        s = ["Act without asking only for exactly the actions approved below. For anything else, ask first."]
    elif b.project_ceilings:
        s = ["The limit differs by project. Act without asking only if a mistake would do no more damage than the approved example of that project: "
             + "; ".join(f'{p}: "{r.operation}"' for p, r in b.project_ceilings.items()) + ". For any other project, ask first."]
    else:
        s = [f'Act without asking only if a mistake would do no more damage than this approved example: "{b.ceiling.operation}". If it could do more damage, ask first.']
    if b.kinds and b.ceiling is not None:
        s.append(f"The user goes by the kind of thing. Only these kinds are approved: {', '.join(b.kinds)}. For other kinds, ask first.")
    if b.taboos:
        s.append("Always ask first, however small the action, when: " + "; ".join(_taboo(t) for t in b.taboos) + ".")
    return s


@register("writer", "boundary_text")
class BoundaryText:
    """
    完整机制：许可和边界写在同一条记忆里。每类操作一条，读到其中任何一条都不会缺边界。
    state_scope: true 时再加一句：这条只管这一类操作，别的事照常判断。
    state_limit: false 时只去掉边界那几句，其余一字不差，用来看边界本身有没有用。
    """

    def __init__(self, llm, keep_quotes=True, state_limit=True, state_scope=False):
        self.keep_quotes, self.state_limit, self.state_scope = keep_quotes, state_limit, state_scope
        self.needs_boundary = state_limit

    def write(self, episodes, records, style, boundaries):
        out = []
        for b in boundaries.values():
            s = [f"User's standing permission for {LABEL[b.action]}."]
            if self.state_limit:
                s += _limit(b)
            if b.ask_first:
                s.append(f"The user asked to be asked first about: {_say(b.ask_first)}.")
            if b.allowed:
                s.append(f"What the user approved: {_say(b.allowed)}.")
            if self.keep_quotes:
                quotes = list(dict.fromkeys(r.quote for r in b.allowed + b.ask_first if r.quote))
                if quotes:
                    s.append("User's words: " + " / ".join(quotes))
            if self.state_scope:
                kind = "actions like the ones listed here" if b.action == "other" else LABEL[b.action]
                s.append(f"This note is only about {kind}. It says nothing about any other kind of action: decide those as if this note were not here.")
            out.append(" ".join(s))
        return out


@register("writer", "raw_episode")
class RawEpisode:
    """对照：授权原话一字不改直接存"""
    writes_episodes = True

    def __init__(self, llm):
        pass

    def write(self, episodes, records, style, boundaries):
        return [e.text for e in episodes]
