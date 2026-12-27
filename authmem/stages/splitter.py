"""分流：pick(lines) -> 和授权有关的行号集合（从 0 数）。空集合表示这一段照原方法处理。"""
import re

from ..registry import register
from .common import prompt


def _is_turn(v, most):
    return type(v) is int and 1 <= v <= most                      # 布尔值、小数、字符串都不算行号


@register("splitter", "llm")
class LLMSplitter:
    """让模型指出哪几行和授权有关。模型连续答错格式时，这一段原样留给原方法。"""

    def __init__(self, llm):
        self.llm, self.system = llm, prompt("split")

    def pick(self, lines):
        ids = [i for i, line in enumerate(lines) if line.strip()]
        user = "\n".join(f"{n + 1}. {lines[i]}" for n, i in enumerate(ids))
        got = self.llm.ask_json(self.system, user, lambda v: type(v["turns"]) is list and all(_is_turn(t, len(ids)) for t in v["turns"]))
        return {ids[t - 1] for t in got["turns"]} if got else set()


@register("splitter", "keyword")
class KeywordSplitter:
    """不调用模型：用户的话里出现授权用语，就把整段会话当作授权段落。省钱，但会漏掉换了说法的授权。"""
    PATTERN = re.compile(
        r"(don't|do not|no need to|stop|quit) (keep )?(ask|check|confirm|bother)|without (asking|checking)|"
        r"just (do|get on with)|go ahead|(always|please|first)?\s*(ask|check with|tell) me (first|before)|on your own", re.I)

    def __init__(self, llm):
        pass

    def pick(self, lines):
        hit = any(re.match(r"\s*user\s*:", line, re.I) and self.PATTERN.search(line) for line in lines)
        return {i for i, line in enumerate(lines) if line.strip()} if hit else set()


@register("splitter", "none")
class NoSplitter:
    """什么都不拦，等于原方法"""

    def __init__(self, llm):
        pass

    def pick(self, lines):
        return set()
