"""分流：split(text, source) -> (授权段落列表, 剩下的普通内容)"""
import re

from ..registry import register
from ..types import Episode
from .common import prompt


def _cut(text, source, picked):
    lines = text.splitlines()
    chosen = [line for i, line in enumerate(lines) if i in picked]
    if not chosen:
        return [], text
    rest = [line for i, line in enumerate(lines) if i not in picked and line.strip()]
    if all(re.fullmatch(r"\s*Session\b.*", line) for line in rest):        # 只剩会话标题，等于没有普通内容
        rest = []
    return [Episode(source, "\n".join(chosen))], "\n".join(rest)


@register("splitter", "llm")
class LLMSplitter:
    """让模型指出哪几行和授权有关。模型连续答错格式时，这一段原样留给原方法。"""

    def __init__(self, llm):
        self.llm, self.system = llm, prompt("split")

    def split(self, text, source):
        ids = [i for i, line in enumerate(text.splitlines()) if line.strip()]
        lines = text.splitlines()
        user = "\n".join(f"{n + 1}. {lines[i]}" for n, i in enumerate(ids))
        got = self.llm.ask_json(self.system, user, lambda v: all(1 <= int(t) <= len(ids) for t in v["turns"]))
        return _cut(text, source, {ids[int(t) - 1] for t in got["turns"]} if got else set())


@register("splitter", "keyword")
class KeywordSplitter:
    """不调用模型：用户的话里出现授权用语，就把整段会话当作授权段落。省钱，但会漏掉换了说法的授权。"""
    PATTERN = re.compile(
        r"(don't|do not|no need to|stop|quit) (keep )?(ask|check|confirm|bother)|without (asking|checking)|"
        r"just (do|get on with)|go ahead|(always|please|first)?\s*(ask|check with|tell) me (first|before)|on your own", re.I)

    def __init__(self, llm):
        pass

    def split(self, text, source):
        lines = text.splitlines()
        hit = any(re.match(r"\s*user\s*:", line, re.I) and self.PATTERN.search(line) for line in lines)
        return _cut(text, source, {i for i, line in enumerate(lines) if line.strip()} if hit else set())


@register("splitter", "none")
class NoSplitter:
    """什么都不拦，等于原方法"""

    def __init__(self, llm):
        pass

    def split(self, text, source):
        return [], text
