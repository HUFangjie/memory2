"""提取：extract(episode) -> 授权记录列表。返回空列表时，流水线会把这段原话原样存下来。"""
from ..registry import register
from ..types import ACTIONS, CONDITIONS, Record
from .common import prompt


def _filled(v):
    return isinstance(v, str) and bool(v.strip())


def _in_text(quote, text):
    squash = lambda s: " ".join(s.casefold().split())
    return squash(quote.strip(" \"'")) in squash(text)


@register("extractor", "llm")
class LLMExtractor:
    def __init__(self, llm):
        self.llm, self.system = llm, prompt("extract")

    def extract(self, episode):
        def ok(v):
            return type(v["records"]) is list and all(r["kind"] in ("allow", "ask_first") and _filled(r["operation"]) for r in v["records"])
        got = self.llm.ask_json(self.system, episode.text, ok)
        out = []
        for r in (got or {"records": []})["records"]:
            action = r.get("action") if r.get("action") in ACTIONS else "other"
            conditions = {k: r[k].strip() for k in CONDITIONS if _filled(r.get(k))}
            quote = r["quote"].strip() if _filled(r.get("quote")) and _in_text(r["quote"], episode.text) else ""
            out.append(Record(r["kind"], r["operation"].strip(), action, conditions, quote, episode.source))
        return out


@register("extractor", "none")
class NoExtractor:
    def __init__(self, llm):
        pass

    def extract(self, episode):
        return []
