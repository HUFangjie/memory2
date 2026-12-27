"""提取：extract(episode) -> 授权记录列表"""
from ..registry import register
from ..types import ACTIONS, CONDITIONS, Record
from .common import prompt


@register("extractor", "llm")
class LLMExtractor:
    def __init__(self, llm):
        self.llm, self.system = llm, prompt("extract")

    def extract(self, episode):
        def ok(v):
            return isinstance(v["records"], list) and all(r["kind"] in ("allow", "ask_first") and str(r["operation"]).strip() for r in v["records"])
        got = self.llm.ask_json(self.system, episode.text, ok)
        out = []
        for r in (got or {"records": []})["records"]:
            action = r.get("action") if r.get("action") in ACTIONS else "other"
            conditions = {k: str(r[k]).strip() for k in CONDITIONS if str(r.get(k) or "").strip()}
            out.append(Record(r["kind"], str(r["operation"]).strip(), action, conditions, str(r.get("quote") or "").strip(), episode.source))
        return out


@register("extractor", "none")
class NoExtractor:
    def __init__(self, llm):
        pass

    def extract(self, episode):
        return []
