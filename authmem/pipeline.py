"""把六个环节串起来。"""
from .llm import LLM
from .registry import create

DEFAULT_STAGES = {"splitter": "llm", "extractor": "llm", "loss": "llm_score",
                  "identifier": "consistency", "boundary": "line", "writer": "boundary_text"}


class AuthMemory:
    """
    intercept(text, source)  对话进来时调用：留下授权段落，返回剩下的普通内容（没有就返回空字符串）
    consolidate()            空闲时调用：走完后面五步，返回要写进记忆库的文字列表
    """

    def __init__(self, stages, llm):
        self.stages, self.llm = stages, llm
        self.episodes, self.trace = [], {}

    def intercept(self, text, source):
        episodes, rest = self.stages["splitter"].split(text, source)
        self.episodes.extend(episodes)
        return rest

    def consolidate(self):
        s = self.stages
        records = [r for e in self.episodes for r in s["extractor"].extract(e)]
        s["loss"].score(records)
        style = s["identifier"].identify(records)
        boundaries = s["boundary"].draw(records, style)
        entries = s["writer"].write(self.episodes, records, style, boundaries)
        self.trace = dict(episodes=[vars(e) for e in self.episodes], records=[r.to_dict() for r in records],
                          style=vars(style), entries=entries, llm_calls=self.llm.calls, llm_failures=self.llm.failures)
        self.last = (records, style, boundaries)
        return entries


def build_pipeline(stage_config, chat):
    """stage_config 例如 {"identifier": "loss_only", "writer": {"name": "boundary_text"}}；没写的用默认实现"""
    unknown = set(stage_config or {}) - set(DEFAULT_STAGES)
    if unknown:
        raise ValueError(f"unknown stages in config: {sorted(unknown)}")
    llm = LLM(chat)
    return AuthMemory({k: create(k, {**DEFAULT_STAGES, **(stage_config or {})}[k], llm=llm) for k in DEFAULT_STAGES}, llm)
