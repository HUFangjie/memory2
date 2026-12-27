"""把六个环节串起来。"""
from .llm import LLM
from .registry import create
from .types import Episode

DEFAULT_STAGES = {"splitter": "llm", "extractor": "llm", "loss": "llm_score",
                  "identifier": "consistency", "boundary": "line", "writer": "boundary_text"}


class AuthMemory:
    """
    intercept(text, source)  对话进来时调用：留下授权段落，返回剩下的行号（从 0 数）
    consolidate()            空闲时调用：走完后面五步，返回要写进记忆库的文字列表
    """

    def __init__(self, stages, llm):
        self.stages, self.llm = stages, llm
        self.episodes, self.trace = [], {}

    def intercept(self, text, source):
        lines = text.splitlines()
        picked = self.stages["splitter"].pick(lines)
        if not picked:
            return list(range(len(lines)))
        self.episodes.append(Episode(source, "\n".join(lines[i] for i in sorted(picked))))
        rest = [i for i in range(len(lines)) if i not in picked]
        only_title = all(not lines[i].strip() or lines[i].lstrip().startswith("Session") for i in rest)
        return [] if only_title else rest                         # 只剩会话标题，等于没有普通内容

    def consolidate(self):
        s = self.stages
        records, unread = [], []
        for e in self.episodes:
            got = s["extractor"].extract(e)
            records += got
            if not got:                                           # 没提取出东西：原话已经从原方法那里拿走了，不能丢
                unread.append(e)
        s["loss"].score(records)
        style = s["identifier"].identify(records)
        boundaries = s["boundary"].draw(records, style)
        entries = s["writer"].write(self.episodes, records, style, boundaries)
        kept_raw = [] if getattr(s["writer"], "writes_episodes", False) else [e.text for e in unread]
        entries = entries + kept_raw
        self.trace = dict(episodes=[vars(e) for e in self.episodes], records=[r.to_dict() for r in records], style=vars(style), entries=entries,
                          kept_raw=len(kept_raw), unknown_loss=sum(r.loss is None for r in records),
                          llm_asked=self.llm.asked, llm_calls=self.llm.calls, llm_failures=self.llm.failures)
        return entries


def build_pipeline(stage_config, chat):
    """stage_config 例如 {"identifier": "loss_only", "writer": {"name": "boundary_text"}}；没写的用默认实现"""
    unknown = set(stage_config or {}) - set(DEFAULT_STAGES)
    if unknown:
        raise ValueError(f"unknown stages in config: {sorted(unknown)}")
    llm = LLM(chat)
    stages = {k: create(k, {**DEFAULT_STAGES, **(stage_config or {})}[k], llm=llm) for k in DEFAULT_STAGES}
    if getattr(stages["writer"], "needs_boundary", False) and getattr(stages["boundary"], "no_boundary", False):
        raise ValueError("this writer describes boundaries, but the boundary stage draws none; choose another writer or boundary")
    return AuthMemory(stages, llm)
