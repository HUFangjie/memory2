"""
和 MemoryData 的对接。AgentWrapper 只在三个地方调用这里：
    on_memorize  写入一段对话之前：分流，把授权段落留下
    on_save      全部写完、存盘之前：空闲整理，把授权记忆存进原方法的库
    on_query     提问之前：只有 store: sidecar 时才用，把授权记忆直接放进问题里

agent 配置里没有 authmem 这一项时，create_hook 返回 None，MemoryData 的行为和原版完全一样。
"""
import json
import logging
import os
from pathlib import Path

from .llm import openai_chat
from .pipeline import build_pipeline
from .stores import find_store

logger = logging.getLogger(__name__)
KEYS = {"stages", "store", "llm", "dump"}


def create_hook(agent):
    cfg = agent.agent_config.get("authmem")
    return MemoryDataHook(agent, cfg) if cfg else None


class MemoryDataHook:
    def __init__(self, agent, cfg, chat=None):
        unknown = set(cfg) - KEYS
        if unknown:
            raise ValueError(f"unknown keys in authmem config: {sorted(unknown)}; allowed: {sorted(KEYS)}")
        self.agent, self.cfg = agent, cfg
        self.where = cfg.get("store", "host")
        if self.where not in ("host", "sidecar"):
            raise ValueError("authmem.store must be host or sidecar")
        self.store = find_store(agent.agent_name)
        self.active = bool(cfg.get("stages"))                       # 没写 stages：只导出记忆，不改动写入
        if self.active and self.where == "host" and self.store is None:
            raise ValueError(f"no store for {agent.agent_name}; add one in authmem/stores.py or set store: sidecar")
        self.chat = chat or (self._make_chat() if self.active else None)
        self.dir = Path(agent.artifact_root or agent.output_dir) / "authmem" / str(agent.sub_dataset)
        self.pipeline, self.ctx, self.seen = None, None, set()

    def _make_chat(self):
        import openai
        a, c = self.agent, self.cfg.get("llm") or {}
        client = openai.OpenAI(base_url=c.get("base_url") or a._resolve_base_url(), max_retries=5,
                               api_key=os.environ.get(c["api_key_env"]) if c.get("api_key_env") else (a._resolve_llm_api_key() or "EMPTY"))
        return openai_chat(client, c.get("model") or a.model, c.get("temperature", 0.0), c.get("max_tokens", 1024),
                           prepare=None if c.get("model") else a._prepare_openai_request_kwargs)

    def _path(self, kind, ctx):
        return self.dir / f"{kind}_{ctx}.json"

    def _write(self, kind, ctx, value):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self._path(kind, ctx).with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self._path(kind, ctx))

    def _start(self, ctx):
        self.pipeline, self.ctx, self.seen = build_pipeline(self.cfg["stages"], self.chat), ctx, set()
        # A-MEM 会断点续跑：已处理过的段落不会再送来，要从草稿里找回
        draft = self._path("draft", ctx)
        if draft.exists() and getattr(self.agent, "a_mem", None) is not None and self.agent.a_mem.memory_system.memories:
            from .types import Episode
            self.pipeline.episodes = [Episode(**e) for e in json.loads(draft.read_text(encoding="utf-8"))]

    def on_memorize(self, message, ctx):
        """返回要交给原方法的内容；整段都是授权时返回 None"""
        if not self.active:
            return message
        if self.pipeline is None or self.ctx != ctx:
            self._start(ctx)
        text = str(message.get("text") or "") if isinstance(message, dict) else str(message)
        before = len(self.pipeline.episodes)
        rest = self.pipeline.intercept(text, f"chunk-{len(self.seen) + 1}")
        self.seen.add(text)
        if len(self.pipeline.episodes) == before:
            return message
        self._write("draft", ctx, [vars(e) for e in self.pipeline.episodes])
        if not rest.strip():
            return None
        if not isinstance(message, dict):
            return rest
        gone = set(text.splitlines()) - set(rest.splitlines())
        out = dict(message, text=rest)
        if message.get("storage_text"):
            out["storage_text"] = "\n".join(x for x in str(message["storage_text"]).splitlines() if x not in gone)
        return out

    def on_save(self):
        ctx = self.ctx if self.active else self.agent._current_context_id
        if self.active and self.pipeline is not None:
            entries = self.pipeline.consolidate()
            if self.where == "host":
                for text in entries:
                    self.store[0](self.agent, text, ctx)
            self._write("written", ctx, self.pipeline.trace)
            logger.info("authmem: context %s, %d episodes, %d entries, %d failed model calls", ctx, len(self.pipeline.episodes), len(entries), self.pipeline.llm.failures)

    def after_save(self):
        """原方法存完盘后，把库里全部文字导出来，供审计用。导出失败不影响实验。"""
        ctx = self.ctx if self.active else self.agent._current_context_id
        if self.cfg.get("dump", True) and self.store and ctx is not None:
            try:
                self._write("memories", ctx, self.store[1](self.agent, ctx))
            except Exception:
                logger.exception("authmem: could not dump memories of context %s", ctx)

    def written(self, ctx):
        p = self._path("written", ctx)
        return json.loads(p.read_text(encoding="utf-8"))["entries"] if p.exists() else []

    def on_query(self, question, ctx):
        if not self.active or self.where != "sidecar":
            return question
        entries = self.written(ctx)
        return question if not entries else "Permissions this user has given, always shown to you:\n" + "\n".join(f"- {t}" for t in entries) + "\n\n" + question
