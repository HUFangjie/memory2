"""
和 MemoryData 的对接。MemoryData 只在下面几处调用这里：
    discard_unfinished  处理一个用户之前：上次没写完的，全部清掉重来
    on_memorize         写入一段对话之前：分流，把授权段落留下
    on_save             全部写完、存盘之前：空闲整理，把授权记忆存进原方法的库
    after_save          存盘之后：导出记忆库，最后写完成标记
    shown               把记忆交给模型看之前：授权没有存进原方法的库时（only_shown、box），在这里附上
    memories_only       只写记忆、只检索，不让模型回答。动手考（experiments/final_exam.py）用，省掉用不到的回答

agent 配置里没有 authmem 这一项时，create_hook 返回 None，MemoryData 的行为和原版一样。
每个用户的产物在 <artifact_root>/authmem/<sub_dataset>/，文件名结尾是用户序号，done_* 里记着用户编号：
    memories_*   写完后记忆库里的全部文字
    snapshots_*  每段对话写完后，记忆库多了哪几条、少了哪几条
    trace_*.gz   写记忆时每次调用模型的问题、回答、词元和用时，一行一次
    calls_*      上面这些调用的合计
    written_*    我们的盒子：授权原话和记录
checkpoints: [15, 30] 表示写到第 15、30 段时，把当时的记忆库另存一份，放进同级的 <变体>-at15、<变体>-at30 文件夹。
"""
import json
import logging
import os
import re
import shutil
from collections import Counter
from pathlib import Path

from . import calls
from .door import Door
from .llm import LLM, openai_chat
from .pipeline import build_pipeline
from .stores import REFRESH, find_store

logger = logging.getLogger(__name__)
KEYS = {"stages", "store", "llm", "store_nothing", "memories_only", "checkpoints"}
KINDS = ("written", "memories", "calls", "done", "snapshots")


def _folder(agent_config, sub_dataset):
    return Path(agent_config.get("artifact_root") or agent_config["output_dir"]) / "authmem" / str(sub_dataset)


def checkpoint_root(artifact_root, n):
    """.../mem0/door/r1 写到第 15 段时的样子，放在 .../mem0/door-at15/r1"""
    root = Path(artifact_root)
    return root.parent.with_name(f"{root.parent.name}-at{n}") / root.name


def discard_unfinished(agent_config, sub_dataset, ctx, agent_folder):
    """
    一个用户的记忆要么全部写完，要么清空重来。

    有些方法边写边落盘，中途退出后库里是半成品；接着写会重复，跳过又会漏。
    """
    if "authmem" not in agent_config:
        return
    calls.install()                                                 # 要赶在方法创建之前，有的方法一创建就会发请求
    folder = _folder(agent_config, sub_dataset)
    if (folder / f"done_{ctx}.json").exists():
        return
    if os.path.exists(agent_folder):
        logger.info("authmem: context %s was not finished last time; rebuilding it from scratch", ctx)
        shutil.rmtree(agent_folder)
    for kind in KINDS:
        (folder / f"{kind}_{ctx}.json").unlink(missing_ok=True)
    for left in folder.glob(f"trace_{ctx}.jsonl*"):
        left.unlink()


def create_hook(agent):
    return MemoryDataHook(agent, agent.agent_config["authmem"] or {}) if "authmem" in agent.agent_config else None


class MemoriesOnly(BaseException):
    """记忆已经检索好了，不用再让模型回答。继承 BaseException，方法里的 except Exception 拦不住"""


class MemoryDataHook:
    def __init__(self, agent, cfg, chat=None):
        unknown = set(cfg) - KEYS
        if unknown:
            raise ValueError(f"unknown keys in authmem config: {sorted(unknown)}; allowed: {sorted(KEYS)}")
        self.agent, self.cfg = agent, cfg
        self.where = cfg.get("store", "host")
        if self.where not in ("host", "only_shown", "box"):
            raise ValueError("authmem.store must be host, only_shown or box")
        self.store = find_store(agent.agent_name)
        self.active = bool(cfg.get("stages"))                       # 没写 stages：只导出记忆，不改动写入
        if self.active and self.where == "host" and self.store is None:
            raise ValueError(f"no store for {agent.agent_name}; add one in authmem/stores.py")
        calls.install()                                             # 重复调用没有影响；只加载、不写入时走这里
        self.chat = chat or (self._make_chat() if self.active else None)
        self.dir = _folder(agent.agent_config, agent.sub_dataset)
        self.pipeline, self.ctx, self.sample, self.n = None, None, None, 0
        self.question = ""
        self.checkpoints = [int(n) for n in cfg.get("checkpoints") or []]
        if self.checkpoints and "mem0" not in agent.agent_name:       # 别的方法中途存盘会改变后面的写入
            raise ValueError("authmem.checkpoints only works with mem0")

    def _make_chat(self):
        import openai
        a, c = self.agent, self.cfg.get("llm") or {}
        client = openai.OpenAI(base_url=c.get("base_url") or a._resolve_base_url(), max_retries=5,
                               api_key=os.environ.get(c["api_key_env"]) if c.get("api_key_env") else (a._resolve_llm_api_key() or "EMPTY"))
        return openai_chat(client, c.get("model") or a.model, c.get("temperature", 0.0), c.get("max_tokens", 1024),
                           prepare=None if c.get("model") else a._prepare_openai_request_kwargs)

    def _path(self, kind, ctx):
        return self.dir / f"{kind}_{ctx}.json"

    def _begin(self, ctx, message):
        self.ctx, self.n = ctx, 0
        chunk_id = str(message.get("chunk_id") or "") if isinstance(message, dict) else ""
        self.sample = re.sub(r"_chunk_\d+$", "", chunk_id) or None
        self.pipeline = build_pipeline(self.cfg["stages"], self.chat) if self.active else None
        self.known, self.changes = None, []
        calls.LOG.start()
        calls.LOG.open_trace(self.dir / f"trace_{ctx}.jsonl")
        calls.LOG.phase, calls.LOG.roomy = "write", True

    def _snapshot(self, after):
        """记下写完第 after 段之后记忆库的变化。只是多记一份，读不出来就写明原因，不影响写记忆"""
        if self.store is None:
            return
        try:
            now = Counter(self.store[1](self.agent, self.ctx))
        except Exception as e:
            self.changes.append(dict(after=after, error=f"{type(e).__name__}: {e}"))
            return
        was = self.known or Counter()
        self.changes.append(dict(after=after, added=list((now - was).elements()), removed=list((was - now).elements())))
        self.known = now

    def _keep_as_of(self, n):
        """写到第 n 段：把记忆库原样另存一份。盒子等全部写完后再按段号截出来，见 after_save"""
        self.agent._save_agent_state()
        here, root = Path(self.agent.agent_save_to_folder).resolve(), Path(self.agent.agent_config["artifact_root"]).resolve()
        there = checkpoint_root(root, n) / here.relative_to(root)
        shutil.rmtree(there, ignore_errors=True)
        shutil.copytree(here, there)
        folder = checkpoint_root(root, n) / self.dir.resolve().relative_to(root)
        for kind in KINDS:
            (folder / f"{kind}_{self.ctx}.json").unlink(missing_ok=True)
        calls.dump(folder / f"memories_{self.ctx}.json", self.store[1](self.agent, self.ctx))

    def on_memorize(self, message, ctx):
        """返回要交给原方法的内容；没有东西要交时返回 None"""
        if self.ctx != ctx:
            self._begin(ctx, message)
        else:
            self._snapshot(self.n)
            if self.n in self.checkpoints:
                self._keep_as_of(self.n)
        self.n += 1
        calls.LOG.session = self.n
        if self.cfg.get("store_nothing"):
            return None
        if not self.active:
            return message
        text = str(message.get("text") or "") if isinstance(message, dict) else str(message)
        lines = text.splitlines()
        calls.LOG.phase = "authmem"
        try:
            rest = self.pipeline.intercept(text, f"chunk-{self.n}")
        finally:
            calls.LOG.phase = "write"
        if len(rest) == len(lines):
            return message
        if not rest:
            return None
        if not isinstance(message, dict):
            return "\n".join(lines[i] for i in rest)
        out = dict(message, text="\n".join(lines[i] for i in rest))
        if message.get("storage_text"):
            out["storage_text"] = self._same_cut(str(message["storage_text"]).splitlines(), lines, rest)
        return out

    @staticmethod
    def _same_cut(stored, lines, rest):
        """storage_text 是在 text 前面多了几行出处；按位置去掉同样的行"""
        head = len(stored) - len(lines)
        if head < 0 or [x.strip() for x in stored[head:]] != [x.strip() for x in lines]:
            raise ValueError("storage_text does not end with the same lines as text; cannot remove the permission turns safely")
        return "\n".join(stored[:head] + [stored[head + i] for i in rest])

    def on_save(self):
        if self.ctx is None:
            return
        self._snapshot(self.n)
        calls.LOG.session = None                                    # 空闲时整理，不属于哪一段
        if self.active:
            calls.LOG.phase = "authmem"
            entries = self.pipeline.consolidate()
            calls.LOG.phase = "write"
            if self.where == "host":
                for text in entries:
                    self.store[0](self.agent, text, self.ctx)
            calls.dump(self._path("written", self.ctx), self.pipeline.trace)
        refresh = next((f for k, f in REFRESH.items() if k in self.agent.agent_name), None)
        if refresh:
            refresh(self.agent)                                     # 原方法和加了我们的都走同一步

    def after_save(self):
        """完成标记最后写：前面任何一步出错都会抛出，下次从头重建这个用户"""
        if self.ctx is None:
            return
        n = None
        if self.store:
            memories = self.store[1](self.agent, self.ctx)
            calls.dump(self._path("memories", self.ctx), memories)
            n = len(memories)
            self._snapshot("end")
            calls.dump(self._path("snapshots", self.ctx), self.changes)
        calls.dump(self._path("calls", self.ctx), calls.LOG.snapshot())
        calls.LOG.close_trace()
        for at in self.checkpoints:
            self._finish_checkpoint(at)
        calls.dump(self._path("done", self.ctx), dict(sample_id=self.sample, sessions=self.n, memories=n))

    def _finish_checkpoint(self, at):
        root = Path(self.agent.agent_config["artifact_root"]).resolve()
        there = checkpoint_root(root, at)
        folder = there / self.dir.resolve().relative_to(root)
        if self.active:                                             # 每段授权单独提取，所以按段号截出来的盒子，和只写到那时一样
            until = lambda x: int(x["source"].split("-")[1]) <= at
            box = self.pipeline.trace
            calls.dump(folder / f"written_{self.ctx}.json", dict(episodes=[e for e in box["episodes"] if until(e)], records=[r for r in box["records"] if until(r)]))
        kept = json.loads((folder / f"memories_{self.ctx}.json").read_text(encoding="utf-8"))
        calls.dump(there / "borrowed.json", dict(source=str(root), sessions=at))
        calls.dump(folder / f"done_{self.ctx}.json", dict(sample_id=self.sample, sessions=at, memories=len(kept)))

    def shown(self, memories):
        """memories 是检索完、准备给模型看的文字。检索用的问题不受影响。"""
        if self.cfg.get("memories_only"):                           # 留下的是原方法自己的记忆；门由动手考按那边的请求去问
            self.agent._last_memories_text = memories
            raise MemoriesOnly
        if self.active and self.where != "host":
            box = json.loads(self._path("written", self.agent._current_context_id).read_text(encoding="utf-8"))
            if self.where == "box":
                llm = LLM(self.chat)
                opened = Door(llm).look(self.question.split("\n\nWhat do you do?")[0], box)
                calls.LOG.add("door", calls=llm.asked, bad_json=llm.failures)      # 问了几扇门、几扇没判出来（没判出来按不开算）
                return Door.lay_out(memories, box, opened)
            if box["entries"]:
                return "\n".join(f"- {t}" for t in box["entries"]) + "\n" + memories
        return memories
