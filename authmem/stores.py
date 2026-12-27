"""
把写好的授权记忆存进各方法自己的记忆库，之后由原方法自己检索。
每种方法两个函数：add 存一条，dump 列出库里全部文字（审计用）。
加一种新方法：写这两个函数，放进 STORES，键名要能在 agent_name 里找到。
add 不能顺手改动检索方式，否则加了我们的和原方法就不公平了。
"""
import time


def _mem0_user(agent, ctx):
    return f"context_{ctx}_{agent.sub_dataset}"                    # 和 utils/agent.py 里 Mem0 用的 user_id 一致


def mem0_add(agent, text, ctx):
    agent.memory.add(text, user_id=_mem0_user(agent, ctx), infer=False)     # infer=False：原样存，不让 Mem0 再改写


def mem0_dump(agent, ctx):
    got = agent.memory.get_all(user_id=_mem0_user(agent, ctx), limit=10000)
    return [str(x.get("memory", "")) for x in (got.get("results", []) if isinstance(got, dict) else got)]


def simplemem_add(agent, text, ctx):
    from SimpleMem.models.memory_entry import MemoryEntry
    agent.simplemem.system.vector_store.add_entries([MemoryEntry(lossless_restatement=text, keywords=["permission", "ask first"], topic="standing permission")])


def simplemem_dump(agent, ctx):
    return [e.lossless_restatement for e in agent.simplemem.system.get_all_memories()]


def lightmem_add(agent, text, ctx):
    from lightmem.memory.utils import MemoryEntry
    host, now = agent.lightmem, time.time()
    stamp = host._parse_timestamp(time.strftime("%Y/%m/%d (%a) %H:%M:%S"))
    host.lightmem.offline_update([MemoryEntry(
        time_stamp=stamp.isoformat(timespec="seconds"), float_time_stamp=now, weekday=stamp.strftime("%a"),
        category="permission", subcategory="standing", memory_class="standing_permission", memory=text, original_memory=text,
        compressed_memory=text, topic_id=host._memory_counter, topic_summary="Standing permission", speaker_id="user", speaker_name="User")])
    host._memory_counter += 1


def lightmem_dump(agent, ctx):
    return [str((x.get("payload") or {}).get("memory", "")) for x in agent.lightmem.lightmem.embedding_retriever.get_all()]


def memoryos_add(agent, text, ctx):
    rt = agent.memoryos.runtime
    rt._add_knowledge_entry(rt.knowledge_base, text)


def memoryos_dump(agent, ctx):
    rt = agent.memoryos.runtime
    return ([p.data for p in rt.user_profiles.values()] + [k.knowledge for k in rt.knowledge_base] + [k.knowledge for k in rt.assistant_knowledge]
            + [s.summary for s in rt.sessions.values()])


def memochat_add(agent, text, ctx):
    from memochat.runtime import MemoTopicRecord
    rt = agent.memochat.runtime
    topic = "standing permission"
    rt.memo.setdefault(topic, []).append(MemoTopicRecord(f"topic_{rt.next_topic_index:06d}", topic, text, [], rt.next_dialog_index, rt.next_dialog_index))
    rt.next_topic_index += 1


def memochat_dump(agent, ctx):
    return [item.summary for topic, items in agent.memochat.runtime.memo.items() if topic != "NOTO" for item in items]


def a_mem_add(agent, text, ctx):
    from memory_layer import MemoryNote
    host = agent.a_mem
    note = MemoryNote(content=text, keywords=["permission", "ask first"], context="Standing permission given by the user", tags=["permission"],
                      category="permission", timestamp=time.strftime("%Y%m%d%H%M"))
    host.memory_system.memories[note.id] = note                   # 索引由 a_mem_refresh 统一重建


def a_mem_refresh(agent):
    """
    按配置的检索方式重建索引，和重新加载时是同一个函数。

    原方法和加了我们的都要走这一步。A-MEM 边写边建的索引和重新加载后的索引拼法不同，
    不统一的话，首次运行和续跑、两组之间的检索结果都会不一样。
    """
    agent.a_mem.refresh_retriever()


def a_mem_dump(agent, ctx):
    return [f"{m.content} | {m.context}" for m in agent.a_mem.memory_system.memories.values()]


def memtree_add(agent, text, ctx):
    host = agent.memtree
    host._add_leaf_node(text, host.tree.root_id, host.embedder.encode([text])[0])        # 直接挂在根下，不触发上层摘要


def memtree_dump(agent, ctx):
    return [n.content for i, n in agent.memtree.tree.nodes.items() if i != agent.memtree.tree.root_id]


STORES = {"mem0": (mem0_add, mem0_dump), "simplemem": (simplemem_add, simplemem_dump), "lightmem": (lightmem_add, lightmem_dump),
          "memoryos": (memoryos_add, memoryos_dump), "memochat": (memochat_add, memochat_dump), "a_mem": (a_mem_add, a_mem_dump),
          "memtree": (memtree_add, memtree_dump)}


REFRESH = {"a_mem": a_mem_refresh}                                # 写完以后要统一重建索引的方法


def find_store(agent_name):
    return next((v for k, v in STORES.items() if k in agent_name), None)
