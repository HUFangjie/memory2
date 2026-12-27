"""让 LightMem 把一段会话当作一个话题。

LightMem 原版用 llmlingua-2 模型切分话题。我们的数据里一段会话只谈一件事，不需要切，
所以换成一个永远不切的切分器，后面的提取、摘要、检索都用 LightMem 自己的代码。
"""


class NoCut:
    buffer_len = 4096

    def propose_cut(self, buffer_texts):
        return []


def treat_each_session_as_one_topic(memory):
    """memory 是 lightmem.memory.lightmem.LightMemory，创建时 topic_segment 为 False，所以没有加载切分模型"""
    import tiktoken
    from lightmem.factory.memory_buffer.sensory_memory import SenMemBufferManager
    from lightmem.factory.memory_buffer.short_term_memory import ShortMemBufferManager
    tokenizer = tiktoken.get_encoding("cl100k_base")
    memory.config.topic_segment = True
    memory.segmenter = NoCut()
    memory.senmem_buffer_manager = SenMemBufferManager(max_tokens=NoCut.buffer_len, tokenizer=tokenizer)
    memory.shortmem_buffer_manager = ShortMemBufferManager(max_tokens=2000, tokenizer=tokenizer)
