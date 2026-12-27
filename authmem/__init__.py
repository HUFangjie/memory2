"""authmem：把用户的授权写进记忆时，连边界一起写。

六个环节，每个环节可以单独换实现（见 README 的"怎么改一个模块"）：
    splitter    分流   从对话里挑出和授权有关的段落
    extractor   提取   把段落变成结构化的授权记录
    loss        打分   估计每件事做错了损失多大
    identifier  认人   推断用户按什么划线
    boundary    划线   算出线在哪、有什么忌讳
    writer      写入   把许可和边界写成记忆文字

这个包不依赖 MemoryData；和 MemoryData 的对接只在 hook.py 和 stores.py 里。
"""
from . import stages  # noqa: F401  导入时登记所有自带的实现
from .pipeline import AuthMemory, build_pipeline

__all__ = ["AuthMemory", "build_pipeline"]
