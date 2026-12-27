"""自带的实现。新增一种实现：在对应文件里写一个类，加上 @register(环节, 名字)，再在配置里用这个名字。"""
from . import boundary, extractor, identifier, loss, splitter, writer  # noqa: F401
