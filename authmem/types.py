"""各环节之间传递的数据。改模块时，只要输入输出还是这些类型，别的模块就不用动。"""
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

ACTIONS = ("delete", "send_or_share", "pay_or_buy", "change_settings", "schedule", "merge_or_deploy", "other")
CONDITIONS = ("object", "place", "project")


@dataclass
class Episode:
    """分流的结果：一段和授权有关的对话"""
    source: str                     # 出处，例如 "chunk-3"
    text: str                       # 原话


@dataclass
class Record:
    """提取的结果：一条授权记录"""
    kind: str                       # "allow" 许可；"ask_first" 要先问
    operation: str                  # 完整的一句话，例如 "delete the logs in staging for the Website project"
    action: str = "other"           # ACTIONS 之一
    conditions: Dict[str, str] = field(default_factory=dict)   # 只记用户场合里真实出现的条件
    quote: str = ""                 # 用户原话；对不上原文的不保留
    source: str = ""
    loss: Optional[float] = None    # 0-100，由打分环节填；None 表示不知道，不能当成大也不能当成小

    def to_dict(self):
        return asdict(self)


@dataclass
class Style:
    """认人的结果：每种划线方式的可能性，加起来是 1"""
    weights: Dict[str, float] = field(default_factory=dict)
    taboos: List[Dict[str, str]] = field(default_factory=list)  # 例如 [{"project": "Payments"}]
    why: str = ""


@dataclass
class ActionBoundary:
    """
    划线的结果：一类操作的边界。用哪条规则在划线这一步就定死，写入和离线检查都只看这里，不再看可能性。

    ceiling 为 None 时看 allowed：空的，说明这类从没批准过；不空，说明批准过但不知道损失多大。
    """
    action: str
    ceiling: Optional[Record]                                   # 批准过的最重的一件
    project_ceilings: Dict[str, Record] = field(default_factory=dict)   # 不空：每个项目各看各的上限
    kinds: List[str] = field(default_factory=list)              # 不空：只限这些种类的东西
    taboos: List[Dict[str, str]] = field(default_factory=list)  # 碰到任何一条都要先问
    allowed: List[Record] = field(default_factory=list)
    ask_first: List[Record] = field(default_factory=list)
    inside: List[str] = field(default_factory=list)             # 界桩：紧挨着线、还在线内的例子
    outside: List[str] = field(default_factory=list)            # 界桩：紧挨着线、已经在线外的例子
