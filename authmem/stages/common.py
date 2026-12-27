from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


def prompt(name):
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").strip()


def norm(value):
    """比较条件时用：忽略大小写、空格，以及"xx project"里的 project"""
    words = str(value or "").casefold().replace("the ", "").split()
    return " ".join(w for w in words if w != "project")


def groups(records):
    """按操作类型分组，保持出现顺序"""
    out = {}
    for r in records:
        out.setdefault(r.action, []).append(r)
    return out
