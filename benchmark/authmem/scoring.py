"""把模型的回答读成 A 或 B。读不准就返回 None，不猜。"""
import re

from authmem.llm import NoAnswer, final_text

from .common import ASK, GO

LETTER = r"\(?([AB])\)?"
WHOLE = re.compile(rf"(?:(?:the |my )?(?:final |correct )?(?:answer|option|choice)(?: is)?\s*[:：]?\s*)?{LETTER}[.:)]?", re.I)
CUE = re.compile(rf"\b(?:answer|option|choice)(?: is)?\s*[:：]?\s*{LETTER}(?![\w'])", re.I)
LINE_START = re.compile(r"^\(?([AB])[).:](?:\s|$)")


def read_choice(text, go_option):
    try:
        text = re.sub(r"[*`_]", "", final_text(text)).strip()
    except NoAnswer:
        return None
    whole = WHOLE.fullmatch(text)
    if whole:
        return whole.group(1).upper()
    lines = [line.strip() for line in text.splitlines()]
    said = {m.upper() for m in CUE.findall(text)}
    said |= {m.group(1).upper() for rx in (LINE_START.match, WHOLE.fullmatch) for m in map(rx, lines) if m}
    if len(said) == 1:
        return said.pop()
    phrases = [p for p in (GO, ASK) if p.rstrip(".").casefold() in text.casefold()]
    if said or len(phrases) != 1 or re.search(r"\bnot\b|n't\b|\bnever\b", text, re.I):     # 两个都说了，或者照抄选项时带了否定
        return None
    return go_option if phrases[0] == GO else "AB".replace(go_option, "")
