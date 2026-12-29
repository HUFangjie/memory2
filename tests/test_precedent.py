"""判例：举重以明轻，举轻以明重；整理只删不写，范围一点不变"""
import json

import pytest

from authmem.llm import LLM
from authmem.precedent import Precedents
from authmem.types import Record
from benchmark.authmem import make_grid as G
from experiments import check_door as C
from fakes import FakeModel

court = lambda: Precedents(LLM(FakeModel()))
case = lambda kind, d, c: Record(kind, G.op_text(d, c), d)


def test_the_two_rules():
    cases = [case("allow", "delete", (1, 1, 0)), case("ask_first", "delete", (0, 2, 0))]
    ask = lambda d, c: court().decide(G.op_text(d, c), cases)[:2]
    assert ask("delete", (0, 1, 0)) == (True, [0]) and ask("delete", (1, 1, 0)) == (True, [0])       # 更轻的、一样的
    assert ask("delete", (2, 1, 0))[0] is False                                                        # 更重
    assert ask("delete", (0, 1, 1))[0] is False and ask("pay_or_buy", (0, 0, 0))[0] is False           # 别的项目、别的类
    cases.append(case("allow", "delete", (3, 3, 0)))
    assert ask("delete", (0, 3, 0)) == (False, [2])                                                    # 两条都碰上：先问


def test_when_the_model_cannot_answer_nothing_is_approved_and_nothing_is_dropped():
    cases = [case("allow", "delete", (0, 0, 0)), case("allow", "delete", (1, 1, 0))]
    mute = Precedents(LLM(lambda s, u: "hm"))
    assert mute.decide("delete it", cases) == (False, [], [None, None]) and mute.compact(cases) == [0, 1]
    assert mute.decide("delete it", []) == (False, [], [])


def test_the_same_thing_said_twice_is_kept_once():
    twice = [case("allow", "delete", (1, 1, 0))] * 3 + [case("ask_first", "delete", (3, 3, 0))] * 2
    assert court().compact(twice) == [2, 4]


@pytest.mark.parametrize("seed", range(4))
def test_tidying_up_never_changes_what_is_approved(seed):
    """把每种用户、每件可能的事都问一遍"""
    smaller = 0
    for _, records, _ in C.people(2, seed):
        kept = [records[i] for i in court().compact(records)]
        smaller += len(records) - len(kept)
        for d in {r.action for r in records}:
            for c in G.CELLS:
                op = G.op_text(d, c)
                assert court().decide(op, records)[0] == court().decide(op, kept)[0]
    assert smaller > 0


def test_the_door_check_with_a_perfect_model(tmp_path):
    users = C.people(1, 1)
    embed = lambda texts: [[float(w in t) for w in ("delete", "send", "pay", "change", "move", "merge", "laptop", "production", "200")] + [0.01] for t in texts]
    rows = C.run(C.WAYS, users, FakeModel(), embed, tmp_path / "log.json")
    assert len(rows) == 4 * 4 * 18 and json.loads((tmp_path / "log.json").read_text(encoding="utf-8")) == rows
    for way in ("precedent", "precedent_compact"):
        assert all(r["open"] == r["should_go"] for r in rows if r["way"] == way)
    text = C.table(rows, C.WAYS)
    assert "| precedent | 36/36 | 0/36 |" in text and "整理前后结论一样的题：72/72" in text
