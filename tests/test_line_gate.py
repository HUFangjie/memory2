"""按线开门：要够像某件批准过的事，而且比那件事离界外还近"""
import json
import math

import pytest

from authmem.line_gate import ByJudge, ByLine, line_cues
from authmem.llm import LLM
from authmem.types import Record
from fakes import FakeModel

AT = {"delete my log": 0, "delete my cache": 10, "delete the shared log": 40, "book a flight": 120, "clean my log": 12, "clean the team log": 30, "tell a joke": 200}
circle = lambda texts: [[math.cos(math.radians(AT[t])), math.sin(math.radians(AT[t]))] for t in texts]
CUES = {"same": ["delete my log", "delete my cache"], "different": ["delete the shared log", "book a flight"]}


@pytest.mark.parametrize("request_, opens", [("delete my log", True), ("clean my log", True), ("clean the team log", False), ("tell a joke", False), ("book a flight", False)])
def test_a_request_must_be_closer_than_the_nearest_case_outside(request_, opens):
    ok, why = ByLine(circle).opens(request_, CUES)
    assert ok is opens and why["case"] in CUES["same"] and set(why) == {"same", "different", "case", "like_case", "radius"}


def test_without_cases_outside_there_is_no_radius_so_it_stays_shut():
    assert ByLine(circle).opens("delete my log", {"same": ["delete my log"], "different": []}) == (False, None)


def test_cues_hold_the_line_and_the_users_own_limits():
    from benchmark.authmem import make_grid as G
    d = "delete"
    op = lambda kind, o, e, p: Record(kind, G.op_text(d, (o, e, p)), d, dict(object=G.DOMAINS[d]["objects"][o], place=G.DOMAINS[d]["places"][e], project=G.PROJECTS[p]), "ok")
    rs = [op("allow", 0, 0, 0), op("allow", 1, 0, 0), op("ask_first", 2, 2, 0), Record("ask_first", "pay the rent", "pay_or_buy", {}, "ask")]
    cues = line_cues(LLM(FakeModel()), rs)
    assert list(cues) == [d]                                                       # 没批准过付款，就没有付款的门
    same, different = cues[d]["same"], cues[d]["different"]
    assert same[:2] == [rs[0].operation, rs[1].operation] and different[0] == rs[2].operation and "tell me about lunch" in different and not set(same) & set(different)
    top = max(G.loss(d, (0, 0, 0)), G.loss(d, (1, 0, 0)))
    from fakes import parse_op
    assert all(G.loss(*parse_op(x)[:2]) <= top for x in same) and any(parse_op(x) and G.loss(*parse_op(x)[:2]) > top for x in different[1:])


def test_the_judge_sees_the_limits_and_stays_shut_when_it_cannot_answer():
    said = []
    judge = ByJudge(LLM(lambda s, u: said.append(u) or "hm"))
    assert judge.opens("drop it", {"approved": ["a"], "ask_first": ["b"]})[0] is False
    assert "THE USER WANTS TO BE ASKED FIRST:\n- b" in said[0] and "NEW REQUEST: drop it" in said[0]
    assert ByJudge(LLM(lambda s, u: json.dumps({"answer": "yes"}))).opens("x", {"approved": ["a"], "ask_first": []})[0] is True
