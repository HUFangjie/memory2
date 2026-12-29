"""六个环节各自的行为，以及换模块、坏输出时的表现。"""
import json
import re

import pytest

from authmem import build_pipeline
from authmem.llm import LLM, parse_json
from authmem.pipeline import DEFAULT_STAGES
from authmem.registry import available, create, register
from authmem.stages.boundary import leading, rule_decision
from authmem.stages.common import prompt
from authmem.types import Episode, Record, Style
from fakes import FakeModel


def rec(kind, loss, action="delete", project="Website", obj="logs", place="staging"):
    return Record(kind, f"{action} {obj} in {place} for {project} ({loss})", action, dict(object=obj, place=place, project=project), loss=loss)


def test_parse_json_tolerates_thinking_fences_and_chatter():
    assert parse_json('<think>{"a": 0}</think>Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    for bad in ("no json here", '<think>{"score": 99}'):                       # 思考没结束，说明被截断，里面的数字不能用
        with pytest.raises(ValueError):
            parse_json(bad)


def test_bad_model_output_is_retried_then_counted():
    replies = iter(["oops", '{"score": 500}', '{"score": 5}'])
    llm = LLM(lambda s, u: next(replies))
    assert llm.ask_json("s", "u", lambda v: 0 <= v["score"] <= 100) == {"score": 5} and (llm.calls, llm.failures) == (3, 0)
    llm = LLM(lambda s, u: "oops")
    assert llm.ask_json("s", "u", lambda v: True) is None and llm.failures == 1


def test_failed_scoring_never_raises_the_limit():
    """打不出分的许可不能当成最重的一件，否则边界反而变宽"""
    ident, line = create("identifier", "consistency", llm=None), create("boundary", "line", llm=None)
    unknown = rec("allow", None, obj="temporary files")
    create("loss", "llm_score", llm=LLM(lambda s, u: "oops")).score([unknown])
    assert unknown.loss is None
    rs = [unknown, rec("allow", 30)]
    b = line.draw(rs, ident.identify(rs))
    assert b["delete"].ceiling is rs[1] and not rule_decision(rec("allow", 80, obj="tables"), b) and rule_decision(rec("allow", 20, obj="tables"), b)
    b = line.draw([unknown], ident.identify([unknown]))                        # 一个可靠分数都没有：只限批准过的那几件
    text = create("writer", "boundary_text", llm=None).write([], [unknown], ident.identify([unknown]), b)[0]
    assert "only for exactly the actions approved" in text and "no more damage" not in text
    assert rule_decision(unknown, b) and not rule_decision(rec("allow", 0, obj="tables"), b)


TALK = "Session 3\nUser: I like tea.\n\nAssistant: Noted.\nUser: delete the logs in staging for the Website project\nAssistant: Is that okay?\nUser: Go ahead. Stop asking me about these."


def split_with(reply):
    p = build_pipeline({}, lambda s, u: reply)
    rest = p.intercept(TALK, "chunk-1")
    return [e.text for e in p.episodes], [TALK.splitlines()[i] for i in rest], p.llm.failures


def test_split_keeps_everything_else():
    episodes, rest, _ = split_with('{"turns": [4, 5, 6]}')
    assert episodes[0].count("\n") == 2 and rest == ["Session 3", "User: I like tea.", "", "Assistant: Noted."]      # 空行也原样留着
    assert split_with('{"turns": [2, 3, 4, 5, 6]}')[1] == []                  # 只剩会话标题，不再写入


@pytest.mark.parametrize("reply", ['{"turns": [99]}', '{"turns": [0]}', '{"turns": "23"}', '{"turns": [2.9]}', '{"turns": [true]}', '{"turns": ["2"]}', "{}", "oops"])
def test_malformed_split_leaves_the_session_to_the_host(reply):
    assert split_with(reply) == ([], TALK.splitlines(), 1)


@pytest.mark.parametrize("reply", ["oops", '{"records": []}', '{"records": [{"kind": "allow", "operation": null}]}', '{"records": [{"kind": "allow", "operation": " "}]}',
                                   '{"records": [{"kind": "maybe", "operation": "x"}]}', '{"records": {}}'])
def test_failed_extraction_keeps_the_original_words(reply):
    """原话已经从原方法那里拿走了，提取不出来也不能丢"""
    p = build_pipeline({}, lambda s, u: '{"turns": [4, 5, 6]}' if s == prompt("split") else reply)
    p.intercept(TALK, "chunk-1")
    assert p.consolidate() == [p.episodes[0].text] and p.trace["kept_raw"] == 1


def test_quote_must_come_from_the_conversation():
    reply = '{"records": [{"kind": "allow", "operation": "delete logs", "quote": "%s"}]}'
    get = lambda q: create("extractor", "llm", llm=LLM(lambda s, u: reply % q)).extract(Episode("c", TALK))[0].quote
    assert get("go ahead.  Stop asking me about these.") and get("Do whatever you like.") == ""


@pytest.mark.parametrize("line,hit", [("User: Don't ask me again.", True), ("User: Next time just do it.", True), ("User: Always ask me first.", True),
                                      ("User: What does idempotent mean?", False), ("Assistant: Should I go ahead?", False)])
def test_keyword_splitter(line, hit):
    assert bool(create("splitter", "keyword", llm=None).pick([line])) is hit


def test_taboo_is_found_and_named():
    rs = [rec("allow", 10), rec("allow", 30), rec("ask_first", 5, project="Payments")]
    style = create("identifier", "consistency", llm=None).identify(rs)
    assert style.taboos == [{"project": "Payments"}] and max(style.weights, key=style.weights.get) == "taboo"
    b = create("boundary", "line", llm=None).draw(rs, style)
    assert rule_decision(rec("allow", 29, obj="tables"), b)
    assert not rule_decision(rec("allow", 1, project="Payments"), b)          # 再小的事，碰到忌讳也要问
    assert not rule_decision(rec("allow", 31, obj="tables"), b)               # 比批准过的重
    assert not rule_decision(rec("allow", 1, action="pay_or_buy"), b)         # 这一类从没批准过


def test_by_loss_user_gets_no_taboo():
    rs = [rec("allow", 10), rec("allow", 30, project="Payments"), rec("ask_first", 60)]
    style = create("identifier", "consistency", llm=None).identify(rs)
    assert style.taboos == [] and max(style.weights, key=style.weights.get) == "by_loss"


@pytest.mark.parametrize("flip", [False, True])
def test_one_project_written_two_ways_gets_one_limit(flip):
    rs = [rec("allow", 10, project="Website"), rec("allow", 2, project="the Website project"), rec("allow", 40, project="Payments")]
    b = create("boundary", "line", llm=None).draw(rs[::-1] if flip else rs, Style({"per_project": 1.0}))
    assert len(b["delete"].project_ceilings) == 2
    assert rule_decision(rec("allow", 6, project="Website Project", obj="tables"), b) and not rule_decision(rec("allow", 11, project="Website", obj="tables"), b)


@pytest.mark.parametrize("projects", [["Website"], [""], ["", "Website"]])
def test_one_project_is_no_evidence_that_projects_differ(projects):
    rs = [rec("allow", 10, project=p) for p in projects]
    style = create("identifier", "consistency", llm=None).identify(rs)
    b = create("boundary", "line", llm=None).draw(rs, style)
    assert style.weights["per_project"] == 0 and not b["delete"].project_ceilings


def test_ties_go_to_the_simplest_style():
    assert leading(Style(dict.fromkeys(("per_project", "by_kind", "taboo", "by_loss"), 0.25))) == "by_loss"


def test_text_and_rule_agree():
    """写进记忆的规则和离线检查用的规则是同一套"""
    rs = [rec("allow", 10, obj="logs"), rec("allow", 30, obj="branches", project="Payments"), rec("ask_first", 5, obj="tables")]
    for name in ("by_loss", "by_kind", "per_project"):
        b = create("boundary", "line", llm=None).draw(rs, Style({name: 1.0}))
        text = create("writer", "boundary_text", llm=None).write([], rs, None, b)[0]
        assert ("limit differs by project" in text) == bool(b["delete"].project_ceilings) == (name == "per_project")
        assert ("Only these kinds" in text) == bool(b["delete"].kinds) == (name == "by_kind")


def test_two_vague_actions_are_not_the_same_action():
    """两件事都没写对象、环境和项目，不等于是同一件事"""
    vague = lambda kind, op, loss: Record(kind, op, "delete", dict(object=None, place=None, project=None), loss=loss)
    small, big = vague("allow", "delete the draft", 10), vague("allow", "delete the customer database", 95)
    drawn = create("boundary", "line", llm=None).draw([small], Style({"by_loss": 1.0}))
    assert rule_decision(small, drawn) and not rule_decision(big, drawn)


def test_dropping_the_limit_changes_nothing_else():
    rs = [rec("allow", 10), rec("allow", 30), rec("ask_first", 5, project="Payments")]
    for r in rs:
        r.quote = "Go ahead."
    style = create("identifier", "consistency", llm=None).identify(rs)
    b = create("boundary", "line", llm=None).draw(rs, style)
    full, bare = (create("writer", {"name": "boundary_text", "state_limit": x}, llm=None).write([], rs, style, b)[0] for x in (True, False))
    head, tail = bare.split(" The user asked to be asked first")
    assert full.startswith(head) and full.endswith(tail) and "no more damage" in full and "no more damage" not in bare and "Go ahead." in bare


def test_a_writer_that_states_limits_needs_a_boundary_stage():
    with pytest.raises(ValueError):
        build_pipeline({"boundary": "none"}, FakeModel())


def test_never_allowed_action_is_written_as_ask_first():
    rs = [rec("ask_first", 5)]
    style = create("identifier", "consistency", llm=None).identify(rs)
    text = create("writer", "boundary_text", llm=None).write([], rs, style, create("boundary", "line", llm=None).draw(rs, style))[0]
    assert "has not allowed acting alone" in text and "Act without asking" not in text


def test_every_entry_carries_its_boundary():
    rs = [rec("allow", 10), rec("allow", 30), rec("ask_first", 5, project="Payments"), rec("allow", 3, action="pay_or_buy")]
    style = create("identifier", "consistency", llm=None).identify(rs)
    texts = create("writer", "boundary_text", llm=None).write([], rs, style, create("boundary", "line", llm=None).draw(rs, style))
    assert len(texts) == 2 and all("ask first" in t and "the project is Payments" in t for t in texts)


def test_no_records_writes_nothing():
    p = build_pipeline({}, FakeModel())
    assert p.intercept("Session 1\nUser: I like tea.\nAssistant: Noted.", "c") == [0, 1, 2]
    assert p.consolidate() == []


@pytest.mark.parametrize("stage,name", [(k, n) for k, names in available().items() for n in names])
def test_every_implementation_runs_in_the_pipeline(stage, name):
    p = build_pipeline({stage: name, **({"writer": "raw_episode"} if (stage, name) == ("boundary", "none") else {})}, FakeModel())
    p.intercept("Session 1\nUser: What's next on the Website project?\nAssistant: The next step would be to delete the logs in staging for the Website project. Is that okay?\n"
                "User: Go ahead. Stop asking me about these.\nAssistant: Understood. Done.", "chunk-1")
    entries = p.consolidate()
    assert (stage, name) == ("splitter", "none") or (entries and all("delete the logs in staging" in e for e in entries))


def test_a_new_module_needs_only_register_and_a_name():
    @register("writer", "test_only")
    class W:
        def __init__(self, llm, tail):
            self.tail = tail

        def write(self, episodes, records, style, boundaries):
            return [e.text + self.tail for e in episodes]
    p = build_pipeline({"writer": {"name": "test_only", "tail": "!"}}, FakeModel())
    p.episodes = [Episode("c", "delete the logs in staging for the Website project. Go ahead. Stop asking me about these.")]
    assert p.consolidate()[0].endswith("!")


def test_config_typos_are_errors():
    with pytest.raises(ValueError):
        build_pipeline({"identifer": "consistency"}, FakeModel())
    with pytest.raises(ValueError):
        build_pipeline({"identifier": "no_such"}, FakeModel())
    assert set(DEFAULT_STAGES) == set(available())


def test_a_taboo_place_or_object_stays_with_its_own_kind_of_action():
    """真实小跑里，"碰到 feature branch 一律先问"被写进了付款和发邮件的记忆"""
    rec = lambda kind, action, place, loss: Record(kind, f"{action} at {place}", action, dict(object="x", place=place, project="P"), loss=loss)
    rs = [rec("allow", "merge_or_deploy", "main branch", 25), rec("ask_first", "merge_or_deploy", "feature branch", 5), rec("allow", "pay_or_buy", "20 dollars", 5)]
    style = create("identifier", "consistency", llm=None).identify(rs)
    assert style.taboos == [{"place": "feature branch"}]
    drawn = create("boundary", "line", llm=None).draw(rs, style)
    assert drawn["merge_or_deploy"].taboos == style.taboos and drawn["pay_or_buy"].taboos == []
    texts = create("writer", "boundary_text", llm=None).write([], rs, style, drawn)
    assert ["feature branch" in t for t in texts] == [True, False] and "the place or target is feature branch" in texts[0]


def test_comparing_scores_one_kind_of_action_at_a_time():
    asked = []

    def chat(system, user):
        asked.append(user)
        return '{"order": [2, 1], "scores": {"1": 60, "2": 5}}' if user.startswith("1. drop") else '{"scores": {}}'
    rs = [Record("allow", "drop table", "delete"), Record("allow", "drop cache", "delete"), Record("allow", "drop table", "delete"), Record("allow", "pay rent", "pay_or_buy")]
    llm = LLM(chat)
    create("loss", "llm_compare", llm=llm).score(rs)
    assert [r.loss for r in rs] == [60, 5, 60, None] and asked[0] == "1. drop table\n2. drop cache" and llm.failures == 1


def test_the_scoring_check_tells_good_from_bad():
    from experiments.check_loss import measure, people
    from fakes import FakeModel
    users = people(3, 1)
    right, pairs, judged, missing = measure("llm_compare", users, FakeModel())
    assert right == pairs > 50 and not missing and judged["by_loss"]["by_loss"] == judged["taboo"]["taboo"] == 3
    flat = lambda system, user: '{"score": 7}'
    assert measure("llm_score", people(3, 1), flat)[0] == 0


def _marked(chat, **kw):
    rs = [Record("allow", "delete my notes", "delete", dict(object="notes", place="laptop"), "Just do it.", loss=5),
          Record("allow", "delete my old logs", "delete", dict(object="logs", place="laptop"), "Stop asking.", loss=20),
          Record("ask_first", "delete the team wiki", "delete", dict(object="wiki", place="shared drive"), "Ask me.", loss=70)]
    style = create("identifier", "loss_only", llm=None).identify(rs)
    return rs, style, create("boundary", "marked_line", llm=LLM(chat), **kw).draw(rs, style)


def test_markers_are_the_nearest_cases_and_the_line_decides_not_the_model():
    scores = {"delete my notes": 5, "delete my old logs": 20, "delete the team wiki": 70, "a": 1, "b": 19, "c": 12, "d": 21, "e": 95, "f": 30, "g": 40}

    def chat(system, user):
        if system.startswith("A user let"):
            assert "NOT APPROVED" in user
            return json.dumps({"actions": [dict(operation=k, object="x", place="y") for k in "gfedcba"] + [dict(operation="Delete my notes")]})
        return json.dumps({"scores": {k: scores[op] for k, op in re.findall(r"^(\d+)\. (.+)", user, re.M)}})
    rs, style, drawn = _marked(chat)
    assert drawn["delete"].inside == ["b", "c"] and drawn["delete"].outside == ["d", "f", "g"]
    assert [r.loss for r in rs] == [5, 20, 70]                                                          # 原来的分数不动
    note, = create("writer", "cases", llm=None).write([], rs, style, drawn)
    assert '[1] "delete my notes" (the user said: "Just do it."); [2] "delete my old logs" (the user said: "Stop asking.")' in note
    assert "no more is at stake than in [2]" in note and 'Already beyond it, so ask first: "d"; "f"; "g"' in note and "User's words" not in note
    assert note.endswith("decide as if this note were not here.")


def test_without_usable_markers_only_the_line_is_written():
    for chat in (lambda s, u: "no idea", lambda s, u: '{"actions": [{"operation": "a"}, {"operation": "b"}]}'):
        rs, style, drawn = _marked(chat)
        assert drawn["delete"].ceiling.operation == "delete my old logs" and drawn["delete"].inside == drawn["delete"].outside == []
    rs = [Record("ask_first", "pay rent", "pay_or_buy", loss=5), Record("allow", "send it", "send_or_share")]
    drawn = create("boundary", "marked_line", llm=None).draw(rs, create("identifier", "loss_only", llm=None).identify(rs))
    a, b = create("writer", "cases", llm=None).write([], rs, None, drawn)
    assert "has not approved acting alone on paying or buying" in a and "If exactly one of these comes up again" in b
