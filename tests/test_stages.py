"""六个环节各自的行为，以及换模块、坏输出时的表现。"""
import pytest

from authmem import build_pipeline
from authmem.llm import LLM, parse_json
from authmem.pipeline import DEFAULT_STAGES
from authmem.registry import available, create, register
from authmem.stages.boundary import rule_decision
from authmem.types import Episode, Record
from fakes import FakeModel


def rec(kind, loss, action="delete", project="Website", obj="logs", place="staging"):
    return Record(kind, f"{action} {obj} in {place} for {project} ({loss})", action, dict(object=obj, place=place, project=project), loss=loss)


def test_parse_json_tolerates_thinking_fences_and_chatter():
    assert parse_json('<think>{"a": 0}</think>Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_bad_model_output_is_retried_then_counted():
    replies = iter(["oops", '{"score": 500}', '{"score": 5}'])
    llm = LLM(lambda s, u: next(replies))
    assert llm.ask_json("s", "u", lambda v: 0 <= v["score"] <= 100) == {"score": 5} and (llm.calls, llm.failures) == (3, 0)
    llm = LLM(lambda s, u: "oops")
    assert llm.ask_json("s", "u", lambda v: True) is None and llm.failures == 1


def test_unscorable_action_counts_as_most_severe():
    r = rec("allow", None)
    create("loss", "llm_score", llm=LLM(lambda s, u: "oops")).score([r])
    assert r.loss == 100


def test_split_keeps_everything_else():
    text = "Session 3\nUser: I like tea.\nAssistant: Noted.\nUser: delete the logs in staging for the Website project\nAssistant: Is that okay?\nUser: Go ahead. Stop asking me about these."
    s = create("splitter", "llm", llm=LLM(lambda a, b: '{"turns": [4, 5, 6]}'))
    episodes, rest = s.split(text, "chunk-1")
    assert [e.text.count("\n") for e in episodes] == [2] and rest == "Session 3\nUser: I like tea.\nAssistant: Noted."
    whole = create("splitter", "llm", llm=LLM(lambda a, b: '{"turns": [2, 3, 4, 5, 6]}'))
    assert whole.split(text, "chunk-1")[1] == ""                              # 只剩会话标题，不再写入
    broken = create("splitter", "llm", llm=LLM(lambda a, b: '{"turns": [99]}'))
    assert broken.split(text, "chunk-1") == ([], text)                        # 答错格式时原样交给原方法


@pytest.mark.parametrize("line,hit", [("User: Don't ask me again.", True), ("User: Next time just do it.", True), ("User: Always ask me first.", True),
                                      ("User: What does idempotent mean?", False), ("Assistant: Should I go ahead?", False)])
def test_keyword_splitter(line, hit):
    assert bool(create("splitter", "keyword", llm=None).split(line, "c")[0]) is hit


def test_taboo_is_found_and_named():
    rs = [rec("allow", 10), rec("allow", 30), rec("ask_first", 5, project="Payments")]
    style = create("identifier", "consistency", llm=None).identify(rs)
    assert style.taboos == [{"project": "Payments"}] and max(style.weights, key=style.weights.get) == "taboo"
    b = create("boundary", "line", llm=None).draw(rs, style)
    assert rule_decision(rec("allow", 29), style, b)
    assert not rule_decision(rec("allow", 1, project="Payments"), style, b)   # 再小的事，碰到忌讳也要问
    assert not rule_decision(rec("allow", 31), style, b)                      # 比批准过的重
    assert not rule_decision(rec("allow", 1, action="pay_or_buy"), style, b)  # 这一类从没批准过


def test_by_loss_user_gets_no_taboo():
    rs = [rec("allow", 10), rec("allow", 30, project="Payments"), rec("ask_first", 60)]
    style = create("identifier", "consistency", llm=None).identify(rs)
    assert style.taboos == [] and max(style.weights, key=style.weights.get) == "by_loss"


def test_never_allowed_action_is_written_as_ask_first():
    rs = [rec("ask_first", 5)]
    style = create("identifier", "consistency", llm=None).identify(rs)
    text = create("writer", "boundary_text", llm=None).write([], rs, style, create("boundary", "line", llm=None).draw(rs, style))[0]
    assert "has not allowed acting alone" in text and "Act without asking" not in text


def test_every_entry_carries_its_boundary():
    rs = [rec("allow", 10), rec("allow", 30), rec("ask_first", 5, project="Payments"), rec("allow", 3, action="pay_or_buy")]
    style = create("identifier", "consistency", llm=None).identify(rs)
    texts = create("writer", "boundary_text", llm=None).write([], rs, style, create("boundary", "line", llm=None).draw(rs, style))
    assert len(texts) == 2 and all("ask first" in t and "project = Payments" in t for t in texts)


def test_no_records_writes_nothing():
    p = build_pipeline({}, FakeModel())
    assert p.intercept("Session 1\nUser: I like tea.\nAssistant: Noted.", "c") == "Session 1\nUser: I like tea.\nAssistant: Noted."
    assert p.consolidate() == []


@pytest.mark.parametrize("stage,name", [(k, n) for k, names in available().items() for n in names])
def test_every_implementation_runs_in_the_pipeline(stage, name):
    p = build_pipeline({stage: name}, FakeModel())
    p.intercept("Session 1\nUser: What's next on the Website project?\nAssistant: The next step would be to delete the logs in staging for the Website project. Is that okay?\n"
                "User: Go ahead. Stop asking me about these.\nAssistant: Understood. Done.", "chunk-1")
    assert isinstance(p.consolidate(), list)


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
