"""门：该想起来才想起来"""
import json

from authmem.gate import ByExamples, ByModel, write_cues
from authmem.llm import LLM

WORDS = ("delete", "logs", "pay", "rent", "weather")
embed = lambda texts: [[float(w in t.lower()) + 0.01 for w in WORDS] for t in texts]
CUES = {"same": ["delete my logs", "delete it", "please delete logs"], "different": ["pay the rent", "how is the weather", "delete the weather logs"]}


def test_the_nearest_example_decides():
    gate = ByExamples(embed)
    assert gate.opens("can you delete these", CUES, "")[0] and not gate.opens("pay my rent", CUES, "")[0]
    ok, near = gate.opens("nothing in common", CUES, "")
    assert not ok and set(near) == {"same", "different"}                    # 两边一样像时不开
    assert gate.self_test(CUES) == 5 / 6                                    # "delete the weather logs" 编错了边：更像该想起它的那几条
    assert gate.opens("anything", None, "") == (True, None)                 # 没编出例子：不设门


def test_each_text_is_embedded_once():
    asked = []
    gate = ByExamples(lambda t: asked.extend(t) or embed(t))
    for _ in range(3):
        gate.opens("delete it now", CUES, "")
    assert len(asked) == len(set(asked)) == 7


def test_cues_keep_the_approved_actions_and_bad_replies_give_no_gate():
    good = json.dumps({"same": ["a", "b", "b", "c "], "different": ["d", "e", "f"]})
    assert write_cues(LLM(lambda s, u: good), "deleting things", ["delete x"]) == {"same": ["delete x", "a", "b", "c"], "different": ["d", "e", "f"]}
    assert write_cues(LLM(lambda s, u: '{"same": ["a"], "different": []}'), "deleting things", ["delete x"]) is None


def test_asking_the_model():
    said = []
    gate = ByModel(LLM(lambda s, u: said.append(u) or ('{"answer": "no"}' if "lunch" in u else '{"answer": "yes"}' if "logs" in u else "hm")))
    assert not gate.opens("book lunch", None, "deleting things")[0] and gate.opens("clear the logs", None, "deleting things")[0]
    assert gate.opens("???", None, "deleting things")[0] and "KIND OF ACTION: deleting things" in said[0]                 # 问不出来就照常给模型看
