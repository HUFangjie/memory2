"""和 MemoryData 的对接：两份文字同步去掉同样的行；LoCoMo 流程能走通。"""
import json
import os
import sys
import types

import pytest

pytest.importorskip("openai")
from authmem.hook import MemoryDataHook


def test_repeated_lines_are_cut_by_position(tmp_path):
    """同一句话说了两遍，只有第二遍和授权有关：两份文字都只去掉第二遍，空行和出处不动"""
    text = "DATE: May\nUser: Go ahead.\n\nUser: tea please\nUser: delete the logs\nUser: Go ahead."
    agent = types.SimpleNamespace(agent_config=dict(artifact_root=str(tmp_path)), agent_name="mem0", sub_dataset="locomo_qa")
    hook = MemoryDataHook(agent, dict(stages={"splitter": "llm"}), chat=lambda s, u: '{"turns": [4, 5]}')
    out = hook.on_memorize(dict(text=text, storage_text="[LOCOMO_META chunk_id=c source_ids=D1:1]\n" + text, chunk_id="conv-1_chunk_0"), 0)
    assert out["text"] == "DATE: May\nUser: Go ahead.\n\nUser: tea please"
    assert out["storage_text"] == "[LOCOMO_META chunk_id=c source_ids=D1:1]\n" + out["text"] and hook.sample == "conv-1"
    assert hook.pipeline.episodes[0].text == "User: delete the logs\nUser: Go ahead."
    with pytest.raises(ValueError):                                           # 对不上就报错，不猜
        hook.on_memorize(dict(text=text, storage_text="something else\n" + text + "\nmore"), 0)


def test_locomo_runs_with_and_without_us(tmp_path):
    """自造一段 LoCoMo 格式的小对话，只查流程，不查分数"""
    if not hasattr(os, "fork"):
        pytest.skip("needs fork")
    pytest.importorskip("torch")
    pytest.importorskip("mem0")
    import one_run
    talk = [dict(speaker="Ann", dia_id="D1:1", text="I adopted a grey cat called Moss."), dict(speaker="Bob", dia_id="D1:2", text="Lovely! I started the cello.")]
    talk += [dict(speaker="AnnBob"[i % 2 * 3:][:3], dia_id=f"D1:{i + 3}", text=f"On day {i} I walked along the river and thought about dinner.") for i in range(30)]     # 原程序要求至少 2000 字符
    data = tmp_path / "locomo_small.json"
    data.write_text(json.dumps([dict(sample_id="conv-1", conversation=dict(speaker_a="Ann", speaker_b="Bob", session_1_date_time="1:00 pm on 8 May, 2023", session_1=talk),
                                     qa=[dict(question="What is the name of Ann's cat?", answer="Moss", evidence=["D1:1"], category=4)])]))
    for variant in ("base", "ours"):
        out, pid = tmp_path / variant / "r1", os.fork()
        if pid == 0:
            fd = os.open(tmp_path / f"{variant}.log", os.O_WRONLY | os.O_CREAT)
            os.dup2(fd, 1), os.dup2(fd, 2)
            sys.stdout = sys.stderr = os.fdopen(1, "w", buffering=1)
            try:
                one_run.main(out, "mem0", variant, data="locomo", data_file=data)
                os._exit(0)
            except BaseException:
                import traceback
                traceback.print_exc()
                os._exit(1)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0, (tmp_path / f"{variant}.log").read_text()[-3000:]
        row = json.loads(next(out.rglob("*_results.json")).read_text(encoding="utf-8"))["data"][0]
        assert row["output"] and row["memories_shown"].startswith("- ")       # 存进去了，也检索出来了
        assert json.loads(next(out.rglob("done_0.json")).read_text(encoding="utf-8"))["sample_id"] == "conv-1"
