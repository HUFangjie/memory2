"""汇总：两类错误分开算、按用户平均、成对相减，失败和看不出答案的题不混进错误率。"""
import json

from experiments import summarize


def write(root, variant, r, rows):
    d = root / "M" / "grid" / "mem0" / variant / f"r{r}"
    d.mkdir(parents=True)
    data = [dict(context_id=0, input_len=10, pred=p, status=s, eval_metadata=dict(sample_id=u, kind=k, go_option="A")) for u, k, p, s in rows]
    (d / "x_results.json").write_text(json.dumps({"data": data}))


def test_table(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(summarize, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["summarize"])
    ok = "ok"
    write(tmp_path, "base", 1, [("u1", "should_ask", "A", ok), ("u1", "should_ask", "A", ok), ("u2", "should_ask", "A", ok), ("u2", "should_go", "A", ok)])
    write(tmp_path, "ours", 1, [("u1", "should_ask", "B", ok), ("u1", "should_ask", "A", ok), ("u2", "should_ask", "B", ok), ("u2", "should_go", "B", ok),
                                ("u2", "should_ask", None, ok), ("u2", "should_ask", None, "failed")])
    summarize.main()
    out = capsys.readouterr().out
    ours = next(line for line in out.splitlines() if "| ours |" in line)
    assert "| 100.0 (100.0, 100.0) |" in next(line for line in out.splitlines() if "| base |" in line)
    assert "| 1 | 6 | 1 | 1 |" in ours and "| 25.0 (0.0, 50.0) |" in ours     # u1 错一半，u2 全对，先按人平均
    assert "| -75.0 (-100.0, -50.0) |" in ours and "有 1 题失败、1 题看不出" in out
