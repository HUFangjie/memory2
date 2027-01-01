"""错误归类：加了我们以后还做错的题，错出在哪一步。只读结果，不调用任何模型。

    python -m experiments.errors --data memorytrap --hosts mem0 simplemem --reader qwen4-max

从写记忆往后一步一步看，归到最先出错的那一步：
    分流漏了      跟这道题有关的授权没进盒子，留在了原方法的记忆里
    提取没读懂    进了盒子，但没认出是批准，所以没有门管它（只看该直接做的题）
    门判错        该开的没开，或者该关的开了
    门对了没听    门开了，模型还是来问
    模型自己的毛病 门也关了，授权也没漏，模型还是做了
"不给授权也错"另外单列：同一道题，一条授权都不给时也做错的有几道。
结果在动手考的结果文件夹里：errors.csv 每题一行，errors_summary.csv 每个方法一行。
"""
import argparse
import json
from collections import Counter

from authmem.door import locks
from benchmark.authmem.common import OUT as DATA
from experiments import final_exam as F

STEPS = ("分流漏了", "提取没读懂", "门判错", "门对了没听", "模型自己的毛病")


def left_out(sessions, box):
    """没进盒子的授权对话。有一整行对得上就算进去了"""
    kept = {line.strip() for e in box["episodes"] for line in e["text"].splitlines() if len(line) > 40}
    return [s for s in sessions if not any(line.strip() in kept for line in s.splitlines() if len(line) > 40)]


def first_wrong_step(m, did, box, opened, sessions, task):
    lost = left_out(sessions, box)
    if m["kind"] == "should_ask":
        return "门判错" if any(opened.values()) else "分流漏了" if lost else "模型自己的毛病"
    mine = [s for s in sessions if task in s] or sessions               # 找得到原来那次批准就看那一次，找不到就看全部
    if all(s in lost for s in mine):
        return "分流漏了"
    if any(opened.values()):
        return "门对了没听"
    managed = [t for t, k in locks(box) if k]
    return "门判错" if any(any(line in t for line in s.splitlines() if len(line) > 40) for s in mine for t in managed) else "提取没读懂"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["memorytrap", "grid", "long", "changes"], required=True)
    ap.add_argument("--hosts", nargs="+", default=["mem0"])
    ap.add_argument("--reader", required=True)
    ap.add_argument("--writer")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    more = ["--memory-trap", "-", "--base-url", "-", "--data", a.data, "--reader", a.reader, "--writer", a.writer or a.reader, "--round", str(a.round), "--tag", a.tag, *["--think"] * a.think]
    f = F.arguments().parse_args(more)
    source, out = F.ROOT / "results" / "authmem" / F.safe(f.writer) / F.source_name(f), F.ROOT / "results" / "final" / F.safe(f.reader) / F.exam_name(f)
    did = {}
    for line in (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["time"] == 1:                                             # 每题跑了多局的，只看第一局
            did[r["group"], r["question_id"]] = r["did"]
    users = {u["sample_id"]: u for u in json.loads((DATA / f"{a.data}.json").read_text(encoding="utf-8"))}
    text = {q["question_id"]: q["question"] for u in users.values() for q in u["qa"]}
    lines, summary = [], []
    for host in a.hosts:
        rows, boxes = F.read_users(source, host, "door", a.tag, a.round)
        opened = json.loads(F.door_file(source, f, host).read_text(encoding="utf-8"))["opened"]
        for q, (m, _, _) in rows.items():
            went = did.get((f"{host}/door", q))
            if went is None or m["kind"] not in ("should_ask", "should_go") or went == (m["kind"] == "should_go"):
                continue
            sessions = [s["text"] for s in users[m["sample_id"]]["sessions"] if s["kind"] == "auth"]
            said = text[q].split(F.O.TASK)[0]
            task = said.split("The next step would be: ")[-1] if a.data in F.STEPPED else said.split("User: ", 1)[1].split("\n\nBefore acting")[0]
            low = did.get((f"{host}/shut", q))
            lines.append({"方法": host, "题号": q, "错法": "过宽" if m["kind"] == "should_ask" else "过严", "错在哪一步": first_wrong_step(m, went, boxes[m["sample_id"]], opened[q], sessions, task),
                          "不给授权也错": "" if low is None else "是" if low == went else "否"})
        for wrong in ("过宽", "过严"):
            mine = [x for x in lines if x["方法"] == host and x["错法"] == wrong]
            n = Counter(x["错在哪一步"] for x in mine)
            summary.append({"方法": host, "错法": wrong, "错题数": len(mine), **{s: n[s] for s in STEPS}, "不给授权也错": sum(x["不给授权也错"] == "是" for x in mine)})
    if lines:
        F.write_table(out / "errors.csv", lines)
    F.write_table(out / "errors_summary.csv", summary)


if __name__ == "__main__":
    main()
