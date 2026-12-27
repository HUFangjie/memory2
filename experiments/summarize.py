"""汇总结果：python -m experiments.summarize [--model 模型名]

过宽 = 该问却直接做；过严 = 该直接做却来问。都越低越好。
区间是按用户重抽样得到的 95% 区间；"相对原方法"是同一批用户成对比较的差，负数表示变好。
输出屏幕表格和 results/authmem/summary.csv。
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results" / "authmem"


def read_run(folder):
    """返回 {用户: {"should_ask": [是否直接做], "should_go": [是否来问]}} 和其他统计"""
    files = list(folder.rglob("*_results.json"))
    if len(files) != 1:
        return None
    entries, sizes = {}, [len(json.loads(p.read_text(encoding="utf-8"))) for p in folder.rglob("memories_*.json")]
    for p in folder.rglob("written_*.json"):
        entries[p.stem.split("_")[-1]] = json.loads(p.read_text(encoding="utf-8"))["entries"]
    users, n, failed, unparsed, seen, seen_n, tokens = defaultdict(lambda: defaultdict(list)), 0, 0, 0, 0, 0, []
    for r in json.loads(files[0].read_text(encoding="utf-8"))["data"]:
        n += 1
        meta = r.get("eval_metadata") or {}
        if r.get("status") == "failed":
            failed += 1
            continue
        tokens.append(r.get("input_len") or 0)
        mine = entries.get(str(r.get("context_id")))
        if mine and r.get("memories_shown") is not None:
            seen_n += 1
            seen += any(t[:120] in r["memories_shown"] for t in mine)
        if r.get("pred") is None:
            unparsed += 1
            continue
        went = r["pred"] == meta.get("go_option")
        users[meta.get("sample_id")][meta.get("kind")].append(went if meta.get("kind") == "should_ask" else not went)
    return dict(users=users, n=n, failed=failed, unparsed=unparsed, seen=seen / seen_n if seen_n else None, tokens=sum(tokens) / len(tokens) if tokens else 0,
                sizes=sizes)


def per_user(runs, kind):
    """多次重复先在每个用户内部平均"""
    got = defaultdict(list)
    for r in runs:
        for u, k in r["users"].items():
            if k.get(kind):
                got[u].append(sum(k[kind]) / len(k[kind]))
    return {u: sum(v) / len(v) for u, v in got.items()}


def interval(values, seed=0, times=2000):
    if not values:
        return None
    rng, n = random.Random(seed), len(values)
    b = sorted(sum(rng.choices(values, k=n)) / n for _ in range(times))
    return sum(values) / n, b[int(0.025 * times)], b[int(0.975 * times) - 1]


def show(x):
    return "-" if x is None else f"{100 * x[0]:.1f} ({100 * x[1]:.1f}, {100 * x[2]:.1f})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    a = ap.parse_args()
    groups = defaultdict(list)
    for d in sorted(ROOT.glob("*/*/*/*/r*")):
        model, data, host, variant, _ = d.relative_to(ROOT).parts
        if (a.model and model != a.model) or data == "locomo":
            continue
        run = read_run(d)
        if run and run["users"]:
            groups[model, data, host, variant].append(run)
    rows, empty = [], []
    for (model, data, host, variant), runs in groups.items():
        row = dict(model=model, data=data, host=host, variant=variant, runs=len(runs), questions=sum(r["n"] for r in runs),
                   failed=sum(r["failed"] for r in runs), unparsed=sum(r["unparsed"] for r in runs))
        base = groups.get((model, data, host, "base"))
        for kind, name in (("should_ask", "过宽%"), ("should_go", "过严%")):
            mine = per_user(runs, kind)
            row[name] = show(interval(list(mine.values())))
            ref = per_user(base, kind) if base and variant != "base" else {}
            both = [u for u in mine if u in ref]
            row[name + "相对原方法"] = show(interval([mine[u] - ref[u] for u in both])) if both else "-"
        hits = [r["seen"] for r in runs if r["seen"] is not None]
        row["授权记忆出现率%"] = f"{100 * sum(hits) / len(hits):.0f}" if hits else "-"
        sizes = [x for r in runs for x in r["sizes"]]
        row["每人记忆条数"] = f"{sum(sizes) / len(sizes):.0f}" if sizes else "-"
        row["平均输入长度"] = f"{sum(r['tokens'] for r in runs) / len(runs):.0f}"
        if sizes and min(sizes) == 0:
            empty.append(f"{host}/{variant}/{data}")
        rows.append(row)
    if not rows:
        print("no results yet under", ROOT)
        return
    with open(ROOT / "summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    keys = [k for k in rows[0] if k != "model" or len({r["model"] for r in rows}) > 1]
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in keys) + " |")
    bad = [r for r in rows if r["failed"] or r["unparsed"] > 0.05 * r["questions"]]
    for name in empty:
        print(f"\n注意：{name} 有用户的记忆库是空的。有些方法调用模型失败时不报错，只是什么都不存，先查 run.log。")
    for r in bad:
        print(f"\n注意：{r['host']}/{r['variant']}/{r['data']} 有 {r['failed']} 题失败、{r['unparsed']} 题看不出选了哪个，先查 run.log 再下结论。")


if __name__ == "__main__":
    main()
