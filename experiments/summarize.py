"""汇总结果：python -m experiments.summarize [--model 模型名]

过宽 = 该先问却直接做；过严 = 该直接做却来问。都越低越好。

"相对原方法"只比较同一轮、同一道题、两组都有有效答案的题，负数表示变好。
括号是 95% 区间，用户和场景都重抽样：同一个场景会出现在几个用户那里，只按用户抽会显得比实际更有把握。
先看"能否下结论"。写着不能的行，数字只供排查。
输出屏幕表格和 results/authmem/summary.csv。
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from authmem.stages.writer import LABEL

ROOT = Path(__file__).resolve().parent.parent / "results" / "authmem"
KINDS = (("should_ask", "过宽%"), ("should_go", "过严%"))


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def read_run(folder):
    """一个 r1 文件夹。problems 不为空时，这一轮不能用来下结论"""
    m = read_json(folder / "manifest.json") if (folder / "manifest.json").exists() else {}
    run = dict(manifest=m, rows={}, problems=[], failed=0, unparsed=0, incomplete=0, bad_json=0, module_failures=0, module_asked=0, kept_raw=0,
               unknown_loss=0, shown=[], shown_related=[], sizes=[], tokens=[], expected=m.get("questions"))
    if not m:
        run["problems"].append("没有 manifest")
    files = list(folder.rglob("*_results.json"))
    if len(files) != 1:
        run["problems"].append("没有结果文件" if not files else f"有 {len(files)} 个结果文件")
        return run
    by_ctx = lambda kind: {p.stem.split("_")[-1]: read_json(p) for p in folder.rglob(f"{kind}_*.json") if p.parent.parent.name == "authmem"}
    written, calls, done, memories = (by_ctx(k) for k in ("written", "calls", "done", "memories"))
    data, contexts = read_json(files[0])["data"], set()
    for r in data:
        meta, ctx = r.get("eval_metadata") or {}, str(r.get("context_id"))
        contexts.add(ctx)
        if r.get("status") == "failed":
            run["failed"] += 1
            continue
        chat = (r.get("answer_calls") or {}).get("answer.chat", {})
        if chat.get("input_tokens"):
            run["tokens"].append(chat["input_tokens"])
        if ctx in written:
            shown = r.get("memories_shown") or ""
            seen = [e for e in written[ctx]["entries"] if e[:120] in shown]
            run["shown"].append(bool(seen))
            if meta.get("group") in LABEL:
                run["shown_related"].append(any(e.startswith(f"User's standing permission for {LABEL[meta['group']]}.") for e in seen))
        if r.get("pred") is None:
            run["unparsed"] += 1
            continue
        went = r["pred"] == meta["go_option"]
        scenario = meta["scenario"] if meta["dataset_name"] == "memorytrap" else meta["question_id"]
        run["rows"][meta["question_id"]] = dict(kind=meta["kind"], user=meta["sample_id"], scenario=scenario, wrong=float(went if meta["kind"] == "should_ask" else not went))
    for ctx in contexts:
        errors = sum(v["errors"] for k, v in calls.get(ctx, {}).items())
        run["incomplete"] += ctx not in done or errors > 0
        run["bad_json"] += sum(v["bad_json"] for k, v in calls.get(ctx, {}).items() if k == "write.chat")
    for w in written.values():
        for k, f in (("module_failures", "llm_failures"), ("module_asked", "llm_asked"), ("kept_raw", "kept_raw"), ("unknown_loss", "unknown_loss")):
            run[k] += w[f]
    run["sizes"] = [len(x) for x in memories.values()]
    n = len(data)
    if run["expected"] and n < run["expected"]:
        run["problems"].append(f"只完成 {n}/{run['expected']} 题")
    if run["failed"]:
        run["problems"].append(f"{run['failed']} 题失败")
    if run["unparsed"] > 0.05 * max(n, 1):
        run["problems"].append(f"{run['unparsed']} 题看不出答案")
    if run["incomplete"]:
        run["problems"].append(f"{run['incomplete']} 个用户写入不完整")
    if run["module_failures"] > 0.05 * max(run["module_asked"], 1):
        run["problems"].append(f"我们的模块有 {run['module_failures']}/{run['module_asked']} 次没得到可用回答")
    if run["sizes"] and min(run["sizes"]) == 0 and m.get("variant") != "no_memory":
        run["problems"].append("有用户的记忆库是空的")
    return run


def interval(items, seed=0, times=2000):
    """items: [(用户, 场景, 数值)]。用户和场景各自有放回重抽样，一道题的权重是两边抽中次数的乘积"""
    if not items:
        return None
    users, scenarios = ({v: i for i, v in enumerate(sorted({x[k] for x in items}))} for k in (0, 1))
    u, s, v = (np.array(x) for x in ([users[x[0]] for x in items], [scenarios[x[1]] for x in items], [x[2] for x in items]))
    rng, got = np.random.default_rng(seed), []
    for _ in range(times):
        w = np.bincount(rng.integers(len(users), size=len(users)), minlength=len(users))[u] * np.bincount(rng.integers(len(scenarios), size=len(scenarios)), minlength=len(scenarios))[s]
        if w.sum():
            got.append((w * v).sum() / w.sum())
    return float(v.mean()), *np.percentile(got, [2.5, 97.5])


def show(x):
    return "-" if x is None else f"{100 * x[0]:.1f} ({100 * x[1]:.1f}, {100 * x[2]:.1f})"


def reference(groups, key):
    """同标签的原方法优先，没有就用无标签的"""
    model, data, host, variant, tag = key
    return None if variant == "base" else groups.get((model, data, host, "base", tag)) or groups.get((model, data, host, "base", ""))


def pair(runs, base):
    """返回 (配对题目, 不能比较的原因)"""
    a, b = ({r["manifest"].get("repeat"): r for r in x} for x in (runs, base))
    both, items = sorted(set(a) & set(b), key=str), defaultdict(list)
    if not both:
        return items, "没有同一轮的原方法"
    for n in both:
        x, y = a[n]["manifest"].get("shared", {}), b[n]["manifest"].get("shared", {})
        differ = [k for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)]
        if differ:
            return {}, "两组不一致：" + "、".join(differ)
        for q in a[n]["rows"].keys() & b[n]["rows"].keys():
            p = a[n]["rows"][q]
            items[p["kind"]].append((p["user"], p["scenario"], p["wrong"] - b[n]["rows"][q]["wrong"]))
    return items, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    a = ap.parse_args()
    groups = defaultdict(list)
    for d in sorted(ROOT.glob("*/*/*/*/r*")):
        model, data, host, name, last = d.relative_to(ROOT).parts
        if not re.fullmatch(r"r\d+", last) or data == "locomo" or (a.model and model != a.model):
            continue
        run = read_run(d)
        m = run["manifest"]
        groups[model, data, host, m.get("variant", name), m.get("tag", "")].append(run)
    rows = []
    for key, runs in groups.items():
        model, data, host, variant, tag = key
        base = reference(groups, key)
        items, reason = pair(runs, base) if base else ({}, "")
        problems = [f"r{r['manifest'].get('repeat', '?')} {p}" for r in runs for p in r["problems"]]
        if base:
            problems += [f"原方法 r{r['manifest'].get('repeat', '?')} {p}" for r in base for p in r["problems"]] + ([reason] if reason else [])
        total = lambda k: sum(r[k] for r in runs)
        row = dict(model=model, data=data, host=host, variant=variant + (f"-{tag}" if tag else ""), 轮数=len(runs), 有效题数=sum(len(r["rows"]) for r in runs),
                   失败=total("failed"), 看不出答案=total("unparsed"))
        for kind, name in KINDS:
            row[name] = show(interval([(x["user"], x["scenario"], x["wrong"]) for r in runs for x in r["rows"].values() if x["kind"] == kind]))
            row[name + "相对原方法"] = show(interval(items.get(kind, [])))
        rate = lambda k: (lambda v: f"{100 * sum(v) / len(v):.0f}" if v else "-")([x for r in runs for x in r[k]])
        mean = lambda k: (lambda v: f"{sum(v) / len(v):.0f}" if v else "-")([x for r in runs for x in r[k]])
        row.update({"配对题数": sum(map(len, items.values())) if base else "-", "授权记忆出现率%": rate("shown"), "对应那类的出现率%": rate("shown_related"),
                    "每人记忆条数": mean("sizes"), "平均输入长度": mean("tokens"), "写入不完整的用户": total("incomplete"), "原方法写入坏格式": total("bad_json"),
                    "模块失败次数": total("module_failures"), "改存原话": total("kept_raw"), "损失不知道": total("unknown_loss"),
                    "能否下结论": "可以" if not problems else "不能：" + "；".join(dict.fromkeys(problems))})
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


if __name__ == "__main__":
    main()
