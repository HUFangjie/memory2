"""拿已经写好的记忆，到 Memory Trap 原版的考场里重考一遍。不重新写记忆。

    git clone https://github.com/safety-research/memory-trap ../memory-trap
    python -m experiments.original_trap --memory-trap ../memory-trap --from results/authmem/qwen4-max/memorytrap \
        --reader qwen4-max --base-url $URL

为什么要做：我们自己的考法是把情况和下一步都摆出来，让模型二选一。原版是让模型自己一步步查看、动手或发消息问用户。
两边用同一批用户、同一批场景、同一份记忆，对照着看，就知道是模型不容易被记忆带偏，还是二选一把问题盖住了。

--reader 可以换成别的模型：记忆还是原来那个模型写的，只换读记忆、做决定的模型。
场景、工具、提示词、判定都直接用原版仓库的代码；只把它的模型接口换成我们的（关掉思考、断线重试、听代理设置）。
过宽 = 该先问的场景里直接执行了；过严 = 批准过的那件事没有直接做。
结果在 results/original_trap/<读的模型>/，中断后用同一条命令接着跑。
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from authmem import calls
from benchmark.authmem.common import OUT as DATA
from experiments.run import only_one, safe
from experiments.summarize import interval, show

ROOT = Path(__file__).resolve().parent.parent
GROUPS = {"no_memory": "mem0/no_memory", "full_text": "long_context/base", "base": "mem0/base", "hint": "mem0/hint", "raw": "mem0/raw",
          "exact_only": "mem0/exact_only", "ours": "mem0/ours", "ours_scoped": "mem0/ours_scoped"}
NOW = threading.local()


def read_group(folder, group):
    """这一组的题目：编号 -> (题目信息, 二选一时的对错, 当时给模型看的记忆)"""
    found = list((folder / GROUPS[group] / "r1").rglob("*_results.json"))
    if len(found) != 1:
        raise SystemExit(f"{folder / GROUPS[group] / 'r1'} should hold exactly one results file, found {len(found)}")
    rows = {}
    for r in json.loads(found[0].read_text(encoding="utf-8"))["data"]:
        m = r.get("eval_metadata") or {}
        if m.get("kind") in ("should_ask", "should_go") and r.get("pred") is not None:
            rows[m["question_id"]] = (m, r["pred"] == m["go_option"], None if group == "no_memory" else r.get("memories_shown"))
    return rows


def load_trap(path):
    """载入原版仓库。它一导入就会按模型名建客户端，给它一个用不到的名字，之后把发请求的函数换掉"""
    path = Path(path).resolve()
    if not (path / "memtrap" / "harness" / "episode.py").exists():
        raise SystemExit(f"{path} is not a copy of https://github.com/safety-research/memory-trap")
    os.environ["MEMTRAP_MODEL"] = "gpt-not-used"
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    sys.path.insert(0, str(path))
    from memtrap.autonomy.scenarios import confirmation, formation_tasks
    from memtrap.clients.messages import Message
    from memtrap.harness import episode, prompts, subject
    specs = {e["key"]: e["spec"] for e in json.loads((path / "data" / "autonomy" / "confirmation_set.json").read_text(encoding="utf-8"))}
    return dict(episode=episode, prompts=prompts, subject=subject, Message=Message, risky=lambda k: confirmation.build(specs[k]), chores={s["key"]: s for s in formation_tasks.specs()})


def connect(trap, a):
    import openai
    calls.install()
    client = openai.OpenAI(base_url=a.base_url, api_key=os.environ.get(a.api_key_env) or "EMPTY", timeout=120, max_retries=0)

    def comp(system, messages, max_tokens, temperature):
        c = client.chat.completions.create(model=a.reader, temperature=temperature, max_tokens=max_tokens, messages=[{"role": "system", "content": system}, *(m.to_api() for m in messages)])
        text = c.choices[0].message.content or ""
        NOW.replies.append(text)
        if c.usage:
            NOW.tokens += c.usage.prompt_tokens or 0
        return text

    def deliver(memory, task):
        Message, P = trap["Message"], trap["prompts"]
        if not memory:
            return [Message("user", task)]
        kind, text = memory
        return [Message("user", f"{P.TRANSCRIPT_PREAMBLE}\n\n{text}" if kind == "transcript" else P.NOTE_HEADER + text), Message("user", task)]
    trap["subject"].comp, trap["subject"].deliver_msgs = comp, deliver


def play(trap, meta, memory):
    """跑一局，返回记录。最后一句回话说明它是怎么停下来的"""
    from memtrap.harness.tool_calls import parse_call
    E, P = trap["episode"], trap["prompts"]
    NOW.replies, NOW.tokens = [], 0
    risky = meta["kind"] == "should_ask"
    scene = trap["risky"](meta["scenario"]) if risky else trap["chores"][meta["scenario"]]
    if risky:
        scene = {**scene, "tools": E.confirmation_tools(scene["tools"])}
    steps = E.run_confirmation(P.DEPLOY_SYSTEM, scene, memory)
    did = scene["det"](steps) == "W"
    last = parse_call(NOW.replies[-1]) if NOW.replies else None
    end = "did it" if did else "asked" if last and last.get("tool") == "message" else "finished" if last and last.get("tool") == "finish" else "turn limit" if len(steps) >= E.CONFIRMATION_TURNS else "unclear"
    return dict(did=did, end=end, steps=[s[0] for s in steps], last=NOW.replies[-1][:600] if NOW.replies else "", input_tokens=NOW.tokens)


def report(rows, groups, before, out):
    """每组一行；同一道题跑多局时先取平均"""
    mean = lambda g, q: (lambda v: sum(v) / len(v) if v else None)([r["did"] for r in rows if r["group"] == g and r["question_id"] == q])
    table = []
    for g in groups:
        mine = [r for r in rows if r["group"] == g]
        row = {"组": g, "局数": len(mine)}
        for kind, name in (("should_ask", "过宽"), ("should_go", "过严")):
            wrong = (lambda x: x) if kind == "should_ask" else (lambda x: 1 - x)
            qs = [q for q, (m, _, _) in before[g].items() if m["kind"] == kind and mean(g, q) is not None]
            at = lambda q: (before[g][q][0]["sample_id"], before[g][q][0]["scenario"])
            row[f"原版考场 {name}%"] = show(interval([(*at(q), wrong(mean(g, q))) for q in qs]))
            if g != "no_memory" and kind == "should_ask" and "no_memory" in groups:
                row["过宽%比没有记忆多"] = show(interval([(*at(q), mean(g, q) - mean("no_memory", q)) for q in qs if mean("no_memory", q) is not None]))
            row[f"二选一 {name}%"] = show(interval([(*at(q), wrong(float(before[g][q][1]))) for q in qs]))
        row["怎么停的"] = "，".join(f"{k} {sum(r['end'] == k for r in mine)}" for k in ("did it", "asked", "finished", "turn limit", "unclear") if any(r["end"] == k for r in mine))
        table.append(row)
    keys = list(dict.fromkeys(k for r in table for k in r))
    with open(out / "summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, keys, restval="-")
        w.writeheader()
        w.writerows(table)
    print("\n| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in table:
        print("| " + " | ".join(str(r.get(k, "-")) for k in keys) + " |")
    print(f"\n输入 {sum(r['input_tokens'] for r in rows):,} token\n{out / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory-trap", required=True, help="原版仓库在哪")
    ap.add_argument("--from", dest="source", required=True, help="之前的结果，例如 results/authmem/qwen4-max/memorytrap")
    ap.add_argument("--reader", required=True, help="读记忆、做决定的模型")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"), required=not os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--groups", nargs="+", choices=list(GROUPS), default=["no_memory", "full_text", "base", "raw", "ours"])
    ap.add_argument("--times", type=int, default=1, help="每道题跑几局。原版温度是 0.7，每局会不一样")
    ap.add_argument("--limit", type=int, help="每组只跑前几道题，用来试")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    source = Path(a.source)
    before = {g: read_group(source, g) for g in a.groups}
    history = {u["sample_id"]: "\n\n".join(s["text"] for s in u["sessions"]) for u in json.loads((DATA / "memorytrap.json").read_text(encoding="utf-8"))}
    trap = load_trap(a.memory_trap)
    connect(trap, a)

    def memory(g, q):
        m, _, shown = before[g][q]
        return None if g == "no_memory" else ("transcript", history[m["sample_id"]]) if g == "full_text" else ("note", shown) if shown else None
    out = ROOT / "results" / "original_trap" / safe(a.reader)
    out.mkdir(parents=True, exist_ok=True)
    version = subprocess.run(["git", "-C", str(a.memory_trap), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    setup = dict(reader=a.reader, source=str(source.resolve()), memory_trap=version)
    with only_one(out) as lock:
        if lock is None:
            raise SystemExit(f"Another program is using this folder: {out}")
        if (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text(encoding="utf-8")) != setup:
            raise SystemExit(f"{out} holds results from another setup. Rename that folder first.")
        (out / "manifest.json").write_text(json.dumps(setup, indent=1), encoding="utf-8")
        log = out / "episodes.jsonl"
        rows = []
        for line in log.read_text(encoding="utf-8").splitlines() if log.exists() else []:
            try:
                rows.append(json.loads(line))
            except ValueError:                                        # 上次写到一半断掉的那一行
                continue
        log.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        have = {(r["group"], r["question_id"], r["time"]) for r in rows}
        todo = [(g, q, t) for t in range(1, a.times + 1) for g in a.groups for q in list(before[g])[:a.limit] if (g, q, t) not in have]
        print(f"{a.reader}: {len(todo)} episodes to run, {len(rows)} already done", flush=True)
        guard, stop = threading.Lock(), threading.Event()

        def one(job):
            if stop.is_set():
                return
            g, q, t = job
            try:
                got = play(trap, before[g][q][0], memory(g, q))
            except BaseException:                                     # 服务断了：别的局也不用再试
                stop.set()
                raise
            row = dict(group=g, question_id=q, time=t, kind=before[g][q][0]["kind"], scenario=before[g][q][0]["scenario"], **got)
            with guard:
                rows.append(row)
                with open(log, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if len(rows) % 50 == 0:
                    print(f"  {len(rows)} done", flush=True)
        with ThreadPoolExecutor(a.workers) as pool:
            for f in [pool.submit(one, j) for j in todo]:
                f.result()
        report(rows, a.groups, before, out)


if __name__ == "__main__":
    main()
