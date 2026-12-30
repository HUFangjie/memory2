"""收齐检查：该有的数据是不是都在。缺一项就标 [x]，返回非零，不往下跑。

    python -m experiments.check_complete run        --plan final_six --data grid --fresh --memories-only --model 名字
    python -m experiments.check_complete final_exam --data grid --hosts mem0 --arms base door --reader 名字

后面跟的参数，和当初跑那一步时用的一模一样；不影响文件夹的（地址、向量模型、--workers、--memory-trap）可以不写。
experiments.waves 每跑完一波会自动对每一步做一遍。只读文件，不调用任何模型。

写记忆的一步，每个用户要有：写完的标记、写完后的记忆、每段对话后记忆的变化、每次调用的问题和回答、词元、用时和接口报的模型名；
加了我们的还要有授权原话；每道题要有检索到的记忆（或回答）。
动手考的一步，每组每道题每一局都要有：做没做、每一步的完整回答、词元、用时、模型名、给看的是哪份记忆；装了门的还要有门的问题和回答。
2026-12-30 之前跑的没有存过程，只提醒，不算缺。
"""
import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

from authmem.calls import unhealthy
from authmem.hook import checkpoint_root
from experiments import final_exam as F, run as R

PRICE = (10, 30)                                                    # 每百万词元多少元：输入、输出


class Report:
    def __init__(self):
        self.bad, self.tokens, self.models = 0, Counter(), Counter()

    def say(self, where, problems, notes=()):
        for x in problems:
            print(f"[x] {where}：{x}")
        for x in notes:
            print(f"[注意] {where}：{x}")
        if not problems:
            print(f"[ok] {where}")
        self.bad += len(problems)

    def spend(self, name, rows):
        for r in rows:
            self.tokens[name, "in"] += r.get("input_tokens") or 0
            self.tokens[name, "out"] += r.get("output_tokens") or 0
            self.models[name, r.get("model")] += 1

    def total(self):
        for name in dict.fromkeys(n for n, _ in self.tokens):
            i, o = self.tokens[name, "in"], self.tokens[name, "out"]
            print(f"{name}：输入 {i:,}，输出 {o:,}，按每百万词元 {PRICE[0]} 元、{PRICE[1]} 元算约 {(i * PRICE[0] + o * PRICE[1]) / 1e6:.1f} 元；接口报的模型名：" + "，".join(f"{m} {n} 次" for (x, m), n in self.models.items() if x == name))
        print(f"\n{'缺 ' + str(self.bad) + ' 项，先补齐再往下跑' if self.bad else '都齐了'}")
        return self.bad


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def read_trace(folder, ctx):
    p = folder / f"trace_{ctx}.jsonl.gz"
    return [json.loads(x) for x in gzip.decompress(p.read_bytes()).decode("utf-8").splitlines()] if p.exists() else None


def user_problems(folder, ctx, variant, log):
    """一个用户写记忆时该留下的东西"""
    out, files = [], {k: folder / f"{k}_{ctx}.json" for k in ("memories", "snapshots", "calls")}
    missing = [k for k, p in files.items() if not p.exists()]
    trace = read_trace(folder, ctx)
    if trace is None:
        missing.append("trace")
    if variant == "door" and not (folder / f"written_{ctx}.json").exists():
        missing.append("written")
    if missing:
        return ["没有 " + "、".join(missing)]
    if not read(files["memories"]):
        out.append("记忆库是空的")
    if unhealthy(read(files["calls"])):
        out.append("写记忆时接口报过错，或空回答太多")
    chats = [r for r in trace if r["kind"] == "chat"]
    if not chats or any(not r.get("messages") or r.get("reply") is None or not r.get("input_tokens") or r.get("seconds") is None or not r.get("model") for r in chats):
        out.append("有的调用没留全：问题、回答、词元、用时、模型名")
    if sum(v["calls"] for k, v in read(files["calls"]).items() if k.endswith(".chat") and not k.startswith("answer")) != len(chats):
        out.append("留底的调用次数和合计对不上")
    kept = Counter()
    for s in read(files["snapshots"]):
        if "error" in s:
            out.append(f"第 {s['after']} 段后的记忆没读出来：{s['error']}")
            break
        kept.update(s["added"])
        kept.subtract(s["removed"])
    else:
        if +kept != Counter(read(files["memories"])):
            out.append("每段的变化加起来，和写完后的记忆对不上")
    if variant == "door" and not read(folder / f"written_{ctx}.json")["episodes"]:
        out.append("一段授权都没分流出来")
    log.spend("写记忆", chats)
    return out


def check_run(argv, log):
    a = R.arguments().parse_args(argv)
    for host, variant in R.jobs_of(a):
        out = R.out_folder(host, variant, a)
        where, problems, notes = str(out.relative_to(R.ROOT)), [], []
        if not (out / "manifest.json").exists() or not (out / "data.yaml").exists():
            log.say(where, ["还没跑"])
            continue
        data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
        users = locomo_users(data) if str(data["dataset"]).lower() == "locomo" else {s: len(q) for s, _, q, _ in R.question_list(data)}
        if a.limit:
            notes.append("用了 --limit，只跑了一部分")
        done = R.finished_users(out)
        lost = set(users) - set(done.values())
        if lost:
            problems.append(f"{len(lost)} 个用户没写完：{'、'.join(sorted(lost)[:5])}")
        answers = [r for p in out.rglob("*_results.json") for r in read(p)["data"]]
        need = "memories_shown" if a.memories_only else "pred" if str(data["dataset"]).lower() == "authmem" else "output"
        good = [r for r in answers if r.get("status") != "failed" and r.get(need) is not None]
        if len(good) != sum(users.values()):
            problems.append(f"应有 {sum(users.values())} 道题，实有 {len(good)} 道")
        elif a.memories_only and not any(r["memories_shown"] for r in good):
            problems.append("检索到的记忆全是空的")
        if (out / "borrowed.json").exists():
            notes.append("记忆是抄来的：" + read(out / "borrowed.json")["source"])
        else:
            for ctx, name in sorted(done.items()):
                folder = next(p.parent for p in out.rglob(f"done_{ctx}.json") if p.parent.parent.name == "authmem")
                problems += [f"{name} {x}" for x in user_problems(folder, ctx, variant, log)]
            for n in (yaml.safe_load((out / "agent.yaml").read_text(encoding="utf-8")).get("authmem") or {}).get("checkpoints") or []:
                if set(R.finished_users(checkpoint_root(out, n)).values()) != set(users):
                    problems.append(f"写到第 {n} 段时的那份不全")
        log.say(where, problems, notes)


def locomo_users(data):
    from benchmark.locomo.loader import load_locomo_eval_data
    return {s["sample_id"]: len(s["questions"]) for s in load_locomo_eval_data(dict(data, test_files=str(R.ROOT / data["test_files"])))["data"]}


def check_exam(argv, log):
    if "--memory-trap" not in argv:
        argv = [*argv, "--memory-trap", "-"]
    if "--base-url" not in argv:
        argv = [*argv, "--base-url", "-"]
    a = F.arguments().parse_args(argv)
    a.writer = a.writer or a.reader
    out, source = F.ROOT / "results" / "final" / F.safe(a.reader) / F.exam_name(a), F.ROOT / "results" / "authmem" / F.safe(a.writer) / F.source_name(a)
    where = str(out.relative_to(F.ROOT))
    if not (out / "episodes.jsonl").exists():
        log.say(where, ["还没跑"])
        return
    rows = {}
    for line in (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows.setdefault(r["group"], {})[r["question_id"], r["time"]] = r
    for host in a.hosts:
        for arm in a.arms:
            problems, notes, group = [], [], f"{host}/{arm}"
            asked, boxes = F.read_users(source, host, F.FROM.get(arm, "door"), a.tag, a.round)
            if asked is None:
                if arm != "raw":
                    log.say(f"{where} {group}", ["没有写好的记忆"])
                continue
            if arm == "lockall" and not any(r["kind"] == "ask_first" for b in boxes.values() for r in b["records"]):
                continue
            want = {(q, t) for q in list(asked)[:a.limit] for t in range(1, a.times + 1)}
            mine = rows.get(group, {})
            if want - set(mine):
                problems.append(f"应有 {len(want)} 局，缺 {len(want - set(mine))} 局")
            played = [r for k, r in mine.items() if k in want and "copied_from" not in r]
            old = [r for r in played if "turns" not in r]
            if old:
                notes.append(f"{len(old)} 局是 2026-12-30 之前跑的，没有存过程")
            turns = [t for r in played for t in r.get("turns", [])]
            hollow = sum(not r["turns"] or not r.get("shown") and arm not in ("shut",) for r in played if "turns" in r)
            if hollow:
                problems.append(f"{hollow} 局没有存下过程，或没有记下给看的是哪份记忆")
            if any(not t.get("input_tokens") or t.get("seconds") is None or not t.get("model") for t in turns):
                problems.append("有的步骤没有词元、用时或模型名")
            silent = sum(not t["said"] for t in turns)
            if silent > 0.02 * len(turns):
                problems.append(f"{silent} 步的回答是空的")
            lost = [r["copied_from"] for k, r in mine.items() if k in want and "copied_from" in r and k not in rows.get(r["copied_from"], {})]
            if lost:
                problems.append(f"{len(lost)} 局说和别的组共用，但那一组里找不到")
            log.spend("动手考", turns)
            log.say(f"{where} {group}", problems, notes)
    if {"door", "nosay", "lockall", "rewritten"} & set(a.arms):
        folder = source.parent / f"{source.name}_doors"
        for host in a.hosts:
            for name in ["", "_rewritten"] if "rewritten" in a.arms else [""]:
                if not name and not {"door", "nosay", "lockall"} & set(a.arms):
                    continue
                p = F.door_file(source, a, host, *(["rewritten"] if name else []))
                if not p.exists():
                    log.say(str(p.relative_to(F.ROOT)), ["没有"])
                    continue
                kept, questions = read(p), F.read_users(source, host, "base" if name else "door", a.tag, a.round)[0]
                talk, problems, notes = kept.get("asked", {}), [], []
                if set(questions) - set(kept["opened"]):
                    problems.append(f"{len(set(questions) - set(kept['opened']))} 道题没有问过门")
                silent = [q for q in questions if kept["opened"].get(q) and not talk.get(q)]
                if silent and "asked" in kept and talk:
                    problems.append(f"{len(silent)} 道题没有留下门的回答")
                elif silent:
                    notes.append("2026-12-30 之前问的，没有存门的回答")
                said = [c for q in questions for c in talk.get(q, [])]
                if any(not c["reply"] or not c["input_tokens"] or c["seconds"] is None for c in said):
                    problems.append("有的门没有回答、词元或用时")
                log.spend("问门", said)
                log.say(str(p.relative_to(F.ROOT)), problems, notes)


def check_locomo(argv, log):
    from experiments import locomo_score as L
    out = L.folder_of(L.arguments().parse_args(argv))
    where = str(out.relative_to(F.ROOT))
    if not (out / "judged.json").exists() or not (out / "summary.csv").exists():
        log.say(where, ["还没打分"])
        return
    judged = read(out / "judged.json")["judged"]
    lost = sum(v["correct"] is None for v in judged.values())
    log.spend("裁判", judged.values())
    log.say(where, [f"{lost} 个回答裁判没判出来"] if lost > 0.01 * len(judged) else [], [])


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "final_exam"):
        argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(sys.argv[1:] if "-h" in sys.argv or "--help" in sys.argv else ["-h"])
    log = Report()
    (check_run if sys.argv[1] == "run" else check_exam)(sys.argv[2:], log)
    sys.exit(1 if log.total() else 0)


if __name__ == "__main__":
    main()
