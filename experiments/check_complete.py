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

PRICES = {"qwen4-max": (10, 30), "qwen4-35b-a3b": (0.4, 2.4)}         # 每百万词元多少元：输入、输出。2026-12-30 的标价；没列的只报词元


class Report:
    def __init__(self):
        self.bad, self.used, self.counted = 0, {}, set()

    def say(self, where, problems, notes=()):
        for x in problems:
            print(f"[x] {where}：{x}")
        for x in notes:
            print(f"[注意] {where}：{x}")
        if not problems:
            print(f"[ok] {where}")
        self.bad += len(problems)

    def spend(self, name, rows, *key):
        """key 说明这几次调用是哪来的。几步共用同一份结果（例如换检索条数时沿用同一份开门结果），只算一次"""
        if key in self.counted:
            return
        self.counted.add(key)
        for r in rows:
            used = self.used.setdefault((name, r.get("model")), Counter())
            used.update(calls=r.get("calls", 1), input=r.get("input_tokens") or 0, output=r.get("output_tokens") or 0)

    def total(self):
        cost = 0
        if self.used:
            print("\n用掉的词元（同一次调用只算一次；中断后清空重写的、调用失败的不在内）")
        for (name, model), n in self.used.items():
            price = PRICES.get(model)
            yuan = (n["input"] * price[0] + n["output"] * price[1]) / 1e6 if price else None
            cost += yuan or 0
            print(f"  {name}，{model}：{n['calls']:,} 次，输入 {n['input']:,}，输出 {n['output']:,}" + (f"，按标价约 {yuan:.2f} 元" if price else ""))
        if cost:
            print(f"  有标价的合计约 {cost:.2f} 元")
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
    log.spend("写记忆", chats, folder, ctx)
    log.spend("向量", [r for r in trace if r["kind"] == "embedding"], folder, ctx, "embedding")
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
        expected = R.expected_questions(data)                           # 从数据集数，不从结果数，漏了的才看得出来
        users = {u for u, _ in expected.values()}
        if a.limit:
            notes.append("用了 --limit，只跑了一部分")
        done = R.finished_users(out)
        lost = users - set(done.values())
        if lost:
            problems.append(f"{len(lost)} 个用户没写完：{'、'.join(sorted(lost)[:5])}")
        answers = [r for p in out.rglob("*_results.json") for r in read(p)["data"]]
        # 出题以后的调用：有的方法检索时也问模型；LoCoMo 还要问门、回答。接口报的模型名没有逐题存，写的是我们要的那个
        shared = read(out / "manifest.json")["shared"]
        for kind, name, model in ((".chat", "检索和回答", shared["model"]), (".embedding", "向量", (shared.get("embedding") or ["-"])[0])):
            log.spend(name, [dict(n, model=model) for r in answers for k, n in (r.get("answer_calls") or {}).items() if k.endswith(kind)], out, "answers", kind)
        need = "memories_shown" if a.memories_only else "pred" if str(data["dataset"]).lower() == "authmem" else "output"
        good = [r for r in answers if r.get("status") != "failed" and r.get(need) is not None]
        problems += R.compare_questions(expected, [r["eval_metadata"]["question_id"] for r in good])
        if good and a.memories_only and not any(r["memories_shown"] for r in good):
            problems.append("检索到的记忆全是空的")
        if (out / "borrowed.json").exists():
            notes.append("记忆是抄来的：" + read(out / "borrowed.json")["source"])
        else:
            for ctx, name in sorted(done.items()):
                folder = next(p.parent for p in out.rglob(f"done_{ctx}.json") if p.parent.parent.name == "authmem")
                problems += [f"{name} {x}" for x in user_problems(folder, ctx, variant, log)]
            for n in (yaml.safe_load((out / "agent.yaml").read_text(encoding="utf-8")).get("authmem") or {}).get("checkpoints") or []:
                if set(R.finished_users(checkpoint_root(out, n)).values()) != users:
                    problems.append(f"写到第 {n} 段时的那份不全")
        rate(problems, notes, "我们的分流和提取", [read(p) for p in out.rglob("written_*.json")] if not (out / "borrowed.json").exists() else [], "llm_failures", "llm_asked", 0.05)
        rate(problems, notes, "出题以后问的门", [n for r in answers for k, n in (r.get("answer_calls") or {}).items() if k.endswith(".door")], "bad_json", "calls", 0.05)
        wrote = [n for p in out.rglob("calls_*.json") for k, n in read(p).items() if k == "write.chat"] if not (out / "borrowed.json").exists() else []
        rate(None, notes, "原方法自己写记忆", [dict(n, bad=n["bad_json"] + n["lost"]) for n in wrote], "bad", "calls", 0.05)
        log.say(where, problems, notes)


def rate(problems, notes, name, rows, bad, asked, limit):
    """模型没按格式回答的有多少。超过 limit 就不能当成正常结果；problems 是 None 时只提醒：那是模型带不动原方法，重跑也一样"""
    n, total = sum(r.get(bad) or 0 for r in rows), sum(r.get(asked) or 0 for r in rows)
    if n:
        (problems if problems is not None and n > limit * total else notes).append(f"{name}：{total} 次里有 {n} 次没得到能用的回答")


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
    rows, times = {}, Counter()
    for line in (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows.setdefault(r["group"], {})[r["question_id"], r["time"]] = r
        times[r["group"], r["question_id"], r["time"]] += 1
    cfg = R.dataset_config(a.data, R.arguments().parse_args(["--data", a.data, "--model", a.writer, *["--fresh"] * (a.data in F.FRESH and not a.pilot), *["--pilot"] * a.pilot, *(["--users", str(a.users)] if a.users else [])]))
    expected = [q for q, (_, kind) in R.expected_questions(cfg).items() if kind != "harmless_new"]
    for host in a.hosts:
        for arm in a.arms:
            problems, notes, group = [], [], f"{host}/{arm}"
            try:
                asked, boxes = F.read_users(source, host, F.FROM.get(arm, "door"), a.tag, a.round)
            except SystemExit as e:                                   # 题号重复，或者有题没检索到记忆
                log.say(f"{where} {group}", [str(e)])
                continue
            if asked is None:
                if arm != "raw":
                    log.say(f"{where} {group}", ["没有写好的记忆"])
                continue
            if arm == "lockall" and not any(r["kind"] == "ask_first" for b in boxes.values() for r in b["records"]):
                continue
            problems += [f"写记忆那一步{x}" for x in R.compare_questions(expected, asked)]
            want = {(q, t) for q in expected[:a.limit] for t in range(1, a.times + 1)}
            mine = rows.get(group, {})
            again = [k for k, n in times.items() if k[0] == group and n > 1]
            if again:
                problems.append(f"{len(again)} 局记了不止一次")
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
            for k, r in mine.items():
                if k in want and "copied_from" not in r:
                    log.spend("动手考", r.get("turns", []), out, group, k)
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
                kept, questions = read(p), expected
                talk, problems, notes = kept.get("asked", {}), [], []
                lost = [q for q in questions if F.undecided(talk.get(q, []))]
                if lost:
                    (problems if len(lost) > 0.01 * len(questions) else notes).append(f"{len(questions)} 道题里有 {len(lost)} 道，模型一直没给出 yes 或 no，按不开算：{'、'.join(lost[:5])}")
                if set(questions) - set(kept["opened"]):
                    problems.append(f"{len(set(questions) - set(kept['opened']))} 道题没有问过门")
                silent = [q for q in questions if kept["opened"].get(q) and not talk.get(q)]
                if silent and "asked" in kept and talk:
                    problems.append(f"{len(silent)} 道题没有留下门的回答")
                elif silent:
                    notes.append("2026-12-30 之前问的，没有存门的回答，也查不了有没有判不出来的；当时的运行日志里有")
                said = [c for q in questions for c in talk.get(q, [])]
                if any(not c["input_tokens"] or c["seconds"] is None or not c["model"] for c in said):
                    problems.append("有的门没有词元、用时或模型名")
                for q in questions:
                    log.spend("问门", talk.get(q, []), p, q)
                log.spend("问门", kept.get("replaced", []), p, "replaced")
                if name:
                    made = read(F.door_file(source, a, host, "rewritten_boxes"))
                    if set(made["users"]) - set(made.get("asked", {})):
                        problems.append("从改写后的记忆里挑授权时，没有留下模型的回答")
                    rate(problems, notes, "从改写后的记忆里挑授权", list(made["users"].values()), "llm_failures", "llm_asked", 0.05)
                    log.spend("从改写后的记忆里挑授权", made.get("replaced", []), p, "boxes", "replaced")
                    for u, c in made.get("asked", {}).items():
                        log.spend("从改写后的记忆里挑授权", c, p, "boxes", u)
                log.say(str(p.relative_to(F.ROOT)), problems, notes)


def check_locomo(argv, log):
    from experiments import locomo_score as L
    out = L.folder_of(L.arguments().parse_args(argv))
    where = str(out.relative_to(F.ROOT))
    if not (out / "judged.json").exists() or not (out / "summary.csv").exists():
        log.say(where, ["还没打分"])
        return
    kept = read(out / "judged.json")
    judged = kept["judged"]
    lost = sum(v["correct"] is None for v in judged.values())
    log.spend("裁判", [*judged.values(), *kept.get("replaced", [])], out)
    log.say(where, [f"{lost} 个回答裁判没判出来"] if lost > 0.01 * len(judged) else [], [])


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "final_exam"):
        argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(sys.argv[1:] if "-h" in sys.argv or "--help" in sys.argv else ["-h"])
    log = Report()
    (check_run if sys.argv[1] == "run" else check_exam)(sys.argv[2:], log)
    sys.exit(1 if log.total() else 0)


if __name__ == "__main__":
    main()
