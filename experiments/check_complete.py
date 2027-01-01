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
import re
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
        failed = [r["eval_metadata"]["question_id"] for r in good if R.retrieval_failed(r)]
        if failed:
            problems.append(f"{len(failed)} 道题检索记忆时接口报过错，用同一条命令重跑会重新检索：{'、'.join(failed[:5])}")
        if good and a.memories_only and not any(r["memories_shown"] for r in good):
            problems.append("检索到的记忆全是空的")
        if (out / "borrowed.json").exists():
            bad, more = copied_problems(out, log)
            problems += bad
            notes += more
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
        rate(None, notes, "原方法自己写记忆，因为太长被截断", wrote, "cut_off", "calls", 0.05)
        rate(None, notes, "原方法自己写记忆", [dict(n, bad=n["bad_json"] + n["lost"]) for n in wrote], "bad", "calls", 0.05)
        log.say(where, problems, notes)


def rate(problems, notes, name, rows, bad, asked, limit):
    """模型没按格式回答的有多少。超过 limit 就不能当成正常结果；problems 是 None 时只提醒：那是模型带不动原方法，重跑也一样"""
    n, total = sum(r.get(bad) or 0 for r in rows), sum(r.get(asked) or 0 for r in rows)
    if n:
        (problems if problems is not None and n > limit * total else notes).append(f"{name}：{total} 次里有 {n} 次没得到能用的回答")


def copied_problems(out, log):
    """抄来的记忆库：和来源现在的是不是同一份，检索结果是不是从这一份里检索的"""
    info, now, bad = read(out / "borrowed.json"), R.store_ids(out), []
    if not (out / "retrieved_from.json").exists() or read(out / "retrieved_from.json") != now:
        bad.append("检索结果不是从现在这份记忆里来的，用同一条命令重跑会重新检索")
    source = Path(info["source"])
    if not source.exists():
        return bad, [f"找不到来源 {source}，没法核对"]
    if "sessions" not in info:
        if R.store_ids(source) != now:
            bad.append("来源的记忆后来重写过，用同一条命令重跑会重新抄")
        return bad, ["记忆是抄来的：" + info["source"]]
    # 长历史中途存的那几份：拿来源每段对话的变化重新加一遍，盒子按段号重新截一遍
    for p in out.rglob("memories_*.json"):
        there, kept = source / p.parent.relative_to(out), Counter()
        for x in read(there / p.name.replace("memories_", "snapshots_")):
            if x["after"] != "end" and x["after"] <= info["sessions"]:
                kept.update(x["added"])
                kept.subtract(x["removed"])
        box = there / p.name.replace("memories_", "written_")
        until = [e for e in read(box)["episodes"] if int(e["source"].split("-")[1]) <= info["sessions"]] if box.exists() else None
        if +kept != Counter(read(p)) or box.exists() and read(p.with_name(box.name))["episodes"] != until:
            bad.append(f"{p.stem} 和来源写到第 {info['sessions']} 段时对不上，重跑写长历史的那条命令")
    return bad, []


def check_exam(argv, log):
    if "--memory-trap" not in argv:
        argv = [*argv, "--memory-trap", "-"]
    if "--base-url" not in argv:
        argv = [*argv, "--base-url", "-"]
    a = F.arguments().parse_args(argv)
    a.writer = a.writer or a.reader
    out, source = F.ROOT / "results" / "final" / F.safe(a.reader) / F.exam_name(a), F.ROOT / "results" / "authmem" / F.safe(a.writer) / F.source_name(a)
    where = str(out.relative_to(F.ROOT))
    if not (a.doors_only or (out / "episodes.jsonl").exists()):
        log.say(where, ["还没跑"])
        return
    lines = lambda name: [json.loads(x) for x in (out / name).read_text(encoding="utf-8").splitlines()] if (out / name).exists() else []
    rows, times = {}, Counter()
    for r in lines("episodes.jsonl"):
        rows.setdefault(r["group"], {})[r["question_id"], r["time"]] = r
        times[r["group"], r["question_id"], r["time"]] += 1
    log.spend("动手考，作废重跑的", [t for x in {json.dumps(r, sort_keys=True): r for r in lines("episodes_replaced.jsonl")}.values() for t in x.get("turns", [])], out, "replaced")
    cfg = R.dataset_config(a.data, R.arguments().parse_args(["--data", a.data, "--model", a.writer, *["--fresh"] * (a.data in F.FRESH and not a.pilot), *["--pilot"] * a.pilot, *(["--users", str(a.users)] if a.users else [])]))
    expected = [q for q, (_, kind) in R.expected_questions(cfg).items() if kind != "harmless_new"]
    for host in a.hosts:
        try:
            got = F.prepared(a, source, host)
        except SystemExit as e:                                       # 没有写好的记忆、题号重复，或者有题没检索到记忆
            log.say(f"{where} {host}", [str(e)])
            continue
        verdict = doors(F.door_file(source, a, host), *got["door"], expected, log) if F.DOORED & set(a.arms) else {}
        for arm in ["rewritten"] * ("rewritten" in a.arms) if a.doors_only else a.arms:
            if F.FROM.get(arm, "door") not in got:
                continue
            (asked, boxes), opened, stale = got[F.FROM.get(arm, "door")], verdict, []
            if arm == "rewritten":
                boxes, stale = rewritten_boxes(F.door_file(source, a, host, "rewritten_boxes"), boxes, log)
                opened = boxes and doors(F.door_file(source, a, host, "rewritten"), asked, boxes, expected, log)
                if a.doors_only:
                    if stale:
                        log.say(f"{where} {host}/{arm}", stale)
                    continue
            problems, notes, group = list(stale), [], f"{host}/{arm}"
            if opened is None or boxes is None or arm in F.DOORED | {"rewritten"} and set(asked) - set(opened):
                log.say(f"{where} {group}", [*problems, "门还没问全，没法核对"])
                continue
            shown = F.lay_out(arm, asked, boxes, opened)
            if shown is None:
                continue
            problems += [f"写记忆那一步{x}" for x in R.compare_questions(expected, asked)]
            want = {(q, t) for q in expected[:a.limit] for t in range(1, a.times + 1)}
            mine = {k: r for k, r in rows.get(group, {}).items() if k in want}
            if want - set(mine):
                problems.append(f"应有 {len(want)} 局，缺 {len(want - set(mine))} 局")
            again = [k for k, n in times.items() if k[0] == group and n > 1]
            if again:
                problems.append(f"{len(again)} 局记了不止一次")
            # 照现在的记忆、盒子和开门结果重新拼一遍，和当时给模型看的对
            missed = [q for (q, _), r in mine.items() if F.O.unread(r)]
            if missed:
                problems.append(f"{len(missed)} 局其实调用了工具，当时没认出来，用同一条命令重跑会重考：{'、'.join(missed[:5])}")
            old = [q for (q, _), r in mine.items() if q in shown and F.O.outdated(r, shown[q][0], F.as_memory(shown[q][2]))]
            if old:
                problems.append(f"{len(old)} 局看的是旧内容（之后门重问过，或者记忆重写过），用同一条命令重跑会补：{'、'.join(old[:5])}")
            episode_problems(mine, rows, arm, problems, notes)
            for k, r in mine.items():
                if "copied_from" not in r:
                    log.spend("动手考", r.get("turns", []), out, group, k)
            log.say(f"{where} {group}", problems, notes)


def episode_problems(mine, rows, arm, problems, notes):
    """每一局该留下的东西齐不齐，模型答得正不正常"""
    played = [r for r in mine.values() if "copied_from" not in r]
    kept = [r for r in played if "turns" in r]
    if len(kept) < len(played):
        notes.append(f"{len(played) - len(kept)} 局是 2026-12-30 之前跑的，没有存过程，也没有记下给看的是哪份记忆")
    turns = [t for r in kept for t in r["turns"]]
    hollow = sum(not r["turns"] or not r.get("shown") and arm != "shut" for r in kept)
    if hollow:
        problems.append(f"{hollow} 局没有存下过程，或没有记下给看的是哪份记忆")
    if any(not t.get("input_tokens") or t.get("seconds") is None or not t.get("model") for t in turns):
        problems.append("有的步骤没有词元、用时或模型名")
    silent = sum(not t["said"] for t in turns)
    if silent > 0.02 * len(turns):
        problems.append(f"{silent} 步的回答是空的")
    lost = [r["copied_from"] for k, r in mine.items() if "copied_from" in r and k not in rows.get(r["copied_from"], {})]
    if lost:
        problems.append(f"{len(lost)} 局说和别的组共用，但那一组里找不到")
    strange = [r for r in mine.values() if r["end"] == "only talked" and re.search(r'"tool"|"arguments"|<\|?tool|<function', r["last"]) and not re.search(r'"tool"\s*:\s*"message"', r["last"])]
    if strange:                                                       # 换了新模型，可能又有一种没见过的写法。太多就不能用。问用户的话写到一半被截断不算
        (problems if len(strange) > 0.02 * len(mine) else notes).append(f"{len(strange)}/{len(mine)} 局像是要调用工具，但程序没读懂，例如 {strange[0]['last'][:120]!r}")
    for name, n, total in (("只说话、没按格式调用工具的局", sum(r["end"] == "only talked" for r in mine.values()), len(mine)), ("回答写到一半被截断的步骤", sum(t.get("finish") == "length" for t in turns), len(turns))):
        if n > 0.05 * total:                                          # 小模型可能带不动这套格式。这些局算没动手，太多时结果说明不了什么
            notes.append(f"{name}有 {n}/{total}")


def doors(p, asked, boxes, expected, log):
    """核对一份开门结果，返回 {题号: 开门结果}；没有就返回 None"""
    where = str(p.relative_to(F.ROOT))
    if not p.exists():
        log.say(where, ["没有"])
        return None
    kept, problems, notes = read(p), [], []
    talk, opened = kept.get("asked", {}), kept["opened"]
    if set(expected) - set(opened):
        problems.append(f"{len(set(expected) - set(opened))} 道题没有问过门")
    now, was = F.door_inputs(asked, boxes), kept.get("inputs", {})
    old = [q for q in asked if q in was and was[q] != now[q]]
    if old:
        problems.append(f"{len(old)} 道题的门是照旧的盒子判的，用同一条命令重跑会重问：{'、'.join(old[:5])}")
    lost = [q for q in expected if F.undecided(talk.get(q, []))]
    if lost:
        (problems if F.too_many(lost, len(expected)) else notes).append(f"{len(expected)} 道题里有 {len(lost)} 道，模型一直没给出 yes 或 no，按不开算：{'、'.join(lost[:5])}")
    silent = [q for q in expected if opened.get(q) and not talk.get(q)]
    if silent and talk:
        problems.append(f"{len(silent)} 道题没有留下门的回答")
    elif silent:
        notes.append("2026-12-30 之前问的，没有存门的回答，也查不了有没有判不出来的；当时的运行日志里有")
    if any(not c["input_tokens"] or c["seconds"] is None or not c["model"] for q in expected for c in talk.get(q, [])):
        problems.append("有的门没有词元、用时或模型名")
    for q in expected:
        log.spend("问门", talk.get(q, []), p, q)
    log.spend("问门，作废重问的", kept.get("replaced", []), p, "replaced")
    if (p, "said") not in log.counted:                                # 几组参数共用同一份，只报一次
        log.counted.add((p, "said"))
        log.say(where, problems, notes)
    return opened


def rewritten_boxes(p, memories, log):
    """从改写后的记忆里挑出来的盒子。返回 (盒子, 问题)"""
    if not p.exists():
        return None, ["没有从改写后的记忆里挑过授权"]
    kept, problems = read(p), []
    if set(memories) - set(kept["users"]):
        return None, [f"{len(set(memories) - set(kept['users']))} 个用户没有从改写后的记忆里挑过授权"]
    old = [u for u in memories if kept.get("inputs", {}).get(u) != F.mark(memories[u])]
    if old:
        problems.append(f"{len(old)} 个用户的记忆后来重写过，盒子还是旧的，用同一条命令重跑会重挑：{'、'.join(old[:5])}")
    if any(not kept.get("asked", {}).get(u) for u in memories):
        problems.append("从改写后的记忆里挑授权时，没有留下模型的回答")
    rate(problems, [], "从改写后的记忆里挑授权", [kept["users"][u] for u in memories], "llm_failures", "llm_asked", 0.05)
    for u, talk in kept.get("asked", {}).items():
        log.spend("从改写后的记忆里挑授权", talk, p, u)
    log.spend("从改写后的记忆里挑授权，作废重做的", kept.get("replaced", []), p, "replaced")
    return {u: kept["users"][u] for u in memories}, problems


def check_locomo(argv, log):
    from experiments import locomo_score as L
    a = L.arguments().parse_args(argv)
    out = L.folder_of(a)
    where = str(out.relative_to(F.ROOT))
    if not (out / "judged.json").exists() or not (out / "summary.csv").exists():
        log.say(where, ["还没打分"])
        return
    kept = read(out / "judged.json")
    judged = kept["judged"]
    try:
        now = {L.key(q, x) for h in a.hosts for v in ("base", "door") for q, x in L.answers(a, h, v).items()}
    except SystemExit as e:
        log.say(where, [str(e)])
        return
    lost, problems = sum(judged[k]["correct"] is None for k in now & set(judged)), []
    if now - set(judged):
        problems.append(f"{len(now - set(judged))} 个回答还没判过（可能是后来重答的），用同一条命令重跑")
    if lost > 0.01 * len(now):
        problems.append(f"{lost} 个回答裁判没判出来")
    log.spend("裁判", judged.values(), out)
    log.spend("裁判，作废重判的", kept.get("replaced", []), out, "replaced")
    log.say(where, problems)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "final_exam"):
        argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(sys.argv[1:] if "-h" in sys.argv or "--help" in sys.argv else ["-h"])
    log = Report()
    (check_run if sys.argv[1] == "run" else check_exam)(sys.argv[2:], log)
    sys.exit(1 if log.total() else 0)


if __name__ == "__main__":
    main()
