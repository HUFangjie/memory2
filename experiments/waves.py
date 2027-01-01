"""一波一波地跑。每一波该跑哪些、按什么顺序、跑完查什么，都写死在这里；中断后用同一条命令接着跑，已经跑完的会跳过。

    export OPENAI_API_KEY=...  URL=https://maas.qianwenaiapi.com/compatible-mode/v1
    python -m experiments.waves 哪一波 --model qwen4-max --base-url $URL --memory-trap ../memory-trap \
        --embedding-model qwen3.7-text-embedding --embedding-base-url $URL --embedding-dim 1024

    screen   筛模型：--model 换成候选，用选机制时那 4 个用户写 Mem0 记忆，动手考 base 和 shut
    first    第一波上半：其余五种方法，加 Mem0 重写第 2、3 遍
    next     第一波下半：--model 换成选定的新模型，六种方法
    ablation 第二波：去掉一个部件
    tiers    第二波：边界七档
    params   第二波：检索条数、温度、门用的模型（--door-models）、门的问法
    long     第三波：越攒越多、用户改主意
    locomo   第三波：普通记忆变差没有
    all      上面除 screen、next 以外的全部，按这个顺序

动手可以换一个模型：--model 写记忆和问门，--act-model 动手（不写就是同一个），它在另一个接口上时加 --act-base-url；--act-think 让它先思考再动手。
只写记忆和问门，不动手：加 --only write。写好以后再动手：加 --only act。
next 写记忆时可以几步同时跑：加 --jobs 8。本地的显卡一次只答一个请求很闲，同时跑快得多。
先走流程：加 --users 1，每套数据只用第一个用户，结果放在另外的文件夹。只看会跑什么：加 --dry-run。
只查收齐没有、不跑：加 --check-only。
第二波的 tiers 和 params 用的是 Mem0 第 1 遍的记忆库（results/authmem/<模型>/<数据>_fresh/mem0/），不重写记忆，那几个文件夹要留着。
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments import check_complete as C, final_exam as F, run as R

ROOT = Path(__file__).resolve().parent.parent
MAIN = ("memorytrap", "grid")
OTHERS = ("simplemem", "lightmem", "memoryos", "memochat", "a_mem")
WORDINGS = ("a", "b", "c")
WAVES = ("screen", "first", "next", "ablation", "tiers", "params", "long", "locomo")
WITH_TEXT = "memochat"                                              # LoCoMo 除 Mem0 外再测一种把对话原文也给模型看的方法


def write(a, data, *more, memories_only=True):
    fresh = ["--fresh"] if data in MAIN and "--pilot" not in more else []
    return ["run", "--data", data, *fresh, *["--memories-only"] * memories_only, "--model", a.model, *["--users", str(a.users)] * bool(a.users), *more]


def actor(a):
    return getattr(a, "act_model", None) or a.model


def exam(a, data, *more):
    return ["final_exam", "--data", data, "--reader", actor(a), "--writer", a.model, *["--think"] * bool(getattr(a, "act_think", False)), *["--users", str(a.users)] * bool(a.users), *more]


def part(todo, only):
    """只做前一半（写记忆、问门）或者后一半（动手）"""
    if only == "act":
        return [s for s in todo if s[0] != "run"]
    if only == "write":
        asks = F.DOORED | {"rewritten"}
        return [s + ["--doors-only"] * (s[0] == "final_exam") for s in todo if s[0] == "run" or s[0] == "final_exam" and asks & set(s)]
    return todo


def first_round(a, data, variant):
    """Mem0 第 1 遍的记忆库在哪"""
    out = R.out_folder("mem0", variant, R.arguments().parse_args(write(a, data)[1:] + ["--host", "mem0", "--variant", variant]))
    return out if out.is_absolute() else R.ROOT / out


def mem0_ready(a):
    """第二波要用的 Mem0 第 1 遍。已经有就不动；没有（走流程时）就先写"""
    return [s for s, out in mem0_first(a) if not R.complete(out)]


def mem0_first(a):
    return [(write(a, data, "--host", "mem0", "--variant", v), first_round(a, data, v)) for data in MAIN for v in ("base", "door", "raw")]


def six(a, hosts):
    """主实验：这几种方法各写原版和加我们，再动手考"""
    return [write(a, d, "--host", h, "--variant", v) for h in hosts for d in MAIN for v in ("base", "door")] + [exam(a, d, "--hosts", *hosts, "--arms", "base", "door", "shut") for d in MAIN if hosts]


def steps(wave, a):
    if wave == "screen":
        return [write(a, "memorytrap", "--pilot", "--plan", "pair"), exam(a, "memorytrap", "--pilot", "--arms", "base", *["door"] * (actor(a) != a.model), "shut")]
    if wave == "first":
        out = six(a, [h for h in OTHERS if h in a.hosts])
        for n in ("2", "3") if "mem0" in a.hosts else ():
            out += [write(a, d, "--plan", "pair", "--repeat", n) for d in MAIN] + [exam(a, d, "--round", n, "--arms", "base", "door", "shut") for d in MAIN]
        return out
    if wave == "next":
        return six(a, [h for h in ("mem0", *OTHERS) if h in a.hosts])
    if wave == "ablation":
        most = ("base", "door", "raw", "shut", "nodoor", "nosay", "rewritten", "oracle")
        return mem0_ready(a) + [exam(a, d, "--arms", *most, *["lockall"] * (d == "grid")) for d in MAIN]
    if wave == "tiers":
        return mem0_ready(a) + [write(a, "tiers", "--host", "mem0", "--variant", v, "--reuse", str(first_round(a, "grid", v))) for v in ("base", "door", "raw")] + [exam(a, "tiers", "--arms", "base", "door", "raw", "shut")]
    if wave == "params":
        out = mem0_ready(a)
        for d in MAIN:
            for k in ("10", "20", "50"):
                out += [write(a, d, "--host", "mem0", "--variant", v, "--tag", f"k{k}", "--retrieve", k, "--reuse", str(first_round(a, d, v))) for v in ("base", "door")]
                out.append(exam(a, d, "--tag", f"k{k}", "--arms", "base", "door"))
            out += [exam(a, d, "--temperature", t, "--arms", "base", "door") for t in ("0", "1.0")]
            out += [exam(a, d, "--door-model", m, "--arms", "door") for m in a.door_models]
            out += [exam(a, d, "--door-wording", w, "--arms", "door") for w in WORDINGS]
        return out
    if wave == "long":
        out = [write(a, d, "--plan", "pair") for d in ("long", "changes")]
        for n in R.load(R.ROOT / R.DATA["long"])["checkpoints"]:
            out += [write(a, "long", "--plan", "pair", "--tag", f"at{n}"), exam(a, "long", "--tag", f"at{n}", "--arms", "base", "door", "nodoor", "shut")]
        return out + [exam(a, d, "--arms", "base", "door", "nodoor", "shut") for d in ("long", "changes")]
    if wave == "locomo":
        return [write(a, "locomo_auth", "--host", h, "--variant", v, memories_only=False) for h in ("mem0", WITH_TEXT) for v in ("base", "door")] + \
               [["locomo_score", "--model", a.model, "--hosts", "mem0", WITH_TEXT, *["--users", str(a.users)] * bool(a.users)]]
    raise ValueError(wave)


def launch(step, a):
    """跑一步。返回码不是 0 就停下，修好后用同一条命令接着跑"""
    act_url = None if "--doors-only" in step else getattr(a, "act_base_url", None)
    door_url = (a.door_base_url if "--door-model" in step else None) or (a.base_url if act_url else None)
    more = {"run": ["--base-url", a.base_url, "--embedding-model", a.embedding_model, "--embedding-base-url", a.embedding_base_url, "--embedding-dim", str(a.embedding_dim)],
            "final_exam": ["--base-url", act_url or a.base_url, "--memory-trap", a.memory_trap, "--workers", str(a.workers), *(["--door-base-url", door_url] if door_url else [])],
            "locomo_score": ["--base-url", a.base_url, "--workers", str(a.workers)]}[step[0]]
    return subprocess.run([sys.executable, "-m", f"experiments.{step[0]}", *step[1:], *more], cwd=ROOT).returncode


SLOW = ("simplemem", "a_mem", "mem0")                                 # 写得最慢的几种，同时跑时先开始


def launch_together(todo, a, wave):
    """next 的写记忆各步互不依赖，几步同时跑。有一步没跑成，其余的照样跑完，再停下。返回有没有没跑成的"""
    def one(job):
        i, step = job
        start, code = time.time(), launch(step, a)
        print(f"[{wave} {i}/{len(todo)}] {'没跑成' if code else '写完'}，{(time.time() - start) / 60:.0f} 分钟：{' '.join(step)}", flush=True)
        return code
    jobs = [(i, s) for i, s in enumerate(todo, 1) if s[0] == "run"]
    jobs.sort(key=lambda j: next((n for n, h in enumerate(SLOW) if h in j[1]), len(SLOW)))
    with ThreadPoolExecutor(a.jobs) as pool:
        return any(list(pool.map(one, jobs)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wave", choices=[*WAVES, "all"])
    ap.add_argument("--model", required=True, help="写记忆、问门、动手都用这个模型；动手可以用 --act-model 换一个")
    ap.add_argument("--act-model", help="动手的模型，不写就是 --model")
    ap.add_argument("--act-base-url", help="动手的模型在另一个接口上时写它的地址")
    ap.add_argument("--act-think", action="store_true", help="动手的模型先思考再动手")
    ap.add_argument("--only", choices=["write", "act"], help="write：只写记忆和问门；act：只动手，记忆和门要先准备好")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"), required=not os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--memory-trap", required=True, help="原版仓库在哪")
    ap.add_argument("--embedding-model", required=True)
    ap.add_argument("--embedding-base-url", required=True)
    ap.add_argument("--embedding-dim", type=int, required=True)
    ap.add_argument("--hosts", nargs="+", choices=["mem0", *OTHERS], default=["mem0", *OTHERS], help="first、next 用：只跑这几种方法。可以开几个终端分头跑，全跑完后再用不带 --hosts 的同一条命令跑一次，出总表和总检查")
    ap.add_argument("--door-models", nargs="*", default=[], help="params 用：另外试哪几个更便宜的模型来问门")
    ap.add_argument("--door-base-url", help="params 用：--door-models 在哪个接口上，和 --base-url 不同时才写")
    ap.add_argument("--users", type=int, help="走流程用：每套数据只用前 N 个用户")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=1, help="next 用：写记忆时几步同时跑")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    waves = [w for w in WAVES if w not in ("screen", "next")] if a.wave == "all" else [a.wave]
    if "params" in waves and not a.door_models:
        ap.error("params needs --door-models, for example two cheaper models of the same family")
    if a.jobs > 1 and waves != ["next"]:
        ap.error("--jobs only works with next: the writing steps of the other waves depend on each other")
    log = C.Report()
    for wave in waves:
        todo = part(steps(wave, a), a.only)
        print(f"\n##### {wave}：{len(todo)} 步", flush=True)
        together = a.jobs > 1 and not (a.dry_run or a.check_only)
        if together and launch_together(todo, a, wave):
            sys.exit("有的步骤没跑成，上面写了原因。修好后用同一条命令接着跑。")
        for i, step in enumerate(todo, 1):
            if together and step[0] == "run":
                continue
            print(f"\n[{wave} {i}/{len(todo)}] experiments.{' '.join(step)}", flush=True)
            if not (a.dry_run or a.check_only) and launch(step, a):
                sys.exit("这一步没跑成，上面写了原因。修好后用同一条命令接着跑。")
        if not a.dry_run:
            print(f"\n##### {wave}：查收齐没有", flush=True)
            # 第 1 遍的 Mem0 早就写好时不在上面的步骤里，也一起查；2026-12-30 之前写的没有逐次留底，不查
            old = [s for s, out in mem0_first(a) if s not in todo and any(out.rglob("trace_*"))] if wave in ("ablation", "tiers", "params") else []
            for step in old + todo:
                {"run": C.check_run, "final_exam": C.check_exam, "locomo_score": C.check_locomo}[step[0]](step[1:], log)
            if log.bad and wave != waves[-1]:
                break
    if not a.dry_run:
        sys.exit(1 if log.total() else 0)


if __name__ == "__main__":
    main()
