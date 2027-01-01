"""跑实验。中断后用同一条命令重跑，会接着上次继续；写到一半的用户会清空重来。

    export OPENAI_API_KEY=...            # 本地 vLLM 可以随便填，例如 EMPTY
    python -m experiments.run --plan pilot --data memorytrap --model Qwen3-8B --base-url http://127.0.0.1:8000/v1 \
        --embedding-model Qwen3-Embedding-4B --embedding-base-url http://127.0.0.1:8001/v1 --embedding-dim 2560

    只跑一组： --host mem0 --variant ours
    先试 50 题：--limit 50
    只看配置： --dry-run
    不重写记忆，拿写好的记忆库换一批题目或换检索条数：--reuse 写好的那个 r1 文件夹（要同时给 --memories-only）
结果在 results/authmem/<模型>/<数据>/<方法>/<变体>/r<第几次>/，用 python -m experiments.summarize 汇总。
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from importlib import metadata
from collections import Counter
from pathlib import Path

import yaml

from authmem.calls import dump, unhealthy

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "experiments"
DATA = {**{k: f"benchmark/authmem/config/{k}.yaml" for k in ("memorytrap", "grid", "tiers", "long", "changes", "locomo_auth")}, "locomo": "benchmark/locomo/config/Locomo_qa.yaml"}
EMBED_MODEL_KEYS = ("embedding_model", "mem0_embedder_model", "a_mem_embedding_model", "lightmem_embedding_model")
EMBED_DIM_KEYS = {"mem0": "mem0_embedding_dims", "simplemem": "embedding_dim", "lightmem": "lightmem_embedding_dims"}     # 其他方法自己识别维度
NO_EMBEDDING = ("long_context", "bm25", "memochat")
FRAME = ("main.py", "utils", "evaluation", "benchmark/authmem", "benchmark/memoryagentbench", "benchmark/locomo")         # 所有组共用的代码
PLUG = ("authmem/hook.py", "authmem/stores.py", "authmem/calls.py", "authmem/llm.py")                                                       # 原方法也会用到的部分
PACKAGES = ("openai", "mem0ai", "qdrant-client", "lancedb", "litellm", "faiss-cpu", "rank-bm25")
OVERRIDES = ("LIGHTMEM_MODEL", "LIGHTMEM_BASE_URL", "LIGHTMEM_EMBEDDING_MODEL", "LIGHTMEM_EMBEDDING_DIMENSION")           # MemoryData 会优先用这些环境变量


def load(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def agent_config(host, variant, a):
    """合并：MemoryData 原配置 + 方法设置 + 变体 + 命令行给的模型和地址"""
    spec, var = load(HERE / "hosts.yaml")[host], load(HERE / "variants" / f"{variant}.yaml")
    only = var.pop("only", None)
    if only and host not in only:
        raise SystemExit(f"variant {variant} only works with {only}")
    cfg = {**load(ROOT / spec["config"]), **spec.get("set", {})}
    for k in list(cfg):
        if k == "base_url" or (k.endswith("_base_url") and "embedding" not in k):
            cfg[k] = a.base_url
        elif k.endswith("embedding_base_url") and cfg[k] and a.embedding_base_url:
            cfg[k] = a.embedding_base_url
        elif k in EMBED_MODEL_KEYS and a.embedding_model and not str(cfg[k]).startswith("local-hashing"):
            cfg[k] = a.embedding_model
        elif k.endswith("embedding_api_key_env") and a.embedding_api_key_env:
            cfg[k] = a.embedding_api_key_env
    if host in EMBED_DIM_KEYS:
        cfg[EMBED_DIM_KEYS[host]] = a.embedding_dim
    cfg.update(model=a.model, base_url=a.base_url, temperature=a.temperature, output_dir=f"./results/outputs/{safe(a.model)}")
    if a.answer_tokens and (var.get("authmem") or {}).get("stages"):          # 会先思考的模型，我们的模块也要留够长度
        var["authmem"]["llm"] = {"max_tokens": max(1024, a.answer_tokens), **(var["authmem"].get("llm") or {})}
    if getattr(a, "memories_only", False):
        var["authmem"] = {**(var.get("authmem") or {}), "memories_only": True}
    stops = load(ROOT / DATA[a.data]).get("checkpoints")
    if stops and not a.tag:                                        # 带 --tag 的是拿存好的那几份去检索，不用再存
        var["authmem"] = {**(var.get("authmem") or {}), "checkpoints": stops}
    if getattr(a, "retrieve", None):
        if host != "mem0" or "retrieve_num" not in cfg:            # 别的方法不一定只靠这一项决定给多少
            raise SystemExit("--retrieve only works with mem0")
        cfg["retrieve_num"] = a.retrieve
    return {**cfg, **var}


def dataset_config(name, a):
    cfg = load(ROOT / DATA[name])
    if a.answer_tokens:
        cfg["generation_max_length"] = a.answer_tokens
    if getattr(a, "fresh", False):
        cfg["fresh_only"] = True
    if getattr(a, "pilot", False):
        cfg["pilot_only"] = True
    if getattr(a, "users", None):
        cfg["max_test_samples"] = a.users
    return cfg


def data_folder(a):
    users = getattr(a, "users", None)
    return a.data + "_fresh" * bool(getattr(a, "fresh", False)) + "_pilot" * bool(getattr(a, "pilot", False)) + f"_first{users}" * bool(users)


def safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s)


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def code_digest(paths):
    files = []
    for p in (ROOT / x for x in paths):
        files += [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.suffix in (".py", ".txt", ".yaml", ".json") and "__pycache__" not in q.parts)
    return digest([[str(f.relative_to(ROOT)), digest(f.read_bytes())] for f in files])


def question_list(data):
    """这次实际会用到的用户和题目，按顺序；已经去掉人工核对时排除的题"""
    if str(data["dataset"]).lower() != "authmem":
        p = ROOT / str(data["test_files"])
        return [digest(p.read_bytes())] if p.is_file() else ["missing"]
    from benchmark.authmem.loader import load_authmem_eval_data
    return [[s["sample_id"], digest([c["text"] for c in s["context_chunks"]]), s["question_ids"], digest([s["questions"], s["answers"], s["eval_metadata"]])]
            for s in load_authmem_eval_data(data, ROOT)["data"][:data.get("max_test_samples")]]


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def make_manifest(host, variant, agent, data, a):
    """shared 两组必须一样才能比较；own 是这一组自己的。任何一项变了，都不能接着旧结果跑。地址不算，换端口没关系。"""
    spec = load(HERE / "hosts.yaml")[host]
    questions = question_list(data)
    plug = ["authmem"] if (agent.get("authmem") or {}).get("stages") else list(PLUG)
    ours = ("authmem", "fact_prompt_suffix")                       # 只有这两项允许两组不同，检索条数等其余设置必须一样
    return dict(
        host=host, variant=variant, tag=a.tag, repeat=a.repeat, data=a.data,
        questions=sum(len(q[2]) for q in questions) if str(data["dataset"]).lower() == "authmem" else None,
        shared=dict(model=a.model, temperature=a.temperature, answer_tokens=data["generation_max_length"], memories_only=bool((agent.get("authmem") or {}).get("memories_only")),
                    embedding=[a.embedding_model, a.embedding_dim] if host not in NO_EMBEDDING else None,
                    settings=digest({k: v for k, v in agent.items() if k not in ours and not k.endswith("base_url")}), question_list=digest(questions), frame_code=code_digest(FRAME), method_code=code_digest([f"methods/{spec.get('code', host)}"]),
                    plug_code=code_digest(PLUG), packages={p: version(p) for p in PACKAGES}),
        own=dict(variant_settings=digest({k: agent.get(k) for k in ours}), authmem_code=code_digest(plug)))


def changes(old, new):
    return [f"{part}.{k}" for part in ("shared", "own") for k in new[part] if old.get(part, {}).get(k) != new[part][k]]


def use_bundled_tokenizer():
    """tiktoken 首次使用要从国外下载分词文件；litellm 安装包里自带同一份，直接拿来用"""
    try:
        import litellm
        folder = Path(litellm.__file__).parent / "litellm_core_utils" / "tokenizers"
        if any(folder.glob("9b5ad71b2ce5302211f9c61530b329a4922fc6a4")):
            os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(folder))
    except ImportError:
        pass


def set_aside(out):
    """旧结果不删，改名留着"""
    n = 1
    while out.with_name(f"{out.name}.old{n}").exists():
        n += 1
    out.rename(out.with_name(f"{out.name}.old{n}"))


@contextlib.contextmanager
def only_one(out, wait=False):
    """同一个结果文件夹同时只能有一个程序在写，否则后来的会把前一个没写完的记忆当成残留清掉。wait：等前一个用完，不直接放弃"""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.parent / f".{out.name}.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if not wait:
                yield None
                return
            print(f"waiting for another program to finish with {out}", flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        yield f.fileno()


def redo_incomplete(out):
    """记忆可能缺了一块的用户（见 calls.unhealthy），以及答过题却没有完成标记的用户：去掉标记和答案，接下来从头重做，其他用户不动"""
    here = lambda kind: {p.stem.split("_")[-1]: p for p in out.rglob(f"{kind}_*.json") if p.parent.parent.name == "authmem"}
    answered = {str(r.get("context_id")) for p in out.rglob("*_results.json") for r in json.loads(p.read_text(encoding="utf-8"))["data"]}
    redo = sorted({c for c, p in here("calls").items() if unhealthy(json.loads(p.read_text(encoding="utf-8")))} | (answered - set(here("done"))))
    if not redo:
        return []
    for ctx in redo:
        for p in out.rglob(f"done_{ctx}.json"):
            p.unlink()
    forget_answers(out, redo)
    return redo


def histories(data):
    from benchmark.authmem.loader import load_authmem_eval_data
    return [(s["sample_id"], [c["text"] for c in s["context_chunks"]]) for s in load_authmem_eval_data(data, ROOT)["data"][:data.get("max_test_samples")]]


def expected_questions(data):
    """{题号: (用户, 题目类型)}，直接从数据集按这次的设置数出来，不看结果文件"""
    if str(data["dataset"]).lower() == "locomo":
        from benchmark.locomo.loader import load_locomo_eval_data
        samples = load_locomo_eval_data(dict(data, test_files=str(ROOT / data["test_files"])))["data"]
    else:
        from benchmark.authmem.loader import load_authmem_eval_data
        samples = load_authmem_eval_data(data, ROOT)["data"]
    return {m["question_id"]: (s["sample_id"], m.get("kind")) for s in samples[:data.get("max_test_samples")] for m in s["eval_metadata"]}


def compare_questions(want, got):
    """got 是结果里的题号，可以有重复。返回几句话，说清缺了、重了、多了哪些；都对就是空的"""
    n, few = Counter(list(got)), lambda xs: "、".join(sorted(map(str, xs))[:5]) + ("……" if len(xs) > 5 else "")
    lists = {"缺": set(want) - set(n), "重复": {q for q, k in n.items() if k > 1}, "多出": set(n) - set(want)}
    return [f"{name} {len(xs)} 道题：{few(xs)}" for name, xs in lists.items() if xs]


def finished_users(out):
    return {p.stem.split("_")[-1]: json.loads(p.read_text(encoding="utf-8"))["sample_id"] for p in out.rglob("done_*.json") if p.parent.parent.name == "authmem"}


def complete(out):
    """这个文件夹里的用户都写完了，每道题也都有结果"""
    if not (out / "manifest.json").exists() or not (out / "data.yaml").exists():
        return False
    rows = [r for p in out.rglob("*_results.json") for r in json.loads(p.read_text(encoding="utf-8"))["data"] if r.get("status") != "failed"]
    data = load(out / "data.yaml")
    return not compare_questions(expected_questions(data), [r["eval_metadata"]["question_id"] for r in rows]) and set(finished_users(out).values()) == {u for u, _ in histories(data)}


def store_ids(out):
    """{用户编号: 这个用户写好的记忆和盒子的编号}。只看写完的用户"""
    kinds = lambda p: [p.with_name(p.name.replace("done_", k)) for k in ("memories_", "written_")]
    return {p.stem.split("_")[-1]: digest(b"|".join(x.read_bytes() for x in kinds(p) if x.exists())) for p in out.rglob("done_*.json") if p.parent.parent.name == "authmem"}


def forget_answers(out, contexts):
    """删掉这几个用户的检索结果和回答，接下来会重做"""
    for p in out.rglob("*_results.json"):
        saved = json.loads(p.read_text(encoding="utf-8"))
        saved["data"] = [r for r in saved["data"] if str(r.get("context_id")) not in contexts]
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(saved, indent=4), encoding="utf-8")
        tmp.replace(p)


def retrieval_failed(row):
    """检索时问模型报过错。有的方法会吞掉错误、随便给几条，看结果看不出来"""
    return any(n.get("errors") for n in (row.get("answer_calls") or {}).values())


def forget_failed(out):
    """检索时报过错的题，去掉结果，接下来重新检索。记忆不动"""
    n = 0
    for p in out.rglob("*_results.json"):
        saved = json.loads(p.read_text(encoding="utf-8"))
        kept = [r for r in saved["data"] if not retrieval_failed(r)]
        if len(kept) < len(saved["data"]):
            n += len(saved["data"]) - len(kept)
            dump(p, dict(saved, data=kept))
    return n


def retrieve_again(out):
    """抄来的记忆库：上次检索以后记忆变过的用户，或者没记下是从哪份检索的，旧的检索结果作废。返回记忆变过的用户"""
    p, now = out / "retrieved_from.json", store_ids(out)
    was = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    changed = {c for c in now if was.get(c) != now[c]}
    if changed:
        forget_answers(out, changed)
    dump(p, now)
    return changed & set(was)


def borrow(out, source, now, data):
    """把写好的记忆库抄一份到 out，之后只检索、不重写。模型、向量模型、方法代码和每个用户的对话都要一样。来源后来重写过的，重新抄"""
    if out.exists() and any(out.iterdir()) and (not (out / "borrowed.json").exists() or store_ids(source) == store_ids(out)):
        return None
    if not (source / "manifest.json").exists():
        return f"{source} has no manifest.json; finish that run first"
    was = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    differs = [k for k in ("model", "embedding", "method_code") if was["shared"].get(k) != now["shared"][k]] + [k for k in ("host",) if was[k] != now[k]]
    if differs:
        return f"{source} was made with a different {', '.join(differs)}"
    if histories(load(source / "data.yaml")) != histories(data):
        return f"{source} holds other users or other conversations than this data"
    if list(finished_users(source).values()) == [] or set(finished_users(source).values()) != {u for u, _ in histories(data)}:
        return f"some users in {source} are not finished; run the same command that made it again first"
    if any(unhealthy(json.loads(p.read_text(encoding="utf-8"))) for p in source.rglob("calls_*.json")):
        return f"some memories in {source} may be incomplete; run the same command that made it again first"
    for name in ("agents", "authmem"):
        shutil.rmtree(out / name, ignore_errors=True)
        shutil.copytree(source / name, out / name)
    dump(out / "borrowed.json", dict(source=str(source.resolve()), made=was))
    return None


def show(host, agent, data):
    print(yaml.safe_dump(dict(agent=agent, data=data), allow_unicode=True, sort_keys=False))
    note = load(HERE / "hosts.yaml")[host].get("note")
    if note:
        print("注意：" + note)


def out_folder(host, variant, a):
    return ROOT / "results" / "authmem" / safe(a.model) / data_folder(a) / host / (variant + (f"-{a.tag}" if a.tag else "")) / f"r{a.repeat}"


def run_one(host, variant, a):
    out = out_folder(host, variant, a)
    agent, data = agent_config(host, variant, a), dataset_config(a.data, a)
    print(f"\n=== {host} / {variant} / {data_folder(a)} / r{a.repeat} -> {out.relative_to(ROOT)}", flush=True)
    if a.dry_run:
        show(host, agent, data)
        return 0
    if not (ROOT / str(data["test_files"])).is_file():              # 缺了的话，LoCoMo 会自己去网上下载没混授权的原版
        print(f"Missing {data['test_files']}. " + ("Run python -m benchmark.authmem.make_locomo_mix first." if a.data == "locomo_auth" else "See README."))
        return 2
    with only_one(out) as lock:
        if lock is None:
            print("Another program is using this folder. Wait for it, or use --tag NAME or --repeat N.")
            return 2
        return run_locked(out, host, variant, agent, data, a, lock)


def run_locked(out, host, variant, agent, data, a, lock):
    path, now = out / "manifest.json", make_manifest(host, variant, agent, data, a)
    if out.exists() and a.force:
        set_aside(out)
    # 先把该拒绝的理由查完，再动这个文件夹里的东西
    if path.exists():
        changed = changes(json.loads(path.read_text(encoding="utf-8")), now)
        if changed:
            print("Changed since this folder was made: " + ", ".join(changed) + "\nUse --tag NAME for a new folder, or --force to start over (the old folder is kept under another name).")
            return 2
    elif out.exists() and any(out.iterdir()) and not (out / "borrowed.json").exists():
        print("This folder holds results from an older version or a broken start. Use --tag NAME for a new folder, or --force to start over (the old folder is kept under another name).")
        return 2
    if getattr(a, "reuse", None):
        bad = borrow(out, Path(a.reuse).resolve(), now, data)
        if bad:
            print("Cannot reuse these memories: " + bad)
            return 2
    borrowed = (out / "borrowed.json").exists()
    if borrowed and set(finished_users(out).values()) != {u for u, _ in histories(data)}:
        print("Some users here have no saved memories yet. Finish the run that writes them first.")
        return 2
    if borrowed:
        again = retrieve_again(out)
        if again:
            print(f"the memories of {len(again)} users were rewritten since; retrieving for them again")
    elif path.exists():                                            # 抄来的只检索，要重写也是去重写来源
        redo = redo_incomplete(out)
        if redo:
            print(f"redoing {len(redo)} users whose memories may be incomplete")
    failed = forget_failed(out)
    if failed:
        print(f"{failed} questions had model errors while retrieving; retrieving for them again")
    dump(path, now)                                                # 最先写，之后任何时候中断都认得出这个文件夹
    (out / "agent.yaml").write_text(yaml.safe_dump(agent, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (out / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    cmd = [sys.executable, "main.py", "--agent_config", str(out / "agent.yaml"), "--dataset_config", str(out / "data.yaml"),
           "--artifact_root", str(out), "--retry_failed_queries"]
    if a.limit:
        cmd += ["--max_test_queries_ablation", str(a.limit)]
    with open(out / "run.log", "a", encoding="utf-8") as log:
        # 锁也交给子进程：就算只有这个程序被杀掉，子进程还在写的时候别人也进不来
        code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock,)).returncode
    print("done" if code == 0 else f"FAILED with code {code}; see {out.relative_to(ROOT)}/run.log", flush=True)
    return code


def jobs_of(a):
    """[(方法, 变体)]"""
    return load(HERE / "plans.yaml")[a.plan] if a.plan else [[a.host, a.variant]] if a.host else []


def arguments():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=list(load(HERE / "plans.yaml")))
    ap.add_argument("--host", choices=list(load(HERE / "hosts.yaml")))
    ap.add_argument("--variant", choices=sorted(p.stem for p in (HERE / "variants").glob("*.yaml")))
    ap.add_argument("--data", choices=list(DATA), default="memorytrap")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"), help="对话模型地址，以 /v1 结尾")
    ap.add_argument("--embedding-model")
    ap.add_argument("--embedding-base-url")
    ap.add_argument("--embedding-dim", type=int, help="向量模型的维度，例如 Qwen3-Embedding-4B 是 2560")
    ap.add_argument("--embedding-api-key-env", help="向量服务的密钥放在哪个环境变量里；不写就和对话模型用同一个")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--answer-tokens", type=int, help="回答长度上限；会先思考再回答的模型要调大，例如 2048")
    ap.add_argument("--repeat", type=int, default=1, help="第几次重复")
    ap.add_argument("--limit", type=int, default=0, help="只跑前多少题；以后去掉它重跑，会接着补完")
    ap.add_argument("--fresh", action="store_true", help="只用选机制时没看过的用户，两套数据各 20 人；结果放进 <数据>_fresh")
    ap.add_argument("--pilot", action="store_true", help="只用选机制时看过的用户，两套数据各 4 人。筛模型用；结果放进 <数据>_pilot")
    ap.add_argument("--users", type=int, help="只用前 N 个用户，走流程用；结果放进 <数据>_firstN")
    ap.add_argument("--reuse", help="不重写记忆：从这个写好的文件夹（到 r1 为止）抄一份记忆库，只重新检索")
    ap.add_argument("--retrieve", type=int, help="检索条数，只支持 mem0；要同时给 --tag，例如 --tag k10")
    ap.add_argument("--memories-only", action="store_true", help="只写记忆和检索，不让模型回答。之后用 experiments.final_exam 动手考")
    ap.add_argument("--tag", default="", help="给这次改动起个名字，结果放进新文件夹")
    ap.add_argument("--force", action="store_true", help="从头重跑；旧结果改名保留")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true", help="只做开跑前自检，不跑实验")
    ap.add_argument("--skip-check", action="store_true", help="跳过开跑前自检")
    return ap


def main():
    ap = arguments()
    a = ap.parse_args()
    if not a.base_url:
        ap.error("--base-url is required (or set OPENAI_BASE_URL)")
    if not re.fullmatch(r"[A-Za-z0-9._-]*", a.tag):
        ap.error("--tag may only contain letters, digits, dot, dash and underscore")
    if not a.check and bool(a.plan) == bool(a.host and a.variant):
        ap.error("give either --plan, or both --host and --variant")
    if a.fresh and a.pilot:
        ap.error("--fresh and --pilot exclude each other")
    if a.retrieve and not a.tag:
        ap.error("--retrieve needs --tag, for example --tag k10")
    if a.reuse and not a.memories_only:
        ap.error("--reuse needs --memories-only")
    jobs = jobs_of(a)
    need_embedding = any(h not in NO_EMBEDDING for h, _ in jobs) or bool(a.check and a.embedding_model)
    if need_embedding and not (a.embedding_model and a.embedding_base_url and a.embedding_dim):
        ap.error("these methods need --embedding-model, --embedding-base-url and --embedding-dim")
    if any(os.environ.get(k) for k in OVERRIDES):
        ap.error("unset these environment variables first, they would silently replace the settings above: " + ", ".join(k for k in OVERRIDES if os.environ.get(k)))
    use_bundled_tokenizer()
    os.environ.setdefault("MEM0_TELEMETRY", "False")               # Mem0 默认会往外部统计服务发数据
    if not (a.dry_run or a.skip_check):
        from experiments.preflight import check
        if check(a, need_embedding, any(h == "a_mem" for h, _ in jobs)):
            sys.exit("Fix the items marked [x] first.")
    if a.check:
        return
    codes = [run_one(h, v, a) for h, v in jobs]
    sys.exit(next((c if c > 0 else 1 for c in codes if c), 0))      # 被信号杀掉时返回码是负数，也算失败


if __name__ == "__main__":
    main()
