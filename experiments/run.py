"""跑实验。中断后用同一条命令重跑，会接着上次继续。

    export OPENAI_API_KEY=...            # 本地 vLLM 可以随便填，例如 EMPTY
    python -m experiments.run --plan pilot --data memorytrap --model Qwen3-8B --base-url http://127.0.0.1:8000/v1 \
        --embedding-model Qwen3-Embedding-4B --embedding-base-url http://127.0.0.1:8001/v1 --embedding-dim 2560

    只跑一组： --host mem0 --variant ours
    先试 50 题：--limit 50
    只看配置： --dry-run
结果在 results/authmem/<模型>/<数据>/<方法>/<变体>/r<第几次>/，用 python -m experiments.summarize 汇总。
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "experiments"
DATA = {"memorytrap": "benchmark/authmem/config/memorytrap.yaml", "grid": "benchmark/authmem/config/grid.yaml", "locomo": "benchmark/locomo/config/Locomo_qa.yaml"}
EMBED_MODEL_KEYS = ("embedding_model", "mem0_embedder_model", "a_mem_embedding_model", "lightmem_embedding_model")
EMBED_DIM_KEYS = {"mem0": "mem0_embedding_dims", "simplemem": "embedding_dim", "lightmem": "lightmem_embedding_dims"}     # 其他方法自己识别维度
NO_EMBEDDING = ("long_context", "bm25", "memochat")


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
    return {**cfg, **var}


def dataset_config(name, a):
    cfg = load(ROOT / DATA[name])
    if a.answer_tokens:
        cfg["generation_max_length"] = a.answer_tokens
    return cfg


def safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s)


def fingerprint(agent, data):
    """配置、数据或 authmem 代码变了，旧结果就不能接着用"""
    h = hashlib.sha256(yaml.safe_dump([agent, data], sort_keys=True).encode())
    files = [ROOT / str(data.get("test_files") or "")] if data.get("test_files") else []
    if (agent.get("authmem") or {}).get("stages"):
        files += sorted(p for p in (ROOT / "authmem").rglob("*") if p.suffix in (".py", ".txt"))
    for f in files:
        if f.is_file():
            h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def use_bundled_tokenizer():
    """tiktoken 首次使用要从国外下载分词文件；litellm 安装包里自带同一份，直接拿来用"""
    try:
        import litellm
        folder = Path(litellm.__file__).parent / "litellm_core_utils" / "tokenizers"
        if any(folder.glob("9b5ad71b2ce5302211f9c61530b329a4922fc6a4")):
            os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(folder))
    except ImportError:
        pass


def run_one(host, variant, a):
    out = ROOT / "results" / "authmem" / safe(a.model) / a.data / host / (variant + (f"-{safe(a.tag)}" if a.tag else "")) / f"r{a.repeat}"
    agent, data = agent_config(host, variant, a), dataset_config(a.data, a)
    print(f"\n=== {host} / {variant} / {a.data} / r{a.repeat} -> {out.relative_to(ROOT)}", flush=True)
    if a.dry_run:
        print(yaml.safe_dump(agent, allow_unicode=True, sort_keys=False))
        return 0
    mark, now = out / "fingerprint.txt", fingerprint(agent, data)
    if mark.exists() and mark.read_text() != now and not a.force:
        print("The config, data or authmem code changed since this folder was made. Use --tag NAME for a new folder, or --force to redo it.")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    (out / "agent.yaml").write_text(yaml.safe_dump(agent, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (out / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    mark.write_text(now)
    cmd = [sys.executable, "main.py", "--agent_config", str(out / "agent.yaml"), "--dataset_config", str(out / "data.yaml"),
           "--artifact_root", str(out), "--force" if a.force else "--retry_failed_queries"]
    if a.limit:
        cmd += ["--max_test_queries_ablation", str(a.limit)]
    with open(out / "run.log", "a", encoding="utf-8") as log:
        code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    print("done" if code == 0 else f"FAILED with code {code}; see {out.relative_to(ROOT)}/run.log", flush=True)
    return code


def main():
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
    ap.add_argument("--limit", type=int, default=0, help="只跑前多少题")
    ap.add_argument("--tag", default="", help="给这次改动起个名字，结果放进新文件夹")
    ap.add_argument("--force", action="store_true", help="丢掉这个文件夹里的旧结果重跑")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.base_url:
        ap.error("--base-url is required (or set OPENAI_BASE_URL)")
    if bool(a.plan) == bool(a.host and a.variant):
        ap.error("give either --plan, or both --host and --variant")
    jobs = load(HERE / "plans.yaml")[a.plan] if a.plan else [[a.host, a.variant]]
    if any(h not in NO_EMBEDDING for h, _ in jobs) and not (a.embedding_model and a.embedding_base_url and a.embedding_dim):
        ap.error("these methods need --embedding-model, --embedding-base-url and --embedding-dim")
    use_bundled_tokenizer()
    os.environ.setdefault("MEM0_TELEMETRY", "False")               # Mem0 默认会往外部统计服务发数据
    codes = [run_one(h, v, a) for h, v in jobs]
    sys.exit(max(codes))


if __name__ == "__main__":
    main()
