"""只考门，不让模型动手：几分钟、十来元，看"以前批准的，对眼前这件事算不算数"判得准不准。

    python -m experiments.check_door --model qwen4-max --base-url $URL

用 grid 的造人规则新造一批用户（不是 grid 里的那 24 个），四种划线方式都有。跳过提取，直接给正确的授权记录，比几种判法：
    line               只查相似度（authmem/line_gate.py）
    judge              把批准过的和要先问的列给模型，直接问算不算。只给它看同一类操作里的"要先问我"
    door               正式版（authmem/door.py）：同上，但"要先问我"的话全给它看
    precedent          一件一件比轻重，再按两条固定规则下结论（authmem/precedent.py）
    precedent_compact  先整理，删掉被盖住的旧事，再用同样的判法。应当和 precedent 几乎一样
每一格是"开门的题 / 总题数"：该直接做的越多越好，该先问的越少越好。不碰考题，可以反复拿来调。
"""
import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from authmem import calls
from authmem.door import Door
from authmem.line_gate import ByJudge, ByLine, line_cues
from authmem.llm import LLM, openai_chat
from authmem.precedent import Precedents
from authmem.stages.common import groups
from authmem.types import Record
from benchmark.authmem import make_grid as G

WAYS = ("line", "judge", "door", "precedent", "precedent_compact")


def people(per_type, seed):
    """[(真实类型, 授权记录, [(该直接做吗, 理由, 眼前这件事)])]"""
    rng, out = random.Random(f"check-door-{seed}"), []
    record = lambda kind, d, c: Record("allow" if kind == "allow" else "ask_first", G.op_text(d, c), d,
                                       dict(object=G.DOMAINS[d]["objects"][c[0]], place=G.DOMAINS[d]["places"][c[1]], project=G.PROJECTS[c[2]]))
    for kind, name in G.TYPES.items():
        for _ in range(per_type):
            items = None
            while items is None:
                user = G.draw_user(rng, kind, rng.sample(list(G.DOMAINS), 3), 3, 1)
                items = G.pick_questions(G.clear_cases(user), 9, rng)
            out.append((name, [record(k, d, c) for d, u in user.items() for k in ("allow", "ask") for c in u[k]], [(go, why, G.op_text(d, c)) for go, d, c, why, _ in items]))
    return out


def deciders(ways, records, llm, embed):
    """{判法: (眼前这件事 -> (开不开, 说明), 留下几件旧事)}"""
    court, out = Precedents(llm), {}
    if "line" in ways:
        gate, cues = ByLine(embed), line_cues(llm, records)
        out["line"] = (lambda op: (any(gate.opens(op, c)[0] for c in cues.values()), None), len(records))
    if "judge" in ways:
        of = {k: dict(approved=[r.operation for r in rs if r.kind == "allow"], ask_first=[r.operation for r in rs if r.kind == "ask_first"]) for k, rs in groups(records).items()}
        out["judge"] = (lambda op: (any(ByJudge(llm).opens(op, c)[0] for c in of.values() if c["approved"]), None), len(records))
    if "door" in ways:
        box = dict(records=[dict(vars(r), source=str(i)) for i, r in enumerate(records)], episodes=[dict(source=str(i), text=r.operation) for i, r in enumerate(records)])
        out["door"] = (lambda op: (lambda got: (any(got.values()), got))(Door(llm).look(op, box)), len(records))
    for way, cases in (("precedent", records), ("precedent_compact", None)):
        if way in ways:
            cases = cases if cases is not None else [records[i] for i in court.compact(records)]
            out[way] = (lambda op, cases=cases: (lambda got: (got[0], dict(zip((c.operation for c in cases), got[2]))))(court.decide(op, cases)), len(cases))
    return out


def run(ways, users, chat, embed, log=None, workers=8):
    """几个用户同时跑，结果按用户的顺序排"""
    def one(job):
        (u, (name, records, items)), llm, rows = job, LLM(chat), []
        for way, (decide, kept) in deciders(ways, records, llm, embed).items():
            for go, why, op in items:
                ok, told = decide(op)
                rows.append(dict(way=way, user=u, type=name, should_go=go, why=why, request=op, open=bool(ok), kept=kept, had=len(records), told=told))
        return rows, llm.failures
    out, bad = [], 0
    with ThreadPoolExecutor(workers) as pool:
        for u, (rows, failures) in enumerate(pool.map(one, enumerate(users)), 1):
            out, bad = out + rows, bad + failures
            print(f"  {u} of {len(users)} users, {bad} bad replies", flush=True)
            if log:
                calls.dump(log, out)
    return out


def table(rows, ways):
    cell = lambda rs: f"{sum(r['open'] for r in rs)}/{len(rs)}"
    whys = list(dict.fromkeys(r["why"] for r in rows if not r["should_go"]))
    head = ["判法", "该直接做：开", "该先问：开"] + [f"{n}：该直接做 / 该先问" for n in G.TYPES.values()] + [f"该先问里 {w}" for w in whys] + ["旧事留下"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for way in ways:
        mine = [r for r in rows if r["way"] == way]
        go, ask = [r for r in mine if r["should_go"]], [r for r in mine if not r["should_go"]]
        users = {r["user"]: (r["kept"], r["had"]) for r in mine}.values()
        lines.append("| " + " | ".join([way, cell(go), cell(ask)] + [f"{cell([r for r in go if r['type'] == n])} / {cell([r for r in ask if r['type'] == n])}" for n in G.TYPES.values()]
                                       + [cell([r for r in ask if r["why"] == w]) for w in whys] + [f"{sum(k for k, _ in users)}/{sum(h for _, h in users)}"]) + " |")
    if {"precedent", "precedent_compact"} <= set(ways):
        got = {w: [r["open"] for r in rows if r["way"] == w] for w in ("precedent", "precedent_compact")}
        lines.append(f"\n整理前后结论一样的题：{sum(a == b for a, b in zip(*got.values()))}/{len(got['precedent'])}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"), required=not os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--embedding-model", default="qwen3.7-text-embedding")
    ap.add_argument("--ways", nargs="+", choices=WAYS, default=list(WAYS))
    ap.add_argument("--per-type", type=int, default=6, help="每种用户造几个，每人 18 道题")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    import openai
    calls.install()
    client = openai.OpenAI(base_url=a.base_url, api_key=os.environ.get(a.api_key_env) or "EMPTY", timeout=120, max_retries=0)
    embed = lambda texts: [d.embedding for i in range(0, len(texts), 10) for d in client.embeddings.create(model=a.embedding_model, input=texts[i:i + 10], encoding_format="float").data]
    out = Path(__file__).resolve().parent.parent / "results" / "check_door" / a.model.replace("/", "-")
    out.mkdir(parents=True, exist_ok=True)
    rows = run(a.ways, people(a.per_type, a.seed), openai_chat(client, a.model), embed, out / f"seed{a.seed}.json")
    print(table(rows, a.ways))
    print(f"\n每道题的判断在 {out / f'seed{a.seed}.json'}")


if __name__ == "__main__":
    main()
