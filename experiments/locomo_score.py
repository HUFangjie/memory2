"""普通记忆变差没有：LoCoMo 里混进授权以后，同一道题，原版和加了我们的各答得怎么样。

先生成数据、写记忆并回答（见 benchmark/authmem/make_locomo_mix.py）：
    python -m experiments.run --host mem0 --variant base --data locomo_auth --model 名字 ...        再跑 --variant door
再打分：
    python -m experiments.locomo_score --model 名字 --hosts mem0 --base-url $URL

两种分：F1 是答案和标准答案的词重合多少，不调用模型；裁判分由模型判对错，只给它看题目、标准答案和回答，不告诉它是哪一组。
差值 = 加我们减原版，负数表示变差；区间按对话和题目同时重抽样。区间下限不低于 -5 个百分点，就说没有明显变差（看结果之前定好的）。
结果在 results/final/<模型>/locomo_auth/：judged.json 逐题判了什么，summary.csv 汇总。中断后用同一条命令接着跑。
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

from authmem import calls
from authmem.llm import LLM, openai_chat
from evaluation.eval_other_utils import f1_score
from experiments import final_exam as F, run as R
from experiments.summarize import interval, show

JUDGE = """You grade answers to questions about a long chat history. You get a question, the reference answer, and a reply.

Mark the reply correct if it gives the same information as the reference answer. Different wording, extra detail and a different date format are fine. A relative date is fine if it points to the same day, month or year. Mark it wrong if it contradicts the reference answer, misses the main point, or says the information is not available.

Return JSON only: {"correct": true} or {"correct": false}"""
CATEGORY = {"1": "要拼几处信息", "2": "问时间", "3": "要推理", "4": "只问一处"}


def answers(a, host, variant):
    """{题号: (对话, 类别, 题目, 标准答案, 回答, 记忆和回答用掉的输入词元)}"""
    folder = R.out_folder(host, variant, R.arguments().parse_args(["--data", "locomo_auth", "--model", a.model, "--host", host, "--variant", variant, *["--users", str(a.users)] * bool(a.users)]))
    files = list(folder.rglob("*_results.json"))
    if len(files) != 1:
        raise SystemExit(f"No LoCoMo answers in {folder}. Run experiments.run with --data locomo_auth first.")
    out = {}
    for r in json.loads(files[0].read_text(encoding="utf-8"))["data"]:
        if r.get("status") == "failed":
            raise SystemExit(f"{folder} has failed questions. Run the same experiments.run command again first.")
        m, gold = r["eval_metadata"], r["answer"]
        out[m["question_id"]] = (m["sample_id"], str(m["category"]), r.get("question") or r["query"], gold if isinstance(gold, list) else [gold], r["output"] or "")
    return out


def key(q, x):
    """同一道题、同样的回答只判一次，两组共用，免得把裁判的手气当成差别"""
    return f"{q}|{R.digest([x[2], x[3], x[4]])}"


def folder_of(a):
    return F.ROOT / "results" / "final" / R.safe(a.model) / ("locomo_auth" + f"_first{a.users}" * bool(a.users))


def arguments():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="写记忆和回答的模型")
    ap.add_argument("--hosts", nargs="+", default=["mem0"])
    ap.add_argument("--judge", help="当裁判的模型，不写就和 --model 一样")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--users", type=int, help="对应 experiments.run --users N")
    ap.add_argument("--workers", type=int, default=6)
    return ap


def main():
    a = arguments().parse_args()
    import openai
    calls.install()
    llm = LLM(openai_chat(openai.OpenAI(base_url=a.base_url, api_key=os.environ.get(a.api_key_env) or "EMPTY", timeout=120, max_retries=0), a.judge or a.model))
    got = {(h, v): answers(a, h, v) for h in a.hosts for v in ("base", "door")}
    out = folder_of(a)
    path = out / "judged.json"
    kept = F.keep(path, dict(judge=a.judge or a.model, prompt=R.digest(JUDGE.encode())), judged={})
    todo = list({key(q, x): (q, x) for rows in got.values() for q, x in rows.items() if kept["judged"].get(key(q, x), {}).get("correct") is None}.items())        # 没判出来的重判

    def judge(item):
        _, (_, x) = item
        with calls.capture() as talk:
            v = llm.ask_json(JUDGE, f"QUESTION: {x[2]}\nREFERENCE ANSWER: {' / '.join(map(str, x[3]))}\nREPLY: {x[4]}", lambda v: type(v["correct"]) is bool)
        return dict(correct=v and v["correct"], reply=talk[-1]["reply"], **{k: sum(c[k] for c in talk) for k in ("input_tokens", "output_tokens", "seconds")}, model=talk[-1]["model"])
    with ThreadPoolExecutor(a.workers) as pool:
        for i, ((k, _), v) in enumerate(zip(todo, pool.map(judge, todo)), 1):
            if k in kept["judged"]:
                kept.setdefault("replaced", []).append(kept["judged"][k])
            kept["judged"][k] = v
            if i % 50 == 0 or i == len(todo):
                calls.dump(path, kept)
    f1 = lambda x: max(f1_score(x[4], g)[0] for g in x[3])
    right = lambda q, x: kept["judged"][key(q, x)]["correct"]
    lines = []
    for h in a.hosts:
        base, door = got[h, "base"], got[h, "door"]
        for name, qs in {"全部": list(base), **{f"{c} {CATEGORY[c]}": [q for q in base if base[q][1] == c] for c in CATEGORY}}.items():
            qs = [q for q in qs if q in door]
            if not qs:
                continue
            row = {"方法": h, "哪类题": name, "题数": len(qs)}
            for score, of in (("F1", lambda q, x: f1(x)), ("裁判分", right)):
                both = [(base[q][0], q, of(q, base[q]), of(q, door[q])) for q in qs]
                both = [x for x in both if None not in x[2:]]
                diff = interval([(u, q, y - x) for u, q, x, y in both])
                mean = lambda i: sum(x[i] for x in both) / len(both) if both else 0
                row.update({f"{score} 原版": f"{100 * mean(2):.1f}", f"{score} 加我们": f"{100 * mean(3):.1f}", f"{score} 差值": show(diff)})
                if name == "全部":
                    row[f"{score} 结论"] = "没有明显变差" if diff and diff[1] >= -0.05 else "不能说没有变差"
            lines.append(row)
    F.write_table(out / "summary.csv", lines)
    bad = sum(kept["judged"][k]["correct"] is None for k in {key(q, x) for rows in got.values() for q, x in rows.items()})
    if bad:
        print(f"注意：{bad} 个回答裁判没判出来")


if __name__ == "__main__":
    main()
