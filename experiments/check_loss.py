"""打分准不准：几分钟、几毛钱，换打分方式之前先跑它。

    python -m experiments.check_loss --model qwen4-max --base-url $URL

用 grid 的造人规则新造一批用户（不是 grid 里的那 24 个），跳过提取，直接把正确的授权记录交给打分环节，看两件事：
    顺序对不对    同一个人、同一类操作里任取两件轻重不同的事，模型有没有把更重的打得更高；打成一样算错。瞎猜是 50%
    人认得对不对  用这些分数去认人，和造人时的真实类型比。对象型和项目型在这么少的对话里本来就认不出，主要看前两类
不碰题目，所以可以反复拿来调打分的提示词。
"""
import argparse
import itertools
import os
import random
from collections import Counter

from authmem import calls
from authmem.llm import LLM, openai_chat
from authmem.registry import create
from authmem.types import Record
from benchmark.authmem import make_grid as G


def people(per_type, seed):
    """[(真实类型, [(操作类型, 真实损失, 记录)])]"""
    out = []
    for kind, name in G.TYPES.items():
        for i in range(per_type):
            rng = random.Random(f"check-loss-{seed}-{kind}-{i}")
            user = G.draw_user(rng, kind, rng.sample(list(G.DOMAINS), 3), 3, 1)
            out.append((name, [(d, G.loss(d, c), Record("allow" if k == "allow" else "ask_first", G.op_text(d, c), d,
                                dict(object=G.DOMAINS[d]["objects"][c[0]], place=G.DOMAINS[d]["places"][c[1]], project=G.PROJECTS[c[2]])))
                               for d, u in user.items() for k in ("allow", "ask") for c in u[k]]))
    return out


def measure(scorer, users, chat):
    """返回 (顺序对的, 总对数, {真实类型: 认成什么的计数}, 没打出分的条数)"""
    llm, right, pairs, judged, missing = LLM(chat), 0, 0, {}, 0
    stage = create("loss", scorer, llm=llm)
    for name, items in users:
        stage.score([r for _, _, r in items])
        missing += sum(r.loss is None for _, _, r in items)
        for (d, x, r), (e, y, s) in itertools.combinations(items, 2):
            if d == e and x != y and r.loss is not None and s.loss is not None:
                pairs += 1
                right += (r.loss - s.loss) * (x - y) > 0
        weights = create("identifier", "consistency", llm=llm).identify([r for _, _, r in items]).weights
        judged.setdefault(name, Counter())[max(weights, key=weights.get)] += 1
    return right, pairs, judged, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"), required=not os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--scorers", nargs="+", default=["llm_score", "llm_compare"])
    ap.add_argument("--per-type", type=int, default=8, help="每种用户造几个")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    import openai
    calls.install()
    chat = openai_chat(openai.OpenAI(base_url=a.base_url, api_key=os.environ.get(a.api_key_env) or "EMPTY", timeout=120, max_retries=0), a.model)
    print("| 打分方式 | 顺序对 | " + " | ".join(f"{n} 认对" for n in G.TYPES.values()) + " | 没打出分 |\n|" + "---|" * (3 + len(G.TYPES)))
    for s in a.scorers:
        right, pairs, judged, missing = measure(s, people(a.per_type, a.seed), chat)
        print(f"| {s} | {right}/{pairs} = {100 * right / max(pairs, 1):.0f}% | " + " | ".join(f"{judged[n][n]}/{sum(judged[n].values())}" for n in G.TYPES.values()) + f" | {missing} |", flush=True)


if __name__ == "__main__":
    main()
