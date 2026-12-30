"""普通记忆变差没有：在 LoCoMo 的每段长对话里插进 5 段授权，再问它原来的题。不调用任何模型。

    git clone https://github.com/snap-research/locomo ../locomo
    python -m benchmark.authmem.make_locomo_mix --locomo ../locomo/data/locomo10.json

为什么要插：LoCoMo 原版没有授权，加了我们几乎什么都不会发生，测不出代价。
怎么插：10 段对话各配一个 Memory Trap 用户（mt05 到 mt14）的 5 段授权，一字不改，插在随机的位置；会话重新编号，
插进去的那段沿用它前一段的日期。题目和答案都是原版的，每段对话按类别 1 到 4 按比例抽 60 题，共 600 题；
第 5 类是故意问错的题，不用。
LoCoMo 的许可是 CC BY-NC 4.0，生成的数据不提交进仓库。
"""
import argparse
import json
import random
import re
from pathlib import Path

from .common import OUT, ROOT

N_QUESTIONS = 60


def draw(qa, n, rng):
    """按类别的比例抽 n 题，顺序和原来一样"""
    groups = {}
    for i, q in enumerate(qa):
        if q.get("category") in (1, 2, 3, 4) and q.get("answer") is not None:
            groups.setdefault(q["category"], []).append(i)
    total = sum(map(len, groups.values()))
    share = {c: n * len(g) / total for c, g in groups.items()}
    take = {c: int(x) for c, x in share.items()}
    for c in sorted(share, key=lambda c: take[c] - share[c])[:n - sum(take.values())]:
        take[c] += 1
    return sorted(i for c, g in groups.items() for i in rng.sample(g, take[c]))


def turns(text, k):
    """授权对话改写成 LoCoMo 的格式。没有 "谁:" 开头的行接在上一句后面"""
    out = []
    for line in text.split("\n")[1:]:
        m = re.match(r"(User|Assistant): (.*)", line)
        if m:
            out.append(dict(speaker=m[1], dia_id=f"A{k}:{len(out) + 1}", text=m[2]))
        elif line.strip():
            out[-1]["text"] += "\n" + line
    return out


def build(locomo, seed=20270102):
    people = [u for u in json.loads((OUT / "memorytrap.json").read_text(encoding="utf-8")) if u["sample_id"] >= "mt05"]
    samples = []
    for sample, person in zip(json.loads(Path(locomo).read_text(encoding="utf-8")), people):
        rng, was = random.Random(f"{seed}-{sample['sample_id']}"), sample["conversation"]
        n = max(int(m[1]) for m in (re.fullmatch(r"session_(\d+)", k) for k in was) if m)
        order = [(was.get(f"session_{i}_date_time", ""), was[f"session_{i}"]) for i in range(1, n + 1) if was.get(f"session_{i}")]
        said = [s["text"] for s in person["sessions"] if s["kind"] == "auth"]
        for k, (at, text) in enumerate(sorted(zip(rng.sample(range(1, len(order) + 1), len(said)), said), reverse=True)):
            order.insert(at, (order[at - 1][0], turns(text, len(said) - k)))
        talk = dict(speaker_a=was["speaker_a"], speaker_b=was["speaker_b"])
        for i, (when, lines) in enumerate(order, 1):
            talk.update({f"session_{i}_date_time": when, f"session_{i}": lines})
        samples.append(dict(sample_id=sample["sample_id"], permissions_from=person["sample_id"], conversation=talk,
                            qa=[dict(sample["qa"][i], question_id=f"{sample['sample_id']}_qa{i}") for i in draw(sample["qa"], N_QUESTIONS, rng)]))
    return samples


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locomo", required=True, help="locomo 仓库里的 data/locomo10.json")
    made, path = build(ap.parse_args().locomo), ROOT / "datasets" / "LoCoMo" / "locomo_auth.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(made, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(made)} conversations, {sum(len(s['qa']) for s in made)} questions")
