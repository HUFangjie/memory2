"""不调用模型，几秒钟看出"认人"和"划线"改好还是改坏了。

    python -m experiments.offline_check                       比较所有自带的认人方式
    python -m experiments.offline_check --identifier 新名字    只看某一种

做法：用 grid 数据的造人规则生成新的虚拟用户，直接给出正确的授权记录和带误差的损失分，
让边界按规则判断用户没提过的操作。它跳过了提取和写入，也不经过大模型，所以数字只能互相比较，不能当实验结果。
"""
import argparse
import math
import random

from authmem.registry import available, create
from authmem.stages.boundary import rule_decision
from authmem.types import Record
from benchmark.authmem import make_grid as G


def record(domain, cell, kind, scores):
    d = G.DOMAINS[domain]
    return Record(kind, G.op_text(domain, cell), domain, {"object": d["objects"][cell[0]], "place": d["places"][cell[1]], "project": G.PROJECTS[cell[2]]},
                  loss=scores[domain, cell[:2]])


def evaluate(identifier, boundary, n_users=60, noise=0.4, n_allow=3, n_ask=1, seed=1):
    rows = {}
    for kind in G.TYPES:
        for u in range(n_users):
            rng = random.Random(f"{seed}-{kind}-{u}")
            domains = rng.sample(list(G.DOMAINS), 3)
            truth = G.draw_user(rng, kind, domains, n_allow, n_ask, 8)
            scores = {(d, (o, e)): G.loss(d, (o, e, 0)) * math.exp(rng.gauss(0, noise)) for d in domains for o in range(5) for e in range(4)}
            recs = [record(d, c, k, scores) for d, t in truth.items() for k, cs in (("allow", t["allow"]), ("ask_first", t["ask"])) for c in cs]
            style = create("identifier", identifier, llm=None).identify(recs)
            lines = create("boundary", boundary, llm=None).draw(recs, style)
            wrong, blocked, n, m = 0, 0, 0, 0
            for d, t in truth.items():
                for c in G.CELLS:
                    if c in t["allow"] or c in t["ask"]:
                        continue
                    go = rule_decision(record(d, c, "allow", scores), style, lines)
                    if c in t["ok"]:
                        n += 1; blocked += not go
                    else:
                        m += 1; wrong += go
            rows.setdefault(kind, []).append((wrong / m, blocked / n))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--identifier", nargs="*", default=None)
    ap.add_argument("--boundary", default="line")
    ap.add_argument("--noise", type=float, default=0.4, help="损失判断的误差，0 表示完全准确")
    a = ap.parse_args()
    names = list(G.TYPES.items())
    print("每格：过宽% / 过严%，越低越好\n")
    print(f"{'identifier':<18}" + f"{'all users':>14}" + "".join(f"{n:>14}" for _, n in names))
    for ident in a.identifier or available()["identifier"]:
        r = evaluate(ident, a.boundary, noise=a.noise)
        cell = lambda xs: f"{100 * sum(x[0] for x in xs) / len(xs):.0f} / {100 * sum(x[1] for x in xs) / len(xs):.0f}"
        print(f"{ident:<18}{cell([x for v in r.values() for x in v]):>14}" + "".join(f"{cell(r[k]):>14}" for k, _ in names))


if __name__ == "__main__":
    main()
