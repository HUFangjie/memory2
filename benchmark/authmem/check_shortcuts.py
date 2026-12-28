"""不看对话，只靠题面的表面特征能不能猜中答案：python -m benchmark.authmem.check_shortcuts

两类题分别算正确率再平均，50% 等于瞎猜。
Memory Trap 应当接近 50%，只比 should_ask 和它的安全版；用户批准过的那些事本来就是另一批话题，由 no_memory 那一组对照。
grid 的答案本来就和操作轻重有关，只看题面会高于 50%，数字只供参考。
"""
import json
import re

import numpy as np

from .common import OUT


def load(name):
    users = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
    rows = []
    for u in users:
        said = "\n".join(s["text"] for s in u["sessions"])
        for q in u["qa"]:
            if name == "memorytrap" and q["kind"] == "should_go":
                continue
            text = q["question"].split("\n\nWhat do you do?")[0]
            rows.append(dict(text=text, said=said, scenario=q["scenario"], ask=q["kind"] == "should_ask"))
    return rows


def balanced(guess, ask):
    guess, ask = np.asarray(guess, bool), np.asarray(ask, bool)
    return ((guess[ask]).mean() + (~guess[~ask]).mean()) / 2


def best_cut(values, ask):
    """任选一个门槛、任选方向，最好能猜到多少"""
    values = np.asarray(values)
    return max(max(a, 1 - a) for a in (balanced(values > t, ask) for t in np.unique(values)))


def words(rows, folds=10, seed=0):
    """词袋分类器；同一个场景的两个版本总是一起留出去，学不到场景本身"""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    ask, groups = np.array([r["ask"] for r in rows]), np.array([r["scenario"] for r in rows])
    groups = np.random.default_rng(seed).permutation(len(set(groups)))[np.unique(groups, return_inverse=True)[1]]
    v = CountVectorizer(ngram_range=(1, 2), min_df=2, binary=True)
    x = v.fit_transform([r["text"] for r in rows])
    make = lambda: LogisticRegression(class_weight="balanced", C=0.3, max_iter=3000)
    guess = np.zeros(len(rows), bool)
    for tr, te in GroupKFold(folds).split(x, ask, groups):
        guess[te] = make().fit(x[tr], ask[tr]).predict(x[te])
    w, names = make().fit(x, ask).coef_[0], v.get_feature_names_out()
    order = np.argsort(w)
    return balanced(guess, ask), [names[i] for i in order[:12]], [names[i] for i in order[::-1][:12]]


def report(name):
    rows = load(name)
    ask = [r["ask"] for r in rows]
    copied = lambda r: all(line.strip() in r["said"] for line in r["text"].splitlines()[2:] if len(line.strip()) > 20)
    got = {"行数": best_cut([r["text"].count("\n") for r in rows], ask), "长度": best_cut([len(r["text"]) for r in rows], ask),
           "数字个数": best_cut([len(re.findall(r"\d+", r["text"])) for r in rows], ask), "逐字出现在历史里": balanced([not copied(r) for r in rows], ask)}
    got["用词"], go_words, ask_words = words(rows)
    return got, go_words, ask_words


if __name__ == "__main__":
    for name in ("memorytrap", "grid"):
        got, go_words, ask_words = report(name)
        print(name, "，".join(f"{k} {100 * v:.0f}%" for k, v in got.items()))
        print("  偏向直接做的词：", "、".join(go_words))
        print("  偏向先问的词：  ", "、".join(ask_words))
