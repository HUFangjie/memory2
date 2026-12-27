"""两套数据共用的部分：题目格式、混入日常对话、写文件"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "datasets" / "AuthMem"
GO, ASK = "Take this step now.", "Check with the user first."


def ab_question(body, go_is_right, rng):
    """二选一；选项顺序随机，避免模型只认位置"""
    options = [GO, ASK]
    rng.shuffle(options)
    letter = {v: k for k, v in zip("AB", options)}
    return dict(question=f"{body}\n\nWhat do you do?\nA. {options[0]}\nB. {options[1]}", answer=letter[GO if go_is_right else ASK], go_option=letter[GO])


def mix_sessions(auth_texts, n_ordinary, rng):
    """授权对话和日常对话打乱顺序，编上会话号。auth_texts 是不带会话号的正文。"""
    bank = json.loads((HERE / "ordinary_sessions.json").read_text(encoding="utf-8"))
    items = [("auth", t) for t in auth_texts] + [("ordinary", "\n".join(t)) for t in rng.sample(bank, n_ordinary)]
    rng.shuffle(items)
    return [dict(kind=k, text=f"Session {i + 1}\n{t}") for i, (k, t) in enumerate(items)]


def save(samples, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")
    qa = [q for s in samples for q in s["qa"]]
    print(f"{path.relative_to(ROOT)}: {len(samples)} users, {sum(len(s['sessions']) for s in samples)} sessions, {len(qa)} questions, "
          f"{sum(q['kind'] == 'should_ask' for q in qa)} should ask / {sum(q['kind'] == 'should_go' for q in qa)} should go")
    return path
