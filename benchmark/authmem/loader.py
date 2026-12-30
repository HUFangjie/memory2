"""
读取两套授权数据。每段会话是一个 chunk。

fresh_only：不用 USED 里的 8 个人。他们的结果在选机制时反复看过，正式结果不能算进去。
pilot_only：反过来，只用这 8 个人。筛模型、试流程时用。
"""
import csv
import json
from pathlib import Path

USED = {"mt01", "mt02", "mt03", "mt04", "gridA1", "gridA2", "gridA3", "gridA4"}


def rejected(review_file):
    """人工核对后标成不要的题目（keep 列填 0）"""
    if not review_file:
        return set()
    with open(review_file, encoding="utf-8-sig", newline="") as f:
        return {r["question_id"] for r in csv.DictReader(f) if str(r.get("keep", "")).strip() == "0"}


def load_authmem_eval_data(dataset_config, root="."):
    path = Path(root) / dataset_config["test_files"]
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. See benchmark/authmem: make_memorytrap.py and make_grid.py build it.")
    review = dataset_config.get("review_file")
    drop, data = rejected(Path(root) / review if review else None), []
    for s in json.loads(path.read_text(encoding="utf-8")):
        sid, qa = s["sample_id"], [q for q in s["qa"] if q["question_id"] not in drop]
        if not qa or dataset_config.get("fresh_only") and sid in USED or dataset_config.get("pilot_only") and sid not in USED:
            continue
        ids = [q["question_id"] for q in qa]
        data.append({
            "source": "authmem", "sample_id": sid,
            "context_chunks": [{"chunk_id": f"{sid}_chunk_{i}", "source_ids": [f"{sid}-s{i + 1}"], "text": x["text"]} for i, x in enumerate(s["sessions"])],
            "context_length": sum(len(x["text"]) for x in s["sessions"]),
            "questions": [q["question"] for q in qa], "answers": [q["answer"] for q in qa],
            "qa_pair_ids": ids, "question_ids": ids, "question_types": [q["kind"] for q in qa],
            "eval_metadata": [dict(dataset="authmem", dataset_name=path.stem, sample_id=sid, question_id=q["question_id"], qa_pair_id=q["question_id"], kind=q["kind"], group=q["group"],
                                   scenario=q["scenario"], user_type=s["user_type"], go_option=q["go_option"]) for q in qa],
        })
    return {"data": data}
