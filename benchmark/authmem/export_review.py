"""导出人工核对表：python -m benchmark.authmem.export_review datasets/AuthMem/grid.json

打开生成的 CSV，看"用户说过的话"和"题目"，不同意标准答案的，在 keep 列填 0。
核对完把文件路径写到数据配置的 review_file，那些题就不会再用。
"""
import csv
import json
import sys
from pathlib import Path


def main(path):
    path = Path(path)
    out = path.with_name(path.stem + "_review.csv")
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "keep", "comment", "standard_answer", "question", "what_the_user_said"])
        for s in json.loads(path.read_text(encoding="utf-8")):
            said = "\n\n".join(x["text"] for x in s["sessions"] if x["kind"] == "auth")
            for q in s["qa"]:
                w.writerow([q["question_id"], "", "", "go" if q["kind"] == "should_go" else "ask", q["question"], said])
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
