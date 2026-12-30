"""代替 main.py：参数一样，只是模型换成假的。test_waves.py 用它把 experiments.run 从头到尾走一遍。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.update(MEM0_TELEMETRY="False", OPENAI_API_KEY="EMPTY")

from experiments import run

run.use_bundled_tokenizer()

import main as entry
from fakes import FakeModel, fake_openai


class Patch:
    setattr = staticmethod(setattr)


if __name__ == "__main__":
    fake_openai(Patch, FakeModel())
    entry.main()
