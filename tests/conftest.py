import os
import sys
from pathlib import Path

os.environ["MEM0_TELEMETRY"] = "False"                                 # 要在导入 mem0 之前设好
ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
