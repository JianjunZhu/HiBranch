#!/usr/bin/env python3
"""修正表示 Test 拓扑符号（§82.42.196）：同 rf_topo.py val，但 --stage test，并把 Test 种子放行到 s300–s315（G12′ 冠脉 K = 16 用）。
不改冻结文件：rf_topo.py 的路径替换照原样执行，g5_topo_val.py 源码只换种子范围一处。"""
import sys
from pathlib import Path
sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
ROOT = Path(__file__).resolve().parents[2]; NEW = ROOT / "outputs/repfix/gen"
import g5_topo_prior_v3 as V3                                          # noqa: E402
V3.V1.BANK = NEW / "bank_R12s_B4" / "Train"; V3.V2.CAPF = NEW / "cap.json"; V3.OUT3 = NEW / "topo_prior_v3"
for m in (V3.V1, V3.V2):
    for k in ("OUT", "OUT2"):
        if hasattr(m, k):
            setattr(m, k, NEW / f"_unused_{m.__name__}_{k}")
assert "--stage" in sys.argv and sys.argv[sys.argv.index("--stage") + 1] == "test"
print(f"[rf_topo_test] BANK={V3.V1.BANK} CAPF={V3.V2.CAPF} OUT3={V3.OUT3}", flush=True)
SRC = Path(V3.__file__).parent / "g5_topo_val.py"; code = SRC.read_text(encoding="utf-8"); old = "else range(300, 307)), \"种子与阶段不匹配\""
assert code.count(old) == 1; sys.argv[0] = str(SRC)
exec(compile(code.replace(old, "else range(300, 316)), \"种子与阶段不匹配\""), str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
