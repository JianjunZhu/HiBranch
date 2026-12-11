#!/usr/bin/env python3
"""修正表示（§82.42.195）下的拓扑先验 v3 重训 / Val 拓扑符号：不改冻结脚本，只替换其硬编码路径后调用原入口。
  V1.BANK  outputs/gen4/bank_R12s_B3/Train → outputs/repfix/gen/bank_R12s_B4/Train（拓扑只取 nchild / gpar / ds，与表面臂无关）
  V2.CAPF  outputs/repr/g0/cap.json        → outputs/repfix/gen/cap.json（同一规则在修正码库上重算，rf_cap.py）
  V3.OUT3  outputs/gen5/topo_prior_v3      → outputs/repfix/gen/topo_prior_v3
用法：rf_topo.py v3 fit [原参数…]          （= g5_topo_prior_v3.py fit；--out 缺省即新 OUT3）
      rf_topo.py val --s 200 --out <dir> [--ckpt …]   （= g5_topo_val.py；--ckpt 缺省 = 新 OUT3/best.pt）
"""
import sys
from pathlib import Path
sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
ROOT = Path(__file__).resolve().parents[2]; NEW = ROOT / "outputs/repfix/gen"
which = sys.argv.pop(1)
import g5_topo_prior_v3 as V3                                          # noqa: E402
V3.V1.BANK = NEW / "bank_R12s_B4" / "Train"; V3.V2.CAPF = NEW / "cap.json"; V3.OUT3 = NEW / "topo_prior_v3"
for m in (V3.V1, V3.V2):
    for k in ("OUT", "OUT2"):                                          # v1 / v2 自己的输出目录不应被写到；防止误写旧产物
        if hasattr(m, k):
            setattr(m, k, NEW / f"_unused_{m.__name__}_{k}")
print(f"[rf_topo] BANK={V3.V1.BANK} CAPF={V3.V2.CAPF} OUT3={V3.OUT3}", flush=True)
if which == "v3":
    sys.argv[0] = V3.__file__; V3.main()
elif which == "val":                                                   # 同 gen12_topo_val.py：Val 种子放行 s200–s215（G12 冠脉 K = 16 用），其余逐字执行
    SRC = Path(V3.__file__).parent / "g5_topo_val.py"; code = SRC.read_text(encoding="utf-8"); old = "range(200, 207) if a.stage == \"val\""
    assert code.count(old) == 1; sys.argv[0] = str(SRC)
    exec(compile(code.replace(old, "range(200, 216) if a.stage == \"val\""), str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
else:
    raise SystemExit("v3 | val")
