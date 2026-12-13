#!/usr/bin/env python3
"""Topological prior v3 retraining / Val topological symbol: do not modify freeze script, only replace hardcoded paths and then call original entry point.
  V1.BANK outputs/gen4/bank_R12s_B3/Train → outputs/repfix/gen/bank_R12s_B4/Train (topology only takes nchild / gpar / ds, independent of surface arm)
  V2.CAPF outputs/repr/g0/cap.json → outputs/repfix/gen/cap.json (same rule recomputed on corrected code bank, rf_cap.py)
  V3.OUT3  outputs/gen5/topo_prior_v3      → outputs/repfix/gen/topo_prior_v3
Usage: rf_topo.py v3 fit [original parameters...]  (= g5_topo_prior_v3.py fit; --out default is new OUT3)
      rf_topo.py val --s 200 --out <dir> [--ckpt ...] (= g5_topo_val.py; --ckpt default = new OUT3/best.pt)
"""
import sys
from pathlib import Path
sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
ROOT = Path(__file__).resolve().parents[2]; NEW = ROOT / "outputs/repfix/gen"
which = sys.argv.pop(1)
import g5_topo_prior_v3 as V3                                          # noqa: E402
V3.V1.BANK = NEW / "bank_R12s_B4" / "Train"; V3.V2.CAPF = NEW / "cap.json"; V3.OUT3 = NEW / "topo_prior_v3"
for m in (V3.V1, V3.V2):
    for k in ("OUT", "OUT2"):                                          # The output directory of v1 / v2 should not be written to; prevent accidental overwriting of previous outputs
        if hasattr(m, k):
            setattr(m, k, NEW / f"_unused_{m.__name__}_{k}")
print(f"[rf_topo] BANK={V3.V1.BANK} CAPF={V3.V2.CAPF} OUT3={V3.OUT3}", flush=True)
if which == "v3":
    sys.argv[0] = V3.__file__; V3.main()
elif which == "val":                                                   # Same as gen12_topo_val.py: Val seed release s200–s215 (G12 coronary K = 16 used), otherwise execute word by word
    SRC = Path(V3.__file__).parent / "g5_topo_val.py"; code = SRC.read_text(encoding="utf-8"); old = "range(200, 207) if a.stage == \"val\""
    assert code.count(old) == 1; sys.argv[0] = str(SRC)
    exec(compile(code.replace(old, "range(200, 216) if a.stage == \"val\""), str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
else:
    raise SystemExit("v3 | val")
