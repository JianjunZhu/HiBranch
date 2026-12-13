#!/usr/bin/env python3
"""Correct representation of Test topological symbol (§82.42.196): same as rf_topo.py val, but --stage test, and allow Test seed to pass to s300–s315 (G12′ coronary K = 16 used).
Do not modify frozen files: replace path of rf_topo.py as-is, modify only seed range in g5_topo_val.py source code."""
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
SRC = Path(V3.__file__).parent / "g5_topo_val.py"; code = SRC.read_text(encoding="utf-8"); old = "else range(300, 307)), \"Seed does not match the evaluation stage\""
assert code.count(old) == 1; sys.argv[0] = str(SRC)
exec(compile(code.replace(old, "else range(300, 316)), \"Seed does not match the evaluation stage\""), str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
