#!/usr/bin/env python3
"""Measure generated masks on the reference grid and load comparison metrics."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
PYB = sys.executable
RV = "cap"
FREEZE = ROOT / "outputs/gen4/FREEZE_G4.json"
MAIN_AN = ("airway", "pulmonary", "coronary", "liver")


def jload(p):
    return json.loads(Path(p).read_text())


def jdump(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(p.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8"); tmp.replace(p)


def records(gen_dir):
    """samples_s*.jsonl → {sid: row} (take last row for same sid)."""
    out = {}
    for f in sorted(Path(gen_dir).glob("samples_s*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line); out[r["sid"]] = r
    return out


# =================================================================================================
# measure
# =================================================================================================
def cmd_measure(a):
    what = [f"gen:{a.gen_dir}:u_{m}" for m in a.modes.split(",")]
    cmd = [PYB, str(ROOT / "experiments/repr/gen_eval.py"), "measure", *what, "--meas-dir", str(Path(a.gen_dir) / "meas"), "--workers", str(a.workers)]
    print(" ".join(cmd), flush=True); subprocess.run(cmd, check=True)


# =================================================================================================
# gen-sel / gen-val (G1.x generation metric)
# =================================================================================================
def _g1x():
    os.environ.pop("G12_ARMS", None); os.environ.pop("G12_TAG", None)
    import g1_eval as V
    import gen_eval as E
    import g0_common as G
    return None, V, E, G


# =================================================================================================
# surface (surface layer correspondence)
# =================================================================================================




if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["measure"])
    ap.add_argument("--gen-dir", type=Path, required=True)
    ap.add_argument("--modes", default="sample")
    ap.add_argument("--workers", type=int, default=12)
    cmd_measure(ap.parse_args())
