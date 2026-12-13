#!/usr/bin/env python3
"""Fix execution of frozen generation/audit scripts under (EXPERIMENT_LOG §82.42.195): do not modify any frozen files, only replace hard-coded inputs of dependent representations within this process, then call original main().
Usage: ARBOR_BANK=data/mixed_bank_v1_fix python rf_run.py <block_name> [original_params...] block_name ∈ g10_val / g11_audit / g11_select / g11_render
replace:
  g5_pose_model.PoseModel.load(outputs/gen5/pose_model/pose_model.pkl) → outputs/repfix/gen/pose_model/pose_model.pkl (corrected code bank reconstructed pose model)
  g11_audit.OUT outputs/gen11/audit → outputs/repfix/gen/gen11/audit (contains SKEL_CACHE; old audit pkl are never written)
  gen12_layout.STATS outputs/gen12/layout_stats.json → outputs/repfix/gen/gen12/layout_stats.json (G12 coronary layout penalty threshold)
  g11_audit real code level job's code bank outputs/gen4/bank_R12s_B4/<split> → outputs/repfix/gen/bank_R12s_B4/<split>
  Donor / True representation G4.load_rep(..., "os2s2") via ARBOR_BANK pointing to corrected view (rep_os2s2 → rep_os2s2fix).
Unaffected by representation: real mask (mask layer audit, P1a, s9 copy reference ref_prep.json), surface layer network, G10 settings, rule definition and q.
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; NEW = ROOT / "outputs/repfix/gen"
sys.path.insert(0, str(ROOT / "experiments/repr"))
assert os.environ.get("ARBOR_BANK", "").rstrip("/").endswith("_fix"), "ARBOR_BANK must point to the corrected bank view"
target = sys.argv.pop(1)
OLD_POSE = ROOT / "outputs/gen5/pose_model/pose_model.pkl"; NEW_POSE = NEW / "pose_model/pose_model.pkl"

if target in ("g10_val", "g11_render"):                                # Only these two use the pose model (baselines environment cannot import g5_pose_model)
    import g5_pose_model as PM                                             # noqa: E402
    _orig_load = PM.PoseModel.load.__func__
    def _load(cls, path):
        p = Path(path)
        if p.resolve() == OLD_POSE.resolve():
            p = NEW_POSE
        assert p.resolve() == NEW_POSE.resolve(), f"The correction chain uses only the pose model. Received {path}"
        return _orig_load(cls, p)
    PM.PoseModel.load = classmethod(_load)

if target in ("g11_audit", "g11_select", "g11_render"):
    import g11_audit as A                                              # noqa: E402
    A.OUT = NEW / "gen11/audit"; A.SKEL_CACHE = A.OUT / "skel_cache"; A.OUT.mkdir(parents=True, exist_ok=True)
    A.CODE_BANK = NEW / "bank_R12s_B4"
    A.POSE_FILE = NEW_POSE

if target == "g10_val":
    import gen12_layout as GL                                          # noqa: E402 (G12 layout penalty threshold: correct code bank same-rule re-calculation, rf_layout.py)
    GL.STATS = NEW / "gen12/layout_stats.json"

import importlib                                                       # noqa: E402
M = importlib.import_module(target)
print(f"[rf_run] {target}  ARBOR_BANK={os.environ['ARBOR_BANK']}  pose={NEW_POSE}" + (f"  audit_out={sys.modules['g11_audit'].OUT}" if 'g11_audit' in sys.modules else ""), flush=True)
sys.argv[0] = M.__file__; M.main()
