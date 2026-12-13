#!/usr/bin/env python3
"""Fix the execution of frozen E4 script under Representation (EXPERIMENT_LOG §82.42.197, scheme reports/repfix_e3e4_plan.md Section 2): do not modify any frozen files, only replace hard-coded inputs of dependencies within this process, then call the original main().
Usage: ARBOR_BANK=data/mixed_bank_v1_fix python rf_e4.py <block> [original parameters...], <block> ∈ e4_attr / e4_read / e4_chain / e4_vt_rej
replace:
  code bank tree loading: g4_bank.load_tree: outputs/gen4/bank_R12s_B4/<split> → outputs/repfix/gen/bank_R12s_B4/<split> (corrected code bank); reading other code banks under outputs/gen4 always fails.
  e4_attr.OUT / STATS → outputs/repfix/e4 (real attributes, σ, code level targets recalculated on corrected code bank according to original rules).
  e4_read.RD / stats() / real_attrs() → outputs/repfix/e4 (readings, selection, interlacing).
  e4_vt_rej.OUT / RD → outputs/repfix/e4/vt (mask layer statistics mattr_stats / mtargets / mattrs_real are independent of representation and are copied from outputs/e4/vt by driver; this module only changes the output location of readings).
  e4_chain: The --ckpt, --pose-model, --topo-dir, and knobs' attr_targets/attr_stats in parameters must point to the corrected chain (assertion); donor refers to the view corrected via ARBOR_BANK.
Unaffected by representation: surface layer network R12s_B4, G10 / G9-1a settings, γ*, cap, sample position ↔ real case pairing, real mask, all outputs of VesselTok.
GPU: Set CUDA_VISIBLE_DEVICES=<physical card> before command, --gpu uses the same physical card number (pin_gpu will be overridden by --gpu).
"""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; NEW = ROOT / "outputs/repfix/e4"; GEN = ROOT / "outputs/repfix/gen"
sys.path.insert(0, str(ROOT / "experiments/repr"))
assert os.environ.get("ARBOR_BANK", "").rstrip("/").endswith("_fix"), "ARBOR_BANK must point to the corrected bank view"
target = sys.argv.pop(1)
assert target in ("e4_attr", "e4_read", "e4_chain", "e4_vt_rej"), target
if target == "e4_chain":                                               # GPU binding: g5_sample's import chain binds to --gpu before importing torch, so torch must not be imported here
    i = sys.argv.index("--gpu"); g = sys.argv[i + 1]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == g, f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} with --gpu {g} mismatch"

    def val(k):
        return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    assert val("--ckpt") == "outputs/repfix/gen/train/TA03/best.pt", val("--ckpt")
    assert val("--pose-model") == "outputs/repfix/gen/pose_model/pose_model.pkl", val("--pose-model")
    assert val("--topo-dir") == "outputs/repfix/gen/val/topo/s200", val("--topo-dir")
    kn = json.loads(val("--knobs") or "{}")
    if "attr" in kn:
        assert kn["attr_targets"].startswith("outputs/repfix/e4/") and kn["attr_stats"].startswith("outputs/repfix/e4/"), kn
    for k in ("--targets", "--from", "--from-pre", "--choice", "--out"):
        v = val(k)
        assert v is None or v.startswith("outputs/repfix/e4"), (k, v)
    import g5_sample                                                   # # noqa: F401,E402 (complete card binding first)

import g4_bank as GB                                                   # noqa: E402
OLDB, NEWB = str(ROOT / "outputs/gen4/bank_R12s_B4"), str(GEN / "bank_R12s_B4")
_load_tree = GB.load_tree


def load_tree(path):
    p = str(path) if str(path).startswith("/") else str(ROOT / path)
    if p.startswith(OLDB):
        p = p.replace(OLDB, NEWB, 1)
    assert not p.startswith(str(ROOT / "outputs/gen4")), f"The corrected pipeline cannot read the original code bank: {path}"
    assert p.startswith(NEWB) and Path(p).exists(), p
    return _load_tree(p)


GB.load_tree = load_tree
import g4_common as G4                                                 # noqa: E402
G4.GB.load_tree = load_tree
NEW.mkdir(parents=True, exist_ok=True)
rep = dict(ARBOR_BANK=os.environ["ARBOR_BANK"], bank=NEWB)

if target in ("e4_attr", "e4_read", "e4_chain"):
    import e4_attr as EA                                               # noqa: E402
    EA.OUT = NEW; EA.STATS = NEW / "attr_stats.json"; rep.update(e4_attr_OUT=str(EA.OUT), STATS=str(EA.STATS))
if target == "e4_read":
    import e4_read as ER                                               # noqa: E402
    ER.RD = NEW / "read"
    ER.stats = lambda: json.loads((NEW / "attr_stats.json").read_text())["by_anat"]
    ER.real_attrs = lambda which="sel_ref": json.loads((NEW / f"attrs_real_{which}.json").read_text())["attrs"]
    rep.update(RD=str(ER.RD))
if target == "e4_vt_rej":
    import e4_vt_rej as VR                                             # noqa: E402
    VR.OUT = NEW / "vt"; VR.RD = VR.OUT / "read"; rep.update(vt_OUT=str(VR.OUT))
    for f in ("mattr_stats.json", "mtargets_val.json", "mattrs_real_val.json"):
        assert (VR.OUT / f).exists(), f"missing {VR.OUT / f}(Driver should be copied from outputs/e4/vt)"

import importlib                                                       # noqa: E402
M = importlib.import_module(target)
print(f"[rf_e4] {target} " + " ".join(f"{k}={v}" for k, v in rep.items()), flush=True)
sys.argv[0] = M.__file__; M.main()
