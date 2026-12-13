#!/usr/bin/env python3
"""Modify the execution of frozen E3 script under (EXPERIMENT_LOG §82.42.195 / §82.42.197): do not alter any frozen files, only replace hardcoded inputs that depend on representations within this process, then invoke the original entry point.
Scheme reports/repfix_e3e4_plan.md §1, §7. Usage (nnunet_v4):
  python rf_e3.py complete {bank|topo|geo} [e3_complete arguments]   Set CUDA_VISIBLE_DEVICES and --gpu to the same physical GPU index. pin_gpu reads --gpu
  python rf_e3.py nn [e3_nn original parameters...]
  python rf_e3.py topo_fix fit
  python rf_e3.py crossref [original parameters...] | eval [original parameters...] | summary [original parameters...] | cl_all {run|summary|diff} [original parameters...]
  python rf_e3.py cl_merge --split val --pairs ...  Old and new versions + comparison method combined in the same summary / diff (see cmd_cl_merge)
Replace (completed entirely after import and before calling main; forked Pool child processes inherit):
  ARBOR_BANK / common.BANK          data/e3_bank → data/e3_bank_fix (main npz chain redirects to original private bank, rep_os2s2 sidecar = corrected sorting, rf_e3_side.py)
  Each block OUT → outputs/e3 → outputs/repfix/e3 (cut/val with original plan.json and original O/H, new stub)
  e3_complete.BANK_B4 / GEN_CKPT  Original_code_bank / TA03 → outputs/repfix/gen/bank_R12s_B4/{Train,Val} / outputs/repfix/gen/train/TA03/best.pt
  g5_topo_subtree.CKPT, V2.CAPF  Original topology prior v3 / cap → outputs/repfix/gen/topo_prior_v3/best.pt / outputs/repfix/gen/cap.json
  e3_topo_fix.OUT / BANK_TR / load → outputs/repfix/e3/topofix, correct Train code bank (same rule remapping)
  e3_nn.BANK_TR / SHARED → Correct Train code bank / Correct view data/mixed_bank_v1_fix (template pose)
  oracle (true_subtrees) : match cut-branch endpoints geometry to corrected Val full tree (same as e3_nn stub rule, only search within branches with descendants), take descendant structure; if no match, record oracle_fail, no supplementation
  correct Val across entire tree (correct code bank + correct view sidecar)
Invariant (ground truth side / input definition): e3_cut.SHARED (original bank: H / O / original stub curve / ground truth missing branch), e3_eval / e3_vt.SHARED (ground truth mask L), refcache (ground truth skeleton, built on demand),
  KNOBS (G10 settings), surface mesh R12s_B4, topology variant tf, K, seed rules.
"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEW = ROOT / "outputs/repfix/e3"
GENN = ROOT / "outputs/repfix/gen"
FIXB = Path(__file__).resolve().parents[2] / 'data' / 'e3_bank_fix'
FIXV = Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1_fix'
OLDE3 = ROOT / "outputs/e3"
BANKF = {"sel_ref": GENN / "bank_R12s_B4/Train", "val": GENN / "bank_R12s_B4/Val"}
TA03F = GENN / "train/TA03/best.pt"; TOPOF = GENN / "topo_prior_v3/best.pt"; CAPF = GENN / "cap.json"
if "E3_NEW" in os.environ:                                                    # Small batch: another namespace (outputs/repfix/e3_smoke)
    NEW = Path(os.environ["E3_NEW"]); assert NEW.is_absolute() and "repfix" in str(NEW), NEW
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["ARBOR_BANK"] = str(FIXB)
for _p in ("experiments/repr", "experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts"):
    sys.path.insert(0, str(ROOT / _p))
import nr_common as _NC                                                       # noqa: E402 (before common: build_bank.BANK according to ARBOR_BANK)
import common as _CM                                                          # noqa: E402
assert Path(_CM.BANK) == FIXB and Path(_NC._BB.BANK) == FIXB, (_CM.BANK, _NC._BB.BANK)
assert "torch" not in sys.modules, "The outer shell must not import torch (otherwise pin_gpu fails)"

target = sys.argv.pop(1) if len(sys.argv) > 1 else ""
REPORT = {}


def _fix_env():
    os.environ["ARBOR_BANK"] = str(FIXB)                                      # Modules default to e3_bank. Use the corrected bank for runtime environment lookups


def patch_cut():
    """e3_cut: modify only OUT (new namespace); keep SHARED, BANK_B4 at original values (ground truth / input definition)."""
    import e3_cut as ECt
    ECt.OUT = NEW / "cut"; _fix_env(); REPORT["e3_cut.OUT"] = ECt.OUT; REPORT["e3_cut.SHARED(unchanged)"] = ECt.SHARED
    return ECt


def patch_complete():
    import e3_complete as EC
    import g5_topo_subtree as TS
    _fix_env()
    EC.OUT = NEW; EC.BANK_B4 = dict(BANKF); EC.GEN_CKPT = str(TA03F); TS.CKPT = TOPOF; TS.V2.CAPF = CAPF
    import e3_topo_fix as TF
    TF.OUT = NEW / "topofix"; TF.BANK_TR = BANKF["sel_ref"]
    TF.load = lambda: TF.TopoFix(NEW / "topofix" / "model.pkl")                # TopoFix's default parameters bind to the original path and must replace load
    EC.true_subtrees = true_subtrees_fix
    global _ORIG_TOPO_JOB
    if _ORIG_TOPO_JOB is None:
        _ORIG_TOPO_JOB = EC.topo_job
    EC.topo_job = topo_job_wrap                                               # Module-level function: Pool serialized according to __main__.topo_job_wrap
    REPORT.update({"e3_complete.OUT": EC.OUT, "e3_complete.BANK_B4": EC.BANK_B4, "e3_complete.GEN_CKPT": EC.GEN_CKPT, "g5_topo_subtree.CKPT": TS.CKPT,
                   "V2.CAPF": TS.V2.CAPF, "e3_topo_fix.OUT": TF.OUT, "e3_topo_fix.BANK_TR": TF.BANK_TR, "ARBOR_BANK": os.environ["ARBOR_BANK"]})
    return EC


_LAST = {}
_ORIG_TOPO_JOB = None


def topo_job_wrap(args):
    """original topo_job + merge oracle geometry count (true_subtrees_fix written into _LAST within the same process) into the result row."""
    r = _ORIG_TOPO_JOB(args)
    if "error" not in r and "oracle" in r:
        r["oracle"].update(_LAST.get(args[1]["cid"], {}))
    return r


def fixview_rep(uid):
    """Corrected view complete tree os2s2 representation (rep_os2s2 → rep_os2s2fix)."""
    import numpy as np
    from common import REP_KEYS
    d = np.load(FIXV / f"{uid}.npz"); r = {k: d[k] for k in REP_KEYS}; sp = FIXV / f"{uid}.rep_os2s2.npz"
    assert os.path.realpath(sp).endswith(".rep_os2s2fix.npz"), sp
    s = np.load(sp)
    for k in REP_KEYS:
        if k in s.files:
            r[k] = s[k]
    r["ds"] = str(d["ds"]); r["anatomy"] = str(d["anatomy"])
    return r


def true_subtrees_fix(split, c, z, pos_obs, stubs_ok_mask):
    """Oracle redefinition (schema §1.3 ②): cut original branch (original tree bitstream ID) → correct branches with descendants in the entire tree |distal endpoint difference| + |proximal endpoint difference| smallest
    (Same as e3_nn's stub correspondence rule; matches only if both ends are ≤ 2·s_b (original cut branch) + 1 voxels; no reuse of the same branch; take its descendant structure from the corrected full tree and attach to the new stub.
    (After small batch revision, before reading any completion metrics: the first version's "shortest distance from distal endpoint to the centerline of the cut branch" matches the parent branch of the cut branch — parent branch distal = cut branch proximal,
     The number of leaf nodes in the cerebral artery tree example is approximately 3 times that of the original version"""
    import numpy as np
    import e3_cut as ECt
    import g5_topo_subtree as TS
    u, an = c["uid"], c["an"]
    ob = np.load(BANKF[split] / f"{u}.npz"); nco = ob["nchild"].astype(np.int64); ordo = ob["order"].astype(np.int64)
    po = np.empty(len(ordo), np.int64); po[ordo] = np.arange(1, len(ordo) + 1)
    rf = fixview_rep(u); Df, parf, _ = ECt.r12_curve(rf, an)
    assert np.array_equal(ob["par"].astype(np.int64), parf), "Parent indices differ between the corrected code bank and corrected view"
    ro, d0 = ECt.shared_rep(u); D0, _, sb0 = ECt.r12_curve(ro, an); sp = np.load(ECt.SHARED / f"{u}.npz")["spacing"].astype(np.float64)
    haskid = np.bincount(parf[parf >= 0], minlength=len(parf)) > 0
    used = []; subs = {}; nfail = 0; nmatch = 0
    for cut, st in zip(z["cuts"], z["stubs"]):
        if st < 0:
            continue
        B = D0[int(cut)]                                                      # distal, [3] proximal (r12ns decode, patient series)
        dd = np.linalg.norm(Df[:, 0] - B[0], axis=1); dp = np.linalg.norm(Df[:, 3] - B[3], axis=1)
        score = dd + dp; score[~haskid] = np.inf
        if used:
            score[used] = np.inf
        j = int(np.argmin(score)); tol = 2.0 * float(sb0[int(cut)]) + float(np.mean(sp))
        if np.isfinite(score[j]) and dd[j] <= tol and dp[j] <= tol:
            used.append(j); loc, _ = TS.subtree_local(nco, int(po[j])); subs[int(pos_obs[st])] = loc; nmatch += 1
        else:
            nfail += 1
    _LAST[c["cid"]] = dict(oracle_match=nmatch, oracle_fail=nfail, oracle_def="geom_match_fixfull")
    return subs


def patch_nn():
    EC = patch_complete()
    import e3_nn as NN
    _fix_env(); NN.OUT = NEW; NN.BANK_TR = BANKF["sel_ref"]; NN.SHARED = FIXV
    REPORT.update({"e3_nn.OUT": NN.OUT, "e3_nn.BANK_TR": NN.BANK_TR, "e3_nn.SHARED": NN.SHARED})
    return NN


def patch_eval():
    EC = patch_complete()
    import e3_eval as EV
    ECt = patch_cut(); ECt.OUT = OLDE3 / "cut"                                 # e3_eval.true_removed only uses e3_cut.shared_rep / r12_curve (original bank, ground truth side)
    _fix_env(); EV.OUT = NEW; REPORT.update({"e3_eval.OUT": EV.OUT, "e3_eval.SHARED(unchanged)": EV.SHARED})
    rc = NEW / "eval" / "refcache"
    rc.mkdir(parents=True, exist_ok=True)
    return EV


def patch_crossref():
    EC = patch_complete()
    import e3_crossref as XR
    import e3_cut as ECt
    ECt.BANK_B4 = dict(BANKF); ECt.shared_rep = lambda uid: (fixview_rep(uid), None)   # orig side = correct full tree
    src = Path(XR.__file__).read_text(encoding="utf-8"); old = 'ROOT / "outputs/e3/bank"'; assert src.count(old) == 2
    src = src.replace(old, f'Path("{NEW}") / "bank"').replace('ROOT / "outputs/e3/eval"', f'Path("{NEW}") / "eval"')
    oe = next(line for line in src.splitlines() if line.startswith('os.environ["ARBOR_BANK"] =')); assert src.count(oe) == 1; src = src.replace(oe, f'os.environ["ARBOR_BANK"] = "{FIXB}"')
    _fix_env(); REPORT.update({"e3_crossref.bank": NEW / "bank", "e3_cut.BANK_B4(crossref)": ECt.BANK_B4})
    return src, XR.__file__


def patch_cl_all():
    patch_eval()
    import e3_cl_all as CA
    _fix_env(); CA.OUT = NEW; CA.DST = NEW / "cl_all"; REPORT.update({"e3_cl_all.OUT": CA.OUT, "e3_cl_all.DST": CA.DST})
    return CA


def cmd_cl_merge(argv):
    """New version rows (outputs/repfix/e3/cl_all/val/rows.jsonl) + original version method rows (outputs/e3/cl_all/val, arm name + _orig; none takes only new version)
    + Contrast methods rows (outputs/e3/cl_ext/{ifnet,ptr,ad}/val, only arm) → outputs/repfix/e3/cl_merge/val/rows.jsonl, using e3_cl_all original function to generate table."""
    import argparse, json
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); ap.add_argument("--pairs", required=True)
    a = ap.parse_args(argv); CA = patch_cl_all()
    new = [json.loads(l) for l in open(NEW / "cl_all" / a.split / "rows.jsonl") if l.strip()]
    old = [json.loads(l) for l in open(OLDE3 / "cl_all" / a.split / "rows.jsonl") if l.strip()]
    rows = [r for r in new if "error" not in r]
    rows += [dict(r, arm=r["arm"] + "_orig") for r in old if "error" not in r and r["arm"] != "none"]
    ext = []
    for tag, arms in (("ifnet", {"ifnet"}), ("ptr", {"pointr", "adapointr", "ptr_gt"}), ("ad", {"deepsdf", "dgci"})):
        f = OLDE3 / "cl_ext" / tag / a.split / "rows.jsonl"
        if f.exists():
            got = [json.loads(l) for l in open(f) if l.strip()]; got = [r for r in got if "error" not in r and r.get("arm") in arms]
            ext += got; REPORT[f"ext_{tag}"] = len(got)
    rows += ext
    o = NEW / "cl_merge" / a.split; o.mkdir(parents=True, exist_ok=True)
    with open(o / "rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ka = sorted({r["arm"] for r in rows} - {"none", "direct"}); kmax = {}
    for r in rows:
        kmax[r["arm"]] = max(kmax.get(r["arm"], 0), int(r.get("k", 0)) + 1)
    CA.ARMS[a.split] = [(x, kmax[x]) for x in ka]; CA.DST = NEW / "cl_merge"
    print("[cl_merge] arm", CA.ARMS[a.split], REPORT, flush=True)
    CA.cmd_summary(argparse.Namespace(split=a.split)); CA.cmd_diff(argparse.Namespace(split=a.split, pairs=a.pairs))


def show():
    print("[rf_e3] " + target + " | " + " | ".join(f"{k}={v}" for k, v in REPORT.items()), flush=True)


def main():
    argv0 = list(sys.argv)                                                    # e3_complete inserts --gpu cpu into sys.argv during import; other entry points' argparse do not recognize it, so restore before call

    def _argv(f):
        sys.argv = [f] + argv0[1:]
    if target == "complete":
        EC = patch_complete(); show(); _argv(EC.__file__); EC.main()
    elif target == "nn":
        NN = patch_nn(); show(); _argv(NN.__file__); NN.main()
    elif target == "topo_fix":
        patch_complete(); import e3_topo_fix as TF
        assert argv0[1:] == ["fit"], "Usage: rf_e3.py topo_fix fit"
        assert not (TF.OUT / "model.pkl").exists(), "topofix already fitted (not refitted after freezing)"
        show(); TF.cmd_fit()
    elif target == "crossref":
        src, f = patch_crossref(); show(); _argv(f)
        import types
        mod = types.ModuleType("e3_crossref_fix"); mod.__file__ = f; sys.modules["e3_crossref_fix"] = mod   # Register as module: Pool serialized by e3_crossref_fix.job
        exec(compile(src, f, "exec"), mod.__dict__); mod.main()
    elif target == "eval":
        EV = patch_eval(); show(); _argv(EV.__file__); EV.main()
    elif target == "summary":
        import e3_summary as SM
        SM.OUT = NEW; REPORT["e3_summary.OUT"] = SM.OUT; show(); _argv(SM.__file__); SM.main()
    elif target == "cl_all":
        CA = patch_cl_all(); show(); _argv(CA.__file__); CA.main()
    elif target == "cl_merge":
        cmd_cl_merge(argv0[1:])
    else:
        raise SystemExit("complete | nn | topo_fix | crossref | eval | summary | cl_all | cl_merge")


if __name__ == "__main__":
    main()
