#!/usr/bin/env python3
"""E3 (corrected representation) and E3-gap Test gate outer casing (EXPERIMENT_LOG §82.42.201 item 2, §82.42.202; User 11-07 "1-6 all start immediately" item 1 = read Test).
New file; do not modify any frozen files (the SHA256 of called freeze scripts remains unchanged, test freeze records are verified individually). Only perform three actions:
  (Gate): The files configs/experiments/freeze_e3_repfix_test.json (for task e3) or freeze_e3gap_test.json (for task gap) must exist, and the SHA256 hashes of all listed files must match individually,
      Otherwise, reject execution;
  (2) Unfreeze the hardcoded "only allow sel_ref / val" in the freeze script by adding a test to argparse's --split choices containing val; e3_cut.uids_of / e3_ad_common.SPLITS
      / e3_cl_all.ARMS add test (arm table same val);
  (3) Add constants/input paths required for test, following Val's rule; leave Val's original value unchanged:
      · e3_cut.BANK_B4["test"] = outputs/e3/cut/test_parsb (only par, sb: same as g4_bank.build_one, derived from original bank os2s2; Val 704 cases bit-wise reproduced via parsb subcommand)
      · gap_cut.BANKF["test"] = outputs/repfix/e3gap/cut/test_parf (par, sb: correction view os2s2 parent pointer and s_b, same formula; Val bit-by-bit reproduction as above)
      · rf_e3.BANKF["test"] = outputs/repfix/gen/bank_R12s_B4/Test (Corrected full tree code bank, g4_bank.build_one original function; oracle and interleaving ratio reference use)
      · e3_complete.BASE["test"] = 70000000; gap_complete.BASE["test"] = 80000000 (seed rule BASE[split] + 1000000·tier + 10000·k + case_index unchanged),
        Provide only one starting point for Test that does not overlap with sel_ref / val or any other task; to be written before any Test execution
      The rest (cutting / random break point default_rng([SEED, tier number, case sequence]), comparison method crc32(cid) seed, DGCI sequence seed 20261030) originally does not depend on split.
Usage (nnunet_v4 or pointr interpreter):
  python rf_test.py <e3|gap> gate                              only check frozen records
  python rf_test.py <e3|gap> parsb [--workers N]               generate test_parsb / test_parf (and first reproduce B4 code bank's par / sb bit-by-bit on Val)
  python rf_test.py <e3|gap> mod <script.py> [original params...]    import module-wise, freeze script (Pool serialization by module name), call its main() after patching
  python rf_test.py e3 rf_e3 <target> [original parameters...]         Same as above, for experiments/repfix/rf_e3.py (target = complete|nn|crossref|eval|summary|cl_all)
  python rf_test.py e3 cl_ext --arms a,b --tag T [--workers N] missing centerline comparison method rows (= e3_cl_ext.py step 1, original namespace outputs/e3)
  python rf_test.py e3 cl_merge --pairs ...                      corrected version rows + comparison method rows → outputs/repfix/e3/cl_merge/test (= rf_e3.cmd_cl_merge, Test without original representation)
  python rf_test.py e3 bankf [--workers N]                       Fix full tree test code bank (g4_bank.build_one; surface code placeholder 0, see cmd_bankf)
"""
import argparse, hashlib, importlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE = {"e3": ROOT / "configs/experiments/freeze_e3_repfix_test.json"}
E3_TEST_BASE = 70_000_000
GAP_TEST_BASE = 80_000_000
PARSB_ORIG = ROOT / "outputs/e3/cut/test_parsb"
PARF_TEST = ROOT / "outputs/repfix/e3gap/cut/test_parf"
BANKF_TEST = ROOT / "outputs/repfix/gen/bank_R12s_B4/Test"
U0_CODES = ROOT / "outputs/repfix/gen/bank_R12s_B4/Test_u0codes"   # Surface code placeholder (all 0): oracle uses only par / nchild / order; interleaving ratio uses only z / s_b
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate(task):
    f = FREEZE[task]
    assert f.exists(), f"Missing Test freeze record {f}(Refuse to read Test)"
    fz = json.loads(f.read_text())
    bad = [p for p, h in fz["sha256"].items() if sha(p if p.startswith("/") else ROOT / p) != h]
    assert not bad, f"Test freeze sha256 inconsistency: {bad}"
    print(f"[rf_test] Gate passed: {f.name} sha256 {sha(f)[:16]}…, {len(fz['sha256'])} Each file consistently matches", flush=True)
    return fz


def patch_argparse():
    _orig = argparse.ArgumentParser.add_argument

    def _add(self, *a, **k):
        if "--split" in a and k.get("choices") is not None and "val" in list(k["choices"]) and "test" not in list(k["choices"]):
            k["choices"] = list(k["choices"]) + ["test"]
        return _orig(self, *a, **k)
    argparse.ArgumentParser.add_argument = _add


def test_uids():
    import g0_common as G
    import g1_common as C1
    sp = G.by_anat("Test", allow_test=True)
    return [(an, u) for an in C1.AN_ORDER for u in sp[an]]


def _paths():
    for p in ("experiments/repr", "experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/data_prep",
              "experiments/repfix"):
        if str(ROOT / p) not in sys.path:
            sys.path.append(str(ROOT / p))


def post_patch(name, m):
    """Complete path by module name with "test": /block/test/constant (val original value unchanged)."""
    if name == "e3_cut" or hasattr(m, "EC") and getattr(m.EC, "__name__", "") == "e3_cut":
        ec = m if name == "e3_cut" else m.EC
        _orig_uids = ec.uids_of
        if not getattr(_orig_uids, "_rf_test", False):
            def uids_of(split, _o=_orig_uids):
                return test_uids() if split == "test" else _o(split)
            uids_of._rf_test = True; ec.uids_of = uids_of
        ec.BANK_B4["test"] = PARSB_ORIG
    if name == "e3_complete":
        m.BASE["test"] = E3_TEST_BASE
    for mod in ("e3_ad_common",):
        if mod in sys.modules and "test" not in sys.modules[mod].SPLITS:
            sys.modules[mod].SPLITS = tuple(sys.modules[mod].SPLITS) + ("test",)
    if "e3_cl_all" in sys.modules:
        sys.modules["e3_cl_all"].ARMS.setdefault("test", list(sys.modules["e3_cl_all"].ARMS["val"]))
    if "e3_complete" in sys.modules:
        sys.modules["e3_complete"].BASE.setdefault("test", E3_TEST_BASE)


def run_mod(task, script, args):
    p = Path(script); p = p if p.is_absolute() else ROOT / p
    sys.path.insert(0, str(p.parent)); _paths()
    sys.argv = [str(p)] + list(args)
    if task == "e3" and p.stem.startswith("e3_ad_"):
        import e3_ad_common  # noqa: F401 (import SPLITS for early availability)
        post_patch("e3_ad_common", e3_ad_common)
    m = importlib.import_module(p.stem)
    sys.argv = [str(p)] + list(args)                                           # e3_complete modifies sys.argv during import; restore it before calling main
    for n in list(sys.modules):
        if n in ("e3_cut", "e3_complete", "e3_ad_common", "e3_cl_all"):
            post_patch(n, sys.modules[n])
    post_patch(p.stem, m)
    print(f"[rf_test] {task} mod {p.name} {' '.join(args)}", flush=True)
    m.main()


def run_rf_e3(target, args):
    _paths()
    sys.argv = [str(ROOT / "experiments/repfix/rf_e3.py"), target] + list(args)
    import rf_e3 as RF
    RF.BANKF["test"] = BANKF_TEST
    _pc, _pcl = RF.patch_complete, RF.patch_cl_all

    def patch_complete():
        EC = _pc(); EC.BASE["test"] = E3_TEST_BASE; return EC

    def patch_cl_all():
        CA = _pcl(); CA.ARMS.setdefault("test", list(CA.ARMS["val"])); return CA
    RF.patch_complete = patch_complete; RF.patch_cl_all = patch_cl_all
    import e3_cut
    post_patch("e3_cut", e3_cut)
    print(f"[rf_test] e3 rf_e3 {target} {' '.join(args)}", flush=True)
    RF.main()


def cmd_native(workers):
    """Compute original-order cut metadata only. Never substitute corrected B4 codes."""
    _paths()
    import numpy as np
    import g0_common as G
    import e3_cut as EC
    from multiprocessing import Pool
    with Pool(workers) as pool:
        for split, target in (("Train", "sel_ref"), ("Val", "val")):
            uids = [u for us in G.by_anat(split).values() for u in us]
            dst = EC.BANK_B4[target]
            if dst.resolve() == (BANKF_TEST.parent / split).resolve():
                raise ValueError(f"Native and corrected banks must be separate: {dst}")
            dst.mkdir(parents=True, exist_ok=True)
            results = pool.imap(_parsb_one, (("e3", u) for u in uids), chunksize=4)
            for uid, (par, sb) in zip(uids, results):
                path = dst / f"{uid}.npz"
                if path.exists():
                    with np.load(path) as bank:
                        if not (np.array_equal(bank["par"], par) and np.array_equal(bank["sb"], sb)):
                            raise ValueError(f"Native order mismatch in {path}")
                    continue
                tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez(tmp, par=par.astype(np.int32), sb=sb)
                tmp.replace(path)
            print(f"{split}: verified {len(uids)} original-order records in {dst}")


def cmd_parsb(task, workers):
    """Test input construction parent pointer / s_b (read-only representation, not encoded). First reconstruct code bank bit by bit on case Val 704, then write Test."""
    _paths(); os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank')
    import numpy as np
    from multiprocessing import Pool
    import g0_common as G
    import g1_common as C1
    val = [u for an in C1.AN_ORDER for u in G.by_anat("Val")[an]]
    tst = [u for _, u in test_uids()]
    ref = ROOT / "outputs/gen4/bank_R12s_B4/Val"; dst = PARSB_ORIG
    with Pool(workers) as p:
        res = p.map(_parsb_one, [(task, u) for u in val], chunksize=4)
    bad = []
    for u, (par, sb) in zip(val, res):
        b = np.load(ref / f"{u}.npz")
        if not np.array_equal(b["par"].astype(np.int64), par) or not np.array_equal(b["sb"], sb):
            bad.append(u)
    print(f"[parsb {task}] Val reproduction: {len(val) - len(bad)}/{len(val)} case and {ref.relative_to(ROOT)} par, sb are bit-by-bit identical", flush=True)
    assert not bad, bad[:5]
    dst.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as p:
        res = p.map(_parsb_one, [(task, u) for u in tst], chunksize=4)
    for u, (par, sb) in zip(tst, res):
        np.savez(dst / f"{u}.npz", par=par.astype(np.int32), sb=sb)
    print(f"[parsb {task}] Test {len(tst)} cases → {dst}", flush=True)


def _parsb_one(args):
    task, u = args
    import numpy as np
    import nr_common as NC
    import e3_cut as EC
    rep, _ = EC.shared_rep(u)
    n = int(rep["n_branch"]); par = np.asarray(rep["parent_idx"])[:n].astype(np.int64)
    sb = NC.s_b_of(rep).astype(np.float32)
    return par, sb


def cmd_bankf(workers):
    """Correct full tree Test code bank: g4_bank.build_one original function (representation = corrected view; surface code placeholder 0——oracle' uses only par / nchild / order, interleaving ratio uses only z / s_b)."""
    _paths(); os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1_fix')
    from multiprocessing import Pool
    import g4_bank as GB
    assert Path(GB.NC._BB.BANK) == Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1_fix', GB.NC._BB.BANK
    import numpy as np, tempfile
    import g0_common as G
    vu = [u for v in G.by_anat("Val").values() for u in v][::35]                 # First reproduce the existing surface code bank (same function, same surface code root) on Val
    with tempfile.TemporaryDirectory() as td:
        with Pool(workers) as p:
            rv = p.map(GB.build_one, [(u, "R12s_B4", str(ROOT / "outputs/repfix/gen/val_arms_B4"), td, False, None) for u in vu])
        assert not [r for r in rv if "error" in r], rv
        bad = []
        for u in vu:
            a_, b_ = np.load(Path(td) / f"{u}.npz"), np.load(ROOT / "outputs/repfix/gen/bank_R12s_B4/Val" / f"{u}.npz")
            bad += [(u, k) for k in b_.files if not np.array_equal(a_[k], b_[k])]
        print(f"[bankf] Val replication {len(vu)} Inconsistent field {bad[:5]}", flush=True)
        assert not bad
    tst = [u for _, u in test_uids()]; BANKF_TEST.mkdir(parents=True, exist_ok=True)
    cdir = U0_CODES / "sbneck_R12s_B4_c_nq" / "rep"; cdir.mkdir(parents=True, exist_ok=True)
    import common as CM
    for u in tst:                                                              # Surface code occupancy u = 0 (k = 4): not included in any oracle matching and interlacing ratio calculation
        if not (cdir / f"{u}.npz").exists():
            np.savez(cdir / f"{u}.npz", b=np.zeros((int(CM.load_rep(u, "os2s2")["n_branch"]), 4), np.float32))
    (BANKF_TEST / "README.json").write_text(json.dumps(dict(
        note="Correct full tree Test code bank (rf_test.py bankf): par / z / s_b / order / nchild etc. = g4_bank.build_one original function (corrected view representation); surface code u and tok last 4 columns are placeholder 0"
             "(Correct view reconstruction chain Test code unavailable (11-07). Only for rf_e3’s oracle geometry match (par / nchild / order) and intersection ratio reference (z / s_b), neither reads u."), ensure_ascii=False, indent=1))
    todo = [u for u in tst if not (BANKF_TEST / f"{u}.npz").exists()]
    with Pool(workers) as p:
        res = p.map(GB.build_one, [(u, "R12s_B4", str(U0_CODES), str(BANKF_TEST), False, None) for u in todo], chunksize=2)
    err = [r for r in res if "error" in r]
    print(f"[bankf] Test {len(tst)} cases, current run {len(todo)}, Error {len(err)} {err[:3]}", flush=True)
    assert not err
    (BANKF_TEST / ".DONE").write_text(f"{len(tst)}\n")


def cmd_cl_ext(arms, tag, workers):
    """Missing region centerline rows: = e3_cl_ext.py Step 1 (e3_cl_all.cmd_run original function, original namespace outputs/e3, arm table replaced with contrast method)."""
    _paths(); patch_argparse()
    import e3_cl_all as CA
    new = [(x, 1) for x in arms.split(",")]
    CA.ARMS["test"] = new; CA.DST = CA.OUT / "cl_ext" / tag / "new"
    CA.cmd_run(argparse.Namespace(split="test", only="", workers=workers))
    print(f"[cl_ext] {tag} → {CA.DST / 'test' / 'rows.jsonl'}", flush=True)


def cmd_cl_merge(pairs):
    """= rf_e3.cmd_cl_merge, Test version: corrected rows (none / direct / nn / ours_tf / oracle) + comparison method rows (outputs/e3/cl_ext/<tag>/new/test, only taking comparison method arm).
    Test has no _orig arm representation; others same as Val."""
    _paths()
    sys.argv = [str(ROOT / "experiments/repfix/rf_e3.py"), "cl_all"]
    import rf_e3 as RF
    CA = RF.patch_cl_all(); CA.ARMS.setdefault("test", list(CA.ARMS["val"]))
    new = [json.loads(l) for l in open(RF.NEW / "cl_all" / "test" / "rows.jsonl") if l.strip()]
    rows = [r for r in new if "error" not in r]; rep = {}
    for tag, arms in (("ifnet", {"ifnet"}), ("ptr", {"pointr", "adapointr", "ptr_gt"}), ("ad", {"deepsdf", "dgci"})):
        f = RF.OLDE3 / "cl_ext" / tag / "new" / "test" / "rows.jsonl"
        got = [json.loads(l) for l in open(f) if l.strip()] if f.exists() else []
        got = [r for r in got if "error" not in r and r.get("arm") in arms]; rows += got; rep[tag] = len(got)
    o = RF.NEW / "cl_merge" / "test"; o.mkdir(parents=True, exist_ok=True)
    with open(o / "rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ka = sorted({r["arm"] for r in rows} - {"none", "direct"}); kmax = {}
    for r in rows:
        kmax[r["arm"]] = max(kmax.get(r["arm"], 0), int(r.get("k", 0)) + 1)
    CA.ARMS["test"] = [(x, kmax[x]) for x in ka]; CA.DST = RF.NEW / "cl_merge"
    print("[cl_merge test] arm", CA.ARMS["test"], rep, flush=True)
    CA.cmd_summary(argparse.Namespace(split="test")); CA.cmd_diff(argparse.Namespace(split="test", pairs=pairs))


def main():
    task = sys.argv[1]; cmd = sys.argv[2]; rest = sys.argv[3:]
    assert task == "e3", "This release supports subtree completion (e3)."
    if cmd == "native":
        ap = argparse.ArgumentParser(description=cmd_native.__doc__)
        ap.add_argument("--workers", type=int, default=4)
        return cmd_native(ap.parse_args(rest).workers)
    gate(task)
    if cmd == "gate":
        return
    patch_argparse()
    if cmd == "parsb":
        ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=32); a = ap.parse_args(rest); cmd_parsb(task, a.workers)
    elif cmd == "mod":
        run_mod(task, rest[0], rest[1:])
    elif cmd == "rf_e3":
        assert task == "e3"; run_rf_e3(rest[0], rest[1:])
    elif cmd == "bankf":
        ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=32); a = ap.parse_args(rest); cmd_bankf(a.workers)
    elif cmd == "cl_ext":
        ap = argparse.ArgumentParser(); ap.add_argument("--arms", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--workers", type=int, default=32)
        a = ap.parse_args(rest); cmd_cl_ext(a.arms, a.tag, a.workers)
    elif cmd == "table":
        from completion_table import build_table
        ap = argparse.ArgumentParser(description=build_table.__doc__)
        ap.add_argument("--matched", type=int, default=210)
        build_table(ROOT, ap.parse_args(rest).matched)
    elif cmd == "cl_merge":
        ap = argparse.ArgumentParser(); ap.add_argument("--pairs", required=True); a = ap.parse_args(rest); cmd_cl_merge(a.pairs)
    else:
        raise SystemExit("native | gate | parsb | mod | rf_e3 | bankf | cl_ext | cl_merge | table")


if __name__ == "__main__":
    main()
