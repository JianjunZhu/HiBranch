#!/usr/bin/env python3
"""Correct frozen Test once for E4 (EXPERIMENT_LOG §82.42.201, item 2; user 11-07 authorized): Test gate outer shell. Rewritten from experiments/repfix/rf_e4.py,
Freeze file unchanged; methods, γ*, settings, arm, seed rules, reading protocol all inherited from configs/experiments/freeze_e4_repfix.json (Val frozen); only replace reference/condition set with Test.
Usage: ARBOR_BANK=data/mixed_bank_v1_fix python rf_e4_test.py <subcommand> [parameters...]
The config file configs/experiments/freeze_e4_repfix_test.json must exist and its SHA256 must match the one recorded in it (verified by each process at startup).

Test Gate (process-level patch, no source code modification):
  g0_common.by_anat("Test"); explicit release (allow_test=True); g0_common.strata(an, "test") thus available (Test dataset counts).
  g5_sample.stage_of: s ∈ 300..315 → "test" (seed_of("test", 300, i, m) = SEED_BASE["test"] + ..., follows the same rule as §89 correction chain Test s300).
  argparse: when "--stage" choices in the freeze script contain "val", append "test" (only affects sid prefix test_<anatomy>_t1_<i> and the seed/layer branch above it).
Replace as in rf_e4.py: code bank outputs/gen4/bank_R12s_B4 → outputs/repfix/gen/bank_R12s_B4; e4_attr.OUT / STATS, e4_read.RD / stats / real_attrs,
  e4_vt_rej.OUT / RD → outputs/repfix/e4 (σ remains Train pool, attr_stats.json / vt/mattr_stats.json unchanged).
Subcommands:
  e4_chain <original parameters> freeze e4_chain.main(); assert --stage test --s 300 --topo-dir outputs/repfix/gen/test/topo/s300 TA03' pose' output in outputs/repfix/e4/test.
  e4_read <original parameters> freeze e4_read.main() (control / compose; --real-set test read attrs_real_test.json).
  attr_real                 code level real attributes (Test, 4 main anatomy) → outputs/repfix/e4/attrs_real_test.json.
                            --source rep: computed z, s_b (float32, first 13 dims of tok code bank) via g4_bank.build_one from os2s2 sidecar view,
                                          Test code bank (requires surface code) used before assembly; --source bank: read outputs/repfix/gen/bank_R12s_B4/Test (e4_attr._real_one unchanged).
                            --check: complete equality per case and per attribute between two sources (no target specified).
  attr_targets              code level targets: same as e4_attr cmd_targets' val branch (pair_slots paired by dataset level), set swap Test → targets_test.json / targets_test_src.json.
  mreal                     mask layer real attributes (freeze CMP measurement, e4_vt_rej.mask_attrs) → vt/mattrs_real_test.json; target vt/mtargets_test.json (pair = targets_test_src.json).
  vt_control <same as e4_vt_rej control parameters> e4_vt_rej.cmd_control's test version (only replace mode / sample with test; keep original functions for control_table / reject / arm_attrs).
  vt_copy <same as e4_vt_rej copy parameters>         e4_vt_rej.cmd_copy original.
  cross --dirs name=directory ... code level crossing (e4_read.crossing original function); Test real reference take attr_real same-source token (--source rep)|bank) → read/cross_real_test.json, cross_<name>.json.
  bank                      Test surface code assembly: g4_bank.build_one original function (disable G1 symbol bank verification, same as g4_bank_nog1), surface code taken from reconstructed Test chain R12s_B4 (c)
                            (outputs/repfix/recon_full/Test/arms), geometry offload bit-by-bit verification, n_geo and run log verification → outputs/repfix/gen/bank_R12s_B4/Test.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; NEW = ROOT / "outputs/repfix/e4"; GEN = ROOT / "outputs/repfix/gen"
FZ = ROOT / "configs/experiments/freeze_e4_repfix_test.json"
sys.path.insert(0, str(ROOT / "experiments/repr"))
assert os.environ.get("ARBOR_BANK", "").rstrip("/").endswith("_fix"), "ARBOR_BANK must point to the corrected bank view"
assert FZ.exists(), "Test gate: freeze_e4_repfix_test.json record does not exist, cannot read Test"
_me = "experiments/repfix/rf_e4_test.py"
assert hashlib.sha256((ROOT / _me).read_bytes()).hexdigest() == json.loads(FZ.read_text())["sha256"][_me], "rf_e4_test.py inconsistent with frozen record"
MAIN = ["airway", "pulmonary", "coronary", "liver"]
S_TEST = 300; TOPO = "outputs/repfix/gen/test/topo/s300"

# argparse: --stage release test
import argparse as _ap                                                 # noqa: E402
_add = _ap.ArgumentParser.add_argument


def _add_argument(self, *args, **kw):
    if "--stage" in args and kw.get("choices") and "val" in kw["choices"] and "test" not in kw["choices"]:
        kw["choices"] = list(kw["choices"]) + ["test"]
    return _add(self, *args, **kw)


_ap.ArgumentParser.add_argument = _add_argument

target = sys.argv.pop(1)
TARGETS = ("e4_chain", "e4_read", "attr_real", "attr_targets", "mreal", "vt_control", "vt_copy", "cross", "bank")
assert target in TARGETS, target
if target == "e4_chain":                                               # GPU binding: g5_sample's import chain binds to --gpu before importing torch
    g = sys.argv[sys.argv.index("--gpu") + 1]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == g, f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} with --gpu {g} mismatch"


    def val(k):
        return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    assert val("--stage") == "test" and val("--s") == str(S_TEST), (val("--stage"), val("--s"))
    assert val("--ckpt") == "outputs/repfix/gen/train/TA03/best.pt", val("--ckpt")
    assert val("--pose-model") == "outputs/repfix/gen/pose_model/pose_model.pkl", val("--pose-model")
    assert val("--topo-dir") == TOPO, val("--topo-dir")
    kn = json.loads(val("--knobs") or "{}")
    if "attr" in kn:
        assert kn["attr_targets"] == "outputs/repfix/e4/targets_test.json" and kn["attr_stats"] == "outputs/repfix/e4/attr_stats.json", kn
    if val("--targets") is not None:
        assert val("--targets") == "outputs/repfix/e4/targets_test.json", val("--targets")
    for k in ("--from", "--out"):
        v = val(k)
        assert v is None or v.startswith("outputs/repfix/e4/test/"), (k, v)
    import g5_sample                                                   # # noqa: F401,E402 (complete card binding first)

import g0_common as G0                                                 # noqa: E402
_by_anat = G0.by_anat


def _by_anat_test(split, allow_test=False):
    return _by_anat(split, allow_test=(allow_test or split == "Test"))


G0.by_anat = _by_anat_test
if "g5_sample" in sys.modules:
    S5 = sys.modules["g5_sample"]; _so = S5.stage_of
    S5.stage_of = lambda s: "test" if 300 <= int(s) <= 315 else _so(s)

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
import numpy as np                                                     # noqa: E402
import e4_attr as EA                                                   # noqa: E402
EA.OUT = NEW; EA.STATS = NEW / "attr_stats.json"
rep = dict(ARBOR_BANK=os.environ["ARBOR_BANK"], bank=NEWB, e4_attr_OUT=str(EA.OUT), STATS=str(EA.STATS), freeze=str(FZ.relative_to(ROOT)))


def test_uids():
    """{anatomy: [Test uid...]} (splits_v2 order; 4 main anatomy)."""
    T = G0.by_anat("Test", allow_test=True)
    return {an: list(T[an]) for an in MAIN}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# Code level real attributes
def tok_from_rep(u):
    """= g4_bank.build_one's geometry part (same formula, same float32 rounding): → (tok (n + 1, 13) float32, gpar, n). surface code u does not participate in attributes, not needed."""
    r = GB.load_rep(u, "os2s2"); n = int(r["n_branch"]); par = np.asarray(r["parent_idx"])[:n].astype(np.int64)
    curve = np.asarray(r["curve"], np.float64)[:n]; assert curve.shape == (n, 12), curve.shape
    sb = GB.NC.s_b_of(r).astype(np.float32).astype(np.float64); an = r["anatomy"]
    z, D, n_geo = GB.RN.encode(curve, par, sb, an, GB.VARIANT)
    assert np.array_equal(D, GB.RN.decode(z, par, sb, an, GB.VARIANT)), "Encoding end and decoding end reconstruction inconsistency"
    g = GB.C1.stream_to_gen(par); order = g["order"]
    tok = np.zeros((n + 1, GB.ZD + 1), np.float32)
    tok[1:, :GB.ZD] = z[order]; tok[1:, GB.ZD] = np.log(sb[order]).astype(np.float32)
    return tok, g["gpar"], n


def _real_rep(args):
    u, an = args
    try:
        tok, gpar, n = tok_from_rep(u); a = EA.attrs_raw(tok, gpar, an)
        a.update(n=int(n), L=int((np.bincount(np.asarray(gpar)[1:], minlength=len(gpar))[1:] == 0).sum()))
        return u, an, a
    except Exception as e:                                                           # noqa: BLE001
        return u, an, repr(e)


def _real_bank(args):
    u, an = args
    _, u2, an2, a = EA._real_one(("Test", u, an))
    return u2, an2, a


def cmd_attr_real(argv):
    from multiprocessing import Pool
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--source", choices=["rep", "bank"], required=True); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--check", action="store_true"); a = ap.parse_args(argv)
    torch.set_num_threads(1); U = test_uids(); jobs = [(u, an) for an in MAIN for u in U[an]]
    with Pool(a.workers) as p:
        res = p.map(_real_rep if a.source == "rep" else _real_bank, jobs, chunksize=4)
    out = {}; bad = []
    for u, an, r in res:
        if isinstance(r, str):
            bad.append((u, r)); continue
        out.setdefault(an, {})[u] = r
    if a.check:
        ref = json.loads((NEW / "attrs_real_test.json").read_text())
        diff = [(an, u, k, ref["attrs"][an][u][k], v) for an in out for u, r in out[an].items() for k, v in r.items()
                if not (ref["attrs"][an][u][k] == v or (isinstance(v, float) and np.isnan(v) and np.isnan(ref["attrs"][an][u][k])))]
        rpt = dict(time=time.strftime("%F %T"), ref_source=ref.get("source"), check_source=a.source, n=sum(len(v) for v in out.values()), bad=bad, n_diff=len(diff), diff=diff[:50])
        (NEW / "read/attrs_real_test_check.json").write_text(json.dumps(rpt, indent=1, ensure_ascii=False)); print("Verify", rpt["n"], "Example; unequal", len(diff), "; failure", len(bad))
        assert not diff and not bad
        return
    f = NEW / "attrs_real_test.json"; assert not f.exists(), f"{f} Already exists (Test read once)"
    f.write_text(json.dumps(dict(set="test", split="Test", source=a.source, time=time.strftime("%F %T"), script_sha256=_sha(EA.__file__), gate_sha256=_sha(ROOT / _me),
                                 bad=bad, attrs=out), indent=0))
    print("test", {an: len(v) for an, v in out.items()}, "failure", len(bad), bad[:3])
    assert not bad, "Real attributes have failure (pairing misalignment)"


def cmd_attr_targets(argv):
    """= e4_attr.cmd_targets' val branch, set union Test (sid prefix test, strata(an, 'test'))."""
    R = json.loads((NEW / "attrs_real_test.json").read_text())["attrs"]; tg = {}; src = {}
    for an in MAIN:
        for i, ds, u in EA.pair_slots(an, "test", list(R[an].keys())):
            sid = f"test_{an}_t1_{i:04d}"; tg[sid] = {n: R[an][u][n] for n in EA.ATTRS}; src[sid] = u
    for nm, d in (("targets_test.json", tg), ("targets_test_src.json", src)):
        assert not (NEW / nm).exists(), nm
        (NEW / nm).write_text(json.dumps(d, indent=0))
    print("targets_test", len(tg), {an: sum(s.split("_")[1] == an for s in tg) for an in MAIN})


# mask layer
def _vr():
    import e4_vt_rej as VR
    VR.OUT = NEW / "vt"; VR.RD = VR.OUT / "read"
    assert (VR.OUT / "mattr_stats.json").exists()
    return VR


def _mreal_job(u):
    VR = _vr(); return u, VR.mask_attrs(VR.REALMEAS / f"{u}.npz")


def cmd_mreal(argv):
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=24); a = ap.parse_args(argv)
    VR = _vr(); U = test_uids()
    with Pool(a.workers) as p:
        res = {an: dict(p.map(_mreal_job, U[an], chunksize=8)) for an in MAIN}
    f = VR.OUT / "mattrs_real_test.json"; assert not f.exists(), f
    f.write_text(json.dumps(dict(set="test", time=time.strftime("%F %T"), script_sha256=_sha(VR.__file__), attrs=res)))
    print("test", {an: (len(v), sum(r["ok"] for r in v.values())) for an, v in res.items()})
    src = json.loads((NEW / "targets_test_src.json").read_text()); flat = {u: r for d in res.values() for u, r in d.items()}
    tg = {sid: {n: flat[u][n] for n in VR.ATTRS} for sid, u in src.items()}
    (VR.OUT / "mtargets_test.json").write_text(json.dumps(tg, indent=0)); print("mtargets_test", len(tg), "Objective is not finite: ", {n: sum(not np.isfinite(t[n]) for t in tg.values()) for n in VR.ATTRS})


def slots_test():
    return [f"test_{an}_t1_{i:04d}" for an in MAIN for i in range(sum(c for _, c in G0.strata(an, "test")))]


def cmd_vt_control(argv):
    """= e4_vt_rej.cmd_control, only replace mode / sample set with test (all other lines remain identical, original function control_table / reject / arm_attrs)."""
    VR = _vr()
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="test", choices=["test"]); ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--cands", nargs="*", default=[]); ap.add_argument("--K", default="2,4,8"); ap.add_argument("--tag", default="test"); a = ap.parse_args(argv)
    ATTRS = VR.ATTRS; OUT = VR.OUT; RD = VR.RD
    st = json.loads((OUT / "mattr_stats.json").read_text())["by_anat"]; mode = "test"
    T = json.loads((OUT / f"mtargets_{mode}.json").read_text()); real = json.loads((OUT / f"mattrs_real_{mode}.json").read_text())["attrs"]
    S = slots_test(); assert set(S) == set(T), (len(S), len(T)); res = {}; choices = {}
    for spec in a.arms:
        nm, rest = spec.split("=", 1); d, _, at = rest.partition(":"); ctrl = [x for x in at.split(",") if x]
        A = VR.arm_attrs(d, S); res[nm] = dict(dir=d, ctrl=ctrl, n_ok=sum(r["ok"] for r in A.values()), table=VR.control_table(A, T, st, ctrl, real))
        print(nm, res[nm]["n_ok"], flush=True)
    for spec in a.cands:
        nm, pre = spec.split("=", 1); C = []
        for m in range(8):
            d = f"{pre}{m}"
            if not (ROOT / d).exists():
                break
            C.append(VR.arm_attrs(d, S))
        print(nm, "candidates", len(C), [sum(r["ok"] for r in c.values()) for c in C], flush=True)
        res[f"{nm}_cand_ok"] = dict(per_m=[sum(r["ok"] for r in c.values()) for c in C])
        for n in ATTRS:
            for K in map(int, a.K.split(",")):
                if K > len(C):
                    continue
                A, ch = VR.reject(C, K, [n], T, st); k = f"{nm}_REJ{K}_{n}"
                res[k] = dict(dir=f"{pre}*", ctrl=[n], K=K, n_ok=sum(r["ok"] for r in A.values()), table=VR.control_table(A, T, st, [n], real),
                              m_hist=np.bincount(list(ch.values()), minlength=8).tolist()); choices[k] = ch
    RD.mkdir(parents=True, exist_ok=True)
    (RD / f"control_{a.tag}.json").write_text(json.dumps(dict(time=time.strftime("%F %T"), script_sha256=_sha(VR.__file__), gate_sha256=_sha(ROOT / _me), stage="test", arms=res),
                                                          indent=1, ensure_ascii=False))
    (RD / f"choice_{a.tag}.json").write_text(json.dumps(choices))
    L = [f"# E4-VT mask layer control reading {a.tag}(stage test; target mtargets_test; σ = (pool true mask)", "",
         "| arm| attribute| Effective measurement| " + " | ".join(f"{an} ρ / error ÷ σ" for an in MAIN) + " | Uncontrolled attribute KS mean (airway / pulmonary / coronary / hepatic) |", "|---|---|---:|" + "---|" * 5]
    for nm, r in res.items():
        if "table" not in r:
            continue
        for n in (r["ctrl"] or ["—"]):
            cells = [r["table"][an][n] if n != "—" else None for an in MAIN]
            ks = [np.mean([r["table"][an][x]["ks_real"] for x in ATTRS if x not in r["ctrl"] and r["table"][an][x]["ks_real"] is not None]) for an in MAIN]
            L.append(f"| {nm} | {n} | {r['n_ok']} | " + " | ".join("—" if c is None else f"{c['rho']:.2f} / {c['err_mean']:.2f}" for c in cells)
                     + " | " + " / ".join(f"{k:.3f}" for k in ks) + " |")
    (RD / f"control_{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


# interpenetration
def _cross_job(args):
    kind, key, an, src = args
    import e4_read as ER
    try:
        if kind == "realtest":
            if src == "rep":
                tok, gpar, _ = tok_from_rep(key)
            else:
                t = load_tree(NEWB + f"/Test/{key}.npz"); tok, gpar = t["tok"], t["gpar"]
            c, n = ER.crossing(tok, gpar, an)
        else:
            z = np.load(key); tg = EA.stream_to_gen_tok(z["tok"], z["order"]); c, n = ER.crossing(tg, z["gpar"], an)
        return kind, key, an, (c, n)
    except Exception as e:                                                           # noqa: BLE001
        return kind, key, an, repr(e)


def cmd_cross(argv):
    """= e4_read.cmd_cross's test version: real reference swapped to test (token from same source as attr_real), generate arm with original expression."""
    from multiprocessing import Pool
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--dirs", nargs="*", default=[]); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--source", choices=["rep", "bank"], default="rep"); a = ap.parse_args(argv)
    torch.set_num_threads(1); RD = NEW / "read"; RD.mkdir(parents=True, exist_ok=True); U = test_uids()
    jobs = [("realtest", u, an, a.source) for an in MAIN for u in U[an]]
    for spec in a.dirs:
        nm, d = spec.split("=", 1)
        for f in sorted((ROOT / d / "codes").glob("*.npz")):
            an = f.stem.split("_")[1]
            if an in MAIN:
                jobs.append((nm, str(f), an, a.source))
    with Pool(a.workers) as p:
        res = p.map(_cross_job, jobs, chunksize=2)
    out = {}
    for kind, key, an, v in res:
        out.setdefault(kind, {}).setdefault(an, {})[Path(key).stem if kind != "realtest" else key] = v
    for kind, d in out.items():
        nm = "real_test" if kind == "realtest" else kind
        (RD / f"cross_{nm}.json").write_text(json.dumps(d))
        print(nm, {an: float(np.mean([100 * c / n for c, n in (v for v in dd.values() if not isinstance(v, str))])) for an, dd in d.items()})


# ---------------------------------------------------------------- Test code bank
def cmd_bank(argv):
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument("--code-root", default="outputs/repfix/recon_full/Test/arms"); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--runrec", default="outputs/repfix/recon_full/Test/run/val_s*.jsonl"); ap.add_argument("--anat", default=",".join(MAIN)); a = ap.parse_args(argv)
    od = GEN / "bank_R12s_B4" / "Test"; od.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    T = G0.by_anat("Test", allow_test=True); ids = [u for an in a.anat.split(",") for u in T[an]]
    gs = str(ROOT / a.code_root / "sbneck_R12geo_rep_r12ns")
    jobs = [(u, "R12s_B4", str(ROOT / a.code_root), str(od), False, gs) for u in ids if not (od / f"{u}.npz").exists()]
    with Pool(a.workers) as pool:
        res = pool.map(GB.build_one, jobs, chunksize=4)
    err = [r for r in res if "error" in r]; ok = [r for r in res if "error" not in r]
    rr = GB.load_runrec(str(ROOT / a.runrec)); ng_bad = [(r["uid"], r["n_geo"], rr[r["uid"]]) for r in ok if r["uid"] in rr and rr[r["uid"]] != r["n_geo"]]
    man = dict(section="EXPERIMENT_LOG §82.42.201 E4 Test: Test code bank assembly (g4_bank.build_one original function, G1 symbol bank verification disabled)", split="Test", arm="R12s_B4", code_root=a.code_root,
               n_requested=len(jobs), n_ok=len(ok), n_error=len(err), errors=err[:50], n_geo_side_checked=sum(bool(r.get("geo_side")) for r in ok),
               n_geo_checked=sum(r["uid"] in rr for r in ok), n_geo_mismatch=ng_bad[:50], runrec=a.runrec, anat=a.anat, sec=round(time.monotonic() - t0, 1),
               time=time.strftime("%F %T"), gate_sha256=_sha(ROOT / _me))
    (od / f"manifest_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(f"[bank Test] Success {len(ok)}, Error {len(err)}; n_geo verification {man['n_geo_checked']}, mismatch {len(ng_bad)}; Bitwise geometry sidecar checks {man['n_geo_side_checked']}; {man['sec']}s", flush=True)
    for r in err[:5]:
        print("  Error", r["uid"], r["error"], flush=True)
    assert not err and not ng_bad and man["n_geo_side_checked"] == len(ok)


if target in ("e4_chain", "e4_read"):
    if target == "e4_read":
        import e4_read as ER                                           # noqa: E402
        ER.RD = NEW / "read"
        ER.stats = lambda: json.loads((NEW / "attr_stats.json").read_text())["by_anat"]
        ER.real_attrs = lambda which="sel_ref": json.loads((NEW / f"attrs_real_{which}.json").read_text())["attrs"]
        rep.update(RD=str(ER.RD))
    import importlib                                                   # noqa: E402
    M = importlib.import_module(target)
    print(f"[rf_e4_test] {target} " + " ".join(f"{k}={v}" for k, v in rep.items()), flush=True)
    sys.argv[0] = M.__file__; M.main()
else:
    print(f"[rf_e4_test] {target} " + " ".join(f"{k}={v}" for k, v in rep.items()), flush=True)
    dict(attr_real=cmd_attr_real, attr_targets=cmd_attr_targets, mreal=cmd_mreal, vt_control=cmd_vt_control, cross=cmd_cross, bank=cmd_bank,
         vt_copy=lambda argv: (_vr(), sys.argv.__setitem__(slice(1, None), ["copy"] + argv), sys.modules["e4_vt_rej"].main()))[target](sys.argv[1:])
