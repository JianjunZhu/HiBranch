#!/usr/bin/env python3
"""G4 Stage 2 (EXPERIMENT_LOG §82.42.66): Code bank assembly — compile final representation θ = (θ_topo, θ_geo = R12n-s, θ_surf = per branch B-k) into token array for diffusion.

One npz per case: outputs/gen4/bank_<arm>/<split>/<uid>.npz
  bitstream index ( = branch index represented by os2s2 = bitstream index in G1 symbol bank; per-case assertion par equals G1 symbol bank; for case Val with no symbol bank, only assert parent index < child index ):
    par (n,) int32; z (n, 12) float32 = r12n_common.encode(..., "r12ns"); z (non-root branches, columns 9–11 are always 0); sb (n,) float32 = nr_common.s_b_of float32;
    logsb (n,) float32 = log(sb); u (n, k) float32 = surface layer (c) code (<code_root>/sbneck_arm_c_nq/rep/<uid>.npz)["b"]
  Generation order (G1 convention: position 0 = superroot, 1..n = breadth-first; g1_common.stream_to_gen):
    order (n,): bitstream index for position i >= 1, order[i - 1]; nchild / gpar / depth / sib / rootid (n + 1,); addr (n + 1, 6) float32 (g12_common.addr_gen);
    tok (n + 1, D) float32 = [z(12), log s_b, u(k)], D = 13 + k; row 0 (superroot) all zeros; droot (n + 1,) bool = root branch (gpar == 0 and position > 0); only these rows have z dimensions 9–11 valid.
  Scalar: uid, ds, anatomy, arm, k, n_geo (R12n-s geometry layer count = 9 × non-root + 12 × root, compared with reconstruction run record's n_geo), n_root.
geometry z computed on CPU (same as r12n_common.raw_geometry: load_rep(uid, "os2s2")'s curve / parent_idx, s_b = s_b_of via float32),
  Assert that after encoding and decoding, the bitstream is identical to the encoding end reconstruction. Also, per-case verify n_geo against reconstruction run record (--runrec, one jsonl line per uid + n_geo); report error if mismatch found.
Statistics (using only Train; --stats): compute per-dimension mean/std of all branches in G1 training set (train from outputs/repr/g1/split.json, matching G1.x; excluding sel_ref and its group) →
  outputs/gen4/bank_<arm>/stats.json. z dimensions 9–11 are statistically computed only at the root branch; additionally provide asinh tail version (apply asinh to z dimensions before statistics; log s_b, u remain unchanged),
  For g4_diff.py --tail asinh (§82.42.63 Step 0: z heavy tail, non-root kurtosis 12–51, root 25–552). Note marginal kurtosis, |x| Maximum (descriptive).

Usage:
  # Val (704 cases, surface code completed per §82.42.65)
  python experiments/repr/g4_bank.py --split Val --arm R12s_B3 --code-root outputs/baselines --runrec 'outputs/mixed/surf_bfinal/run_val/val_s*.jsonl' \
      --geo-side outputs/baselines/sbneck_R12geo_rep_r12ns
  # Train (4,505 cases; surface code from stage 1 GPU job output to outputs/gen4/bank_arms, run after output; then compute statistics)
  python experiments/repr/g4_bank.py --split Train --arm R12s_B3 --code-root outputs/gen4/bank_arms --runrec 'outputs/gen4/run_train_bank/**/*.jsonl' \
      --geo-side outputs/gen4/bank_arms/sbneck_R12geo_rep_r12ns --stats
  # Smoke (only Val 3 cases, statistics also taken from these 3 cases, stats.json marks as smoke)
  python experiments/repr/g4_bank.py --split Val --arm R12s_B3 --code-root outputs/baselines --limit 3 --out <scratch>/bank --stats --stats-split Val --allow-partial
Interpreter nnunet_v4 (using CPU). Read only Train / Val, do not read Test.
"""
import argparse, glob, hashlib, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))
import nr_common as NC                                                               # noqa: E402 (must be before common: ARBOR_BANK)
import r12n_common as RN                                                             # noqa: E402
from common import uids, load_rep                                                    # noqa: E402
import g1_common as C1                                                               # noqa: E402
import g12_common as C2                                                              # noqa: E402

OUT = ROOT / "outputs/gen4"
VARIANT = "r12ns"
ZD = 12                                                                              # geometry z dimension
ZROOT = (9, 10, 11)                                                                  # Only the root branch is valid in the z dimension (P3 − Q)


def dim_names(k):
    return [f"z{i}" for i in range(ZD)] + ["logsb"] + [f"u{i}" for i in range(k)]


def bank_dir(out, arm, split):
    return Path(out) / f"bank_{arm}" / split


def code_path(code_root, arm, uid):
    return Path(code_root) / f"sbneck_{arm}_c_nq" / "rep" / f"{uid}.npz"


_LIB = {}


def _g1_par(uid):
    """bitstream index parent pointer in G1 symbol bank (containing only Train); None if not present."""
    if not _LIB:
        _LIB.update(C1.load_library())
    r = _LIB.get(uid)
    return None if r is None else r["par"]


def build_one(args):
    """case → write npz, return validation dict (or dict(uid, error))."""
    uid, arm, code_root, out_dir, check_g1, geo_side = args
    try:
        rep = load_rep(uid, "os2s2"); n = int(rep["n_branch"]); par = np.asarray(rep["parent_idx"])[:n].astype(np.int64)
        curve = np.asarray(rep["curve"], np.float64)[:n]; assert curve.shape == (n, 12), curve.shape
        sb = NC.s_b_of(rep).astype(np.float32).astype(np.float64); an = rep["anatomy"]
        z, D, n_geo = RN.encode(curve, par, sb, an, VARIANT)
        assert np.array_equal(D, RN.decode(z, par, sb, an, VARIANT)), "Encoding end and decoding end reconstruction inconsistency"
        nonroot = par >= 0; assert not np.any(z[nonroot][:, list(ZROOT)]), "Non-root branches z at dimensions 9–11 should always be 0"
        assert n_geo == 9 * int(nonroot.sum()) + 12 * int((~nonroot).sum())
        gs = Path(geo_side) / f"{uid}.npz" if geo_side else None
        geo_chk = None
        if gs is not None and gs.exists():                                           # The reconstruction geometry sidecar (geo_y = z, s_b) must match bit for bit
            gz = np.load(gs); assert np.array_equal(gz["geo_y"], z) and np.array_equal(gz["s_b"], sb.astype(np.float32)), "Geometry differs from the reconstruction sidecar"
            geo_chk = True
        cp = code_path(code_root, arm, uid)
        if not cp.exists():
            return dict(uid=uid, error=f"Missing surface code {cp}")
        u = np.load(cp)["b"].astype(np.float32); assert u.ndim == 2 and len(u) == n, (u.shape, n)
        if check_g1:
            gp = _g1_par(uid)
            if gp is not None:
                assert np.array_equal(gp, par), "os2s2 parent pointer inconsistent with G1 symbol bank"
        g = C1.stream_to_gen(par); order = g["order"]; k = u.shape[1]
        tok = np.zeros((n + 1, ZD + 1 + k), np.float32)
        tok[1:, :ZD] = z[order]; tok[1:, ZD] = np.log(sb[order]).astype(np.float32); tok[1:, ZD + 1:] = u[order]
        droot = np.zeros(n + 1, bool); droot[1:] = g["gpar"][1:] == 0
        assert droot.sum() == (~nonroot).sum()
        addr = C2.addr_gen(par)
        dst = Path(out_dir) / f"{uid}.npz"; tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, uid=np.array(uid), ds=np.array(rep["ds"]), anatomy=np.array(an), arm=np.array(arm), k=np.array(k), variant=np.array(VARIANT),
                            par=par.astype(np.int32), z=z.astype(np.float32), sb=sb.astype(np.float32), logsb=np.log(sb).astype(np.float32), u=u,
                            order=order.astype(np.int32), nchild=g["nchild"].astype(np.int16), gpar=g["gpar"].astype(np.int32), depth=g["depth"].astype(np.int16),
                            sib=g["sib"].astype(np.int16), rootid=g["rootid"].astype(np.int16), addr=addr.astype(np.float32), tok=tok, droot=droot,
                            n_geo=np.array(n_geo), n_root=np.array(int((~nonroot).sum())))
        tmp.replace(dst)
        return dict(uid=uid, an=an, ds=str(rep["ds"]), n=n, k=k, n_geo=int(n_geo), n_root=int((~nonroot).sum()), geo_side=geo_chk)
    except Exception as e:                                                           # noqa: BLE001 (per case errors, fails overall after aggregation)
        return dict(uid=uid, error=f"{type(e).__name__}: {e}")


def load_runrec(pattern):
    """Reconstruct runtime record (encode_shape's jsonl, one line contains uid and top-level n_geo) → {uid: n_geo}."""
    out = {}
    for f in sorted(glob.glob(pattern, recursive=True)):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ng = r.get("n_geo", (r.get("shape_codec") or {}).get("n_geo")) if isinstance(r, dict) else None   # encode_shape line: shape_codec.n_geo
            if "uid" in r and ng is not None:
                out[r["uid"]] = int(ng)
    return out


def load_tree(path):
    """read a code bank npz → dict (for g4_diff / g4_sample)."""
    z = np.load(path, allow_pickle=False); d = {k: z[k] for k in z.files}
    for k in ("uid", "ds", "anatomy", "arm", "variant"):
        d[k] = str(d[k])
    for k in ("k", "n_geo", "n_root"):
        d[k] = int(d[k])
    d["n"] = len(d["par"])
    return d


def compute_stats(paths, k):
    """Per-dimensional mean / standard deviation (raw vs. asinh tail compression, two versions). z dimensions 9–11 use only root branch."""
    D = ZD + 1 + k; acc = {v: [np.zeros(D), np.zeros(D), np.zeros(D), np.zeros(D)] for v in ("raw", "asinh")}   # compute mean before n, Σx, Σx², Σx⁴; do this twice
    rows = []; roots = []
    for p in paths:
        t = load_tree(p); assert t["k"] == k, (p, t["k"], k)
        rows.append(t["tok"][1:].astype(np.float64)); roots.append(t["droot"][1:])
    X = np.concatenate(rows); R = np.concatenate(roots); out = {}
    for v in ("raw", "asinh"):
        Y = X.copy()
        if v == "asinh":
            Y[:, :ZD] = np.arcsinh(Y[:, :ZD])
        mean = np.zeros(D); std = np.ones(D); kurt = np.zeros(D); amax = np.zeros(D); cnt = np.zeros(D, np.int64)
        for j in range(D):
            col = Y[R, j] if j in ZROOT else Y[:, j]; cnt[j] = len(col); mean[j] = col.mean(); std[j] = col.std() + 1e-6
            kurt[j] = float((((col - mean[j]) / std[j]) ** 4).mean()); amax[j] = float(np.abs(col).max())
        out[v] = dict(mean=mean.tolist(), std=std.tolist(), kurtosis=np.round(kurt, 3).tolist(), abs_max=np.round(amax, 3).tolist(), n=cnt.tolist())
    return out, int(len(paths)), int(len(X)), int(R.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["Train", "Val"]); ap.add_argument("--arm", required=True, help="Surface layer arm name, case R12s_B3 / R12s_B8")
    ap.add_argument("--code-root", type=Path, required=True, help="Its below sbneck_<arm>_c_nq/rep/<uid>.npz (Val: outputs/baselines; Train: outputs/gen4/bank_arms)")
    ap.add_argument("--out", type=Path, default=OUT); ap.add_argument("--runrec", default="", help="reconstruction run log jsonl glob (verify n_geo; empty = no verify)")
    ap.add_argument("--geo-side", default="", help="Optional directory for bitwise verification of geo_y and s_b in <uid>.npz (Val: outputs/baselines/sbneck_R12geo_rep_r12ns)")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--limit", type=int, default=0, help="Run only first few cases (smoke tests)"); ap.add_argument("--uids", default="", help="comma-separated uid (smoke)")
    ap.add_argument("--skip-existing", action="store_true"); ap.add_argument("--allow-missing", action="store_true", help="Missing surface code examples report only, no failure judgment (when train code bank not completed)")
    ap.add_argument("--stats", action="store_true", help="Compute statistics after assembly (using only Train)"); ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--stats-split", default="Train", choices=["Train", "Val"], help="Split taken from Train; Val used only for smoke (stats.json marks smoke)")
    ap.add_argument("--allow-partial", action="store_true", help="Statistics allow G1 training set to be incomplete (only for smoke testing, marked as smoke in stats.json)")
    a = ap.parse_args()
    assert a.split in ("Train", "Val") and a.stats_split in ("Train", "Val")                   # Do not read Test
    od = bank_dir(a.out, a.arm, a.split); od.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    if not a.stats_only:
        ids = [u for _, u in uids(a.split)]
        if a.uids:
            want = a.uids.split(","); ids = [u for u in ids if u in want]; assert len(ids) == len(want), "There exists a uid not in this split"
        if a.limit:
            ids = ids[:a.limit]
        if a.skip_existing:
            ids = [u for u in ids if not (od / f"{u}.npz").exists()]
        jobs = [(u, a.arm, str(a.code_root), str(od), a.split == "Train", a.geo_side) for u in ids]
        if a.workers > 1 and len(jobs) > 1:
            with Pool(a.workers) as pool:
                res = pool.map(build_one, jobs, chunksize=4)
        else:
            res = [build_one(j) for j in jobs]
        err = [r for r in res if "error" in r]; ok = [r for r in res if "error" not in r]
        miss = [r for r in err if r["error"].startswith("Missing surface code")]; hard = [r for r in err if not r["error"].startswith("Missing surface code")]
        rr = load_runrec(a.runrec) if a.runrec else {}; ng_bad = [(r["uid"], r["n_geo"], rr[r["uid"]]) for r in ok if r["uid"] in rr and rr[r["uid"]] != r["n_geo"]]
        ng_chk = sum(r["uid"] in rr for r in ok)
        man = dict(section="EXPERIMENT_LOG §82.42.66 Phase 2: G4 code bank assembly", split=a.split, arm=a.arm, code_root=str(a.code_root), variant=VARIANT, n_requested=len(jobs),
                   n_ok=len(ok), n_missing_code=len(miss), n_error=len(hard), errors=hard[:50], missing=[r["uid"] for r in miss][:50],
                   n_geo_side_checked=sum(bool(r.get("geo_side")) for r in ok), n_geo_checked=ng_chk, n_geo_mismatch=ng_bad[:50], runrec=a.runrec, k=sorted({r["k"] for r in ok}),
                   by_anat={an: sum(r["an"] == an for r in ok) for an in C1.AN_ORDER}, sec=round(time.monotonic() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                   cmd=" ".join(sys.argv), r12n_stats_sha256=hashlib.sha256(RN.STATS_PATH.read_bytes()).hexdigest())
        (od / f"manifest_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[g4_bank] {a.split} {a.arm}: success {len(ok)}, Missing surface code {len(miss)}, Error {len(hard)}; n_geo verification {ng_chk} cases, mismatches {len(ng_bad)}; Bitwise geometry sidecar checks {man['n_geo_side_checked']} cases; {man['sec']}s", flush=True)
        for r in hard[:5]:
            print("  Error", r["uid"], r["error"], flush=True)
        if hard or ng_bad or (miss and not a.allow_missing):
            raise SystemExit("Code bank assembly error (see manifest)")
    if a.stats or a.stats_only:
        sd = bank_dir(a.out, a.arm, a.stats_split); split = C1.load_split(); smoke = a.stats_split != "Train" or a.allow_partial
        if a.stats_split == "Train":
            want = [u for an in C1.AN_ORDER for u in split["train"][an]]; paths = [sd / f"{u}.npz" for u in want]; have = [p for p in paths if p.exists()]
            if len(have) < len(paths) and not a.allow_partial:
                raise SystemExit(f"G1 training set {len(paths)} cases, only {len(have)} Case in code bank: Train code bank not fully completed, no statistics (smoke test can add --allow-partial)")
            paths = have
        else:
            paths = sorted(sd.glob("*.npz"))
        k = load_tree(paths[0])["k"]; st, ntree, nbr, nroot = compute_stats(paths, k)
        out = dict(section="EXPERIMENT_LOG §82.42.66 Phase 2: G4 code bank dimension-wise statistical quantities", arm=a.arm, k=k, D=ZD + 1 + k, dims=dim_names(k), z_root_only_dims=list(ZROOT),
                   source_split=a.stats_split, subset="G1 training set (split.json’s train)" if a.stats_split == "Train" else "all (smoke)", n_tree=ntree, n_branch=nbr, n_root=nroot,
                   smoke=bool(smoke), note="raw = [z, log s_b, u]; asinh = z; # element-wise asinh applied to z, log s_b and u unchanged; z dimensions 9–11 use only root branch statistics; std incremented by 1e-6.",
                   time=time.strftime("%Y-%m-%d %H:%M:%S"), cmd=" ".join(sys.argv), **st)
        p = Path(a.out) / f"bank_{a.arm}" / ("stats.json" if not smoke else "stats_smoke.json"); p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[g4_bank] statistics → {p} ({ntree} trees, {nbr} a branch, root {nroot}; smoke={smoke})", flush=True)


if __name__ == "__main__":
    main()
