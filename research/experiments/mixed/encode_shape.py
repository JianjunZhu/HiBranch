#!/usr/bin/env python3
"""Encoding of shape codes (case-fitted) and end-to-end evaluation (EXPERIMENT_LOG §82.7). Read-only Val (Test must be frozen before further registration).

two processes (--arms):
  shape_rep: anchors + shape code decoded directly (os2s2) → output (sidecar rb2 already contains supervised patch points)
  shape_codec representation → codec (quantization) → decoded anchor + shape code → output (closed loop: shape code fits on compressed geometry),
               Compensate for geometry compression errors; supervised patch recalculated based on new anchors)
Shape code fitted by case (freeze readout network, same as shape_readout.fit_codes), then quantized by step size in --q list (0 = no quantization),
Reconstruct at each step size {Phi<0} and evaluate six metrics; bitrate estimated using "discrete Laplace, per-dimensional scale drawn from all cases in this batch" (development set protocol, slightly optimistic).

§82.16 Coding End Options (default fully off, same as original behavior; network unchanged, only modifies "how to fit the code" — the encoder already sees the full mask):
  --sched cos       cosine annealing schedule to 0 (originally constant 1e-2, final stage with Adam noise)
  --dense-band N    support contains all surface voxels (|EDT-SDF| < 2 voxels, at most N of them) plus inner and outer hinge (clearance sign_m)
  --dense-far N     change surface point to support inner |SDF| >= 2 voxel centers at most N (originally 12000 in rb2) voxels
  --mine R          Fit completed, reconstruct once, add misclassified voxels to inner/outer supervision, then fit --mine-steps steps; repeat R rounds
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/mixed"))
from common import BANK, uids, load_rep, junc_of, load_mask, support_mask, anchor_features_canon   # noqa: E402
from evaluate import ref_skeleton, load_codec                                                     # noqa: E402
from metrics_full import reference_full, score_full                                               # noqa: E402
from shape_readout import Tree, fit_codes, fit_codes_multi, bern, _load, blend_film             # noqa: E402
from generalize_b1 import Gen                                                                     # noqa: E402
from learned_local import Decoder                                                                 # noqa: E402
from train_b1 import blend                                                                        # noqa: E402


QW = 2                                                     # number of threads for kd-tree in query_patches (--workers; result is independent of thread count)
import entropy_model as EM                                                                          # noqa: E402
from build_bank import ANATOMY as ANAT_OF                                                           # noqa: E402


def load_shape(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    gen = Gen(0, 7, ck["latent_dim"]).to(dev); dec = Decoder(ck["latent_dim"], ck["dec_hidden"], ck["dec_layers"]).to(dev)
    gen.load_state_dict(ck["gen"]); dec.load_state_dict(ck["dec"]); gen.eval(); dec.eval()
    for p in list(gen.parameters()) + list(dec.parameters()):
        p.requires_grad_(False)
    return gen, dec, ck


def cap_basis(t, own, n_branch, deg_c):
    """Identifiable cap: branch b's codeword order d_b = min(deg_c, n_b − 1) (n_b is the number of anchors on this branch; 0 anchors yields −1, no codeword transmission);
    Anchor basis functions take d_b-th order Bernstein basis, all other columns are 0 (excess control point gradients are 0, always 0, not encoded) → (basis (n, deg_c+1), d_b)"""
    nanc = np.bincount(own[own >= 0], minlength=n_branch); db = np.minimum(deg_c, nanc - 1).astype(np.int64)
    Bm = np.zeros((len(own), deg_c + 1), np.float32)
    for d in range(deg_c + 1):
        sel = (own >= 0) & (db[np.maximum(own, 0)] == d)
        if sel.any():
            Bm[sel, :d + 1] = bern(t[sel], d)
    return Bm, db


def codec_tree(uid, codec, stats, K, keep_b, n_far, dev, deg_c=3, geo=None, deg_cap=False):
    """Codec output → decode anchor → compute supervision patch (same rules as build_rb2.one), assemble into dict with same format as rb2.

    geo = (geometry bitstream configuration, Prior64) (§82.30) when geometry is taken from the decoding result of the real bitstream: quantization gain, dequantized pose, normalized order of junc;
    geometry_bytes = real_bitstream_bytes, per_case full-field decode verification, fail then error. Not provided then old protocol (continuous gain + ideal code length)."""
    from scipy import ndimage as ndi
    from graph_rep import decode_graph_meta
    from tree_graph import query_patches
    from mixed_codec import prepare
    r = load_rep(uid, codec.rep_version); prepare([r], stats)
    ginfo = None
    if geo is not None:
        from geo_bitstream import honest_geometry
        rr, ginfo = honest_geometry(codec, stats, geo[0], geo[1], r, dev)
        if not ginfo["ok"]:
            raise RuntimeError(f"Geometry bitstream verification failed {ginfo['ok_detail']}")
        n = rr["n_branch"]; gb = float(ginfo["bytes"])
    else:
        with torch.no_grad():
            o = codec([r], dev)
        s = stats[r["anatomy"]]; n = r["n_branch"]; cd = 3 * (r["deg"] + 1)
        v = o["out"][0, :n].cpu().numpy().astype(np.float64) * s["sd"] + s["mu"]
        rr = dict(curve=v[:, :cd], rprof=v[:, cd:], deg=r["deg"], rdeg=r["rdeg"], basis=r["basis"], root_pos=r["root_pos"],
                  root_frame=r["root_frame"], parent_idx=r["parent_idx"], junc=junc_of(r))
        gb = float(o["bits"]) / 8.0 + float(r["extra_bits"]) / 8.0
    C, R, own, t = decode_graph_meta(rr, alpha=1.0, K=K, synth_junc=True)
    d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); vox = float(np.mean(sp)); mk = load_mask(d)
    P = d["P"][:keep_b].astype(np.float64); y = d["y_mesh"][:keep_b]
    ib, wb, ob, rb = query_patches(P, C, R, warn=False, workers=QW); kb = (ib >= 0).any(1)
    sdf = ndi.distance_transform_edt(~mk, sampling=sp) - ndi.distance_transform_edt(mk, sampling=sp)
    cand = np.argwhere(support_mask(C, R, mk.shape, sp) & (np.abs(sdf) >= 2.0 * vox))
    rng = np.random.default_rng(0); pick = cand[np.sort(rng.choice(len(cand), min(n_far, len(cand)), replace=False))] if len(cand) else cand
    iff, wf, of, rf = query_patches(pick * sp, C, R, warn=False, workers=QW); kf = (iff >= 0).any(1)
    ic, wc, oc, rc = query_patches(C, C, R, warn=False, workers=QW)
    jn = own < 0; jid = np.full(len(own), -1, np.int64); jid[jn] = np.arange(int(jn.sum()))
    Bm, db = cap_basis(t, own, int(n), deg_c) if deg_cap else (bern(t, deg_c), None)
    raw = dict(uid=uid, ds=uid.split("__")[0], vox=vox, F=anchor_features_canon(C, R), owner=own.astype(np.int64), jid=jid,
               B=Bm, n_branch=int(n), n_junc=int(jn.sum()), r=(R / K).astype(np.float32), deg_b=db,
               b=[ib[kb], wb[kb], ob[kb], rb[kb], y[kb]], f=[iff[kf], wf[kf], of[kf], rf[kf], sdf[tuple(pick[kf].T)].astype(np.float32)],
               c=[ic, wc, oc, rc])
    if ginfo is not None:
        raw["geo_info"] = {k: ginfo[k] for k in ("bytes", "ideal", "parts", "n_links", "old_estimate", "mae_cont", "mae_q", "bits_cont", "bits_q")}
        raw["geo_sym"] = ginfo["_sym"]
    return raw, C, R, gb


def sign_points(sdf, sup, sp, C, R, lo, hi, cap, seed):
    """support inner lo <= |SDF|/voxel < hi: randomly sample up to cap voxel centers and return patches and SDF values (positive outside, negative inside)."""
    from tree_graph import query_patches
    vox = float(np.mean(sp)); a = np.abs(sdf)
    cand = np.argwhere(sup & (a >= lo * vox) & (a < hi * vox))
    if len(cand) > cap:
        cand = cand[np.sort(np.random.default_rng(seed).choice(len(cand), cap, replace=False))]
    idx, wgt, off, rad = query_patches(cand * sp, C, R, warn=False, workers=QW); k = (idx >= 0).any(1)
    return idx[k], wgt[k], off[k], rad[k], sdf[tuple(cand[k].T)].astype(np.float32)


class Support:
    """A flow (anchor C, R) supports all voxel centers and patches inside, checked once (--support-cache, §82.16 speedup).

    Reconstruction of each q, back-dig, and overall primitive supervision is taken from here. Candidate order matches np.argwhere, reconstructed blocks match rasterise,
    Thus, sampling, misclassification set, and sequential inspection are identical.
    """

    def __init__(self, C, R, shape, sp, chunk=500_000):
        from tree_graph import query_patches
        self.shape = shape; self.vox = np.argwhere(support_mask(C, R, shape, sp))
        parts = [query_patches(self.vox[i:i + chunk] * sp, C, R, warn=False, workers=QW)
                 for i in range(0, len(self.vox), chunk)] or [query_patches(np.zeros((0, 3)), C, R, warn=False)]
        self.idx, self.wgt, self.off, self.rad = (np.concatenate([q[j] for q in parts]) for j in range(4))
        self.cov = (self.idx >= 0).any(1)

    def sign_points(self, sdf, sp, lo, hi, cap, seed):
        """same sign_points: lo <= |SDF|/Voxel < hi's support voxels, at most cap ones (same random number, same order)."""
        vox = float(np.mean(sp)); a = np.abs(sdf[tuple(self.vox.T)])
        cand = np.flatnonzero((a >= lo * vox) & (a < hi * vox))
        if len(cand) > cap:
            cand = cand[np.sort(np.random.default_rng(seed).choice(len(cand), cap, replace=False))]
        cand = cand[self.cov[cand]]
        return self.idx[cand], self.wgt[cand], self.off[cand], self.rad[cand], sdf[tuple(self.vox[cand].T)].astype(np.float32)

    @torch.no_grad()
    def rasterise(self, tree, gen, dec, Zs, Zj, dev, chunk=250_000, film=None):
        T = lambda v, t=torch.float32: torch.as_tensor(v, dtype=t, device=dev)
        z = tree.latent(gen, Zs, Zj); out = np.zeros(self.shape, bool)
        for i in range(0, len(self.vox), chunk):
            s = slice(i, i + chunk); cov = self.cov[s]
            if cov.any():
                a_ = (T(self.idx[s][cov], torch.int64), T(self.wgt[s][cov]), T(self.off[s][cov]), T(self.rad[s][cov]))
                if film is None:
                    phi = blend(z, dec, *a_).cpu().numpy()
                else:                                     # Per case FiLM (§82.25): Same coefficients broadcast to all points
                    n_ = len(a_[0]); phi = blend_film(z, dec, *a_, film[0].expand(n_, *film[0].shape),
                                                      film[1].expand(n_, *film[1].shape)).cpu().numpy()
                w = self.vox[s][cov][phi < 0]; out[w[:, 0], w[:, 1], w[:, 2]] = True
        return out

    def errors(self, pred, L):
        """support with patch-covered misclassified voxels → patch + innerouter label (same argwhere((pred != L) & sup) then remove uncovered ones)."""
        v = tuple(self.vox.T); e = np.flatnonzero((pred[v] != L[v]) & self.cov)
        return self.idx[e], self.wgt[e], self.off[e], self.rad[e], np.where(L[v][e], -1.0, 1.0), int(((pred != L)[v]).sum())


@torch.no_grad()
def rasterise(tree, gen, dec, Zs, Zj, C, R, shape, sp, dev, chunk=250_000):
    from tree_graph import query_patches
    T = lambda v, t=torch.float32: torch.as_tensor(v, dtype=t, device=dev)
    z = tree.latent(gen, Zs, Zj); cand = np.argwhere(support_mask(C, R, shape, sp)); out = np.zeros(shape, bool)
    for i in range(0, len(cand), chunk):
        v = cand[i:i + chunk]; idx, wgt, off, rad = query_patches(v * sp, C, R, warn=False, workers=QW)
        cov = (idx >= 0).any(1)
        if cov.any():
            phi = blend(z, dec, T(idx[cov], torch.int64), T(wgt[cov]), T(off[cov]), T(rad[cov])).cpu().numpy()
            w = v[cov][phi < 0]; out[w[:, 0], w[:, 1], w[:, 2]] = True
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", type=Path, required=True); ap.add_argument("--codec", type=Path, default=None)
    ap.add_argument("--arms", default="shape_rep"); ap.add_argument("--q", default="0,0.05,0.1,0.2")
    ap.add_argument("--fit-steps", type=int, default=1500); ap.add_argument("--lr-code", type=float, default=1e-2)
    ap.add_argument("--datasets", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--post", default="", choices=["", "keep"], help="keep: retain connected components of size >= max(100, 1%% of the largest component) after prediction")
    ap.add_argument("--qat-q", type=float, default=0.0); ap.add_argument("--qat-steps", type=int, default=500)
    ap.add_argument("--lam-code", type=float, default=None, help="Coverage checkpoint shape code L2 prior")
    ap.add_argument("--sched", default="const", choices=["const", "cos"])
    ap.add_argument("--dense-band", type=int, default=0); ap.add_argument("--dense-far", type=int, default=0)
    ap.add_argument("--dense-pts", type=int, default=16384); ap.add_argument("--dense-w", type=float, default=1.0)
    ap.add_argument("--mine", type=int, default=0); ap.add_argument("--mine-steps", type=int, default=1000)
    ap.add_argument("--mine-lr", type=float, default=3e-3); ap.add_argument("--mine-pts", type=int, default=8192)
    ap.add_argument("--fit-pts", type=int, default=0, help="Fit number of shell points per step (0 = training value from checkpoint)")
    ap.add_argument("--fit-far-pts", type=int, default=0)
    ap.add_argument("--deg-code", type=int, default=0, help="Shape code curve order (0 = training value from checkpoint; decoder sees z, can be modified)")
    ap.add_argument("--support-cache", action="store_true", help="Each patch of support voxels is checked only once per flow (result identical to current check, only speed-up)")
    ap.add_argument("--fused", action="store_true", help="Blend terms are combined into a single evaluation (same math, same sampling, only faster)")
    ap.add_argument("--qref", default="", choices=["", "ste", "sga"], help="§82.17: Quantization-aware continuation fitting based on target step size (requires --support-cache)")
    ap.add_argument("--qref-q", type=float, default=0.1); ap.add_argument("--qref-steps", type=int, default=1000)
    ap.add_argument("--qref-lr", type=float, default=3e-3); ap.add_argument("--qref-rounds", type=int, default=2)
    ap.add_argument("--batch", type=int, default=0, help="Number of cases fitted simultaneously by a process (multiple cases combined in one forward pass, §82.16 speedup; requires --support-cache)")
    ap.add_argument("--film", action="store_true", help="§82.25: Per-case decoder hidden layer FiLM coefficients transmitted via bitstream (requires --batch)")
    ap.add_argument("--split", default="Val", choices=["Train", "Val", "Test"], help="§82.29: Train is used only for fitting entropy models (with --no-score); §82.42.201: Test must pass the freeze gate")
    ap.add_argument("--no-score", action="store_true", help="Output only quantized symbols, no reconstruction, no scoring (for entropy model fitting)")
    ap.add_argument("--prior", type=Path, default=None, help="§82.29: Entropy model JSON; encode true interval as specified during evaluation and verify decoding")
    ap.add_argument("--rate-lam", type=float, default=0.0, help="§82.29: Rate weight for SGA stage (per kB), requires --prior and --qref")
    ap.add_argument("--rate-lams", default="", help="§82.29: Multiple λ share the main fit and back-dig, each connected to a segment of SGA; output <out>_lam<λ>.jsonl")
    ap.add_argument("--film-q", type=float, default=0.02); ap.add_argument("--film-lr", type=float, default=0.1, help="multiple of relative shape code learning rate")
    ap.add_argument("--film-lam", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=2, help="kd-tree query thread count")
    ap.add_argument("--geo-cfg", type=Path, default=None, help="§82.30: Geometry bitstream configuration (geo_bitstream select output); if provided, geometry is taken from the decoded result of the real bitstream")
    ap.add_argument("--deg-cap", action="store_true", help="§82.36: Branch curve degree capped by the number of anchors d_b = min(order, n_b − 1)")
    ap.add_argument("--amp", default="", choices=["", "bf16"], help="§82.38: Forward decoder quantization uses automatic mixed precision bf16 (default fp32)")
    ap.add_argument("--rate-ctx", type=Path, default=None, help="§82.37: The branch coding part of the SGA rate term uses this shape context entropy model (ctx_entropy / ctx_entropy_deg checkpoint)")
    ap.add_argument("--uids-file", type=Path, default=None, help="§82.40: Code only cases listed in the list (one uid per line)")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--device", default="cuda:6")
    a = ap.parse_args()
    global QW
    QW = a.workers
    torch.set_num_threads(2); dev = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = True
    gen, dec, ck = load_shape(a.shape, dev); K = float(ck["K"]); D = ck["latent_dim"]; A = ck["args"]
    DEGC = a.deg_code or ck.get("deg_code", 3)
    PTS, FPTS = a.fit_pts or A["pts"], a.fit_far_pts or A["far_pts"]
    codec, stats = load_codec(a.codec, dev) if a.codec else (None, None)
    a.GEO = None
    if a.geo_cfg:
        from geo_bitstream import load_cfg, Prior64
        a.GEO = (load_cfg(a.geo_cfg, codec), Prior64(codec))
    a.CTXRATE = None
    if a.rate_ctx:                                            # Section 82.37: Rate term uses shape coders context entropy model (requires --geo-cfg, --prior, --rate-lam)
        assert a.GEO is not None and a.prior and a.rate_lam, "--rate-ctx requires --geo-cfg, --prior, and --rate-lam"
        from ctx_rate import CtxRate
        a.CTXRATE = CtxRate(a.rate_ctx, codec, stats, a.GEO[0], dev)
    if a.split == "Test":                                     # §82.42.201: Test Gate — environment variable ARBOR_TEST_FREEZE points to frozen records; permit passage only after individual file sha256 verification passes
        import hashlib, os
        fz = os.environ.get("ARBOR_TEST_FREEZE"); assert fz, "Read Test requires ARBOR_TEST_FREEZE=<freeze records>"
        bad = [f for f, h in json.load(open(fz))["sha256"].items() if hashlib.sha256(open(f, "rb").read()).hexdigest() != h]
        assert not bad, ("Freeze check failed", bad)
    ids = uids(a.split, set(a.datasets.split(",")) if a.datasets else None)
    if a.limit:
        ids = [x for ds in sorted({d for d, _ in ids}) for x in [y for y in ids if y[0] == ds][:a.limit]]
    if a.uids_file:                                           # §82.40: Select cases by list (in the same order as above, remove those not on the list)
        want = {l.strip() for l in open(a.uids_file) if l.strip()}
        ids = [x for x in ids if x[1] in want]
    ids = [u for i, (_, u) in enumerate(ids) if i % a.shards == a.shard]
    qs = [float(x) for x in a.q.split(",")]; arms = a.arms.split(",")
    if a.qref:
        qs = [a.qref_q]                                       # The code is fitted with this step size; other step sizes are meaningless
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["uid"] for l in open(a.out)} if a.out.exists() else set()
    if a.rate_lams:
        assert a.batch and a.support_cache and a.qref and a.prior, "--rate-lams requires --batch --support-cache --qref --prior"
        run_lams(a, ids, arms, qs, gen, dec, ck, codec, stats, dev)
        return
    if a.batch:                                               # Batch path: retry calculation on failed lines (e.g., out of GPU memory), summarize by uid taking the last row
        done = {r["uid"] for r in map(json.loads, open(a.out)) if "error" not in r} if a.out.exists() else set()
        assert a.support_cache, "--batch requires --support-cache"
        with open(a.out, "a") as fh:
            run_batched(a, [u for u in ids if u not in done], arms, qs, gen, dec, ck, codec, stats, dev, fh)
        return
    with open(a.out, "a") as fh:
        for u in ids:
            if u in done:
                continue
            t0 = time.monotonic(); row = dict(uid=u, ds=u.split("__")[0])
            try:
                d = np.load(BANK / f"{u}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d)
                ref = reference_full(u, L, ref_skeleton(u, L), BANK)
                if a.dense_band or a.dense_far or a.mine:
                    from scipy import ndimage as ndi
                    sdf = ndi.distance_transform_edt(~L, sampling=sp) - ndi.distance_transform_edt(L, sampling=sp)
                for arm in arms:
                    if arm == "shape_rep":
                        raw = _load((u, f"rb2_K{K:g}", A["keep_band"], A["keep_far"], DEGC))
                        s2 = np.load(BANK / f"{u}.rb2_K{K:g}.npz"); C, R = s2["C"].astype(np.float64), s2["R"].astype(np.float64)
                        geo_bytes = None
                    else:
                        raw, C, R, geo_bytes = codec_tree(u, codec, stats, K, A["keep_band"], A["keep_far"], dev, DEGC, a.GEO, a.deg_cap)
                    tree = Tree(raw, dev, D); info = {}; tc = time.monotonic()
                    Sup = Support(C, R, L.shape, sp) if a.support_cache else None
                    if (a.dense_band or a.dense_far or a.mine) and Sup is None:
                        sup = support_mask(C, R, L.shape, sp)
                    if a.dense_band:
                        sb = Sup.sign_points(sdf, sp, 0.0, 2.0, a.dense_band, 1) if Sup else sign_points(sdf, sup, sp, C, R, 0.0, 2.0, a.dense_band, 1)
                        tree.add_sign_set(*sb[:4], np.sign(sb[4]), a.dense_pts, dev); info["n_dense_band"] = int(len(sb[4]))
                    if a.dense_far:
                        sf = Sup.sign_points(sdf, sp, 2.0, np.inf, a.dense_far, 2) if Sup else sign_points(sdf, sup, sp, C, R, 2.0, np.inf, a.dense_far, 2)
                        Tt = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
                        tree.f = [Tt(sf[0], torch.int32), Tt(sf[1]), Tt(sf[2]), Tt(sf[3]), Tt(sf[4])]; info["n_dense_far"] = int(len(sf[4]))
                    lam = a.lam_code if a.lam_code is not None else A["lam_code"]
                    sw, sm = A.get("sign_w", 0.0), A.get("sign_m", 0.25)
                    dw = a.dense_w if (a.dense_band or a.mine) else 0.0
                    info["t_prep"] = round(tc - t0, 1); tc = time.monotonic()
                    Zs, Zj = fit_codes(tree, gen, dec, a.fit_steps, a.lr_code, PTS, FPTS, A["center_w"], lam, dev,
                                       0, sw, sm, a.qat_q, a.qat_steps if a.qat_q > 0 else 0, sched=a.sched, dense_w=dw, fused=a.fused)
                    info["t_fit"] = round(time.monotonic() - tc, 1); tc = time.monotonic()
                    for rnd in range(a.mine):                 # Back-excavation: Add misclassified voxels (support interior, with patch coverage) to internal/external supervision, then fit
                        if Sup is not None:
                            ie, we, oe, re_, sg, n_err = Sup.errors(Sup.rasterise(tree, gen, dec, Zs, Zj, dev), L)
                            info.setdefault("mine_err", []).append(n_err)
                            if not n_err:
                                break
                            tree.add_sign_set(ie, we, oe, re_, sg, a.mine_pts, dev)
                        else:
                            from tree_graph import query_patches
                            err = np.argwhere((rasterise(tree, gen, dec, Zs, Zj, C, R, L.shape, sp, dev) != L) & sup)
                            info.setdefault("mine_err", []).append(int(len(err)))
                            if not len(err):
                                break
                            ie, we, oe, re_ = query_patches(err * sp, C, R, warn=False, workers=QW); k = (ie >= 0).any(1)
                            tree.add_sign_set(ie[k], we[k], oe[k], re_[k], np.where(L[tuple(err[k].T)], -1.0, 1.0), a.mine_pts, dev)
                        Zs, Zj = fit_codes(tree, gen, dec, a.mine_steps, a.mine_lr, PTS, FPTS, A["center_w"], lam, dev,
                                           1 + rnd, sw, sm, sched="cos", dense_w=a.dense_w, init=(Zs, Zj), fused=a.fused)
                    if a.mine:
                        info["t_mine"] = round(time.monotonic() - tc, 1)
                    if a.qref:                                # Quantized perception continuity: reconstructive back-digging of misclassifications after quantization, followed by quantization-precise forward fitting (§82.17)
                        assert Sup is not None, "--qref needed --support-cache"
                        qq = a.qref_q; tc = time.monotonic()
                        for rnd in range(a.qref_rounds):
                            ie, we, oe, re_, sg, n_err = Sup.errors(Sup.rasterise(tree, gen, dec, torch.round(Zs / qq) * qq,
                                                                                  torch.round(Zj / qq) * qq, dev), L)
                            info.setdefault("qref_err", []).append(n_err)
                            if n_err:
                                tree.add_sign_set(ie, we, oe, re_, sg, a.mine_pts, dev)
                            Zs, Zj = fit_codes(tree, gen, dec, a.qref_steps, a.qref_lr, PTS, FPTS, A["center_w"], lam, dev,
                                               11 + rnd, sw, sm, sched="cos", dense_w=a.dense_w, init=(Zs, Zj),
                                               qref=dict(mode=a.qref, q=qq, tau0=0.5, tau1=0.05), fused=a.fused)
                        info["t_qref"] = round(time.monotonic() - tc, 1)
                    tc = time.monotonic(); res = {}
                    for q in qs:
                        if q > 0:
                            Zq, Jq = torch.round(Zs / q) * q, torch.round(Zj / q) * q
                            sym = torch.cat([torch.round(Zs / q).flatten(), torch.round(Zj[:tree.n_junc] / q).flatten()]).cpu().numpy()
                        else:
                            Zq, Jq, sym = Zs, Zj, None
                        P = Sup.rasterise(tree, gen, dec, Zq, Jq, dev) if Sup is not None else rasterise(tree, gen, dec, Zq, Jq, C, R, L.shape, sp, dev)
                        if a.post == "keep" and P.any():
                            from tree_reconstruct import keep_components
                            P = keep_components(P)
                        extra = {}
                        if sym is not None:                   # Quantize symbol and rate allocation during summarization using discrete Laplace estimation over all cases
                            sdir = a.out.parent / (a.out.stem + "_sym"); sdir.mkdir(exist_ok=True)
                            fn = sdir / f"{u}__{arm}__q{q:g}.npz"; np.savez_compressed(fn, sym=sym.astype(np.int16))
                            extra.update({"sym_file": str(fn), "n_sym": int(len(sym))})           # Equivalent to the original formulation
                        res[str(q)] = score_full(P, ref) | extra
                    info["t_raster"] = round(time.monotonic() - tc, 1)
                    row[arm] = dict(res=res, band_err=tree.band_err(tree.latent(gen, Zs, Zj), dec), geo_bytes=geo_bytes, geo_info=raw.get("geo_info"),
                                    n_branch=tree.n_branch, n_junc=tree.n_junc, deg_code=DEGC) | info
            except Exception as ex:
                row["error"] = repr(ex)[:300]
            row["sec"] = round(time.monotonic() - t0, 1)
            fh.write(json.dumps(row) + "\n"); fh.flush()


def run_batched(a, todo, arms, qs, gen, dec, ck, codec, stats, dev, fh):
    """--batch: every a.batch cases as a group, fit_codes_multi for all (cases, processes) in the group; other steps per case follow single-case paths."""
    K = float(ck["K"]); D = ck["latent_dim"]; A = ck["args"]; DEGC = a.deg_code or ck.get("deg_code", 3)
    PTS, FPTS = a.fit_pts or A["pts"], a.fit_far_pts or A["far_pts"]
    lam = a.lam_code if a.lam_code is not None else A["lam_code"]; sw, sm = A.get("sign_w", 0.0), A.get("sign_m", 0.25)
    dw = a.dense_w if (a.dense_band or a.mine) else 0.0
    Tt = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
    a.FILM = dict(lr_scale=a.film_lr, lam=a.film_lam, q=a.film_q) if a.film else None
    a.PRIOR = EM.load(a.prior) if a.prior else None
    a.DEGC, a.D = DEGC, D
    for g0 in range(0, len(todo), a.batch):
        group = todo[g0:g0 + a.batch]; items = []; rows = {}
        for u in group:                                           # Per-case preparation: reference, anchor, support cache, full primitive supervision set
            t0 = time.monotonic(); row = dict(uid=u, ds=u.split("__")[0]); rows[u] = [row, t0]
            try:
                d = np.load(BANK / f"{u}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d)
                ref = None if a.no_score else reference_full(u, L, ref_skeleton(u, L), BANK)
                if a.dense_band or a.dense_far:
                    from scipy import ndimage as ndi
                    sdf = ndi.distance_transform_edt(~L, sampling=sp) - ndi.distance_transform_edt(L, sampling=sp)
                mine = []
                for arm in arms:
                    if arm == "shape_rep":
                        raw = _load((u, f"rb2_K{K:g}", A["keep_band"], A["keep_far"], DEGC))
                        s2 = np.load(BANK / f"{u}.rb2_K{K:g}.npz"); C, R = s2["C"].astype(np.float64), s2["R"].astype(np.float64)
                        geo_bytes = None
                    else:
                        raw, C, R, geo_bytes = codec_tree(u, codec, stats, K, A["keep_band"], A["keep_far"], dev, DEGC, a.GEO, a.deg_cap)
                    tree = Tree(raw, dev, D); info = {}; Sup = Support(C, R, L.shape, sp)
                    if a.dense_band:
                        sb = Sup.sign_points(sdf, sp, 0.0, 2.0, a.dense_band, 1)
                        tree.add_sign_set(*sb[:4], np.sign(sb[4]), a.dense_pts, dev); info["n_dense_band"] = int(len(sb[4]))
                    if a.dense_far:
                        sf = Sup.sign_points(sdf, sp, 2.0, np.inf, a.dense_far, 2)
                        tree.f = [Tt(sf[0], torch.int32), Tt(sf[1]), Tt(sf[2]), Tt(sf[3]), Tt(sf[4])]; info["n_dense_far"] = int(len(sf[4]))
                    info["t_prep"] = round(time.monotonic() - t0, 1)
                    mine.append(dict(u=u, arm=arm, tree=tree, Sup=Sup, geo=geo_bytes, geo_info=raw.get("geo_info"), geo_sym=raw.get("geo_sym"), deg_b=raw.get("deg_b"), info=info, L=L, ref=ref,
                                     anatomy=ANAT_OF[u.split("__")[0]]))
                items += mine
            except Exception as ex:
                row["error"] = repr(ex)[:300]
        if items:
            try:
                for it in items:                                  # Retry grouping from the same initial supervision set
                    it["sets0"] = list(it["tree"].sign_sets)
                codes = fit_split(items, a, gen, dec, A, PTS, FPTS, lam, sw, sm, dw, dev)
            except Exception as ex:
                codes = None
                for it in items:
                    rows[it["u"]][0]["error"] = repr(ex)[:300]
            for it, c in zip(items, codes or []):               # Per-case evaluation: out-of-memory only affects this case; clear cache, reduce block size, and retry
                if isinstance(c, BaseException):
                    rows[it["u"]][0]["error"] = repr(c)[:300]; continue
                Zs, Zj = c[0], c[1]; fl = (c[2], c[3]) if len(c) == 4 else None; err = None
                for attempt in range(3):
                    try:
                        rows[it["u"]][0][it["arm"]] = evaluate_item(it, Zs, Zj, a, qs, gen, dec, dev, DEGC,
                                                                    chunk=250_000 if attempt == 0 else 50_000, film=fl)
                        err = None; break
                    except Exception as ex:
                        err = repr(ex)[:300]
                        if not _is_oom(ex):
                            break
                        torch.cuda.empty_cache(); time.sleep(30)
                if err:
                    rows[it["u"]][0]["error"] = err
        for u in group:
            row, t0 = rows[u]
            if not any(x in row for x in arms) and "error" not in row:
                row["error"] = "no output"
            row["sec"] = round(time.monotonic() - t0, 1)
            fh.write(json.dumps(row) + "\n"); fh.flush()
        del items
        torch.cuda.empty_cache()


def evaluate_item(it, Zs, Zj, a, qs, gen, dec, dev, DEGC, chunk=250_000, film=None):
    """One case, one process: each q quantized → reconstruction → KC → six metrics; quantization symbols saved separately (bitrate estimated during aggregation).
    film=(g, b) (§82.25): FiLM coefficient quantized by --film-q when q > 0, symbol saved as sym_film."""
    tc = time.monotonic(); res = {}; tree = it["tree"]; u = it["u"]
    for q in qs:
        symf = None
        if q > 0:
            Zq, Jq = torch.round(Zs / q) * q, torch.round(Zj / q) * q
            sym = torch.cat([torch.round(Zs / q).flatten(), torch.round(Zj[:tree.n_junc] / q).flatten()]).cpu().numpy()
            if film is not None:
                qf = a.film_q; fq = (torch.round(film[0] / qf) * qf, torch.round(film[1] / qf) * qf)
                symf = torch.stack([torch.round(film[0] / qf), torch.round(film[1] / qf)]).cpu().numpy()   # (2, layers, width)
            else:
                fq = None
        else:
            Zq, Jq, sym, fq = Zs, Zj, None, film
        extra = {}
        if sym is not None and getattr(a, "PRIOR", None) is not None:   # Bitstream (§82.29)
            cls = EM.classes(tree.n_branch, tree.n_junc, DEGC, a.D, None if symf is None else symf.shape)
            ns = len(sym); sc = EM.scales_for(a.PRIOR, it["anatomy"], cls)
            nb_c, ok_c = EM.rc_encode(sym.astype(np.int64), sc[:ns])
            nb_f, ok_f = EM.rc_encode(symf.reshape(-1).astype(np.int64), sc[ns:]) if symf is not None else (0, True)
            extra["rc"] = dict(code=nb_c, film=nb_f, ok=bool(ok_c and ok_f),
                               ideal=round(EM.ideal_bits(np.concatenate([sym, symf.reshape(-1)]) if symf is not None else sym, sc) / 8, 1))
        if getattr(a, "no_score", False):
            P = None
        else:
            P = it["Sup"].rasterise(tree, gen, dec, Zq, Jq, dev, chunk=chunk, film=fq)
            if a.post == "keep" and P.any():
                from tree_reconstruct import keep_components
                P = keep_components(P)
        if sym is not None:
            sdir = a.out.parent / (a.out.stem + "_sym"); sdir.mkdir(exist_ok=True)
            fn = sdir / f"{u}__{it['arm']}__q{q:g}.npz"
            arrs = dict(sym=sym.astype(np.int16))
            if symf is not None:
                arrs["sym_film"] = symf.astype(np.int16)
            if it.get("geo_sym") is not None:                                    # §82.31: Integer geometry bitstream (latent code yq, gain symbol, parent pointer)
                arrs.update({"geo_" + k: v for k, v in it["geo_sym"].items()})
            if it.get("deg_b") is not None:                                      # §82.36: Branch-wise curve order coding (−1 = no coding)
                arrs["sym_deg"] = np.asarray(it["deg_b"], np.int8)
            np.savez_compressed(fn, **arrs)
            extra.update({"sym_file": str(fn), "n_sym": int(len(sym))})           # Retain the bitstream information written above (§82.29)
        res[str(q)] = (score_full(P, it["ref"]) if P is not None else {}) | extra
    info = it["info"] | it["timing"] | dict(t_raster=round(time.monotonic() - tc, 1))
    be = None if film is not None else tree.band_err(tree.latent(gen, Zs, Zj), dec)   # FiLM thin shell error requires modulation; not reported here
    extra_f = {} if film is None else dict(film_abs=[float(film[0].abs().mean()), float(film[1].abs().mean())])
    gi = {"geo_info": it["geo_info"]} if it.get("geo_info") else {}
    return dict(res=res, band_err=be, geo_bytes=it["geo"], n_branch=tree.n_branch, n_junc=tree.n_junc, deg_code=DEGC) | info | extra_f | gi


def _is_oom(ex):
    return isinstance(ex, torch.cuda.OutOfMemoryError) or (isinstance(ex, RuntimeError) and "out of memory" in str(ex))


def fit_split(items, a, gen, dec, A, PTS, FPTS, lam, sw, sm, dw, dev):
    """A list of all fitting stages, returning a list aligned with items: each item is (Zs, Zj), or an exception object when a singleton remains memory insufficient.

    Insufficient VRAM (GPU shared with others / other shards, peak during back-dig and SGA phases): wait 20s, split group in half and restart separately
    (The supervision set is restored to its pre-split state). A single case is still insufficient; only mark this one case, without affecting other cases in the same group (§82.23.1)."""
    try:
        return fit_stages(items, a, gen, dec, A, PTS, FPTS, lam, sw, sm, dw, dev)
    except Exception as ex:
        if not _is_oom(ex):
            raise
        torch.cuda.empty_cache()
        for it in items:
            it["tree"].sign_sets = list(it["sets0"]); it["info"].pop("mine_err", None); it["info"].pop("qref_err", None)
            it["info"]["oom_split"] = it["info"].get("oom_split", 0) + 1
        if len(items) == 1:
            return [ex]
        time.sleep(20)
        h = len(items) // 2
        return fit_split(items[:h], a, gen, dec, A, PTS, FPTS, lam, sw, sm, dw, dev) + \
               fit_split(items[h:], a, gen, dec, A, PTS, FPTS, lam, sw, sm, dw, dev)


def rate_of(items, a, dev):
    """§82.29: Per-tree scale required for rate term (anatomy-based entropy model scales by tree type); --rate-lam 0 disables rate term."""
    if not a.rate_lam or a.PRIOR is None:
        return None
    nk, D = a.DEGC + 1, a.D; out = dict(lam=a.rate_lam, s=[], j=[], f=[], nj=[], ctx=[], ctxrate=getattr(a, "CTXRATE", None))
    for it in items:
        sc = torch.as_tensor(np.asarray(a.PRIOR.get(it["anatomy"], a.PRIOR["_all"]), np.float32), device=dev)
        out["s"].append(sc[:nk * D].reshape(nk, D)); out["j"].append(sc[nk * D:nk * D + D])
        out["f"].append(sc[nk * D + D:].reshape(2, -1) if a.film else None); out["nj"].append(it["tree"].n_junc)
        if out["ctxrate"] is not None:                    # §82.37: Per-tree static context (requires geometry bitstream integer)
            out["ctx"].append(out["ctxrate"].tree_ctx(it["u"], it["anatomy"], it["geo_sym"], it.get("deg_b")))
    return out


def fit_stages(items, a, gen, dec, A, PTS, FPTS, lam, sw, sm, dw, dev):
    """Main fit → back-dig (--mine) → quantized perception continuation (--qref), trees synchronized within group; return per-tree (Zs, Zj), record timing to it["timing"]."""
    trees = [it["tree"] for it in items]; tc = time.monotonic(); FILM = getattr(a, "FILM", None)
    codes = fit_codes_multi(trees, gen, dec, a.fit_steps, a.lr_code, PTS, FPTS, A["center_w"], lam, dev, 0, sw, sm,
                            sched=a.sched, dense_w=dw, film=FILM, amp=getattr(a, "amp", None))
    t_fit = round(time.monotonic() - tc, 1); tc = time.monotonic()
    for rnd in range(a.mine):                         # Back-dig (same as single instance path; trees synchronized within group)
        for it, c in zip(items, codes):
            fl = (c[2], c[3]) if len(c) == 4 else None
            ie, we, oe, re_, sg, n_err = it["Sup"].errors(it["Sup"].rasterise(it["tree"], gen, dec, c[0], c[1], dev, film=fl), it["L"])
            it["info"].setdefault("mine_err", []).append(n_err)
            if n_err:
                it["tree"].add_sign_set(ie, we, oe, re_, sg, a.mine_pts, dev)
        codes = fit_codes_multi(trees, gen, dec, a.mine_steps, a.mine_lr, PTS, FPTS, A["center_w"], lam, dev, 1 + rnd,
                                sw, sm, sched="cos", dense_w=a.dense_w, init=codes, film=FILM, amp=getattr(a, "amp", None))
    t_mine = round(time.monotonic() - tc, 1); tc = time.monotonic()
    if a.qref and not getattr(a, "QREF_SKIP", False):  # Quantitative perception continuity (§82.17); --rate-lams run by run_lams via λ branch alternative
        qq = a.qref_q
        for rnd in range(a.qref_rounds):
            for it, c in zip(items, codes):
                fl = None if len(c) == 2 else (torch.round(c[2] / a.film_q) * a.film_q, torch.round(c[3] / a.film_q) * a.film_q)
                ie, we, oe, re_, sg, n_err = it["Sup"].errors(it["Sup"].rasterise(
                    it["tree"], gen, dec, torch.round(c[0] / qq) * qq, torch.round(c[1] / qq) * qq, dev, film=fl), it["L"])
                it["info"].setdefault("qref_err", []).append(n_err)
                if n_err:
                    it["tree"].add_sign_set(ie, we, oe, re_, sg, a.mine_pts, dev)
            codes = fit_codes_multi(trees, gen, dec, a.qref_steps, a.qref_lr, PTS, FPTS, A["center_w"], lam, dev, 11 + rnd,
                                    sw, sm, sched="cos", dense_w=a.dense_w, init=codes,
                                    qref=dict(mode=a.qref, q=qq, tau0=0.5, tau1=0.05), film=FILM, rate=rate_of(items, a, dev), amp=getattr(a, "amp", None))
    t_qref = round(time.monotonic() - tc, 1)
    for it in items:
        it["timing"] = dict(t_fit_group=t_fit, t_mine_group=t_mine, t_qref_group=t_qref, group=len(items))
    return codes


def qref_stage(items, codes, a, gen, dec, A, PTS, FPTS, lam, sw, sm, dev):
    """Only run the quantization-aware continuation (SGA, etc.): from the given code, add the a.rate_lam rate increment term (§82.29)."""
    trees = [it["tree"] for it in items]; FILM = getattr(a, "FILM", None); qq = a.qref_q; tc = time.monotonic()
    for rnd in range(a.qref_rounds):
        for it, c in zip(items, codes):
            fl = None if len(c) == 2 else (torch.round(c[2] / a.film_q) * a.film_q, torch.round(c[3] / a.film_q) * a.film_q)
            ie, we, oe, re_, sg, n_err = it["Sup"].errors(it["Sup"].rasterise(
                it["tree"], gen, dec, torch.round(c[0] / qq) * qq, torch.round(c[1] / qq) * qq, dev, film=fl), it["L"])
            it["info"].setdefault("qref_err", []).append(n_err)
            if n_err:
                it["tree"].add_sign_set(ie, we, oe, re_, sg, a.mine_pts, dev)
        codes = fit_codes_multi(trees, gen, dec, a.qref_steps, a.qref_lr, PTS, FPTS, A["center_w"], lam, dev, 11 + rnd,
                                sw, sm, sched="cos", dense_w=a.dense_w, init=codes,
                                qref=dict(mode=a.qref, q=qq, tau0=0.5, tau1=0.05), film=FILM, rate=rate_of(items, a, dev), amp=getattr(a, "amp", None))
    t_q = round(time.monotonic() - tc, 1)
    for it in items:
        it["timing"] = dict(it["timing"], t_qref_group=t_q)
    return codes


def run_lams(a, ids, arms, qs, gen, dec, ck, codec, stats, dev):
    """--rate-lams (§82.29): For each case, first run main fit + back-dig (shared), then for each λ, attach a segment of SGA from each state separately and evaluate,
    Write <out>_lam<λ>.jsonl (store quantized symbols in <out>_lam<λ>_sym/). Consider one case correct across all λ outputs as completion (continue running)."""
    import copy
    lams = [float(x) for x in a.rate_lams.split(",")]; base_out = a.out
    outs = {l: base_out.parent / f"{base_out.stem}_lam{l:g}{base_out.suffix}" for l in lams}
    done = None
    for l, f in outs.items():
        d = {r["uid"] for r in map(json.loads, open(f)) if "error" not in r} if f.exists() else set()
        done = d if done is None else done & d
    todo = [u for u in ids if u not in done]
    K = float(ck["K"]); D = ck["latent_dim"]; A = ck["args"]; DEGC = a.deg_code or ck.get("deg_code", 3)
    PTS, FPTS = a.fit_pts or A["pts"], a.fit_far_pts or A["far_pts"]
    lam_code = a.lam_code if a.lam_code is not None else A["lam_code"]; sw, sm = A.get("sign_w", 0.0), A.get("sign_m", 0.25)
    dw = a.dense_w if (a.dense_band or a.mine) else 0.0
    Tt = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
    a.FILM = dict(lr_scale=a.film_lr, lam=a.film_lam, q=a.film_q) if a.film else None
    a.PRIOR = EM.load(a.prior); a.DEGC, a.D = DEGC, D
    fhs = {l: open(f, "a") for l, f in outs.items()}
    for g0 in range(0, len(todo), a.batch):
        group = todo[g0:g0 + a.batch]; items = []; t0s = {}; errs = {}
        for u in group:
            t0s[u] = time.monotonic()
            try:
                d = np.load(BANK / f"{u}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d)
                ref = None if a.no_score else reference_full(u, L, ref_skeleton(u, L), BANK)
                from scipy import ndimage as ndi
                sdf = ndi.distance_transform_edt(~L, sampling=sp) - ndi.distance_transform_edt(L, sampling=sp)
                for arm in arms:
                    raw, C, R, geo_bytes = codec_tree(u, codec, stats, K, A["keep_band"], A["keep_far"], dev, DEGC, a.GEO, a.deg_cap)
                    tree = Tree(raw, dev, D); info = {}; Sup = Support(C, R, L.shape, sp)
                    if a.dense_band:
                        sb = Sup.sign_points(sdf, sp, 0.0, 2.0, a.dense_band, 1)
                        tree.add_sign_set(*sb[:4], np.sign(sb[4]), a.dense_pts, dev); info["n_dense_band"] = int(len(sb[4]))
                    if a.dense_far:
                        sf = Sup.sign_points(sdf, sp, 2.0, np.inf, a.dense_far, 2)
                        tree.f = [Tt(sf[0], torch.int32), Tt(sf[1]), Tt(sf[2]), Tt(sf[3]), Tt(sf[4])]; info["n_dense_far"] = int(len(sf[4]))
                    info["t_prep"] = round(time.monotonic() - t0s[u], 1)
                    items.append(dict(u=u, arm=arm, tree=tree, Sup=Sup, geo=geo_bytes, geo_info=raw.get("geo_info"), geo_sym=raw.get("geo_sym"), deg_b=raw.get("deg_b"), info=info, L=L, ref=ref,
                                      anatomy=ANAT_OF[u.split("__")[0]]))
            except Exception as ex:
                errs[u] = repr(ex)[:300]
        items = [it for it in items if it["u"] not in errs]
        pre = []
        if items:
            try:
                for it in items:
                    it["sets0"] = list(it["tree"].sign_sets)
                a.QREF_SKIP = True
                pre = fit_split(items, a, gen, dec, A, PTS, FPTS, lam_code, sw, sm, dw, dev)
            except Exception as ex:
                pre = [ex] * len(items)
            finally:
                a.QREF_SKIP = False
        snap = [(list(it["tree"].sign_sets), copy.deepcopy(it["info"]), dict(it.get("timing", {}))) for it in items]
        for l in lams:
            rows = {u: dict(uid=u, ds=u.split("__")[0]) for u in group}
            for u, e in errs.items():
                rows[u]["error"] = e
            ok_items, ok_codes = [], []
            for it, c, (sets, info, tim) in zip(items, pre, snap):
                if isinstance(c, BaseException):
                    rows[it["u"]]["error"] = repr(c)[:300]; continue
                it["tree"].sign_sets = list(sets); it["info"] = copy.deepcopy(info); it["timing"] = dict(tim)
                ok_items.append(it); ok_codes.append(tuple(x.clone() for x in c))
            a.rate_lam = l; a.out = outs[l]
            try:
                codes = qref_stage(ok_items, ok_codes, a, gen, dec, A, PTS, FPTS, lam_code, sw, sm, dev) if ok_items else []
            except Exception as ex:
                codes = [ex] * len(ok_items); torch.cuda.empty_cache()
            for it, c in zip(ok_items, codes):
                if isinstance(c, BaseException):
                    rows[it["u"]]["error"] = repr(c)[:300]; continue
                fl = (c[2], c[3]) if len(c) == 4 else None
                try:
                    rows[it["u"]][it["arm"]] = evaluate_item(it, c[0], c[1], a, qs, gen, dec, dev, DEGC, film=fl) | dict(rate_lam=l)
                except Exception as ex:
                    rows[it["u"]]["error"] = repr(ex)[:300]; torch.cuda.empty_cache()
            for u in group:
                rows[u]["sec"] = round(time.monotonic() - t0s[u], 1)
                fhs[l].write(json.dumps(rows[u]) + "\n"); fhs[l].flush()
        a.out = base_out
        del items
        torch.cuda.empty_cache()
    for fh in fhs.values():
        fh.close()


if __name__ == "__main__":
    main()
