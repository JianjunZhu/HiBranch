"""Geometry layer remove radius: shared part.

- Bank path: Environment variable ARBOR_BANK takes precedence over build_bank.BANK (on a6000, bank is located at work/mixed_bank_v1; no setting on local machine, behavior remains unchanged).
  Must import this module before any `from common import ...`.
- Central line codec: MixedCodec remains unchanged, only split each branch feature from "curve control points + log radius coefficient" to "curve control points" (3(d+1) dimensional).
  Normalize μ/σ by taking the curve columns from original anatomy_stats (element-wise), distortion weight = original curve columns divided by the median radius of the anatomy train (original formula, unit: tube radius).
- Each branch scale number s_b: encoded end takes the ground truth (representing os2s2) log-radius curve's median radius across the same t (N_DENSE instances) in decode_graph_meta;
  The decoder expresses it as 'constant log radius' rprof (least squares to constant, residual assertion < 1e-9), thus decode_graph_meta / query_patches / blend /
  In anchor features, replace all original per-point radii with s_b (anchor spacing α·s_b, patch radius K·s_b, patch internal coordinates divided by K·s_b, read-out SDF multiplied by K·s_b), code unchanged.
"""
import os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "experiments/mixed", ROOT / "experiments/spectral/scripts", ROOT / "experiments/mixed/surf_enc", ROOT / "experiments/mixed/norad"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import build_bank as _BB  # noqa: E402

if os.environ.get("ARBOR_BANK"):
    _BB.BANK = Path(os.environ["ARBOR_BANK"])
BANK = _BB.BANK


# ------------------------------------------------------------------------------------------------
# Central ray codec
# ------------------------------------------------------------------------------------------------
def cl_stats(train):
    """Keep only the curve columns from anatomy_stats results; note rdeg and cd."""
    from mixed_codec import anatomy_stats
    full = anatomy_stats(train); out = {}
    for a, s in full.items():
        cd = 3 * (s["deg"] + 1)
        rd = int(next(r["rdeg"] for r in train if r["anatomy"] == a))
        out[a] = dict(mu=s["mu"][:cd].copy(), sd=s["sd"][:cd].copy(), feat=cd, r_med=s["r_med"], deg=s["deg"], rdeg=rd,
                      n_tree=s["n_tree"], feat_full=s["feat"])
    return out


def prepare_cl(reps, stats):
    """Same as mixed_codec.prepare, only keep the curve columns (_x, _w truncated to 3(d+1) columns)."""
    from order_codec import precompute
    for r in reps:
        s = stats[r["anatomy"]]; cd = s["feat"]; nr = int(r["rdeg"]) + 1
        assert 3 * (int(r["deg"]) + 1) == cd, (r["uid"], r["deg"], cd)
        mu = np.concatenate([s["mu"], np.zeros(nr)]); sd = np.concatenate([s["sd"], np.ones(nr)])
        precompute(r, mu, sd, r["deg"], r["rdeg"], 1)
        r["_x"] = np.ascontiguousarray(r["_x"][:, :cd]).astype(np.float32)
        r["_w"] = np.ascontiguousarray(r["_w"][:, :cd] / s["r_med"]).astype(np.float32)
    return reps


def load_cl_codec(path, dev):
    import torch
    from mixed_codec import MixedCodec
    ck = torch.load(path, map_location=dev, weights_only=False); m = ck["meta"]
    stats = {k: {kk: (np.asarray(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()} for k, v in m["stats"].items()}
    A = m["args"]
    model = MixedCodec({k: int(v["feat"]) for k, v in stats.items()}, A["d_model"], A["layers"], G=A["groups"], grp=A["group_dim"]).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    model.rep_version = A.get("rep", "os2s2"); model.norad = True
    return model, stats


# ------------------------------------------------------------------------------------------------
# number of scale values per branch s_b
# ------------------------------------------------------------------------------------------------
def _t_dense():
    from tree_codec import N_DENSE
    return np.linspace(0.0, 1.0, N_DENSE)


def s_b_of(rep):
    """Ground truth (representation) median radius along branches, one per branch (mm). t-grid identical to decode_graph_meta."""
    from curve_basis import MONO, design
    t = _t_dense(); Ar = design(t, int(rep["rdeg"]), rep.get("basis", MONO))
    rp = np.asarray(rep["rprof"], np.float64).reshape(-1, int(rep["rdeg"]) + 1)
    return np.median(np.exp(np.clip(rp @ Ar.T, -6.0, 6.0)), axis=1)


def const_rprof(s_b, rdeg, basis):
    """log s_b coefficients in (rdeg, basis); assert reconstruction as constant."""
    from curve_basis import design
    t = _t_dense(); Ar = design(t, int(rdeg), basis)
    coef, *_ = np.linalg.lstsq(Ar, np.ones(len(t)), rcond=None)
    rp = np.log(np.asarray(s_b, np.float64))[:, None] * coef[None, :]
    err = np.abs(rp @ Ar.T - np.log(np.asarray(s_b, np.float64))[:, None]).max() if len(s_b) else 0.0
    assert err < 1e-9, f"constant rprof residual {err}"
    return rp


def cl_decode(codec, stats, rep, dev):
    """Central line codec: encode → continuous latent code y (no rounding) → decode (gain set to 0, gain has no effect when no quantization).
    return (curve (n, 3(d+1)) mm, y (n, P) fp32, coefficient level MAE (tube radius unit, same as mae_nq of nq_geo protocol)) . rep must have prepare_cl."""
    import torch
    from order_codec import pack
    an = rep["anatomy"]; x, _, A, mk, w = pack([rep], dev)
    with torch.no_grad():
        y, g = codec.encode(x, A, mk, an)
        y = (y * mk[..., None]).float()
        out = codec.decode(y, torch.zeros_like(y[..., :1]), A, mk, an)
    s = stats[an]; n = int(rep["n_branch"])
    v = out[0, :n].cpu().numpy().astype(np.float64) * s["sd"] + s["mu"]
    mae = float(((out - x) * w).abs()[mk].mean())
    return v, y[0, :n].cpu().numpy().astype(np.float32), mae


def cl_err(curve_pred, rep):
    """Branch line error (as defined by codec_geometry.tree_err): every branch at 32 t's |Q_pred − Q_true| mean of / r_true (tube radius unit);
    Return the mean, median, proportion >1r, and mean diameter in millimeters for each branch of the tree."""
    from curve_basis import BERN, design
    t32 = np.linspace(0.0, 1.0, 32); d = int(rep["deg"]); n = int(rep["n_branch"])
    Ac, Ar = design(t32, d, rep.get("basis", BERN)), design(t32, int(rep["rdeg"]), rep.get("basis", BERN))
    cp = np.asarray(curve_pred, np.float64).reshape(n, d + 1, 3); ct = np.asarray(rep["curve"], np.float64).reshape(n, d + 1, 3)
    dq = np.linalg.norm(np.einsum("tk,nkc->ntc", Ac, cp - ct), axis=-1)
    rt = np.exp(np.clip(np.asarray(rep["rprof"], np.float64).reshape(n, -1) @ Ar.T, -6, 6))
    disp = (dq / rt).mean(1)
    return dict(disp_mean=float(disp.mean()), disp_med=float(np.median(disp)), frac_gt1=float((disp > 1).mean()), mm_mean=float(dq.mean()))


def norad_geometry(codec, stats, cfg, P64, r, dev, new, new_stats):
    """Geometry de-radius: original geometry bitstream (nq_geo.nq_geometry: head / topology / edge fill / quantized root pose / voxel grid, full field validation) take non-latent code part,
    central line replaced with central line decoder's non-quantized decoding, radius replaced with per-branch constant s_b. r must already be prepared by original decoder.
    return (rr, info, g): g contains y, s_b, and errors of centerline between two versions (for caller's record)."""
    import nq_geo
    from common import load_rep
    rr0, info = nq_geo.nq_geometry(codec, stats, cfg, P64, r, dev)
    nq_geo.LAST_Y.pop(r["uid"], None)
    rn = load_rep(r["uid"], new.rep_version); prepare_cl([rn], new_stats)
    assert np.array_equal(np.asarray(rr0["parent_idx"]), np.asarray(rn["parent_idx"])) and int(rr0["n_branch"]) == int(rn["n_branch"])
    curve, y, mae = cl_decode(new, new_stats, rn, dev)
    sb = s_b_of(rn); rp = const_rprof(sb, rn["rdeg"], rn.get("basis"))
    rr = dict(rr0, curve=curve, rprof=rp)
    g = dict(rr=rr, y=y, sb=sb.astype(np.float32), cl_new=cl_err(curve, rn), cl_old=cl_err(rr0["curve"], rn), mae_cl=mae, P=int(new.P))
    return rr, dict(info, mae_cl=mae, norad=True), g
