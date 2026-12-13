"""§82.42.62 Addendum 1: R12 geometry — 12 curve control points (cubic Bernstein, 4 × 3, fp32) per branch stored directly in the representation, bypassing the centerline codec; radius same as N18 changed to constant s_b per branch.
Head / Topology / Edge Fill / Root Pose / Voxel Grid with original geometry bitstream (nq_geo.nq_geometry, same as nr_common.norad_geometry).
Per-case geometry parameters = 12 × branch count (curve) + branch count (s_b); N18 is 18 × branch count + branch count. Store as fp32: curve and s_b are both converted to float32 first."""
import numpy as np

import nr_common as NC


def raw_geometry(codec, stats, cfg, P64, r, dev):
    """return (rr, info, g), interface same as nr_common.norad_geometry (g with y = curve fp32(n, 12), sb, P = 12, cl_new)."""
    import nq_geo
    from common import load_rep
    rr0, info = nq_geo.nq_geometry(codec, stats, cfg, P64, r, dev)
    nq_geo.LAST_Y.pop(r["uid"], None)
    rn = load_rep(r["uid"], "os2s2")
    assert np.array_equal(np.asarray(rr0["parent_idx"]), np.asarray(rn["parent_idx"])) and int(rr0["n_branch"]) == int(rn["n_branch"])
    n = int(rn["n_branch"]); c32 = np.asarray(rn["curve"], np.float64)[:n].astype(np.float32)
    assert c32.shape == (n, 12), c32.shape
    curve = c32.astype(np.float64)
    sb = NC.s_b_of(rn).astype(np.float32).astype(np.float64); rp = NC.const_rprof(sb, rn["rdeg"], rn.get("basis"))
    rr = dict(rr0, curve=curve, rprof=rp)
    g = dict(rr=rr, y=c32, sb=sb.astype(np.float32), cl_new=NC.cl_err(curve, rn), cl_old=NC.cl_err(rr0["curve"], rn), mae_cl=0.0, P=12)
    return rr, dict(info, mae_cl=0.0, norad=True, r12=True), g


# §82.42.63: When environment variable R12N_VARIANT (r12n / r12ns) is set, replace with R12n regularized geometry (r12n_common); otherwise, behavior remains unchanged per line.
import os as _os
_V = _os.environ.get("R12N_VARIANT", "")
if _V:
    import r12n_common as _RN
    assert _V in ("r12n", "r12ns"), _V
    _raw_r12 = raw_geometry

    def raw_geometry(codec, stats, cfg, P64, r, dev):  # noqa: F811
        return _RN.raw_geometry(codec, stats, cfg, P64, r, dev, _V)
