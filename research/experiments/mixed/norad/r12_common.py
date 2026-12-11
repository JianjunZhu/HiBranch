"""§82.42.62 追加 1：R12 几何——每分支直接存表征里的 12 个曲线控制点（三次 Bernstein，4 × 3，fp32），不经中心线编解码器；半径同 N18 换成每分支常数 s_b。
头部 / 拓扑 / 补边 / 根位姿 / 体素网格照原几何码流（nq_geo.nq_geometry，同 nr_common.norad_geometry）。
逐例几何参数 = 12 × 分支数（曲线）+ 分支数（s_b）；N18 是 18 × 分支数 + 分支数。存储按 fp32：曲线与 s_b 都先过一次 float32 再用。"""
import numpy as np

import nr_common as NC


def raw_geometry(codec, stats, cfg, P64, r, dev):
    """返回 (rr, info, g)，接口同 nr_common.norad_geometry（g 带 y = 曲线 fp32 (n, 12)、sb、P = 12、cl_new）。"""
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


# §82.42.63：环境变量 R12N_VARIANT（r12n / r12ns）时换成 R12n 规整化几何（r12n_common）；未设时以上行为逐行不变。
import os as _os
_V = _os.environ.get("R12N_VARIANT", "")
if _V:
    import r12n_common as _RN
    assert _V in ("r12n", "r12ns"), _V
    _raw_r12 = raw_geometry

    def raw_geometry(codec, stats, cfg, P64, r, dev):  # noqa: F811
        return _RN.raw_geometry(codec, stats, cfg, P64, r, dev, _V)
