"""§82.42.53 几何层去掉半径：共用件。

- 库路径：环境变量 ARBOR_BANK 给了就覆盖 build_bank.BANK（a6000 上库在 work/mixed_bank_v1；本机不设，行为不变）。
  必须在任何 `from common import ...` 之前 import 本模块。
- 中心线编解码器：MixedCodec 原类不动，只把每分支特征从「曲线控制点 + 对数半径系数」截成「曲线控制点」（3(d+1) 维）。
  归一化 μ/σ 取原 anatomy_stats 的曲线列（逐位相同），失真权重 = 原式的曲线列再除以该解剖 Train 中位半径（原式，「管半径」单位）。
- 每分支尺度数 s_b：编码端取该分支真值（表征 os2s2）对数半径曲线在 decode_graph_meta 同一组 t（N_DENSE 个）上的半径中位数；
  解码端把它写成「常数对数半径」的 rprof（最小二乘到常数，残差断言 < 1e-9），于是 decode_graph_meta / query_patches / blend /
  锚点特征里原来用逐点半径的地方全部改用 s_b（锚点间距 α·s_b、补丁半径 K·s_b、补丁内坐标除以 K·s_b、读出 SDF 乘回 K·s_b），代码不动。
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
# 中心线编解码器
# ------------------------------------------------------------------------------------------------
def cl_stats(train):
    """原 anatomy_stats 的结果只留曲线列；另记 rdeg 与 cd。"""
    from mixed_codec import anatomy_stats
    full = anatomy_stats(train); out = {}
    for a, s in full.items():
        cd = 3 * (s["deg"] + 1)
        rd = int(next(r["rdeg"] for r in train if r["anatomy"] == a))
        out[a] = dict(mu=s["mu"][:cd].copy(), sd=s["sd"][:cd].copy(), feat=cd, r_med=s["r_med"], deg=s["deg"], rdeg=rd,
                      n_tree=s["n_tree"], feat_full=s["feat"])
    return out


def prepare_cl(reps, stats):
    """同 mixed_codec.prepare，只保留曲线列（_x、_w 截到 3(d+1) 列）。"""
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
# 每分支尺度数 s_b
# ------------------------------------------------------------------------------------------------
def _t_dense():
    from tree_codec import N_DENSE
    return np.linspace(0.0, 1.0, N_DENSE)


def s_b_of(rep):
    """真值（表征）半径沿分支的中位数，每分支 1 个（mm）。t 网格与 decode_graph_meta 相同。"""
    from curve_basis import MONO, design
    t = _t_dense(); Ar = design(t, int(rep["rdeg"]), rep.get("basis", MONO))
    rp = np.asarray(rep["rprof"], np.float64).reshape(-1, int(rep["rdeg"]) + 1)
    return np.median(np.exp(np.clip(rp @ Ar.T, -6.0, 6.0)), axis=1)


def const_rprof(s_b, rdeg, basis):
    """每分支常数对数半径 log s_b 在 (rdeg, basis) 下的系数；断言重建为常数。"""
    from curve_basis import design
    t = _t_dense(); Ar = design(t, int(rdeg), basis)
    coef, *_ = np.linalg.lstsq(Ar, np.ones(len(t)), rcond=None)
    rp = np.log(np.asarray(s_b, np.float64))[:, None] * coef[None, :]
    err = np.abs(rp @ Ar.T - np.log(np.asarray(s_b, np.float64))[:, None]).max() if len(s_b) else 0.0
    assert err < 1e-9, f"常数 rprof 残差 {err}"
    return rp


def cl_decode(codec, stats, rep, dev):
    """中心线编解码器：编码 → 连续潜码 y（不取整）→ 解码（增益置 0，不量化时增益不起作用）。
    返回 (curve (n, 3(d+1)) mm、y (n, P) fp32、系数级 MAE（管半径单位，同 nq_geo 的 mae_nq 口径））。rep 须已 prepare_cl。"""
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
    """中心线误差（同 codec_geometry.tree_err 的定义）：每分支 32 个 t 上 |Q_pred − Q_true| / r_true 的均值（管半径单位）；
    返回该树各分支的均值、中位、>1r 的比例，及毫米口径的均值。"""
    from curve_basis import BERN, design
    t32 = np.linspace(0.0, 1.0, 32); d = int(rep["deg"]); n = int(rep["n_branch"])
    Ac, Ar = design(t32, d, rep.get("basis", BERN)), design(t32, int(rep["rdeg"]), rep.get("basis", BERN))
    cp = np.asarray(curve_pred, np.float64).reshape(n, d + 1, 3); ct = np.asarray(rep["curve"], np.float64).reshape(n, d + 1, 3)
    dq = np.linalg.norm(np.einsum("tk,nkc->ntc", Ac, cp - ct), axis=-1)
    rt = np.exp(np.clip(np.asarray(rep["rprof"], np.float64).reshape(n, -1) @ Ar.T, -6, 6))
    disp = (dq / rt).mean(1)
    return dict(disp_mean=float(disp.mean()), disp_med=float(np.median(disp)), frac_gt1=float((disp > 1).mean()), mm_mean=float(dq.mean()))


def norad_geometry(codec, stats, cfg, P64, r, dev, new, new_stats):
    """去半径的几何：原几何码流（nq_geo.nq_geometry：头部 / 拓扑 / 补边 / 量化根位姿 / 体素网格，全字段核对）取非潜码部分，
    中心线换成中心线编解码器的不量化解码，半径换成每分支常数 s_b。r 须已按原编解码器 prepare。
    返回 (rr, info, g)：g 带 y、s_b、两版中心线误差等（调用方记录用）。"""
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
