#!/usr/bin/env python3
"""§82.42.63 第 0 步（实现正确性，等级 3；只读 Train）：
1. Train 全量算 R12n 标准化统计量 → outputs/mixed/r12n/stats.json（之后冻结，算 sha256 记入日志）；
2. Train 全量往返：r12n 解码曲线 vs 原曲线（管半径单位，最大 / 中位）；r12ns 连接点位移（P3 − 原 P3）与其余控制点误差；
3. z 各维在 Train 上的均值 / 标准差 / 峰度（按根 / 非根），供 G4 参考。
写 outputs/mixed/r12n/step0.json。"""
import hashlib, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

for p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / p))
import nr_common as NC  # noqa: E402
from common import uids, load_rep  # noqa: E402
import r12n_common as RN  # noqa: E402

O = RN.STATS_PATH.parent


def _load(u):
    return load_rep(u, "os2s2")


def _one(u):
    r = load_rep(u, "os2s2"); n = int(r["n_branch"]); par = np.asarray(r["parent_idx"])[:n].astype(np.int64)
    c0 = np.asarray(r["curve"], np.float64)[:n]; sb = NC.s_b_of(r).astype(np.float32).astype(np.float64); a = r["anatomy"]
    out = {"uid": u, "anat": a, "n": n, "n_root": int((par < 0).sum())}
    for v in ("r12n", "r12ns"):
        z, D, ng = RN.encode(c0, par, sb, a, v)
        assert np.array_equal(D, RN.decode(z, par, sb, a, v))
        e = np.linalg.norm((D - c0).reshape(n, 4, 3), axis=2) / sb[:, None]       # (n, 4) 管半径单位
        out[v] = dict(n_geo=ng, err_all_max=float(e.max()), err_all_med=float(np.median(e)), err_p3=e[par >= 0, 3].tolist() if v == "r12ns" else None,
                      err_p012_max=float(e[:, :3].max()))
        if v == "r12n":
            out["z_root"] = z[par < 0].tolist(); out["z_child"] = z[par >= 0][::7].tolist()     # 非根每 7 个取 1 个，供分布描述
    return out


def main():
    ids = [u for _, u in uids("Train")]
    O.mkdir(parents=True, exist_ok=True)
    with Pool(min(48, len(ids))) as pool:
        reps = pool.map(_load, ids, chunksize=8)
    st = RN.compute_stats(reps); del reps
    RN.STATS_PATH.write_text(json.dumps(st, indent=1)); RN._STATS.clear()
    sha = hashlib.sha256(RN.STATS_PATH.read_bytes()).hexdigest()
    with Pool(min(48, len(ids))) as pool:
        res = pool.map(_one, ids, chunksize=8)
    p3 = np.concatenate([np.asarray(r["r12ns"]["err_p3"]) for r in res])
    summ = {"stats_sha256": sha, "n_train": len(res),
            "r12n_roundtrip_max_radius": max(r["r12n"]["err_all_max"] for r in res),
            "r12n_roundtrip_median_radius": float(np.median([r["r12n"]["err_all_med"] for r in res])),
            "r12ns_p3_disp_radius": dict(median=float(np.median(p3)), p90=float(np.quantile(p3, .9)), p99=float(np.quantile(p3, .99)), max=float(p3.max()),
                                         frac_gt_0_5=float((p3 > 0.5).mean()), frac_gt_1=float((p3 > 1).mean()), n=int(len(p3))),
            "r12ns_p012_max_radius": max(r["r12ns"]["err_p012_max"] for r in res),
            "n_geo_ratio_r12ns_over_r12n": float(np.mean([r["r12ns"]["n_geo"] / r["r12n"]["n_geo"] for r in res]))}
    dist = {}
    for k in ("z_root", "z_child"):
        x = np.concatenate([np.asarray(r[k], np.float64).reshape(-1, 12) for r in res if len(r[k])])
        m, s = x.mean(0), x.std(0); kurt = ((x - m) ** 4).mean(0) / s ** 4
        dist[k] = dict(n=int(len(x)), mean=np.round(m, 3).tolist(), std=np.round(s, 3).tolist(), kurtosis=np.round(kurt, 2).tolist(),
                       abs_max=np.round(np.abs(x).max(0), 1).tolist())
    summ["z_dist_train"] = dist
    (O / "step0.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False)); print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
