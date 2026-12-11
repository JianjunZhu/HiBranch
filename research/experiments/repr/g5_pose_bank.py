#!/usr/bin/env python3
"""G5 设计稿 v1（experiments/repr/g5_DESIGN.md）§1.2 姿态层 / §6 B0：姿态库。只用 Train（G1 训练集 + sel_ref，outputs/repr/g1/split.json）；不读 Val / Test。

逐例（码流表征 os2s2 的根位姿，与重建码流、g4_sample 解码所用完全相同）：
  pose_sym  (5,) int64  = geo_bitstream.pose_sym(root_pos, root_frame)：根位置 3 个整数（1/256 mm 格）+ 根弦方向 (θ, φ) 两个整数（2^16 格）
  t         (3,)        = 由 pose_sym 还原的根弦方向（同 geo_bitstream.pose_from 的公式；单位向量，量化后）——解码所用 Fr 的第 0 行
  o         (3,)        = 由 pose_sym 还原的根位置（mm，裁剪框坐标，量化后）
  Fr        (3, 3)      = tree_codec._frame0(t)（行 = 轴；病人系坐标 = 局部坐标 @ Fr + o）
  switch    bool        = _frame0 换参考轴（|t·z| > 0.9 时参考轴由 z 换成 x；设计稿 F10）
  tz        float       = |t·z|
  t_raw / o_raw         = 表征里未量化的 root_frame[0] / root_pos（只作对照）
  n_root、split（train / sel_ref）、anatomy、ds、uid
断言：Fr、o 与 g4_common.quant_pose(rep)（g4_common.build_rr 解码所用）逐位相同。
汇总（每个 (解剖, 数据集) 与每个解剖）：n、t 的离散程度（平均合成长度 R̄、到平均方向的夹角 p50 / p90，度）、切换比例、|t·z| 分位、o 的逐轴标准差（mm）。

输出：outputs/gen5/pose/Train.npz、outputs/gen5/pose/Train_summary.json（含本脚本 sha256 与运行时间）。
用法：python experiments/repr/g5_pose_bank.py [--workers 24]
"""
import argparse, hashlib, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import g4_common as G4                                                               # noqa: E402（设好 sys.path：geo_bitstream、tree_codec）
import g1_common as C1                                                               # noqa: E402
import geo_bitstream as GBS                                                          # noqa: E402
from tree_codec import _frame0                                                       # noqa: E402

OUT = ROOT / "outputs/gen5/pose"


def t_from_sym(s):
    """= geo_bitstream.pose_from 里的方向公式（逐位相同），返回 (o, t)。"""
    pos = (np.asarray(s[:3], np.float64) - (1 << (GBS.POS_BITS - 1))) / GBS.POS_SCALE
    th = s[3] / (GBS.ANG - 1) * math.pi; ph = s[4] / GBS.ANG * 2 * math.pi - math.pi
    return pos, np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])


def one(args):
    uid, split = args
    rep = G4.load_rep(uid, "os2s2")
    s = GBS.pose_sym(rep["root_pos"], rep["root_frame"]); o, t = t_from_sym(s); Fr = _frame0(t)
    o2, Fr2 = G4.quant_pose(rep)
    assert np.array_equal(Fr, Fr2) and np.array_equal(o, o2), uid                   # 与解码所用逐位相同
    tn = t / max(np.linalg.norm(t), 1e-9); sw = bool(abs(float(tn @ np.array([0.0, 0.0, 1.0]))) > 0.9)   # = _frame0 的判据
    a = np.array([1.0, 0.0, 0.0]) if sw else np.array([0.0, 0.0, 1.0]); u = np.cross(tn, a); u /= max(np.linalg.norm(u), 1e-9)
    assert np.array_equal(Fr[1], u), uid                                              # 切换标志与 Fr 的构造一致（同一参考轴才逐位相同）
    par = np.asarray(rep["parent_idx"])[:int(rep["n_branch"])]
    return dict(uid=uid, anatomy=rep["anatomy"], ds=rep["ds"], split=split, pose_sym=np.asarray(s, np.int64), t=t, o=o, Fr=Fr, switch=sw, tz=abs(float(tn[2])),
                t_raw=np.asarray(rep["root_frame"], np.float64)[0], o_raw=np.asarray(rep["root_pos"], np.float64), n_root=int((par < 0).sum()))


def spread(T):
    """单位向量 (n, 3) → 平均方向、平均合成长度 R̄、到平均方向的夹角分位（度）。"""
    T = T / np.linalg.norm(T, axis=1, keepdims=True); m = T.mean(0); Rb = float(np.linalg.norm(m)); mu = m / max(Rb, 1e-12)
    a = np.degrees(np.arccos(np.clip(T @ mu, -1, 1)))
    return dict(mean_dir=[round(float(x), 4) for x in mu], Rbar=round(Rb, 4), ang_to_mean_p50=round(float(np.percentile(a, 50)), 1),
                ang_to_mean_p90=round(float(np.percentile(a, 90)), 1), ang_to_mean_max=round(float(a.max()), 1))


def summ(rows):
    T = np.array([r["t"] for r in rows]); O = np.array([r["o"] for r in rows]); tz = np.array([r["tz"] for r in rows])
    return dict(n=len(rows), n_train=sum(r["split"] == "train" for r in rows), n_sel_ref=sum(r["split"] == "sel_ref" for r in rows),
                t_spread=spread(T), switch_frac=round(float(np.mean([r["switch"] for r in rows])), 3),
                tz_p10_50_90=[round(float(np.percentile(tz, p)), 3) for p in (10, 50, 90)],
                o_std_mm=[round(float(x), 1) for x in O.std(0)], multi_root_frac=round(float(np.mean([r["n_root"] > 1 for r in rows])), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=24); ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(); t0 = time.time()
    sp = C1.load_split(); jobs = [(u, s) for s in ("train", "sel_ref") for an in C1.AN_ORDER for u in sp[s][an]]
    assert len({u for u, _ in jobs}) == len(jobs), "G1 训练集与 sel_ref 有重叠"
    with Pool(a.workers) as pool:
        rows = pool.map(one, jobs, chunksize=16)
    a.out.mkdir(parents=True, exist_ok=True)
    arr = dict(uid=np.array([r["uid"] for r in rows]), anatomy=np.array([r["anatomy"] for r in rows]), ds=np.array([r["ds"] for r in rows]),
               split=np.array([r["split"] for r in rows]), pose_sym=np.stack([r["pose_sym"] for r in rows]), t=np.stack([r["t"] for r in rows]),
               o=np.stack([r["o"] for r in rows]), Fr=np.stack([r["Fr"] for r in rows]), switch=np.array([r["switch"] for r in rows]),
               tz=np.array([r["tz"] for r in rows]), t_raw=np.stack([r["t_raw"] for r in rows]), o_raw=np.stack([r["o_raw"] for r in rows]),
               n_root=np.array([r["n_root"] for r in rows], np.int64))
    for r in rows:                                                                    # 解剖与 split.json 的分组一致
        assert r["uid"] in sp[r["split"]][r["anatomy"]], r["uid"]
    np.savez_compressed(a.out / "Train.npz", **arr)
    by = {}
    for r in rows:
        by.setdefault(r["anatomy"], {}).setdefault(r["ds"], []).append(r)
    out = dict(section="G5 设计稿 v1 §1.2 / §6 B0：姿态库（Train = G1 训练集 + sel_ref；不读 Val / Test）", script=str(Path(__file__).relative_to(ROOT)),
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), npz=str((a.out / "Train.npz").relative_to(ROOT)),
               npz_sha256=hashlib.sha256((a.out / "Train.npz").read_bytes()).hexdigest(), n=len(rows),
               n_by_split={s: sum(r["split"] == s for r in rows) for s in ("train", "sel_ref")}, frame_assert="Fr、o 与 g4_common.quant_pose 逐位相同：全部通过",
               quant_err_deg_max=round(float(max(np.degrees(np.arccos(np.clip(r["t"] @ (r["t_raw"] / np.linalg.norm(r["t_raw"])), -1, 1))) for r in rows)), 4),
               quant_err_pos_mm_max=round(float(max(np.abs(r["o"] - r["o_raw"]).max() for r in rows)), 4),
               by_anat={an: dict(all=summ([r for v in by[an].values() for r in v]), by_ds={ds: summ(v) for ds, v in sorted(by[an].items())}) for an in C1.AN_ORDER},
               wall_s=round(time.time() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (a.out / "Train_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[g5_pose_bank] {len(rows)} 例 → {a.out / 'Train.npz'}；{out['wall_s']} s")
    for an in C1.AN_ORDER:
        s = out["by_anat"][an]["all"]
        print(f"  {an:10s} n {s['n']:4d}  t 到平均方向 p50/p90 {s['t_spread']['ang_to_mean_p50']}/{s['t_spread']['ang_to_mean_p90']}°  R̄ {s['t_spread']['Rbar']}  切换 {s['switch_frac']}")
        for ds, v in out["by_anat"][an]["by_ds"].items():
            print(f"      {ds:16s} n {v['n']:4d}  p50/p90 {v['t_spread']['ang_to_mean_p50']}/{v['t_spread']['ang_to_mean_p90']}°  R̄ {v['t_spread']['Rbar']}  切换 {v['switch_frac']}  |t·z| {v['tz_p10_50_90']}")


if __name__ == "__main__":
    main()
