#!/usr/bin/env python3
"""混合库 → DGCI .mat 契约（EXPERIMENT_LOG §82.42.24 预登记 B，2026-10-05）。

契约照 third_party/dgci/dataset.py 冻结（与 prep_atm_dgci.py 同款）：
  <root>/surface_pts_n_normal/<uid>.mat    'p'      -> (N,6) = xyz | 外法向（归一化单位）
  <root>/free_space_pts/<uid>.mat          'p_sdf'  -> (M,4) = xyz | 真实未截断 SDF（+ 外 / − 内）
  <root>/transinfo/<uid>.json              s / R / t（解码把归一化坐标映回 mm）

与 prep_atm_dgci.py 的差异（§82.42.24 预登记的 G 项猜测，逐条如实记录）：
  G1  归一化：c = (crop_shape − 1)⊙spacing / 2、s = max 轴半长（deepsdf_global.frame 同式），
      xyz_n = (xyz_mm − c)/s × 0.95（NORM_FACTOR 照 prep_atm 口径）。sdf_n = y_mm / s × 0.95。
  G2  表面点：skimage marching_cubes（level 0.5，spacing 感知）顶点，随机抽 80,000（不足全取）。
      法向 = 该例全网格 EDT-SDF 数值梯度（np.gradient，spacing 加权）在顶点处三线性查值归一化
      ——梯度指向 SDF 增大侧，即外法向（自动定向，不用网格面法向：BANK 无现成网格）。
  G3  离表面点：BANK 薄壳（主 npz P/y）全取（~4.5–5.6 万）+ far（.far.npz）全取（~2 万）+
      box（outputs/baselines/deepsdf/box，全框均匀 20,000）全取 ≈ 8.5–9.6 万点/例，
      全部真实 EDT-SDF、无 −1 sentinel（loss 的 inter 项自然停用，同 prep_atm 的 oob 例外）。
  G4  逐例随机 seed：sha1("dgci-surf:<uid>") 前 8 位十六进制（与 deepsdf_global.seed_of 同口径）。

产出：data/dgci_mix/<split>/{surface_pts_n_normal,free_space_pts,transinfo}/
用法：python prep_mix_dgci.py --split Train|Val --workers N [--uids-file f] [--limit K]
"""
import argparse, json, os, sys, time, traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.io import savemat
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, uids, load_mask                      # noqa: E402

NORM_FACTOR = 0.95
N_SURF = 80_000
BOX = ROOT / "outputs/baselines/deepsdf/box"                  # deepsdf_global.box_one 的落盘位置
OUT_ROOT = (Path(__file__).resolve().parents[3] / "data/dgci_mix")


def seed_of(tag, uid):
    import hashlib
    return int(hashlib.sha1(f"{tag}:{uid}".encode()).hexdigest()[:8], 16)


def frame(shape, sp):
    """裁剪框归一化：c = (shape − 1)⊙sp / 2，s = max((shape − 1)⊙sp) / 2（mm）。deepsdf_global.frame 同式。"""
    ext = (np.asarray(shape, np.float64) - 1.0) * np.asarray(sp, np.float64)
    return ext / 2.0, float(ext.max() / 2.0)


def prep_one(uid, out_root):
    out_root = Path(out_root)
    t0 = time.monotonic()
    if (out_root / "transinfo" / f"{uid}.json").is_file():
        return dict(uid=uid, skipped=True)
    try:
        d = np.load(BANK / f"{uid}.npz", allow_pickle=True)
        mk = load_mask(d)
        sp = d["spacing"].astype(np.float64)
        shape = mk.shape
        c, s = frame(shape, sp)
        mm2norm = NORM_FACTOR / s

        # 1) 全网格 EDT-SDF（mm）：法向定向 + 表面校验共用（edt 对偶式与 box_one 相同）
        sdf = ndi.distance_transform_edt(~mk, sampling=sp).astype(np.float64)
        sdf -= ndi.distance_transform_edt(mk, sampling=sp).astype(np.float64)

        # 2) marching-cubes 表面顶点：skimage 输出**数组序 (z, y, x) 的 mm 坐标**（小实验验证过轴序）
        #    → 随机抽 N_SURF；verts 与 crd 全程数组序，落盘 .mat 才转空间序 (x, y, z)
        verts, _, _, _ = marching_cubes(mk.astype(np.float32), level=0.5, spacing=tuple(sp))
        rng = np.random.default_rng(seed_of("dgci-surf", uid))
        if len(verts) > N_SURF:
            verts = verts[rng.choice(len(verts), N_SURF, replace=False)]
        crd = (verts / np.asarray(sp)).T                          # (3, N) 体素索引，行序 (z, y, x)

        # 3) 法向 = SDF 数值梯度在顶点处三线性查值（自动朝外）；另校验 +n 侧 SDF 更大
        #    轴序纪律：g[0..2] 与 crd 行序都是数组序 (z, y, x)；落盘 .mat 时转空间序 (x, y, z)
        g = np.gradient(sdf, sp[0], sp[1], sp[2])               # 轴序 (z, y, x)
        nrm = np.stack([ndi.map_coordinates(g[i], crd, order=1, mode="nearest") for i in range(3)], 1)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / np.maximum(ln, 1e-12)
        chk = rng.choice(len(verts), min(20_000, len(verts)), replace=False)
        step = np.asarray(sp)[:, None]                          # 沿法向走 1 个体素（(z,y,x) 序）
        cplus = ndi.map_coordinates(sdf, crd[:, chk] + nrm[chk].T * step, order=1, mode="nearest")
        cminus = ndi.map_coordinates(sdf, crd[:, chk] - nrm[chk].T * step, order=1, mode="nearest")
        frac_out = float((cplus > cminus).mean())
        s_on = ndi.map_coordinates(sdf, crd, order=1, mode="nearest")
        nrm_xyz = nrm[:, [2, 1, 0]]                              # 落盘空间序 (x, y, z)

        # 4) 离表面点：薄壳全取 + far 全取 + box 全取（全真实 EDT-SDF）
        f = np.load(BANK / f"{uid}.far.npz", allow_pickle=True)
        bx = np.load(BOX / f"{uid}.npz", allow_pickle=True)
        Pts = np.concatenate([d["P"].astype(np.float64), f["P"].astype(np.float64), bx["P"].astype(np.float64)])
        Y = np.concatenate([d["y"].astype(np.float64), f["y"].astype(np.float64), bx["y"].astype(np.float64)])

        # 5) 归一化落盘（.mat 无压缩，同 prep_atm）；坐标/法向转空间序 (x, y, z)；NaN 计数校验
        Sn = ((verts - c) / s * NORM_FACTOR).astype(np.float32)             # 数组序 (z,y,x) mm
        Pn = ((Pts - c) / s * NORM_FACTOR).astype(np.float32)
        Yn = (Y * mm2norm).astype(np.float32)
        n_nan = int(np.isnan(Yn).sum() + np.isnan(Sn).sum() + np.isnan(nrm_xyz).sum())
        (out_root / "surface_pts_n_normal").mkdir(parents=True, exist_ok=True)
        (out_root / "free_space_pts").mkdir(parents=True, exist_ok=True)
        (out_root / "transinfo").mkdir(parents=True, exist_ok=True)
        savemat(out_root / "surface_pts_n_normal" / f"{uid}.mat",
                {"p": np.concatenate([Sn[:, [2, 1, 0]], nrm_xyz], 1).astype(np.float32)}, do_compression=False)
        savemat(out_root / "free_space_pts" / f"{uid}.mat",
                {"p_sdf": np.concatenate([Pn[:, [2, 1, 0]], Yn[:, None]], 1).astype(np.float32)},
                 do_compression=False)
        json.dump({"s": float(s / NORM_FACTOR), "R": np.eye(3).tolist(), "t": c.tolist(),
                   "case": uid, "uid": uid, "ds": uid.split("__")[0],
                   "crop_shape": list(shape), "spacing": sp.tolist()},
                  open(out_root / "transinfo" / f"{uid}.json", "w"), indent=1)
        return dict(uid=uid, n_surf=int(len(verts)), n_free=int(len(Pts)), frac_out=round(frac_out, 4),
                    sdf_on_mean_mm=round(float(np.abs(s_on).mean()), 4), n_nan=n_nan,
                    sec=round(time.monotonic() - t0, 1))
    except Exception as exc:                                    # noqa: BLE001
        return dict(uid=uid, FAILED=True, error=repr(exc)[:200], tb=traceback.format_exc()[-800:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["Train", "Val"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--uids-file", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0, help="小批量：只取前 K 例")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    a = ap.parse_args()

    test = {u for _, u in uids("Test")}
    if a.uids_file:
        ids = [l.strip() for l in open(a.uids_file) if l.strip()]
    else:
        ids = [u for _, u in uids(a.split)]
    bad = [u for u in ids if u in test]
    assert not bad, f"拒绝处理 Test 病例 {bad[:3]}"
    if a.limit:
        # 小批量跨数据集轮转（照 deepsdf_global.train_ids），避免全取同一数据集
        by = {}
        for u in ids:
            by.setdefault(u.split("__")[0], []).append(u)
        ids, k = [], 0
        while len(ids) < a.limit and k < max(map(len, by.values()), default=0):
            for ds in sorted(by):
                if k < len(by[ds]) and len(ids) < a.limit:
                    ids.append(by[ds][k])
            k += 1
    out_root = a.out_root / a.split.lower()
    (out_root / "surface_pts_n_normal").mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic(); n = 0; n_fail = 0; n_skip = 0
    with Pool(a.workers) as p:
        for r in p.imap_unordered(_prep, [(u, out_root) for u in ids], chunksize=1):
            n += 1
            if "FAILED" in r:
                n_fail += 1
                print(f"[{n}/{len(ids)}] FAILED {r['uid']} {r['error'][:120]}", flush=True)
            elif r.get("skipped"):
                n_skip += 1
            elif n % 50 == 0 or n == len(ids):
                print(f"[{n}/{len(ids)}] {r['uid']} surf {r['n_surf']} free {r['n_free']} "
                      f"frac_out {r['frac_out']} |sdf_on| {r['sdf_on_mean_mm']}mm {r['sec']}s "
                      f"累计 {time.monotonic()-t0:.0f}s", flush=True)
    print(f"prep {a.split} 完成：{len(ids)} 例，失败 {n_fail}，跳过 {n_skip}，{time.monotonic()-t0:.0f}s", flush=True)


def _prep(args):
    return prep_one(*args)


if __name__ == "__main__":
    main()
