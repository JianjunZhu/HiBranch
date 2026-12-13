#!/usr/bin/env python3
"""B1 VesselTok（EXPERIMENT_LOG §82.42.2）数据准备：混合表征库 → VesselTok 的输入与真实管腔监督。

子命令（都可续跑；vtp / cache / gt 可分片并行）：
  lists   划分清单：train = 混合 Train 4505；val32 = Val 内按解剖分层抽 32 例（正好一个 batch，
          使 VesselTok「只给最后一个 val batch 打分」的选检查点规则等于看全部 val）；val704 = 全部 Val。
          另写 stems.json（uid ↔ 文件名主干；uid 里有空格与括号，主干把 [A-Za-z0-9._~-] 以外的字符换成 "-"）。
  vtp     Train + Val 每例的锚点图（库中 C、E_all、R）→ centerlines/<主干>.vtp：
            点 = C（mm，裁剪框坐标，体素 i 的中心在 i·spacing），**存 float64**（float32 会让其去心断言失败，§72.4）；
            线 = E_all 的两点线段；cell_data avg/min/max_radius 与 point_data radius = 管腔半径 r = R/2（mm）。
          VesselTok 编码器只读点的 xyz（vessel_tok.py:527），半径只给「输入加半径通道」敏感性用。
          锚点 < 1024 的图（5209 例中 1328 例）沿边加密到 ≥ 1024 点（densify：反复对分最长边；几何与包围盒不变），
          因其编码器要从每例取满 512 个 FPS 关键点再堆叠，≤ 512 点的例（935 例）会直接报错。
  cache   Train + val32 的真实管腔占据缓存（路径 B 做法，见下）→ cache_<抖动档>/occupancy/resolution_512/sampled_points/<主干>.npz
  gt      val32 在其 512³ 归一化网格上的真值（检查点选择用）→ gt_real/occupancy/resolution_512/<主干>.nii.gz 与 <主干>_pc.npy

监督目标（路径 B 的真实管腔做法，vt_make_occ_cache.py 推广到混合库；写明如下）：
  - 坐标系 = VesselTok 自己的 `load_scaled_vtp`：中心 = 中心线包围盒中心，尺度 = 包围盒最大半边长，点 → (x − 中心)/尺度。
  - vol_points：[-1,1]³ 均匀 50 万点；near_points：真实掩膜的表面体素（掩膜 ∧ ¬腐蚀(掩膜) 的体素中心）随机取 50 万个
    （可重复）+ 各向同性高斯抖动 N(0, σ²)，σ ∈ {0.02, 0.05}（归一化单位）。两档共用同一批 vol 点、同一批表面下标与
    同一批标准正态，只差 σ，使两档的差别只来自抖动尺度。
  - 标签：点 → mm → 最近体素（rint(mm / spacing)）→ 库中预处理后掩膜的值；出裁剪框记为外。
    （路径 B 先把掩膜最近邻重采样到 512³ 再查；这里直接查原生网格，少一次重采样，其余相同。）
  - *_sdf 存 ±(到最近表面体素中心的距离，幅值截到 0.25)，内为负；VesselTok 只用 sdf ≤ 0 作标签（AbstractDataset.py:224–225），
    幅值不进训练。
  - surface_points 训练不读（AbstractVesselDataset 只读 vol / near），只存 2 万点以省内存（路径 B 存 50 万）。
  - 适配损失只在 [-1,1]³ 之外：那里没有 vol 点、只有 near 点覆盖；逐例记下掩膜体素落在立方体外的比例（prep_stats.jsonl）。

运行环境：conda `vesseltok`（pyvista、nibabel、scipy）。只读表征库，不写库目录。
"""
from __future__ import annotations

import argparse, hashlib, json, os, re, sys, time, traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
from common import BANK, load_mask, uids as split_uids        # noqa: E402
from build_bank import ANATOMY                                  # noqa: E402

OUT = Path(os.environ.get("VT_DATA", ROOT / "data/vesseltok_mix")).resolve()
N_PT = 500_000
N_SURF_KEEP = 20_000
DCAP = 0.25            # |sdf| 截断（归一化单位）；VesselTok 只用 sdf ≤ 0 的符号，截断只为省 KD 树查询时间
N_MIN_PTS = 1024       # 输入中心线点数下限（densify 的说明）
BANDS = {"b02": 0.02, "b05": 0.05}
N_GRID = 512
VAL_SEED = 20261001
PAPER_SEL_SEED = 20261010   # main_paper 臂从 Train 取 32 例挑检查点（§82.42.38 整改二）
ANAT_ORDER = ["airway", "pulmonary", "cerebral", "coronary", "liver", "aorta", "mesenteric"]


def stem_of(uid):
    return re.sub(r"[^A-Za-z0-9._~-]", "-", uid) + "_graph"


def norm_of(C):
    """与 VesselTok `load_scaled_vtp` 相同：包围盒中心与最大半边长（float64）。"""
    C = np.asarray(C, np.float64)
    lo, hi = C.min(0), C.max(0)
    return (hi + lo) / 2.0, float(((hi - lo) / 2.0).max())


def sha16(lines):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def largest_remainder(weights, total, floor_one=False):
    w = np.asarray(weights, np.float64)
    if not 0 <= total <= w.sum():
        raise ValueError(f"Invalid sample count {total}")
    if not total:
        return np.zeros(len(w), dtype=int)
    q = w / w.sum() * total
    n = np.floor(q).astype(int)
    if floor_one:
        n = np.maximum(n, (w > 0).astype(int))
    rem = q - np.floor(q)
    while n.sum() < total:
        i = int(np.argmax(np.where(n < w, rem, -1)))   # 不超过该层病例数
        n[i] += 1; rem[i] = -1
    while n.sum() > total:                               # floor_one 可能超额：从余数最小、且 > 1 的层减
        cand = np.where(n > 1, rem, np.inf); i = int(np.argmin(cand)); n[i] -= 1; rem[i] = np.inf
    return n


def check_counts(a, tr, va):
    if not tr or not va or len(set(tr + va)) != len(tr) + len(va):
        raise ValueError("Train and Val must be nonempty with unique, disjoint UIDs")
    if a.paper_counts and (len(tr), len(va)) != (4505, 704):
        raise ValueError(f"Expected paper counts 4505/704, got {len(tr)}/{len(va)}")


def cmd_anchors(a):
    """Collect undensified point counts for the optional --mini sampler."""
    tr, _, _, _ = load_lists()
    counts = {}
    for uid in tr:
        with np.load(BANK / f"{uid}.npz") as record:
            counts[uid] = len(record["C"])
    (OUT / "lists/n_anchor.json").write_text(json.dumps(counts))


def cmd_lists(a):
    tr = [u for _, u in split_uids("Train")]
    va = [u for _, u in split_uids("Val")]
    check_counts(a, tr, va)
    stems = {u: stem_of(u) for u in tr + va}
    assert len(set(stems.values())) == len(stems), "主干冲突"
    # val32：解剖层按比例（最大余数，每层至少 1），层内再按数据集比例（最大余数），数据集内随机（固定种子）
    rng = np.random.RandomState(VAL_SEED)
    by_an = {an: [u for u in va if ANATOMY[u.split("__")[0]] == an] for an in ANAT_ORDER}
    target = min(32, len(va))
    n_an = largest_remainder([len(by_an[an]) for an in ANAT_ORDER], target, floor_one=True)
    val32, alloc = [], {}
    for an, k in zip(ANAT_ORDER, n_an):
        dss = sorted({u.split("__")[0] for u in by_an[an]})
        cnt = [sum(u.split("__")[0] == ds for u in by_an[an]) for ds in dss]
        n_ds = largest_remainder(cnt, int(k))
        for ds, m in zip(dss, n_ds):
            pool = sorted(u for u in by_an[an] if u.split("__")[0] == ds)
            pick = sorted(rng.choice(pool, size=int(m), replace=False).tolist()) if m else []
            val32 += pick; alloc[ds] = int(m)
    assert len(val32) == target and len(set(val32)) == target
    d = OUT / "lists"; d.mkdir(parents=True, exist_ok=True)
    for name, L in (("train", tr), ("val32", val32), ("val704", va)):
        (d / f"{name}.txt").write_text("\n".join(L) + "\n")
    (d / "stems.json").write_text(json.dumps(stems, indent=0, ensure_ascii=False))
    meta = dict(seed=VAL_SEED, n_train=len(tr), n_val32=len(val32), n_val704=len(va),
                sha_train=sha16(tr), sha_val32=sha16(val32), sha_val704=sha16(va),
                val32_by_anatomy={an: int(k) for an, k in zip(ANAT_ORDER, n_an)}, val32_by_dataset=alloc,
                rule="解剖层按 Val 占比最大余数分配（每层至少 1）；层内按数据集占比最大余数；数据集内 RandomState(20261001) 无放回")
    (d / "lists_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, indent=1, ensure_ascii=False))


def load_lists():
    d = OUT / "lists"
    rd = lambda n: [l.strip() for l in open(d / f"{n}.txt") if l.strip()]
    return rd("train"), rd("val32"), rd("val704"), json.loads((d / "stems.json").read_text())


def shard_of(L, a):
    return [u for i, u in enumerate(L) if i % a.num_shards == a.shard_index]


def densify(C, E, r, n_min=N_MIN_PTS):
    """锚点少于 n_min 的图：反复把当前最长的边从中点一分为二，直到点数 ≥ n_min。

    其编码器用 FPS 从每例中心线点里取 512 个关键点再按批堆叠（vessel_tok.py:31–43），点数 ≤ 512 的例
    `perform_fps_safe` 原样返回不足 512 个点，堆叠即报错；混合库 5209 例里有 935 例 ≤ 512（ImageCAS 587、
    TS-Aorta 274、AVT 37 等，最少 15 个）。新点在原线段上，几何与包围盒（即归一化）都不变；新点半径取两端均值。
    """
    import heapq
    C = [np.asarray(c, np.float64) for c in C]; r = list(np.asarray(r, np.float64)); edges = [tuple(e) for e in E]
    if len(C) >= n_min:
        return np.asarray(C), np.asarray(edges, np.int64), np.asarray(r)
    heap = [(-float(np.linalg.norm(C[i] - C[j])), k) for k, (i, j) in enumerate(edges)]
    heapq.heapify(heap)
    alive = [True] * len(edges)
    while len(C) < n_min:
        _, k = heapq.heappop(heap)
        if not alive[k]:
            continue
        i, j = edges[k]; alive[k] = False
        C.append((C[i] + C[j]) / 2.0); r.append((r[i] + r[j]) / 2.0); m = len(C) - 1
        for e in ((i, m), (m, j)):
            edges.append(e); alive.append(True)
            heapq.heappush(heap, (-float(np.linalg.norm(C[e[0]] - C[e[1]])), len(edges) - 1))
    E2 = np.asarray([e for e, ok in zip(edges, alive) if ok], np.int64)
    return np.asarray(C), E2, np.asarray(r)


def cmd_vtp(a):
    import pyvista as pv
    tr, v32, va, stems = load_lists()
    todo = shard_of(tr + va, a)
    od = OUT / "centerlines"; od.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic(); n_new = 0; n_dense = 0
    for u in todo:
        f = od / f"{stems[u]}.vtp"
        d = np.load(BANK / f"{u}.npz")
        C = d["C"].astype(np.float64); E = d["E_all"].astype(np.int64); r = d["R"].astype(np.float64) / 2.0
        if f.is_file() and not (a.redo_sparse and len(C) < N_MIN_PTS):
            continue
        assert len(E) >= 1 and E.min() >= 0 and E.max() < len(C), (u, len(E))
        if len(C) < N_MIN_PTS:
            C0 = C
            C, E, r = densify(C, E, r)
            assert np.allclose(C.min(0), C0.min(0)) and np.allclose(C.max(0), C0.max(0)), u   # 归一化不变
            n_dense += 1
        m = pv.PolyData(C, lines=np.hstack([np.full((len(E), 1), 2, np.int64), E]).ravel())
        m.cell_data["avg_radius"] = 0.5 * (r[E[:, 0]] + r[E[:, 1]])
        m.cell_data["min_radius"] = np.minimum(r[E[:, 0]], r[E[:, 1]])
        m.cell_data["max_radius"] = np.maximum(r[E[:, 0]], r[E[:, 1]])
        m.point_data["radius"] = r
        tmp = od / f".{stems[u]}.tmp.vtp"
        m.save(str(tmp)); tmp.replace(f)
        chk = pv.read(str(f))
        assert chk.points.dtype == np.float64 and np.array_equal(np.asarray(chk.points), C), u
        n_new += 1
    print(f"vtp 分片 {a.shard_index}/{a.num_shards}：{len(todo)} 例，新写 {n_new}（其中加密 {n_dense}），"
          f"{time.monotonic()-t0:.0f}s", flush=True)


def make_one_cache(u, stem, rng, workers):
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    d = np.load(BANK / f"{u}.npz")
    sp = d["spacing"].astype(np.float64); M = load_mask(d)
    ctr, scale = norm_of(d["C"])
    surf = M & ~ndi.binary_erosion(M)
    S = (np.argwhere(surf).astype(np.float64) * sp - ctr) / scale          # 归一化坐标（float64）
    if len(S) < 100:
        raise ValueError(f"表面体素 {len(S)} 过少")
    tree = cKDTree(S)
    shp = np.asarray(M.shape)

    def sdf_of(P32):
        P = P32.astype(np.float64)
        idx = np.rint((P * scale + ctr) / sp).astype(np.int64)
        ok = ((idx >= 0) & (idx < shp)).all(1)
        ins = np.zeros(len(P), bool); j = idx[ok]; ins[ok] = M[j[:, 0], j[:, 1], j[:, 2]]
        dist, _ = tree.query(P, k=1, workers=workers, distance_upper_bound=DCAP)
        dist = np.minimum(dist, DCAP)                     # 远场幅值截断（只省时间；符号不受影响）
        return np.where(ins, -dist, dist).astype(np.float32)

    vol = rng.uniform(-1.0, 1.0, (N_PT, 3)).astype(np.float32)
    vol_sdf = sdf_of(vol)
    k = rng.randint(0, len(S), N_PT)
    z = rng.normal(0.0, 1.0, (N_PT, 3))
    ks = rng.choice(len(S), size=min(N_SURF_KEEP, len(S)), replace=False)
    surf_pts = S[ks].astype(np.float32)
    out = {}
    for tag, band in BANDS.items():
        near = (S[k] + band * z).astype(np.float32)
        out[tag] = dict(shifts=np.zeros(3, np.float32), scale=np.float32(1.0), vol_points=vol, vol_sdf=vol_sdf,
                        near_points=near, near_sdf=sdf_of(near), surface_points=surf_pts)
    vox = np.argwhere(M).astype(np.float64) * sp
    out_cube = float((np.abs((vox - ctr) / scale) > 1.0).any(1).mean())
    st = dict(uid=u, scale_mm=scale, ctr_mm=ctr.tolist(), n_surf=int(len(S)), n_fg=int(M.sum()),
              frac_fg_outside_cube=out_cube, vol_in=float((vol_sdf <= 0).mean()),
              **{f"near_in_{t}": float((out[t]["near_sdf"] <= 0).mean()) for t in BANDS})
    return out, st


def cmd_cache(a):
    tr, v32, va, stems = load_lists()
    todo = shard_of(tr + v32, a)
    dirs = {t: OUT / f"cache_{t}" / "occupancy" / f"resolution_{N_GRID}" / "sampled_points" for t in BANDS}
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    stf = OUT / "prep_stats" / f"cache_shard{a.shard_index:03d}.jsonl"; stf.parent.mkdir(exist_ok=True)
    t0 = time.monotonic(); n_new = 0
    for n, u in enumerate(todo, 1):
        stem = stems[u]
        if all((dirs[t] / f"{stem}.npz").is_file() for t in BANDS):
            continue
        t1 = time.monotonic()
        try:
            seed = int(hashlib.sha256(u.encode()).hexdigest()[:8], 16)        # 逐例固定种子，与分片无关
            out, st = make_one_cache(u, stem, np.random.RandomState(seed), a.workers)
            for t in BANDS:
                tmp = dirs[t] / f".{stem}.tmp.npz"
                with open(tmp, "wb") as fh:
                    np.savez(fh, **out[t])
                tmp.replace(dirs[t] / f"{stem}.npz")
            st["sec"] = round(time.monotonic() - t1, 2); st["seed"] = seed
            with open(stf, "a") as fh:
                fh.write(json.dumps(st) + "\n")
            n_new += 1
            if n_new % 20 == 1:
                print(f"[{n}/{len(todo)}] {u} near内 b02 {st['near_in_b02']:.3f} b05 {st['near_in_b05']:.3f} "
                      f"立方外 {st['frac_fg_outside_cube']:.4f} {st['sec']}s", flush=True)
        except Exception as exc:                                              # noqa: BLE001
            (OUT / "prep_stats" / f"FAILED_cache_{stem}.txt").write_text(traceback.format_exc())
            print(f"[{n}/{len(todo)}] {u} FAILED {exc!r}", flush=True)
    print(f"cache 分片 {a.shard_index}/{a.num_shards}：{len(todo)} 例，新写 {n_new}，{time.monotonic()-t0:.0f}s", flush=True)


def cmd_gt(a):
    import nibabel as nib
    tr, v32, va, stems = load_lists()
    gd = OUT / "gt_real" / "occupancy" / f"resolution_{N_GRID}"; gd.mkdir(parents=True, exist_ok=True)
    g = np.linspace(-1.0, 1.0, N_GRID)
    for u in shard_of(v32, a):
        stem = stems[u]
        if (gd / f"{stem}.nii.gz").is_file() and (gd / f"{stem}_pc.npy").is_file():
            continue
        d = np.load(BANK / f"{u}.npz"); sp = d["spacing"].astype(np.float64); M = load_mask(d)
        C = d["C"].astype(np.float64); ctr, scale = norm_of(C)
        ax = [np.rint((g * scale + ctr[k]) / sp[k]).astype(np.int64) for k in range(3)]
        ok = [(x >= 0) & (x < M.shape[k]) for k, x in enumerate(ax)]
        cl = [np.clip(x, 0, M.shape[k] - 1) for k, x in enumerate(ax)]
        occ = M[cl[0][:, None, None], cl[1][None, :, None], cl[2][None, None, :]]
        occ &= ok[0][:, None, None] & ok[1][None, :, None] & ok[2][None, None, :]
        tmp = gd / f".{stem}.tmp.nii.gz"
        nib.save(nib.Nifti1Image(occ.astype(np.uint8), np.eye(4)), str(tmp)); tmp.replace(gd / f"{stem}.nii.gz")
        write_pc(u, stem, gd)
        print(f"gt {u} 前景 {int(occ.sum())} scale {scale:.1f}", flush=True)


def write_pc(u, stem, gd):
    """其 Chamfer 用的真值点云：其原生定义是数据集的 point_cloud，即 load_scaled_vtp 之后的输入中心线点（归一化），
    与预测骨架同类（路径 B 当时用的是掩膜表面体素）。只进其训练期日志里的 Chamfer，不进检查点选择。"""
    import pyvista as pv
    m = pv.read(str(OUT / "centerlines" / f"{stem}.vtp"))
    P = np.asarray(m.points, np.float64); ctr, scale = norm_of(P)
    np.save(gd / f"{stem}_pc.npy", ((P - ctr) / scale).astype(np.float32))


def cmd_pc(a):
    tr, v32, va, stems = load_lists()
    gd = OUT / "gt_real" / "occupancy" / f"resolution_{N_GRID}"
    for u in v32:
        write_pc(u, stems[u], gd)
    print("pc 重写完成", len(v32), flush=True)


def cmd_lists_paper(a):
    """main_paper 臂（EXPERIMENT_LOG §82.42.38 整改二）挑检查点用的 32 例：改从 **Train** 里取，不再用 Val 的子集。
    取法写死：与 val32 同一规则（解剖层按占比最大余数、每层至少 1；层内按数据集占比最大余数；数据集内无放回），
    只是池子换成 lists/train.txt、种子换成 PAPER_SEL_SEED。只读已有清单，只新写 train32_paper.txt 与其 meta，不动其他文件。"""
    tr, v32, va, stems = load_lists()
    check_counts(a, tr, va)
    rng = np.random.RandomState(PAPER_SEL_SEED)
    by_an = {an: [u for u in tr if ANATOMY[u.split("__")[0]] == an] for an in ANAT_ORDER}
    target = min(32, len(tr))
    n_an = largest_remainder([len(by_an[an]) for an in ANAT_ORDER], target, floor_one=True)
    sel, alloc = [], {}
    for an, k in zip(ANAT_ORDER, n_an):
        dss = sorted({u.split("__")[0] for u in by_an[an]})
        cnt = [sum(u.split("__")[0] == ds for u in by_an[an]) for ds in dss]
        n_ds = largest_remainder(cnt, int(k))
        for ds, m in zip(dss, n_ds):
            pool = sorted(u for u in by_an[an] if u.split("__")[0] == ds)
            pick = sorted(rng.choice(pool, size=int(m), replace=False).tolist()) if m else []
            sel += pick; alloc[ds] = int(m)
    assert len(sel) == target and len(set(sel)) == target and set(sel) <= set(tr) and not (set(sel) & set(va))
    d = OUT / "lists"
    f = d / "train32_paper.txt"
    assert not f.exists(), f"{f} 已存在，不覆盖"
    f.write_text("\n".join(sel) + "\n")
    meta = dict(seed=PAPER_SEL_SEED, pool="lists/train.txt", n=len(sel), sha_train32_paper=sha16(sel),
                sha_train=sha16(tr), by_anatomy={an: int(k) for an, k in zip(ANAT_ORDER, n_an)}, by_dataset=alloc,
                rule="解剖层按 Train 占比最大余数分配（每层至少 1）；层内按数据集占比最大余数；数据集内 "
                     f"RandomState({PAPER_SEL_SEED}) 无放回；这 {target} 例仍留在训练集里",
                written=time.strftime("%Y-%m-%d %H:%M:%S"))
    (d / "train32_paper_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, indent=1, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["anchors", "lists", "vtp", "cache", "gt", "pc", "lists_paper"])
    p.add_argument("--paper-counts", action="store_true", help="Require paper cohort sizes for lists and lists_paper")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--workers", type=int, default=2, help="cKDTree 查询线程数")
    p.add_argument("--redo-sparse", action="store_true", help="vtp：锚点 < N_MIN_PTS 的例即使已有文件也重写（加密）")
    a = p.parse_args()
    dict(anchors=cmd_anchors, lists=cmd_lists, vtp=cmd_vtp, cache=cmd_cache, gt=cmd_gt, pc=cmd_pc, lists_paper=cmd_lists_paper)[a.cmd](a)


if __name__ == "__main__":
    main()
