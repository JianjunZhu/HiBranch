#!/usr/bin/env python3
"""§82.42.87 VesselGPT 生成样本 → 本项目评估用掩膜（npz：bits / shape / spacing，同 g0_common.save_mask，gen_eval measure 可读）。

这一步是本项目的格式适配，不是 VesselGPT 的一部分。渲染（写明）：
  - 树：解码数组（阈值后）→ 官方 tree_functions.deserialize_pre_order_k(k = 39)；先序数组里多出的尾巴（反序列化未消费的部分）丢弃并计数。
  - 中心线 + 半径（本项目显式中心线 + 半径的渲染口径，同 B5 / cap 臂）：节点 = 球心，父子节点之间画锥台胶囊
    （probe_datasets.rasterise_capsules）。节点半径 = 该节点截面 B 样条 50 个采样点到节点中心的平均距离（等效圆截面）；
    截面退化（官方 sdf.sample_spline 判据：节点向量均值 ≈ 1）时沿用父节点半径（同官方 vessel3 沿用上一截面）。
    → 丢掉了非圆截面信息；官方网格化（sdf/d3.vessel3 的 SDF + marching cubes）逐点 Python 循环，在体素网格上不可行，未用。
  - 物理尺度：样本是归一化单位（根在原点、|坐标| ≤ 1）。mm / 单位 从该解剖训练样本（prep/samples.jsonl 的 mm_per_unit，r = 0）
    经验分布中按样本种子抽取；体素各向同性，间距 = 该解剖训练集逐例最小体素间距中位数（主动脉 1.5 mm、冠脉 0.350 mm）；
    网格 = 胶囊包围盒外扩 2 格。不做连通分量保留（评估管线自己处理）。
"""
import argparse, json, random, sys, zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "third_party/vesselgpt"))
sys.path.insert(0, str(ROOT / "experiments/data_prep"))
from tree_functions import deserialize_pre_order_k          # noqa: E402
import probe_datasets as PD                                  # noqa: E402

SPACING = {"aorta": 1.5, "coronary": 0.34960938}


def node_radius(r36):
    from scipy.interpolate import splev
    t = np.array(r36[24:]); c = [np.array(r36[i * 8:(i * 8) + 8]) for i in range(3)]
    if np.abs(np.mean(t) - 1) < 1e-1:
        return None
    x, y, z = splev(np.linspace(0, 1, 50), (t, c, 3))
    return np.column_stack((x, y, z))


def tree_to_graph(tree):
    C, R, E = [], [], []
    st = [(tree, -1)]
    while st:
        node, par = st.pop()
        if node is None:
            continue
        p = np.array([node.data["x"], node.data["y"], node.data["z"]], float)
        S = node_radius(node.data["r"])
        r = float(np.linalg.norm(S - p, axis=1).mean()) if S is not None else (R[par] if par >= 0 else np.nan)
        i = len(C); C.append(p); R.append(r)
        if par >= 0:
            E.append((par, i))
        st.append((node.right, i)); st.append((node.left, i))
    R = np.array(R, float)
    if np.isnan(R).any():                                  # 根即退化且无父：取全树中位
        R[np.isnan(R)] = np.nanmedian(R) if np.isfinite(R).any() else 0.0
    return np.array(C).reshape(-1, 3), R, np.array(E, np.int64).reshape(-1, 2)


def convert(npy, an, mm_pool, seed, out_path):
    data = np.load(npy)
    tree, rest = deserialize_pre_order_k(list(data.flatten()), k=39)
    if tree is None:
        return dict(ok=False, err="空树")
    C, R, E = tree_to_graph(tree)
    mm = float(random.Random(seed).choice(mm_pool))
    sp = SPACING[an]; Cm = C * mm; Rm = np.abs(R) * mm
    lo = Cm.min(0) - Rm.max() - 2 * sp; hi = Cm.max(0) + Rm.max() + 2 * sp
    shape = tuple(int(x) for x in np.ceil((hi - lo) / sp) + 1)
    if np.prod(shape) > 1024 ** 3:
        return dict(ok=False, err=f"网格过大 {shape}")
    P = PD.rasterise_capsules(Cm - lo, Rm, E, shape, np.array([sp] * 3))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez(tmp, bits=np.packbits(P.ravel()), shape=np.array(P.shape), spacing=np.array([sp] * 3), mm_per_unit=mm)
    tmp.replace(out_path)
    return dict(ok=True, n_nodes=len(C), leftover_slots=len(rest) // 39, mm_per_unit=mm, shape=list(shape), n_fg=int(P.sum()),
                radius_mm_median=float(np.median(Rm)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anat", required=True)
    ap.add_argument("--samples", required=True, help="vg_sample 的输出目录（含 npy/）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = [json.loads(l) for l in open(ROOT / "outputs/gen6/ext/vesselgpt/prep/samples.jsonl")]
    pool = [r["mm_per_unit"][0] for r in R if r["anatomy"] == a.anat and r["status"] == "ok"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True); logf = open(out / "tomask.jsonl", "a")
    for f in sorted(Path(a.samples, "npy").glob("*.npy"), key=lambda p: int(p.stem)):
        seed = zlib.crc32(f"{a.anat}-{f.stem}".encode()) & 0x7FFFFFFF
        try:
            rec = convert(f, a.anat, pool, seed, out / f"{a.anat}-{f.stem}.npz")
        except Exception as e:                                       # noqa: BLE001
            rec = dict(ok=False, err=repr(e)[:200])
        rec.update(sample=f.stem, seed=seed); logf.write(json.dumps(rec) + "\n"); logf.flush(); print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
