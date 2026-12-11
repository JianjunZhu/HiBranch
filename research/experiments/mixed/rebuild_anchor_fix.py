#!/usr/bin/env python3
"""锚点排序修正与锚点图重建（EXPERIMENT_LOG §82.42.190；问题见 §82.42.189）。CPU，可分片、可续跑；主库与已有旁路一律不改。

问题：tree_reconstruct._ordered 对度 2 骨架段「从欧氏最远点对之一起步 + 贪心最近邻」排序；C / U 形段起点不在端点，
排序走到一端后整段跳回，锚点图多出穿过空白的长跳边，分解后成为假长血管。
修正 ordered_fix：段内 26 邻接图上，起点 = 段内端点（段内邻居 ≤ 1）中图距离双扫描最远者（无端点的闭环取最小下标体素并在此切开）；
  从起点沿邻接逐点走（每步取未访问邻居中欧氏最近者）；走不到的剩余体素（26 邻接下的角点）逐个插到与其相邻的路径体素之后。
  每段输出后断言相邻两点都是 26 邻居（步长 ≤ √3 体素）。
流程（与 build_bank.one + reencode_rep.one_os2s 逐步相同，只换排序）：
  库中预处理后掩膜 mk（mask_bits）→ EDT（sampling = spacing）→ Lee 骨架 → tree_graph.build_anchor_graph(…, 1.0, 2.0)
  → graph_rep.encode_anchor_graph(C, R / 2, E_all, deg, rdeg = 1, basis = bern, split_len_r = κ, oversample = 2)，
  (deg, κ) 按 os2s2（configs/surface_split.json + configs/surface_split_airway.json，其余解剖 build_bank.DEG / KAPPA）。
模式：
  --mode both  同一次运行先原排序、再修正排序，分别写 <BANK>/<uid>.rep_os2s2orig.npz 与 <uid>.rep_os2s2fix.npz（os2s2 旁路的全部表征字段
               + 锚点 C / R / E_all + 最长边统计）；orig 版另记 reproduces_bank（是否逐位复现主库锚点与 rep_os2s2 旁路）。两版只差排序，
               供修正前后对照（部分解剖的主库在别的环境建成、Lee 骨架不能逐位复现，故以同环境重建的 orig 版为对照基准）。
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("experiments/mixed", "experiments/spectral/scripts", "experiments/data_prep"):
    sys.path.insert(0, str(ROOT / p))
from common import BANK, uids, load_mask                       # noqa: E402
from build_bank import DEG, KAPPA                             # noqa: E402
from reencode_rep import GROUP_OF, OVERSAMPLE                 # noqa: E402

CHOICE = {}
for f in ("configs/surface_split.json", "configs/surface_split_airway.json"):
    CHOICE.update(json.loads((ROOT / f).read_text()))
import tree_graph as _TG0                                    # noqa: E402
ORIG_ORDERED = _TG0._ordered                                  # 导入时保存原排序函数
OFFS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])


def ordered_fix(coords):
    coords = np.asarray(coords); n = len(coords)
    if n <= 2:
        return coords
    key = {tuple(v): i for i, v in enumerate(coords)}
    nb = [[key[t] for t in map(tuple, coords[i] + OFFS) if t in key] for i in range(n)]
    deg = np.array([len(x) for x in nb])

    def bfs(s):
        d = np.full(n, -1); d[s] = 0; q = [s]
        for x in q:
            for y in nb[x]:
                if d[y] < 0:
                    d[y] = d[x] + 1; q.append(y)
        return d
    ends = np.flatnonzero(deg <= 1)
    if len(ends):
        d0 = bfs(int(ends[0])); s = int(ends[np.argmax(d0[ends])]) if len(ends) > 1 else int(ends[0])
        d1 = bfs(s); s2 = int(ends[np.argmax(d1[ends])])                 # 双扫描：取图距离最远的一对端点之一
        s = s2 if d1[s2] >= 0 else s
    else:
        s = 0                                                             # 闭环：在最小下标体素处切开
    order, vis = [s], np.zeros(n, bool); vis[s] = True; cur = s
    while True:
        cand = [y for y in nb[cur] if not vis[y]]
        if not cand:
            break
        cur = min(cand, key=lambda y: float(((coords[y] - coords[cur]) ** 2).sum())); order.append(cur); vis[cur] = True
    for y in np.flatnonzero(~vis):                                        # 剩余角点：插到相邻的路径体素之后
        pos = {v: k for k, v in enumerate(order)}
        hosts = [pos[x] for x in nb[y] if x in pos]
        k = min(hosts) if hosts else len(order) - 1
        order.insert(k + 1, int(y)); vis[y] = True
    out = coords[order]
    steps = np.abs(np.diff(out, axis=0)).max(1) if len(out) > 1 else np.zeros(0)
    assert (steps <= 1).all() or not len(ends), f"修正排序仍有非邻接步：{int(steps.max())}"
    return out


def build(uid, mode):
    import tree_graph as TG
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    from graph_rep import encode_anchor_graph, extra_edge_bits
    TG._ordered = ORIG_ORDERED if mode == "orig" else ordered_fix            # 每次显式设定（不能沿用上一次留下的模块状态）
    d = np.load(BANK / f"{uid}.npz"); an = str(d["anatomy"]); sp = d["spacing"].astype(np.float64); mk = load_mask(d)
    ein = ndi.distance_transform_edt(mk, sampling=sp)
    skel = skeletonize(mk, method="lee").astype(bool)
    G = TG.build_anchor_graph(skel, ein, sp, 1.0, 2.0)
    C, R, E = G["C"].astype(np.float64), G["R"].astype(np.float64), np.asarray(G["E_all"], np.int64)
    ch = CHOICE.get(GROUP_OF.get(an, ""), None)
    deg, kap = (ch["d"], ch["kappa"]) if ch is not None else (DEG[an], KAPPA.get(an))
    rep, _ = encode_anchor_graph(C, R / 2.0, E, deg=deg, rdeg=1, basis="bern", split_len_r=kap, oversample=OVERSAMPLE)
    L = np.linalg.norm(C[E[:, 0]] - C[E[:, 1]], axis=1) if len(E) else np.zeros(0)
    flat = [np.asarray(g, np.int64).reshape(-1, 2) for g in rep["junc"]]
    offs = np.cumsum([0] + [len(f) for f in flat]).astype(np.int64)
    out = dict(curve=rep["curve"].astype(np.float32), rprof=rep["rprof"].astype(np.float32), arity=rep["arity"], parent_idx=rep["parent_idx"],
               n_anchor=rep["n_anchor"], n_branch=np.int64(rep["n_branch"]), deg=np.int64(rep["deg"]), rdeg=np.int64(rep["rdeg"]), basis=rep["basis"],
               root_pos=rep["root_pos"], root_frame=rep["root_frame"],
               junc_flat=(np.concatenate(flat) if flat else np.zeros((0, 2), np.int64)), junc_off=offs,
               extra=rep["extra"], extra_bits=np.float64(extra_edge_bits(rep["n_branch"], len(rep["extra"]))),
               n_components=np.int64(rep["n_components"]), n_cuts=np.int64(rep["n_cuts"]), fit_oversample=np.int64(OVERSAMPLE),
               kappa=np.float64(np.nan if kap is None else kap),
               C=C.astype(np.float32), R=R.astype(np.float32), E_all=E.astype(np.int32),
               edge_max_mm=np.float64(L.max() if len(L) else 0), edge_med_mm=np.float64(np.median(L) if len(L) else 0),
               order_fix=np.int64(mode == "fix"))
    if mode == "orig":                                                    # 流程等价性：是否逐位复现主库锚点与 os2s2 旁路（记录，不断言）
        ok = np.array_equal(C.astype(np.float32), d["C"]) and np.array_equal(R.astype(np.float32), d["R"]) and np.array_equal(E.astype(np.int32), d["E_all"])
        if ok:
            b = np.load(BANK / f"{uid}.rep_os2s2.npz")
            ok = all(np.array_equal(np.asarray(out[k]), np.asarray(b[k])) for k in ("curve", "rprof", "parent_idx", "arity", "n_anchor", "extra", "junc_flat", "root_pos", "root_frame"))
        out["reproduces_bank"] = np.int64(ok)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="both", choices=["both"]); ap.add_argument("--split", default="Val")
    ap.add_argument("--only", default=""); ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    a = ap.parse_args()
    ids = a.only.split(",") if a.only else [u for _, u in uids(a.split)]
    ids = [u for i, u in enumerate(ids) if i % a.shards == a.shard]
    for u in ids:
        if all((BANK / f"{u}.rep_os2s2{m}.npz").is_file() for m in ("orig", "fix")):
            continue
        t0 = time.monotonic()
        try:
            msg = []
            for m in ("orig", "fix"):
                out = build(u, m); tmp = BANK / f"{u}.rep_os2s2{m}.{os.getpid()}.tmp.npz"; np.savez_compressed(tmp, **out); tmp.replace(BANK / f"{u}.rep_os2s2{m}.npz")
                msg.append(f"{m}: 分支 {int(out['n_branch'])} 锚点 {len(out['C'])} 最长边 {float(out['edge_max_mm']):.1f}" + (f" 复现主库 {int(out['reproduces_bank'])}" if m == "orig" else ""))
            print(f"{u} | " + " | ".join(msg) + f" | {time.monotonic() - t0:.1f}s", flush=True)
        except Exception:                                                 # noqa: BLE001
            (BANK / f"FAILED_os2s2fix_{u}.txt").write_text(traceback.format_exc()); print(f"{u} FAILED", flush=True)


if __name__ == "__main__":
    main()
