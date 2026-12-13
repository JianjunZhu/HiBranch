#!/usr/bin/env python3
"""§82.42.87 VesselGPT 数据准备：本项目主动脉 / 冠脉 G1 训练集 → VesselGPT 官方格式的二叉树序列（每节点 39 维，先序，缺子节点写零向量）。

只读 Train（outputs/repr/g1/split.json 的 "train"），不读 Val / Test。官方代码 third_party/vesselgpt @ aa379e9 一字不改，
能直接调用的官方函数一律直接调用；notebook 里的单元按原文搬进本文件（逐行注明出处）。

逐例流程（括号内为官方对应物）：
  1. 读表征库：裁剪框掩膜（mask_bits）、锚点图 C（mm，体素 i 中心在 i·spacing）、E_all、spacing。
  2. 去环【数据适配】：官方剔除含环树；本项目锚点图多含分叉缝合产生的小环 → 以边的欧氏长度取最小生成森林
     （scipy minimum_spanning_tree；每个环去掉最长的一条边），记去掉的边数。
  3. 拆分量【数据适配】：官方只处理单连通树；最小生成森林的每个连通分量（≥ 2 个锚点）作为一个独立样本。
     每个分量对应掩膜里锚点落点最多的那个 26 连通分量（其网格用于截面）。
  4. 网格（官方输入是血管网格 .vtp）：该掩膜分量 marching cubes（skimage lorensen，level 0.5，物理间距，同本项目 B8 OccNet 网格导出）。
     归一化（normalizeMesh.ipynb）：网格包围盒中心平移到原点、最大半边长缩放到 1；锚点用同一变换。
  5. 中心线（官方 vmtknetworkextraction + ResamplingRDP.interpolarRDP_conRadio(ε = 0.02)）：森林里两个非 2 度点之间的链 = 一个 cell，
     每条链用官方 ResamplingRDP.rdp(ε = 0.02) 重采样（保留两端），点按 cell 顺序各自存一份（分叉点在每条 cell 里重复，同官方输出布局）。
  6. 截面 B 样条：直接调用官方 splines.calculate_splines（切平面 ⟂ 切线、最近连通轮廓、splprep(s = 0.01, per, nest 12, k 3)、
     分叉重复点取周长最小者、周长 > 3 × 均值的点退化）。
  7. 图与二叉树：中心线写成 OBJ（官方 vtpToObj 经 vtkOBJExporter + 渲染窗口导出，这里直接按同一格式写 v / l 行，顶点顺序 = 点顺序），
     直接调用官方 parseObj.calcularMatrizSplines（合并重复点）；含环检查、binarizar、直径中点定根、建 Arbol.Node 树：
     sections.ipynb 单元 21 原文（见 graph_to_tree）。
  8. 序列化：先序、缺子节点写 39 个 0（官方 tree_functions.serialize_pre_order_k）。官方 traversefeaturesSerializado 返回 features[:-1]
     会丢掉根节点（疑似缺陷，见 §82.42.87），未照搬；改为直接先序序列化整棵树。
  9. 归一化与旋转增广（datasets.ipynb 单元 7 splines_dataset，rotation 两行按作者发布数据的实际做法恢复——发布的 Rotaciones 数据经核对是
     「根归零 → 旋转 xyz 与截面采样点 → 按 xyz ∪ 截面采样点的绝对值最大值缩放 → splprep(s = 1e-7) 重拟合截面」）：
     n_rot = 4（r = 0 不旋转；r = 1..3 角度 randint(10, 350)°、轴 np.random.rand(3)），文件名 <主干>.npy、rot{r}-<主干>.npy（同 Rotaciones）。
     官方退化截面分支用了上一个节点的 tck（变量残留，缺陷；首个节点即退化时抛 NameError）→ 改用该分支自己算出的 coeffs（写明）。
 10. 上下文：slot 数 = 2N + 1 > 199（token > 3,186，论文规模上限）的样本剔除【用户方案 A】；不做高度裁剪。
输出：<out>/npy/<解剖>/*.npy；<out>/samples.jsonl（逐分量：锚点数、去掉的边、RDP 点数、二叉化后节点数、slot、是否纳入、失败原因）。
解释器：vesselgpt 环境（vtk 9.7、pyvista、skimage）。
"""
import argparse, json, os, random, shutil, sys, tempfile, time, traceback, zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
VG = ROOT / "third_party/vesselgpt"
sys.path.insert(0, str(VG / "Preprocessing"))
BANK = Path(os.environ.get("ARBOR_BANK", ROOT / "data/mixed_bank_v1")).resolve()
OUT = ROOT / "outputs/gen6/ext/vesselgpt/prep"
EPS = 0.02
MAX_SLOTS = 199
N_ROT = 4


def load_mask(d):
    shape = tuple(int(x) for x in d["crop_shape"])
    return np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)


def chains_of(tadj, deg):
    out = []; done = set()
    for s in np.flatnonzero(deg != 2):
        for v in tadj[s]:
            if (int(s), int(v)) in done:
                continue
            ch = [int(s), int(v)]; prev, cur = int(s), int(v)
            while deg[cur] == 2:
                nxt = tadj[cur][0] if tadj[cur][0] != prev else tadj[cur][1]
                prev, cur = cur, nxt; ch.append(cur)
            done.add((ch[-1], ch[-2])); done.add((ch[0], ch[1]))
            out.append(ch)
    return out


# ---------------------------------------------------------------- sections.ipynb 单元 21（原文，只去掉文件读写）
def graph_to_tree(grafo):
    import networkx as nx
    import Arbol as modelo
    from splines import binarizar, limpiarRadiosSplines
    grafo = grafo.to_undirected()
    nc = 0
    if len(nx.cycle_basis(grafo)) > 0:
        nc = 1
    nb = 0
    for nodo in grafo.nodes:
        if len(grafo.edges(nodo)) > 3:
            binarizar(grafo)
            break
    if not (nb == 0 and nc == 0):
        raise ValueError(f"官方检查未过：nb={nb} nc={nc}")
    aRecorrer = []
    numeroNodoInicial = 1
    distancias = nx.floyd_warshall(grafo)
    parMaximo = (-1, -1)
    maxima = -1
    for nodoInicial in distancias.keys():
        for nodoFinal in distancias[nodoInicial]:
            if distancias[nodoInicial][nodoFinal] > maxima:
                maxima = distancias[nodoInicial][nodoFinal]
                parMaximo = (nodoInicial, nodoFinal)
    for nodo in grafo.nodes:
        if distancias[parMaximo[0]][nodo] == int(maxima / 2):
            numeroNodoInicial = nodo
            if len(grafo.edges(numeroNodoInicial)) > 2:
                numeroNodoInicial = list(grafo.edges(numeroNodoInicial))[0][1]
            break
    rad = list(grafo.nodes[numeroNodoInicial]['radio'])
    rad = limpiarRadiosSplines(rad)
    nodoRaiz = modelo.Node(numeroNodoInicial, radius=rad)
    for vecino in grafo.neighbors(numeroNodoInicial):
        if vecino != numeroNodoInicial:
            aRecorrer.append((vecino, numeroNodoInicial, nodoRaiz))
    while len(aRecorrer) != 0:
        nodoAAgregar, numeroNodoPadre, nodoPadre = aRecorrer.pop(0)
        radius = list(grafo.nodes[nodoAAgregar]['radio'])
        radius = limpiarRadiosSplines(radius)
        nodoActual = modelo.Node(nodoAAgregar, radius=radius)
        nodoPadre.agregarHijo(nodoActual)
        for vecino in grafo.neighbors(nodoAAgregar):
            if vecino != numeroNodoPadre:
                aRecorrer.append((vecino, nodoAAgregar, nodoActual))
    return nodoRaiz


def preorder(node, k=39):
    """先序、缺子节点写 k 个 0（同 tree_functions.serialize_pre_order_k；Arbol.Node 的 radius = [x, y, z, 36 个截面参数]）。"""
    if node is None:
        return [[0.0] * k]
    return [list(map(float, node.radius))] + preorder(node.left, k) + preorder(node.right, k)


# ---------------------------------------------------------------- datasets.ipynb 单元 6 / 7（原文）
def rotate_3d(points, angle_degrees, axis):
    angle = np.radians(angle_degrees)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = np.cos(angle); s = np.sin(angle); t = 1 - c
    R = np.array([[t*x*x + c, t*x*y - s*z, t*x*z + s*y], [t*x*y + s*z, t*y*y + c, t*y*z - s*x], [t*x*z - s*y, t*y*z + s*x, t*z*z + c]])
    return np.dot(points, R.T)


def sample_spline(coeffs, n_samples):
    from scipy.interpolate import splev
    coeffs = list(coeffs)
    t = np.array(coeffs[24:])
    c = [np.array(coeffs[i*8:(i*8)+8]) for i in range(3)]
    u = np.linspace(0, 1, n_samples)
    x, y, z = splev(u, (t, c, 3))
    return np.column_stack((x, y, z))


def limpiar_ds(radius):                                   # datasets.ipynb 单元 7 的 limpiarRadiosSplines（tck → 36）
    cleaned = []
    for arr in radius[1]:
        arr = np.asarray(arr, dtype=np.float32)
        if len(arr) < 8:
            arr = np.pad(arr, (0, 8 - len(arr)), mode='edge')
        cleaned.extend(arr[:8])
    arr = np.asarray(radius[0], dtype=np.float32)
    if len(arr) < 12:
        arr = np.pad(arr, (0, 12 - len(arr)), mode='edge')
    cleaned.extend(arr[:12])
    return cleaned


def all_elements_equal(l):
    return all(np.allclose(x, l[0], atol=1e-4) for x in l)


def splines_dataset_one(data, n_rot, n_spline_samples=50, stats=None):
    """datasets.ipynb 单元 7 splines_dataset 对一棵先序树（rotation 两行恢复，见文件头第 9 条）→ [r = 0..n_rot−1 的数组]。"""
    from scipy.interpolate import splprep
    data = data.reshape((-1, 39))
    root = data[0, :3]
    not_zero_mask = np.mean(data, axis=1) != 0
    outs = []
    for r in range(n_rot):
        angle = random.randint(10, 350) if r != 0 else 0
        axis = np.random.rand(3)
        spline_points = np.zeros((len(data) * n_spline_samples, 3))
        j = 0
        for i, datum in enumerate(data):
            if np.any(datum):
                if all_elements_equal(datum[3:11]):
                    points = np.hstack((np.full(50, datum[0]).reshape(-1, 1), np.full(50, datum[1]).reshape(-1, 1), np.full(50, datum[2]).reshape(-1, 1))) - root
                else:
                    points = sample_spline(datum[3:], n_samples=n_spline_samples) - root
                spline_points[j * n_spline_samples: (j + 1) * n_spline_samples] = points
            else:
                spline_points[j * n_spline_samples: (j + 1) * n_spline_samples] = np.zeros((n_spline_samples, 3))
            j += 1
        data_xyz = data[:, :3].copy()
        data_xyz[not_zero_mask, :] = data_xyz[not_zero_mask, :] - root
        data_xyz = rotate_3d(data_xyz, angle, axis)
        spline_points = rotate_3d(spline_points, angle, axis)
        all_data = np.vstack((data_xyz, spline_points))
        abs_max = abs(all_data).max()
        if stats is not None:
            stats.setdefault("abs_max", []).append(float(abs_max))
        all_data = all_data / abs_max
        data_xyz = all_data[:len(data_xyz), :]
        spline_points = all_data[len(data_xyz):, :]
        data_splines = []
        tck = None
        for i in range(0, len(data) * n_spline_samples, n_spline_samples):
            if np.any(spline_points[i: i + n_spline_samples]):
                xs = spline_points[i: i + n_spline_samples, 0].flatten()
                ys = spline_points[i: i + n_spline_samples, 1].flatten()
                zs = spline_points[i: i + n_spline_samples, 2].flatten()
                if all_elements_equal(xs):
                    new_row = list(xs[:8]) + list(ys[:8]) + list(zs[:8]) + [1.] * 12      # 官方此处误用残留的 tck（见文件头）
                    if stats is not None:
                        stats["degenerate_rows"] += 1
                else:
                    try:
                        tck, _ = splprep([xs, ys, zs], s=0.0000001, per=True, nest=12, k=3)
                    except Exception:                                                   # 官方 except 里什么都不做、沿用残留 tck
                        if stats is not None:
                            stats["splprep_fail"] += 1
                        if tck is None:
                            raise
                    new_row = limpiar_ds(tck)
                data_splines.append(new_row)
            else:
                data_splines.append(np.zeros(36))
        new_data = np.hstack((data_xyz, np.array(data_splines)))
        new_data[~not_zero_mask] = 0.0                          # 零行保持全零（旋转 / 缩放不改变零向量，这里只是显式保证）
        outs.append(new_data)
    return outs


# ---------------------------------------------------------------- 逐例
def write_centerline_vtp(path, cells):
    import vtk
    pts = vtk.vtkPoints(); ca = vtk.vtkCellArray()
    for cell in cells:
        pl = vtk.vtkPolyLine()
        for p in cell:
            pl.GetPointIds().InsertNextId(pts.InsertNextPoint(*map(float, p)))
        ca.InsertNextCell(pl)
    pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetLines(ca)
    w = vtk.vtkXMLPolyDataWriter(); w.SetFileName(str(path)); w.SetInputData(pd); w.Write()


def write_obj(path, cells):
    with open(path, "w") as fh:
        for cell in cells:
            for p in cell:
                fh.write(f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
        o = 1
        for cell in cells:
            fh.write("l " + " ".join(str(o + i) for i in range(len(cell))) + "\n"); o += len(cell)


def one(job):
    an, uid = job
    import pyvista as pv
    from scipy import ndimage as ndi
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
    from skimage.measure import marching_cubes
    from ResamplingRDP import rdp
    import splines as SPL
    from parseObj import calcularMatrizSplines
    rows = []
    d = np.load(BANK / f"{uid}.npz")
    M = load_mask(d); sp = d["spacing"].astype(np.float64)
    C = d["C"].astype(np.float64); E = d["E_all"].astype(np.int64)
    E = E[E[:, 0] != E[:, 1]]; E = np.unique(np.sort(E, 1), axis=0)
    n = len(C)
    w = np.linalg.norm(C[E[:, 0]] - C[E[:, 1]], axis=1) + 1e-9
    T = minimum_spanning_tree(coo_matrix((w, (E[:, 0], E[:, 1])), shape=(n, n))).tocoo()
    TE = np.stack([T.row, T.col], 1)
    removed = int(len(E) - len(TE))
    ncomp, comp = connected_components(coo_matrix((np.ones(len(TE)), (TE[:, 0], TE[:, 1])), shape=(n, n)), directed=False)
    lab, nlab = ndi.label(M, structure=np.ones((3, 3, 3)))
    vox = np.clip(np.rint(C / sp).astype(np.int64), 0, np.array(M.shape) - 1)
    alab = lab[tuple(vox.T)]
    tadj = [[] for _ in range(n)]
    for a, b in TE:
        tadj[a].append(int(b)); tadj[b].append(int(a))
    deg = np.array([len(x) for x in tadj])
    safe = uid.replace(" ", "_").replace("/", "~")
    for c in range(ncomp):
        idx = np.flatnonzero(comp == c)
        rec = dict(anatomy=an, uid=uid, comp=int(c), n_anchor=int(len(idx)), removed_edges_case=removed, n_comp_case=int(ncomp))
        if len(idx) < 2:
            rec.update(status="skip_single_anchor"); rows.append(rec); continue
        t0 = time.monotonic()
        stem = f"{safe}__c{c}"
        try:
            L = alab[idx]; L = L[L > 0]
            if len(L) == 0:
                raise ValueError("锚点不落在任何掩膜分量内")
            mlab = int(np.bincount(L).argmax())
            sub = np.pad(lab == mlab, 1)
            verts, faces, _, _ = marching_cubes(sub.astype(np.uint8), 0.5, spacing=tuple(sp), method="lorensen")
            verts = verts - sp                                    # 去掉 pad 的一格
            lo, hi = verts.min(0), verts.max(0); ctr = (lo + hi) / 2; sc = float(((hi - lo) / 2).max()) or 1.0
            Vn = (verts - ctr) / sc; Cn = (C - ctr) / sc
            cells = []
            for ch in chains_of(tadj, deg):
                if comp[ch[0]] != c:
                    continue
                pts = [list(p) for p in Cn[ch]]
                cells.append(rdp(pts, EPS))
            # 预计 slot（RDP 点去重 + 二叉化），超上限的不做后续重活
            P = {tuple(np.round(p, 12)) for cell in cells for p in cell}
            dg = {}
            for cell in cells:
                for a_, b_ in zip(cell[:-1], cell[1:]):
                    ka, kb = tuple(np.round(a_, 12)), tuple(np.round(b_, 12))
                    dg.setdefault(ka, set()).add(kb); dg.setdefault(kb, set()).add(ka)
            nn_ = len(P) + sum(len(v) - 2 for v in dg.values() if len(v) > 3)
            rec.update(n_rdp=len(P), n_node_est=int(nn_), slots_est=int(2 * nn_ + 1), mesh_label=mlab, scale_norm_mm=sc)
            if 2 * nn_ + 1 > MAX_SLOTS:
                rec.update(status="excluded_too_long"); rows.append(rec); continue
            wd = Path(tempfile.mkdtemp(prefix="vg_", dir=str(OUT / "tmp")))
            (wd / "cl").mkdir(); (wd / "mesh").mkdir(); (wd / "coeficientes").mkdir(); (wd / "knots").mkdir()
            m = pv.PolyData(Vn, np.hstack([np.full((len(faces), 1), 3), faces]).ravel())
            m.save(str(wd / "mesh" / f"{stem}.vtp"))
            write_centerline_vtp(wd / "cl" / f"{stem}-network.vtp", cells)
            import io, contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                SPL.calculate_splines(f"{stem}.vtp", str(wd / "coeficientes") + "/", str(wd / "cl") + "/", str(wd / "mesh") + "/")
            if "EXCEPT" in buf.getvalue():
                rec["calc_splines_except"] = True
            import pickle
            nco = len(pickle.load(open(wd / "coeficientes" / f"{stem}.pkl", "rb")))
            npt = sum(len(x) for x in cells)
            if nco != npt:
                raise ValueError(f"截面数 {nco} ≠ 中心线点数 {npt}（官方 calculate_splines 跳过了切不到 / 拟合失败的点）")
            write_obj(wd / f"{stem}.obj", cells)
            grafo = calcularMatrizSplines(open(wd / f"{stem}.obj"), str(wd / "coeficientes" / f"{stem}.pkl"))
            tree = graph_to_tree(grafo)
            arr = np.array(preorder(tree), np.float64)
            slots = len(arr); nnode = int((np.abs(arr).sum(1) > 0).sum())
            rec.update(slots=slots, n_node=nnode)
            assert slots == 2 * nnode + 1
            if slots > MAX_SLOTS:
                rec.update(status="excluded_too_long"); rows.append(rec); shutil.rmtree(wd); continue
            seed = zlib.crc32(stem.encode()) & 0x7FFFFFFF
            random.seed(seed); np.random.seed(seed)
            st = dict(degenerate_rows=0, splprep_fail=0)
            outs = splines_dataset_one(arr, N_ROT, stats=st)
            od = OUT / "npy" / an; od.mkdir(parents=True, exist_ok=True)
            arrays = []
            for r, o in enumerate(outs):
                assert o.shape == (slots, 39) and np.isfinite(o).all()
                path = od / (f"{stem}.npy" if r == 0 else f"rot{r}-{stem}.npy")
                np.save(path, o.astype(np.float64))
                arrays.append(str(path.relative_to(ROOT)))
            rec["arrays"] = arrays
            st["mm_per_unit"] = [sc * x for x in st["abs_max"]]          # 生成样本（归一化单位）→ mm 的换算，供以后定物理尺度
            rec.update(status="ok", seed=seed, **st, sec=round(time.monotonic() - t0, 2))
            shutil.rmtree(wd)
        except Exception as e:                                                  # noqa: BLE001
            rec.update(status="fail", err=repr(e)[:300], tb=traceback.format_exc()[-600:])
        rows.append(rec)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anat", nargs="+", default=["aorta", "coronary"])
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sp = json.loads((ROOT / "outputs/repr/g1/split.json").read_text())
    jobs = [(an, u) for an in a.anat for u in sp["train"][an]]
    if a.limit:
        jobs = jobs[:a.limit]
    (OUT / "tmp").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic(); rows = []
    with Pool(a.procs) as pool, open(OUT / f"samples{a.tag}.jsonl", "w") as fh:
        for rr in pool.imap_unordered(one, jobs, chunksize=1):
            for r in rr:
                fh.write(json.dumps(r) + "\n")
            fh.flush(); rows += rr
    from collections import Counter
    for an in a.anat:
        R = [r for r in rows if r["anatomy"] == an]
        paths = sorted(path for row in R if row["status"] == "ok" for path in row["arrays"])
        if len(paths) != len(set(paths)):
            raise ValueError(f"Duplicate array paths for {an}")
        (OUT / f"train_{an}{a.tag}.txt").write_text("".join(path + "\n" for path in paths))
        print(an, "例", len({r['uid'] for r in R}), "分量", len(R), Counter(r["status"] for r in R), flush=True)
    print(f"{time.monotonic() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
