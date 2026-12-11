#!/usr/bin/env python3
"""G0（EXPERIMENT_LOG §82.42.1）的统一测量管线与指标；真实样本、生成样本、R1 重建走同一条管线。

子命令
  subsets     写 outputs/repr/g0/subsets.json：每解剖从 Train 取两份互不相交、受检者组不相交的子集（各 n_val(a) 例）
              sel_ref（选 τ 的参照集）与 anchor（B0 = 真实；R1 = 经本方法表示与重建）。
  measure     [baselines 环境] 掩膜 → CMP 测量，逐样本写 meas/<类>/<id>.npz：
                填洞（binary_fill_holes）→ 26 连通分量（β0、最大分量占比）→ kimimaro TEASAR 骨架（参数同 eval_masks.py，
                各向异性 = 体素间距，在掩膜自身网格上跑）→ 只留最大分量上的骨架 → 骨架图（度 ≠ 2 的顶点为结点，链为分支）
                → 去毛刺（一次性删除长度 < max(3·s_d, r_j) 的末端分支，s_d = 平均体素间距，r_j = 连接结点的骨架半径；不迭代）
                → 合并度 2 结点 → 以最粗的末端分支为根做 BFS（代数）→ 逐分支：长度（3 点滑动平均后求和，mm）、平均半径
                （骨架半径去掉两端后的中位数，mm）、迂曲度（长度 / 弦长）；逐分叉：分叉角（两个最粗子分支的方向夹角，方向取
                子分支起点到弧长 min(L/2, 3 r̄) 处）、Murray 残差 Σr_c³ / r_p³；逐树：最大代数、log r̄ 对代数的斜率；
                点云：沿分支按弧长均匀取 2048 点（种子 = 样本 id 的 sha256 前 8 位）；另存 PCA 对齐 + 尺度归一的形状口径点云。
              另记有效性：V2 非空、V4 网格水密且边流形（marching cubes + trimesh）、V5 最大分量占比、V6 CMP 成功且分支数 ≥ 3。
  verify-cache [baselines] 对若干 Val 例，把本管线的 kimimaro 骨架按 eval_masks.kimi_reference 同法体素化，与
              outputs/baselines/refcache 的缓存逐位比较（确认 kimimaro 配置相同）。
  r1recon     [nnunet_v4] 从 R1 编码（run_r1_encode.sh 的符号）重建掩膜：同 recon_from_syms.py（ES.codec_tree → Tree →
              Support.rasterise → KC），只是不打分（不读参照骨架、不写库目录）。
  metrics     P1a / P1b（1-NNA，Chamfer，mm 与形状口径）、P2（形态分 M）、S1 / S2（MMD-match / COV）、S6（逐级有效率）、
              S9（复制率）、S10（多样性）；锚点 B0、R1。--stage tau | val。
  select-tau  只用 Train 参照集（stage tau 的结果）按预先写定的规则选 τ，写 tau_select.json。
  summary     汇总 → summary.json、summary.md。
  figs        [nnunet_v4] 每解剖生成样例与真实样例的掩膜最大强度投影图。
只读 Train / Val，不读 Test。
"""
import argparse, glob, hashlib, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import g0_common as G                                                               # noqa: E402

TEASAR = dict(scale=1.5, const=1.0, pdrf_scale=100000, pdrf_exponent=4)            # = experiments/baselines/eval_masks.py:TEASAR
NPTS = 2048
MEAS = G.OUT / "meas"
REFCACHE = ROOT / "outputs/baselines/refcache"
K7 = ("L", "rbar", "DM", "theta", "depth", "slope", "murray")                         # P2 的 7 个量
K7_ZH = dict(L="分支长", rbar="平均半径", DM="迂曲度", theta="分叉角", depth="最大代数", slope="log r̄ 对代数的斜率", murray="Murray 残差")


# =================================================================================================
# 测量（CMP）
# =================================================================================================
def kimi(mask, sp):
    import kimimaro
    sk = kimimaro.skeletonize(mask.astype(np.uint8), teasar_params=TEASAR, anisotropy=tuple(float(x) for x in sp), dust_threshold=0,
                              fix_branching=True, fix_borders=True, progress=False, parallel=1)
    if not sk:
        return np.zeros((0, 3)), np.zeros((0, 2), np.int64), np.zeros(0)
    s = list(sk.values())[0]
    return np.asarray(s.vertices, np.float64), np.asarray(s.edges, np.int64), np.asarray(s.radius, np.float64)


def voxelise(V, E, sp, mk):
    """eval_masks.kimi_reference 的体素化：边两端之间按体素直线补全（26 连通），与掩膜求交。"""
    sk = np.zeros(mk.shape, bool); v = np.round(V / np.asarray(sp)).astype(np.int64)
    for a, b in E:
        p, q = v[a], v[b]; n = int(np.abs(q - p).max()) + 1
        for t in np.linspace(0.0, 1.0, n):
            x = np.round(p + t * (q - p)).astype(np.int64)
            if np.all(x >= 0) and np.all(x < mk.shape):
                sk[tuple(x)] = True
    return sk & mk


def smooth(P):
    if len(P) < 3:
        return P.copy()
    Q = P.copy(); Q[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3.0
    return Q


def arclen(P):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) if len(P) else np.zeros(0)


def branches_of(V, E):
    """度 ≠ 2 的顶点为结点，结点之间的度 2 链为分支（顶点下标列表）。纯环取下标最小的顶点为结点。"""
    n = len(V); adj = [set() for _ in range(n)]
    for a, b in E:
        if a != b:
            adj[a].add(int(b)); adj[b].add(int(a))
    adj = [sorted(x) for x in adj]; deg = np.array([len(x) for x in adj])
    nodes = set(np.flatnonzero(deg != 2).tolist())
    if not nodes and n:
        nodes = {0}
    seen, out = set(), []
    for u in sorted(nodes):
        for w in adj[u]:
            if (u, w) in seen:
                continue
            path = [u, w]; seen.add((u, w)); seen.add((w, u)); prev, cur = u, w
            while cur not in nodes:
                nxt = [x for x in adj[cur] if x != prev]
                if not nxt:
                    break
                nx = nxt[0]; seen.add((cur, nx)); seen.add((nx, cur)); path.append(nx); prev, cur = cur, nx
            out.append(path)
    return out


def end_degree(brs):
    cnt = defaultdict(int)
    for p in brs:
        cnt[p[0]] += 1; cnt[p[-1]] += 1
    return cnt


def merge_deg2(brs):
    """度 2 结点（恰两条分支在此相接）两侧的分支合并，直到没有（纯环保留）。"""
    brs = [list(p) for p in brs]
    while True:
        cnt = end_degree(brs); hit = None
        for v, c in cnt.items():
            if c == 2:
                ix = [i for i, p in enumerate(brs) if p[0] == v or p[-1] == v]
                if len(ix) == 2:
                    hit = (v, ix); break
        if hit is None:
            return brs
        v, (i, j) = hit
        a = brs[i] if brs[i][-1] == v else brs[i][::-1]
        b = brs[j] if brs[j][0] == v else brs[j][::-1]
        new = a + b[1:]
        brs = [p for k, p in enumerate(brs) if k not in (i, j)] + [new]


def skeleton_tree(V, E, rad, sp):
    """骨架图 → 去毛刺 → 合并度 2 → 根 + BFS → 逐分支 / 分叉 / 树的形态量与点云用折线。"""
    sd = float(np.mean(sp))
    brs = branches_of(V, E)
    if not brs:
        return None
    rb = lambda p: float(np.median(rad[p[1:-1]])) if len(p) >= 3 else float(np.median(rad[p]))
    Ls = [arclen(smooth(V[p]))[-1] for p in brs]
    cnt = end_degree(brs)
    term = [i for i, p in enumerate(brs) if (cnt[p[0]] == 1) != (cnt[p[-1]] == 1)]
    drop = set()
    for i in term:
        p = brs[i]; j = p[-1] if cnt[p[0]] == 1 else p[0]
        if cnt[j] >= 3 and Ls[i] < max(3.0 * sd, float(rad[j])):
            drop.add(i)
    n_burr = len(drop)
    if len(drop) < len(brs):
        brs = [p for i, p in enumerate(brs) if i not in drop]
    else:
        n_burr = 0
    brs = merge_deg2(brs)
    cnt = end_degree(brs)
    rbar = np.array([rb(p) for p in brs])
    term = [i for i, p in enumerate(brs) if cnt[p[0]] == 1 or cnt[p[-1]] == 1]
    ri = max(term, key=lambda i: rbar[i]) if term else int(np.argmax(rbar))
    p = brs[ri]; root_end = p[0] if cnt[p[0]] == 1 else (p[-1] if cnt[p[-1]] == 1 else p[0])
    at = defaultdict(list)
    for i, q in enumerate(brs):
        at[q[0]].append(i); at[q[-1]].append(i)
    orient = {ri: (p if p[0] == root_end else p[::-1])}; gen = {ri: 0}; kids = defaultdict(list); order = [ri]; qi = 0; n_loop = 0
    while qi < len(order):
        b = order[qi]; qi += 1; tail = orient[b][-1]
        for c in at[tail]:
            if c == b:
                continue
            if c in gen:
                n_loop += 1; continue
            q = brs[c]; orient[c] = q if q[0] == tail else q[::-1]; gen[c] = gen[b] + 1; kids[b].append(c); order.append(c)
    n_loop //= 2
    unreached = len(brs) - len(order)
    br = []
    for b in order:
        P = smooth(V[orient[b]]); s = arclen(P); L = float(s[-1]); ch = float(np.linalg.norm(P[-1] - P[0]))
        br.append(dict(b=b, P=P, s=s, L=L, rbar=float(rbar[b]), DM=(L / ch) if ch > 1e-6 else np.nan, gen=gen[b]))
    idx = {d["b"]: k for k, d in enumerate(br)}
    theta, murray = [], []
    for b in order:
        cs = kids[b]
        if len(cs) >= 2:
            rc = np.array([rbar[c] for c in cs])
            murray.append(float((rc ** 3).sum() / max(rbar[b], 1e-9) ** 3))
            two = [cs[i] for i in np.argsort(-rc)[:2]]; dirs = []
            for c in two:
                d = br[idx[c]]; sstar = min(0.5 * d["L"], 3.0 * d["rbar"])
                k = int(np.searchsorted(d["s"], sstar)); k = min(max(k, 1), len(d["P"]) - 1)
                v = d["P"][k] - d["P"][0]; nv = np.linalg.norm(v); dirs.append(v / nv if nv > 1e-9 else None)
            if dirs[0] is not None and dirs[1] is not None:
                theta.append(float(np.degrees(np.arccos(np.clip(dirs[0] @ dirs[1], -1.0, 1.0)))))
    g = np.array([d["gen"] for d in br], float); lr = np.log(np.maximum([d["rbar"] for d in br], 1e-6))
    slope = float(np.polyfit(g, lr, 1)[0]) if len(br) >= 3 and len(np.unique(g)) >= 2 else np.nan
    # 有根无序树的规范哈希（同构判定）
    hsh = {}
    for b in reversed(order):
        hsh[b] = hashlib.sha1(("(" + "".join(sorted(hsh[c] for c in kids[b])) + ")").encode()).hexdigest()
    return dict(br=br, theta=np.array(theta), murray=np.array(murray), slope=slope, depth=int(max(gen.values())),
                n_branch=len(br), n_burr=n_burr, n_loop=n_loop, unreached=unreached, topo=hsh[ri],
                total_len=float(sum(d["L"] for d in br)))


def sample_cloud(br, sid, n=NPTS):
    segs = [(d["P"][:-1], d["P"][1:]) for d in br if len(d["P"]) >= 2]
    A = np.concatenate([a for a, _ in segs]); B = np.concatenate([b for _, b in segs])
    w = np.linalg.norm(B - A, axis=1); keep = w > 0; A, B, w = A[keep], B[keep], w[keep]
    if not len(w):
        return None
    cw = np.cumsum(w); rng = np.random.default_rng(G.sid_seed(sid)); u = rng.random(n) * cw[-1]
    k = np.minimum(np.searchsorted(cw, u, side="right"), len(w) - 1); f = (u - (cw[k] - w[k])) / w[k]
    return (A[k] + f[:, None] * (B[k] - A[k])).astype(np.float32)


def shape_norm(X):
    """形状口径：去质心 → PCA 主轴对齐（方差降序；前两轴按三阶矩取正，第三轴 = 叉积，保持右手）→ 除以 RMS 半径。"""
    X = X.astype(np.float64) - X.mean(0); w, U = np.linalg.eigh(np.cov(X.T)); U = U[:, np.argsort(-w)]
    for i in range(2):
        if np.mean((X @ U[:, i]) ** 3) < 0:
            U[:, i] = -U[:, i]
    U[:, 2] = np.cross(U[:, 0], U[:, 1]); Y = X @ U
    return (Y / max(np.sqrt((Y ** 2).sum(1).mean()), 1e-9)).astype(np.float32)


def betti1(F, b0):
    """填洞后的掩膜：β2 = 0（背景 6 连通、不触边界的空腔已被 binary_fill_holes 填掉），β1 = β0 − χ；χ 同 eval_masks.betti
    （skimage euler_number，connectivity = 3）。只在包围盒外扩 1 体素内算。"""
    from skimage.measure import euler_number
    idx = np.argwhere(F); lo = idx.min(0); hi = idx.max(0) + 1
    return int(b0 - euler_number(np.pad(F[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1), connectivity=3))


def watertight(mask):
    import trimesh
    from skimage.measure import marching_cubes
    idx = np.argwhere(mask); lo = idx.min(0); hi = idx.max(0) + 1
    m = np.pad(mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1).astype(np.float32)
    v, f, _, _ = marching_cubes(m, 0.5)
    t = trimesh.Trimesh(vertices=v, faces=f, process=False)
    return bool(t.is_watertight and t.is_winding_consistent)


VOX_GUARD = 2.0                                                              # CMP 计算保护：掩膜体素数 > 2 × 该解剖 Train 最大前景体素数
GRID_FACTOR = 2.0                                                            # 与 gen_g0.GRID_FACTOR 同：网格 > 2 × Train 最大裁剪框体素数判 V3 无效
_CROP = {}


def crop_max(an):
    if not _CROP:
        f = G.OUT / "train_crop.json"
        _CROP.update({a: v["max"] for a, v in json.loads(f.read_text())["by_anat"].items()} if f.exists() else {})
    return _CROP.get(an, np.inf)


def vox_limit(an):
    f = G.OUT / "train_vox.json"
    return VOX_GUARD * json.loads(f.read_text())["by_anat"][an]["max"] if f.exists() else np.inf


def anat_of_key(kind, key):
    return key.split("_")[1] if kind.startswith("gen") else G.ANATOMY[G.ds_of(key)]


def measure_mask(P, sp, sid, limit=np.inf):
    """一个掩膜 → 测量记录（dict，可直接 np.savez）。体素数超过 limit（计算保护）判 CMP 失败，不跑骨架。"""
    import cc3d
    from scipy import ndimage as ndi
    t0 = time.monotonic(); sp = np.asarray(sp, np.float64)
    out = dict(sid=sid, spacing=sp, nonempty=bool(P.any()), ok=False, reason="")
    if not P.any():
        out["reason"] = "空掩膜"; return out
    if int(P.sum()) > limit:
        out.update(reason="体素数超过计算保护（2 × Train 最大前景体素数）", n_vox=int(P.sum())); return out
    F = ndi.binary_fill_holes(P)
    lab = cc3d.connected_components(F.astype(np.uint8), connectivity=26); cnts = np.bincount(lab.ravel()); cnts[0] = 0
    big = int(np.argmax(cnts)); out.update(b0=int((cnts > 0).sum()), largest_frac=float(cnts[big] / cnts.sum()), n_vox=int(cnts.sum()))
    out["b1"] = betti1(F, out["b0"])
    idx = np.argwhere(F); out["bbox_ext_mm"] = ((idx.max(0) - idx.min(0) + 1) * sp).astype(np.float64)
    try:
        out["watertight"] = watertight(F)
    except Exception as ex:
        out["watertight"] = False; out["wt_err"] = repr(ex)[:120]
    V, E, rad = kimi(F, sp); out["t_kimi"] = round(time.monotonic() - t0, 2)
    if len(V):
        vi = np.clip(np.round(V / sp).astype(np.int64), 0, np.array(F.shape) - 1)
        keep = lab[vi[:, 0], vi[:, 1], vi[:, 2]] == big
        new = np.full(len(V), -1, np.int64); new[keep] = np.arange(int(keep.sum()))
        E = E[keep[E[:, 0]] & keep[E[:, 1]]]; V, rad = V[keep], rad[keep]; E = new[E]
    out["n_vert"] = int(len(V))
    if len(V) < 2 or len(E) < 1:
        out["reason"] = "骨架少于 2 个顶点"; return out
    T = skeleton_tree(V, E, rad, sp)
    if T is None:
        out["reason"] = "骨架图无分支"; return out
    pc = sample_cloud(T["br"], sid)
    if pc is None:
        out["reason"] = "骨架总长为 0"; return out
    br = T["br"]
    out.update(ok=True, pc=pc, pcn=shape_norm(pc), L=np.array([d["L"] for d in br]), rbar=np.array([d["rbar"] for d in br]),
               DM=np.array([d["DM"] for d in br]), gen=np.array([d["gen"] for d in br]), theta=T["theta"], murray=T["murray"],
               slope=T["slope"], depth=T["depth"], n_branch=T["n_branch"], n_burr=T["n_burr"], n_loop=T["n_loop"],
               unreached=T["unreached"], topo=T["topo"], total_len=T["total_len"])
    out["sec"] = round(time.monotonic() - t0, 2)
    return out


def meas_path(kind, key):
    return MEAS / kind / f"{key}.npz"


def _measure_job(job):
    kind, key, src = job
    f = meas_path(kind, key)
    if f.exists():
        return key, "已有"
    try:
        if src.startswith("bank:"):
            P, sp = G.bank_mask(src[5:])
        elif src.startswith("r1:"):
            u = src[3:]; P, z = G.read_mask(G.OUT / "r1" / "masks" / f"{u}.npz"); sp = np.load(G.BANK / f"{u}.npz")["spacing"].astype(np.float64)
        else:
            P, z = G.read_mask(src); sp = z["spacing"].astype(np.float64)
        rec = measure_mask(P, sp, key if kind != "r1" else f"r1__{key}", limit=vox_limit(anat_of_key(kind, key)))
    except Exception as ex:
        import traceback
        rec = dict(sid=key, ok=False, nonempty=False, reason="异常 " + repr(ex)[:200], tb=traceback.format_exc()[-600:])
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: (np.asarray(v) if not isinstance(v, str) else np.array(v)) for k, v in rec.items()}); tmp.replace(f)
    return key, rec.get("reason") or "ok"


def gen_jobs(gen_dir, variant):
    """生成样本：只测通过 V1–V3–V2 的；其余按意向生成记无效，不跑骨架。variant：pv1 / zero。"""
    lim = train_max_ext(); jobs, skipped = [], []
    for sid, r in gen_records(gen_dir).items():
        if isinstance(r.get("mask_ext_mm_by"), dict):                      # 10-21：与 g1_eval.Ctx.add 一致，换成本变体自己的掩膜包围盒（否则 V3 判定两边不一致）
            r = dict(r); r["mask_ext_mm"] = r["mask_ext_mm_by"].get(variant)
        mp = Path(gen_dir) / variant / "masks" / f"{sid}.npz"
        if validity_pre(r, lim, variant)["V2"] and mp.exists():
            jobs.append(("gen/" + variant, sid, str(mp)))
        else:
            skipped.append(sid)
    return jobs, skipped


def _bbox_ext(u):
    P, sp = G.bank_mask(u); idx = np.argwhere(P)
    return u, ((idx.max(0) - idx.min(0) + 1) * sp).tolist()


def train_max_ext(workers=12):
    """每解剖 Train 掩膜（库中预处理后）包围盒（mm）逐轴最大值（V3 用），缓存到 train_ext.json。"""
    f = G.OUT / "train_ext.json"
    if f.exists():
        return json.loads(f.read_text())
    from multiprocessing import Pool
    tr = G.by_anat("Train"); ext = {}
    with Pool(workers) as pool:
        for u, e in pool.imap_unordered(_bbox_ext, [u for a in G.AN_ORDER for u in tr[a]], chunksize=8):
            ext[u] = e
    out = {a: np.max([ext[u] for u in tr[a]], 0).tolist() for a in G.AN_ORDER}
    f.write_text(json.dumps(dict(rule="Train 全部病例（库中预处理后掩膜）包围盒逐轴（z, y, x）mm 的最大值", by_anat=out), indent=1))
    return json.loads(f.read_text())


def validity_pre(r, lim, variant="pv1"):
    """V1（几何有限、拓扑闭合、有锚点）→ V3（几何层：管腔包围盒（锚点 ± r）与掩膜包围盒逐轴 ≤ 1.5 × Train 最大值，
    且未触发网格计算保护）→ V2（该口径的掩膜非空）。V3 在光栅化之前按几何判（失控几何不光栅化，gen_g0 记 skip_recon），
    故逐级累积顺序为 V1 → V3 → V2 → V4 → V5 → V6；全部通过的比例与顺序无关。网格 = 样本自身支撑包围盒外扩 8 体素，
    掩膜不会触网格边界；真实掩膜常止于视野边界，故不以「触边界」判无效。"""
    lim = lim.get("by_anat", lim)
    v1 = "error" not in r and bool(r.get("finite")) and r.get("n_anchor", 0) > 0
    lm = np.asarray(lim[r["an"]]) * 1.5 if r.get("an") in lim else None
    ok_ext = lambda e: e is None or bool(np.all(np.asarray(e) <= lm))
    grid_ok = r.get("grid_shape") is None or float(np.prod(r["grid_shape"])) <= GRID_FACTOR * crop_max(r["an"])   # 计算保护，对全部样本一致
    v3 = v1 and lm is not None and "skip_recon" not in r and r.get("tube_ext_mm") is not None and ok_ext(r.get("tube_ext_mm")) \
        and ok_ext(r.get("mask_ext_mm")) and grid_ok
    v2 = v3 and (r.get("mask_vox") or {}).get(variant, 0) > 0
    return dict(V1=v1, V2=v2, V3=v3)


def cmd_measure(a):
    global MEAS
    from multiprocessing import Pool
    if getattr(a, "meas_dir", None):                                        # 可选（G1，§82.42.30）：测量写到别的根目录；缺省行为不变
        MEAS = Path(a.meas_dir)
    jobs = []
    for spec in a.what:
        kind, _, arg = spec.partition(":")
        if kind == "train":                                                 # 全部 Train（S9 的训练集一侧、IQR、V3 上限）
            jobs += [("real", u, "bank:" + u) for an in G.AN_ORDER for u in G.by_anat("Train")[an]]
        elif kind == "val":
            jobs += [("real", u, "bank:" + u) for an in G.AN_ORDER for u in G.by_anat("Val")[an]]
        elif kind == "subsets":
            s = G.load_subsets(); jobs += [("real", u, "bank:" + u) for k in ("sel_ref", "anchor") for an in G.AN_ORDER for u in s[k][an]]
        elif kind == "r1":                                                  # R1 块与阶梯用到的重建（已重建的）
            bl = load_blocks(); us = [r["uid"] for an in G.AN_ORDER for r in bl["r1"][an]]
            jobs += [("r1", u, "r1:" + u) for u in us if (G.OUT / "r1" / "masks" / f"{u}.npz").exists()]
        elif kind == "blocks":                                              # blocks.json 引用的全部真实掩膜（B0、B0′、R1 块参照）
            bl = load_blocks()
            us = [u for k in ("b0_tau", "b0_val") for an in G.AN_ORDER for u in bl[k][an]] + \
                 [x for an in G.AN_ORDER for r in bl["r1"][an] for x in (r["uid"], r["ref"])]
            jobs += [("real", u, "bank:" + u) for u in us]
        elif kind.startswith("gen"):                                        # gen:<目录>:<pv1|zero>
            d, _, var = arg.rpartition(":"); j, sk = gen_jobs(d, var); jobs += j
            print(f"{d} {var}：测 {len(j)}，V1–V3 未过（不测） {len(sk)}", flush=True)
    seen = set(); jobs = [j for j in jobs if not ((j[0], j[1]) in seen or seen.add((j[0], j[1])))]
    todo = [j for j in jobs if not meas_path(j[0], j[1]).exists()]
    if a.reverse:                                                            # 与另一个正序的测量进程从两端相向处理同一队列
        todo = todo[::-1]
    print(f"测量 {len(jobs)} 个，待算 {len(todo)}，进程 {a.workers}", flush=True)
    t0 = time.monotonic(); n = 0; bad = 0
    with Pool(a.workers, maxtasksperchild=50) as pool:
        for key, msg in pool.imap_unordered(_measure_job, todo, chunksize=1):
            n += 1; bad += msg not in ("ok", "已有")
            if n % 100 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}（{time.monotonic() - t0:.0f}s，未成功 {bad}）", flush=True)


def _betti_job(job):
    kind, key, src = job; f = meas_path(kind, key)
    try:
        z = dict(np.load(f, allow_pickle=False))
        if "b1" in z or not bool(z.get("nonempty", False)):
            return key, "skip"
        from scipy import ndimage as ndi
        import cc3d
        P, sp = G.bank_mask(src[5:]) if src.startswith("bank:") else (G.read_mask(src)[0], None)
        F = ndi.binary_fill_holes(P); b0 = int(cc3d.connected_components(F.astype(np.uint8), connectivity=26).max())
        z["b1"] = np.asarray(betti1(F, b0)); z["b0"] = np.asarray(b0)
        tmp = f.with_suffix(".tmp.npz"); np.savez(tmp, **z); tmp.replace(f)
        return key, "ok"
    except Exception as ex:
        return key, "异常 " + repr(ex)[:120]


def cmd_betti(a):
    """给早于 β1 字段的真实掩膜测量补算 β1（不重跑骨架）：Val 全部与 blocks.json 引用的真实掩膜。"""
    from multiprocessing import Pool
    bl = load_blocks()
    us = [u for an in G.AN_ORDER for u in G.by_anat("Val")[an]] + [u for k in ("b0_tau", "b0_val") for an in G.AN_ORDER for u in bl[k][an]] + \
         [x for an in G.AN_ORDER for r in bl["r1"][an] for x in (r["uid"], r["ref"])]
    jobs = [("real", u, "bank:" + u) for u in dict.fromkeys(us) if meas_path("real", u).exists()]
    print(f"β1 补算候选 {len(jobs)}", flush=True); n = 0
    with Pool(a.workers) as pool:
        for key, msg in pool.imap_unordered(_betti_job, jobs, chunksize=4):
            n += msg == "ok"
    print(f"补算 {n}", flush=True)


def cmd_verify_cache(a):
    """本管线的 kimimaro 骨架（体素化后）与 refcache（eval_masks.py 写的）逐位比较。"""
    va = G.by_anat("Val"); rng = np.random.default_rng(0); res = []
    for an in G.AN_ORDER:
        for u in rng.choice(va[an], min(a.n, len(va[an])), replace=False):
            P, sp = G.bank_mask(u); V, E, rad = kimi(P, sp); sk = voxelise(V, E, sp, P)
            z = np.load(REFCACHE / f"{u}.kimi.npz"); ref = np.unpackbits(z["bits"])[: P.size].reshape(P.shape).astype(bool)
            res.append(dict(uid=str(u), an=an, equal=bool(np.array_equal(sk, ref)), n_ref=int(ref.sum()), n_mine=int(sk.sum())))
            print(res[-1], flush=True)
    (G.OUT / "verify_refcache.json").write_text(json.dumps(res, indent=1))
    print(f"逐位相同 {sum(r['equal'] for r in res)}/{len(res)}")


# =================================================================================================
# R1 的子集（编码受 GPU 限制后改定义，见 g0_common.R1_RUNS）与重建（nnunet_v4）
# =================================================================================================
def cmd_r1subset(a):
    """每解剖：有定稿方法编码的 Train 病例（三个来源的并集）里取 n_R1 = min(n_val, 可用数) 例（可用数多于 n_val 时按固定种子
    无放回随机取）。n_R1 < n_val 的解剖另按固定种子从 Val 随机取 n_R1 例作 R1 块的参照（1-NNA 要求两侧等量）。
    R1 块的行：B0'（同一批 Train 病例的真实掩膜）、R1（经本方法表示与重建）、G0（前 n_R1 个样本），都对这份参照。"""
    from build_bank import ANATOMY
    rows = G.r1_rows(); va = G.by_anat("Val"); out = dict(rule=cmd_r1subset.__doc__.strip(), runs=[str(r) for r in G.R1_RUNS],
                                                         by_anat={}, ref={}, source={})
    for ai, an in enumerate(G.AN_ORDER):
        av = sorted(u for u in rows if ANATOMY[u.split("__")[0]] == an); n = len(va[an])
        rng = np.random.default_rng([G.SUBSET_SEED, ai, 13])
        pick = sorted(rng.choice(av, n, replace=False).tolist()) if len(av) > n else av
        out["by_anat"][an] = pick; out["source"].update({u: rows[u][0] for u in pick})
        out["ref"][an] = sorted(rng.choice(va[an], len(pick), replace=False).tolist()) if len(pick) < n else va[an]
        print(an, "可用", len(av), "取", len(pick), "n_val", n)
    (G.OUT / "r1_subset.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))



def cmd_r1recon(a):
    """同 experiments/mixed/recon_from_syms.py 的形状层重建（codec_tree → Tree → Support.rasterise → KC），不打分。"""
    import torch
    sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
    import encode_shape as ES
    from evaluate import load_codec
    from geo_bitstream import load_cfg, Prior64
    from shape_readout import Tree
    from tree_reconstruct import keep_components
    FC = json.loads((ROOT / "configs/experiments/final_method.json").read_text())["components"]
    ES.QW = a.workers; torch.set_num_threads(2); dev = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = True
    gen, dec, ck = ES.load_shape(ROOT / FC["shape_readout"]["path"], dev); K = float(ck["K"]); D = ck["latent_dim"]; A = ck["args"]
    codec, stats = load_codec(ROOT / FC["geometry_codec"]["path"], dev)
    GEO = (load_cfg(ROOT / FC["geometry_stream"]["path"], codec), Prior64(codec)); q, fq = 0.1, 0.02
    rows = {u: r for u, (_, r) in G.r1_rows().items()}                  # 三个来源里全部有定稿编码的 Train 病例
    od = G.OUT / "r1"; (od / "masks").mkdir(parents=True, exist_ok=True); logf = od / f"recon_s{a.shard:02d}.jsonl"
    todo = [u for i, u in enumerate(sorted(rows)) if i % a.shards == a.shard]
    done = {u for u in todo if (od / "masks" / f"{u}.npz").exists()}
    with open(logf, "a") as fh:
        for u in todo:
            if u in done:
                continue
            t0 = time.monotonic(); e = rows[u]["shape_codec"]; rec = dict(uid=u)
            try:
                z = np.load(e["res"]["0.1"]["sym_file"]); d = np.load(G.BANK / f"{u}.npz"); sp = d["spacing"].astype(np.float64)
                from common import load_mask
                L = load_mask(d)
                raw, C, R, gb = ES.codec_tree(u, codec, stats, K, A["keep_band"], A["keep_far"], dev, int(e["deg_code"]), GEO, True)
                chk = dict(deg=bool(np.array_equal(np.asarray(raw["deg_b"], np.int64), z["sym_deg"].astype(np.int64))),
                           yq=bool(np.array_equal(raw["geo_sym"]["yq"].astype(np.int64), z["geo_yq"].astype(np.int64))),
                           nb=raw["n_branch"] == e["n_branch"], nj=raw["n_junc"] == e["n_junc"])
                tree = Tree(raw, dev, D); Sup = ES.Support(C, R, L.shape, sp)
                sym = torch.as_tensor(z["sym"].astype(np.float32), device=dev); nb, nk = tree.n_branch, int(e["deg_code"]) + 1; ns = nb * nk * D
                Zs = sym[:ns].reshape(nb, nk, D) * q; Zj = torch.zeros(max(tree.n_junc, 1), D, device=dev)
                if tree.n_junc:
                    Zj[:tree.n_junc] = sym[ns:].reshape(tree.n_junc, D) * q
                sf = torch.as_tensor(z["sym_film"].astype(np.float32), device=dev) * fq
                P = Sup.rasterise(tree, gen, dec, Zs, Zj, dev, chunk=50_000, film=(sf[0], sf[1])); P = keep_components(P) if P.any() else P   # 分块只影响浮点末位
                G.save_mask(od / "masks" / f"{u}.npz", P, spacing=sp)
                inter = int((P & L).sum()); rec.update(check=chk, dice=2 * inter / max(1, int(P.sum() + L.sum())), vox=int(P.sum()))
            except Exception as ex:
                rec["error"] = repr(ex)[:300]
            rec["sec"] = round(time.monotonic() - t0, 1); fh.write(json.dumps(rec) + "\n"); fh.flush()


# =================================================================================================
# 指标
# =================================================================================================
class Store:
    """测量结果的内存索引：(类, id) → 记录。"""

    def __init__(self):
        self.c = {}

    def get(self, kind, key):
        """计算保护对所有条目一致生效：体素数超过 2 × Train 最大前景体素数的，即使早先测过，也按 CMP 失败处理。"""
        k = (kind, key)
        if k not in self.c:
            p = meas_path(kind, key)
            r = dict(np.load(p, allow_pickle=False)) if p.exists() else None
            if r is not None and "n_vox" in r and int(r["n_vox"]) > vox_limit(anat_of_key(kind, key)):
                r["ok"] = np.asarray(False); r["reason"] = np.array("体素数超过计算保护（2 × Train 最大前景体素数）")
            self.c[k] = r
        return self.c[k]


def cd_pair(X, Y, tx=None, ty=None):
    from scipy.spatial import cKDTree
    tx = tx or cKDTree(X); ty = ty or cKDTree(Y)
    return 0.5 * (ty.query(X, k=1)[0].mean() + tx.query(Y, k=1)[0].mean())


_CL = None


def _cd_rows(args):
    """一组行 i 对列 j 的 CD（_CL：云数组列表，在 fork 前设好）；sym 时只算 j > i 的上三角。"""
    from scipy.spatial import cKDTree
    rows, cols, sym = args; X = _CL; out = np.full((len(rows), len(cols)), np.nan); tc = {}
    for a_, i in enumerate(rows):
        ti = cKDTree(X[i])
        for b_, j in enumerate(cols):
            if sym and j <= i:
                continue
            if j not in tc:
                tc[j] = cKDTree(X[j])
            out[a_, b_] = 0.5 * (tc[j].query(X[i], k=1)[0].mean() + ti.query(X[j], k=1)[0].mean())
    return rows, out


def dist_matrix(clouds, rows, cols, workers):
    """clouds：列表；rows、cols：下标列表 → (len(rows), len(cols)) 的 CD 矩阵（并行，按行分块）。
    rows == cols 时只算上三角再镜像（CD 对称），对角为 0。"""
    global _CL
    from multiprocessing import Pool
    sym = list(rows) == list(cols)
    _CL = clouds; D = np.zeros((len(rows), len(cols))); pos = {r: k for k, r in enumerate(rows)}
    order = list(rows)
    if sym:                                                               # 上三角各行工作量不等：交错分块均衡负载
        nb = workers * 8; chunks = [(order[k::nb], cols, True) for k in range(nb) if order[k::nb]]
    else:
        blk = max(1, int(math.ceil(len(rows) / (workers * 4)))); chunks = [(order[i:i + blk], cols, False) for i in range(0, len(order), blk)]
    with Pool(workers) as pool:
        for rr, out in pool.imap_unordered(_cd_rows, chunks):
            for a_, r in enumerate(rr):
                D[pos[r]] = out[a_]
    if sym:
        iu = np.triu_indices(len(rows), 1); D[(iu[1], iu[0])] = D[iu]; np.fill_diagonal(D, 0.0)
    return D


def one_nna(D, lab, valid, rng):
    """1-NNA（留一最近邻；有限距离并列时随机打破）。lab：0 生成 / 1 参照。
    生成侧的无效样本（意向生成）计为分类正确、且不作任何样本的近邻候选；参照侧测量失败的样本（不应出现）不计入、也不作候选。
    → (总准确率, 生成侧, 参照侧)"""
    n = len(lab); D = D.copy(); np.fill_diagonal(D, np.inf); D[:, ~valid] = np.inf
    corr = np.zeros(n, bool); use = valid | (lab == 0)
    for i in range(n):
        if not valid[i]:
            corr[i] = True; continue
        m = D[i].min()
        if not np.isfinite(m):
            corr[i] = True; continue
        cand = np.flatnonzero(D[i] == m); j = cand[rng.integers(len(cand))] if len(cand) > 1 else cand[0]
        corr[i] = lab[j] == lab[i]
    return 100 * corr[use].mean(), 100 * corr[lab == 0].mean(), 100 * corr[use & (lab == 1)].mean()


def one_nna_boot(D, lab, valid, B, seed):
    """排除同源副本的自助法（GENERATION_PLAN_v1 §3.5）：两侧各有放回重抽，同一原始样本的副本互不作为近邻。→ 95% 区间。"""
    rng = np.random.default_rng(seed); g = np.flatnonzero(lab == 0); r = np.flatnonzero((lab == 1) & valid); vals = []
    for _ in range(B):
        I = np.concatenate([rng.choice(g, len(g)), rng.choice(r, len(r))])
        Db = D[np.ix_(I, I)].copy(); Db[I[:, None] == I[None, :]] = np.inf; Db[:, ~valid[I]] = np.inf
        lb = lab[I]; vb = valid[I]; m = Db.min(1); j = Db.argmin(1)
        corr = np.where(~vb | ~np.isfinite(m), True, lb[j] == lb)
        vals.append(100 * corr.mean())
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def mmd_cov(Dgr, gvalid):
    """Dgr：(n_gen, n_ref) 的 CD。S1 MMD-match = 参照 → 最近生成的平均；S2 COV = 被某个生成样本选为最近参照的参照占比。"""
    Dv = Dgr[gvalid]
    if not len(Dv):
        return np.nan, 0.0
    return float(Dv.min(0).mean()), float(len(np.unique(Dv.argmin(1))) / Dgr.shape[1])


def wquant(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w) - 0.5 * w; c /= w.sum()
    return np.interp(q, c, x)


def wvals(recs, key):
    """各树的某个量 + 按树等权的权重（每棵树总权重 1）。"""
    xs, ws = [], []
    for r in recs:
        if r is None or not bool(r["ok"]):
            continue
        v = np.atleast_1d(np.asarray(r[key], np.float64)); v = v[np.isfinite(v)]
        if len(v):
            xs.append(v); ws.append(np.full(len(v), 1.0 / len(v)))
    return (np.concatenate(xs), np.concatenate(ws)) if xs else (np.zeros(0), np.zeros(0))


def morph_M(gen_recs, ref_recs, iqr):
    from scipy.stats import wasserstein_distance
    out = {}
    for k in K7:
        xg, wg = wvals(gen_recs, k); xr, wr = wvals(ref_recs, k)
        out[k] = float(wasserstein_distance(xg, xr, wg, wr) / iqr[k]) if len(xg) and len(xr) else np.nan
    vals = [v for v in out.values() if np.isfinite(v)]
    out["M"] = float(np.mean(vals)) if len(vals) == len(K7) else np.nan
    return out


def train_iqr(store):
    """P2 的 IQR：各解剖全部 Train 的按树等权分位（只由 Train 决定）。"""
    f = G.OUT / "train_iqr.json"
    if f.exists():
        return json.loads(f.read_text())
    tr = G.by_anat("Train"); out = {}
    for a in G.AN_ORDER:
        recs = [store.get("real", u) for u in tr[a]]; out[a] = {}
        for k in K7:
            x, w = wvals(recs, k); q1, q3 = wquant(x, w, 0.25), wquant(x, w, 0.75)
            out[a][k] = float(q3 - q1) if q3 > q1 else float(np.std(x) + 1e-9)
    f.write_text(json.dumps(out, indent=1))
    return out


def ok_cloud(r, key):
    return None if r is None or not bool(r["ok"]) else r[key].astype(np.float64) - (r[key].astype(np.float64).mean(0) if key == "pc" else 0.0)


class Dists:
    """一个解剖内全部条目（(类, id)）两两之间的 CD，mm 与形状两种口径，只算一次；无效条目（测量失败或生成侧未过 V1–V3–V2）
    的行列为 inf。各比较都取它的子块。"""

    def __init__(self, store, items, pre_ok, workers):
        self.items = list(dict.fromkeys(items)); self.ix = {k: i for i, k in enumerate(self.items)}
        recs = [store.get(*k) if (pre_ok is None or pre_ok(*k)) else None for k in self.items]
        self.valid = np.array([r is not None and bool(r["ok"]) for r in recs]); self.D = {}
        idx = np.flatnonzero(self.valid).tolist()
        for mode, key in (("mm", "pc"), ("shape", "pcn")):
            cl = [ok_cloud(r, key) if v else np.zeros((1, 3)) for r, v in zip(recs, self.valid)]
            D = np.full((len(self.items), len(self.items)), np.inf)
            if idx:
                D[np.ix_(idx, idx)] = dist_matrix(cl, idx, idx, workers)
            self.D[mode] = D

    def sub(self, mode, A, B):
        return self.D[mode][np.ix_([self.ix[k] for k in A], [self.ix[k] for k in B])]

    def ok(self, A):
        return self.valid[[self.ix[k] for k in A]]


def compare_sets(store, sets, ref_name, gen_names, an, iqr, dists, B=1000, pre_ok=None):
    """sets：{名: [(类, id)…]}；ref_name 为参照集；gen_names 各与参照比较 → {名: 指标}。距离取自 dists（Dists）。
    pre_ok(类, id)：生成样本是否通过 V1–V3–V2（未通过的一律按意向生成记无效）。"""
    res = {n: {} for n in gen_names}; R = sets[ref_name]
    for mode in ("mm", "shape"):
        for n in gen_names:
            Gs = sets[n]; I = Gs + R; lab = np.r_[np.zeros(len(Gs), int), np.ones(len(R), int)]
            Dsub = dists.sub(mode, I, I); vsub = dists.ok(I)
            acc, ag, ar = one_nna(Dsub, lab, vsub, np.random.default_rng(0))
            ci = one_nna_boot(Dsub, lab, vsub, B, 1) if B else None
            res[n]["P1a" if mode == "mm" else "P1b"] = dict(acc=acc, gen_side=ag, ref_side=ar, ci95=ci, n_gen=len(Gs), n_ref=len(R),
                                                           n_gen_valid=int(dists.ok(Gs).sum()), n_ref_valid=int(dists.ok(R).sum()))
            if mode == "mm":
                Dgr = dists.sub("mm", Gs, R); vg = dists.ok(Gs); mmd, cov = mmd_cov(Dgr, vg)
                gg = dists.sub("mm", Gs, Gs)[np.triu_indices(len(Gs), 1)]; rr = dists.sub("mm", R, R)[np.triu_indices(len(R), 1)]
                gg, rr = gg[np.isfinite(gg)], rr[np.isfinite(rr)]
                res[n].update(S1_mmd=mmd, S2_cov=100 * cov, S10_div_ratio=float(gg.mean() / rr.mean()) if len(gg) and len(rr) else np.nan)
                if B:                                                       # 病例自助区间（两侧各有放回重抽）
                    rngb = np.random.default_rng(2); mm_, cv_ = [], []
                    for _ in range(B):
                        gi = rngb.choice(len(Gs), len(Gs)); ri = rngb.choice(len(R), len(R))
                        m_, c_ = mmd_cov(Dgr[np.ix_(gi, ri)], vg[gi]); mm_.append(m_); cv_.append(100 * c_)
                    res[n]["S1_ci95"] = [float(np.nanpercentile(mm_, 2.5)), float(np.nanpercentile(mm_, 97.5))]
                    res[n]["S2_ci95"] = [float(np.percentile(cv_, 2.5)), float(np.percentile(cv_, 97.5))]
    get = lambda k: store.get(*k) if (pre_ok is None or pre_ok(*k)) else None
    ref_recs = [get(k) for k in R]
    for n in gen_names:
        g_recs = [get(k) for k in sets[n]]
        res[n]["P2"] = morph_M(g_recs, ref_recs, iqr[an]) if iqr is not None else {"M": np.nan, "pending": "Train 未测完，IQR 未定"}
        if B and iqr is not None:
            rngb = np.random.default_rng(3); Ms = []
            for _ in range(min(B, 200)):
                gi = rngb.choice(len(g_recs), len(g_recs)); ri = rngb.choice(len(ref_recs), len(ref_recs))
                Ms.append(morph_M([g_recs[i] for i in gi], [ref_recs[i] for i in ri], iqr[an])["M"])
            res[n]["P2"]["M_ci95"] = [float(np.nanpercentile(Ms, 2.5)), float(np.nanpercentile(Ms, 97.5))]
        ok_ = lambda rs: [r for r in rs if r is not None and bool(r["ok"])]
        tg = [str(r["topo"]) for r in ok_(g_recs)]; tr_ = [str(r["topo"]) for r in ok_(ref_recs)]
        nbg = [int(r["n_branch"]) for r in ok_(g_recs)]; nbr = [int(r["n_branch"]) for r in ok_(ref_recs)]
        iq = lambda v: float(np.subtract(*np.percentile(v, [75, 25]))) if len(v) else np.nan
        b1g = [int(r["b1"]) for r in ok_(g_recs) if "b1" in r]; b1r = [int(r["b1"]) for r in ok_(ref_recs) if "b1" in r]
        res[n].update(S10_unique_topo=100 * len(set(tg)) / max(1, len(sets[n])), S10_unique_topo_ref=100 * len(set(tr_)) / max(1, len(R)),
                      S10_nbranch_iqr_ratio=iq(nbg) / iq(nbr) if nbr and iq(nbr) else np.nan,
                      n_branch_median=float(np.median(nbg)) if nbg else np.nan, n_branch_median_ref=float(np.median(nbr)) if nbr else np.nan,
                      b1_q=[float(q) for q in np.percentile(b1g, [10, 50, 90])] if b1g else None,
                      b1_q_ref=[float(q) for q in np.percentile(b1r, [10, 50, 90])] if b1r else None, b1_n=len(b1g))
    return res


def s9_copy(store, set_keys, train_keys, workers, pre_ok=None):
    """各样本到 Train（该解剖全部 Train）的最近邻 CD（mm 口径）；样本本身在 Train 里时排除自身；无效样本记 NaN（不算复制）。"""
    recs = [store.get(*k) if (pre_ok is None or pre_ok(*k)) else None for k in set_keys]; trecs = [store.get("real", u) for u in train_keys]
    cl = [ok_cloud(r, "pc") for r in recs] + [ok_cloud(r, "pc") for r in trecs]
    valid = np.array([c is not None for c in cl]); clouds = [c if c is not None else np.zeros((1, 3)) for c in cl]
    ns = len(recs); rows = [i for i in range(ns) if valid[i]]; cols = [ns + j for j in range(len(trecs)) if valid[ns + j]]
    D = dist_matrix(clouds, rows, cols, workers); out = np.full(ns, np.nan)
    tk = [train_keys[c - ns] for c in cols]
    for a_, i in enumerate(rows):
        d = D[a_].copy()
        if set_keys[i][0] == "real" and set_keys[i][1] in train_keys:
            d[[b for b, u in enumerate(tk) if u == set_keys[i][1]]] = np.inf
        out[i] = d.min()
    return out


LADDER_N = 20


def strat_b0(an, which, used, rng):
    """按数据集分层的 B0：参照集（which = val / sel_ref）里数据集 D 有 c(D) 例，就取 c(D) 例该数据集的 Train：
    先取 anchor 子集里该数据集的病例（anchor 本身是按受检者组随机抽的），不够再从该数据集其余 Train（排除 used）按 rng 补。"""
    anc = G.load_subsets()["anchor"][an]; tr = G.train_by_ds(); out = []
    for ds, c in G.strata(an, which):
        a_ = [u for u in anc if G.ds_of(u) == ds]
        rest = [u for u in sorted(tr[ds]) if u not in set(a_) and u not in used]
        out += (a_ + rng.permutation(rest).tolist())[:c]
    return out


def cmd_blocks(a):
    """写 blocks.json 与 ladder.json（运行前定死，全部按固定种子）：
      b0_tau / b0_val[an]  按数据集分层的 B0（strat_b0；b0_tau 排除选 τ 参照集 sel_ref）；
      r1[an]               R1 块：每个数据集 m(D) = min(有定稿编码的 Train 病例数, Val 中 D 的例数)，按固定种子无放回取病例与同数据集的
                           Val 参照，并配上该层第 j 个 G0 样本（本解剖内序号 g = 层起点 + j）；
      ladder[an]           误差阶梯（事后诊断，非预登记）：从 r1[an] 按固定种子取 min(20, 行数) 行。"""
    rows = G.r1_rows(); s = G.load_subsets(); out = dict(rule=cmd_blocks.__doc__.strip(), b0_tau={}, b0_val={}, r1={}, ladder={})
    va = G.by_anat("Val")
    for ai, an in enumerate(G.AN_ORDER):
        out["b0_tau"][an] = strat_b0(an, "sel_ref", set(s["sel_ref"][an]), np.random.default_rng([G.SUBSET_SEED, ai, 21]))
        out["b0_val"][an] = strat_b0(an, "val", set(), np.random.default_rng([G.SUBSET_SEED, ai, 22]))
        rng = np.random.default_rng([G.SUBSET_SEED, ai, 23]); blk = []; off = 0
        for ds, c in G.strata(an, "val"):
            av = sorted(u for u in rows if G.ds_of(u) == ds); m = min(len(av), c)
            us = sorted(rng.choice(av, m, replace=False).tolist()) if m else []
            rf = sorted(rng.choice([u for u in va[an] if G.ds_of(u) == ds], m, replace=False).tolist()) if m else []
            blk += [dict(ds=ds, uid=u, ref=r, g=off + j, src=rows[u][0]) for j, (u, r) in enumerate(zip(us, rf))]; off += c
        out["r1"][an] = blk
        k = min(LADDER_N, len(blk)); pick = sorted(np.random.default_rng([G.SUBSET_SEED, ai, 24]).choice(len(blk), k, replace=False).tolist())
        out["ladder"][an] = [blk[i] for i in pick]
        print(an, "B0 val", len(out["b0_val"][an]), "R1 块", len(blk), {ds: sum(r["ds"] == ds for r in blk) for ds, _ in G.strata(an, "val")},
              "阶梯", k, flush=True)
    (G.OUT / "blocks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (G.OUT / "ladder.json").write_text(json.dumps(dict(by_anat={an: [dict(uid=r["uid"], ds=r["ds"]) for r in out["ladder"][an]]
                                                               for an in G.AN_ORDER}), indent=1))


def load_blocks():
    return json.loads((G.OUT / "blocks.json").read_text())


def stage_sets(stage, an, sel):
    """各阶段的集合（全部按数据集分层，两侧各数据集例数相同）。"""
    s = G.load_subsets(); bl = load_blocks()
    if stage == "tau":
        sets = {"ref": [("real", u) for u in s["sel_ref"][an]], "B0": [("real", u) for u in bl["b0_tau"][an]]}
        n = len(s["sel_ref"][an])
        for t in G.TAUS:
            sets[f"G0_t{t:g}"] = [("gen/pv1", f"tau_{an}_t{t:g}_{i:04d}") for i in range(n)]
        return sets
    tau = sel["tau"]; n = len(G.by_anat("Val")[an])
    if stage == "val":
        return {"ref": [("real", u) for u in G.by_anat("Val")[an]], "B0": [("real", u) for u in bl["b0_val"][an]],
                "G0_pv1": [("gen/pv1", f"val_{an}_t{tau:g}_{i:04d}") for i in range(n)],
                "G0_zero": [("gen/zero", f"val_{an}_t{tau:g}_{i:04d}") for i in range(n)]}
    if stage == "val_r1":
        b = bl["r1"][an]
        return {"ref": [("real", r["ref"]) for r in b], "B0p": [("real", r["uid"]) for r in b], "R1": [("r1", r["uid"]) for r in b],
                "G0_pv1": [("gen/pv1", f"val_{an}_t{tau:g}_{r['g']:04d}") for r in b]}
    if stage == "ladder":                                                    # 事后诊断（非预登记）
        b = bl["ladder"][an]
        return {"ref": [("real", r["ref"]) for r in b], "B0": [("real", r["uid"]) for r in b], "R1": [("r1", r["uid"]) for r in b],
                "G0_TG": [("gen/pv1", f"condTG_{an}_t{tau:g}_{i:04d}") for i in range(len(b))],
                "G0_T": [("gen/pv1", f"condT_{an}_t{tau:g}_{i:04d}") for i in range(len(b))],
                "G0_pv1": [("gen/pv1", f"val_{an}_t{tau:g}_{r['g']:04d}") for r in b]}
    raise ValueError(stage)


def gen_records(gen_dir):
    """逐样本记录（同一 sid 取最后一行：出错后重跑的行在后）。早于 V3 预检的版本没有 tube_ext_mm，由诊断里的锚点补算
    （K = 3：管腔半径 r = R / 3；与 gen_g0.reconstruct 同式）。"""
    out = {}
    for f in sorted(glob.glob(str(Path(gen_dir) / "samples_s*.jsonl"))):
        for l in open(f):
            r = json.loads(l); out[r["sid"]] = r
    for sid, r in out.items():
        if "error" not in r and "tube_ext_mm" not in r and r.get("n_anchor", 0) > 0:
            fd = Path(gen_dir) / "diag" / f"{sid}.npz"
            if fd.exists():
                z = np.load(fd); C = z["C"].astype(np.float64); rr = z["R"].astype(np.float64) / 3.0
                if len(C) and np.isfinite(C).all() and np.isfinite(rr).all():
                    r["tube_ext_mm"] = ((C + rr[:, None]).max(0) - (C - rr[:, None]).min(0)).tolist()
    return out


def validity_cascade(store, kind, keys, gen_rec, lim, tau_cc):
    """S6 逐级有效率（累积）：V1 有限且拓扑闭合 → V2 非空 → V3 包围盒 ≤ 1.5 × Train 最大值且未裁 → V4 水密且边流形
    → V5 最大分量占比 ≥ τ_cc（R1 的 p5）→ V6 CMP 成功且分支数 ≥ 3。真实与 R1 样本的 V1 / V3 按定义恒过。"""
    lv = np.zeros((len(keys), 6), bool)
    for i, key in enumerate(keys):
        r = store.get(kind, key)
        if kind.startswith("gen"):                                     # 顺序 V1 → V3 → V2（见 validity_pre）
            pre = validity_pre(gen_rec[key], lim, kind.split("/")[1]); v = [pre["V1"], pre["V3"], pre["V2"]]
        else:
            v = [True, True, r is not None and bool(r["nonempty"])]
        v4 = r is not None and bool(r.get("watertight", False))
        v5 = r is not None and "largest_frac" in r and float(r["largest_frac"]) >= tau_cc
        v6 = r is not None and bool(r["ok"]) and int(r.get("n_branch", 0)) >= 3
        lv[i] = np.cumprod(v + [v4, v5, v6]).astype(bool)
    names = ["V1", "V1+V3", "V1+V3+V2", "+V4", "+V5", "+V6"]
    return {nm: float(100 * lv[:, k].mean()) for k, nm in enumerate(names)}


def spacing_of(kind, key, grec):
    if kind.startswith("gen"):
        return np.asarray(grec[key]["spacing"]) if key in grec else None
    return np.load(G.BANK / f"{key}.npz")["spacing"].astype(np.float64)


def ds_of_item(kind, key, grec):
    return grec[key].get("stratum") if kind.startswith("gen") else G.ds_of(key)


def balance_by_ds(gen, ref, grec):
    """两侧按数据集对齐：每个数据集各取前 min(两侧例数) 个（保持原顺序）。"""
    out_g, out_r = [], []
    for ds in dict.fromkeys(ds_of_item(*k, grec) for k in ref):
        g_ = [k for k in gen if ds_of_item(*k, grec) == ds]; r_ = [k for k in ref if ds_of_item(*k, grec) == ds]
        m = min(len(g_), len(r_)); out_g += g_[:m]; out_r += r_[:m]
    return out_g, out_r


def gen_diag(keys, grec, stage):
    rr = [grec.get(k, {}) for k in keys]; ok = [x for x in rr if "nb" in x]
    if not ok:
        return {}
    fo = [x["frac_anchor_outside_donor"] for x in ok if x.get("frac_anchor_outside_donor") is not None]
    bits = lambda x, k: x.get("bits", {}).get(k, 0)
    return dict(n_records=len(ok), reject_rate=float(np.sum([x["n_reject"] for x in ok]) / np.sum([x["n_reject"] + 1 for x in ok])),
                mean_rejects_per_tree=float(np.mean([x["n_reject"] for x in ok])),
                nb_median=float(np.median([x["nb"] for x in ok])), nb_q=[float(q) for q in np.percentile([x["nb"] for x in ok], [10, 25, 75, 90])],
                single_branch_frac=float(100 * np.mean([x["nb"] == 1 for x in ok])), depth_median=float(np.median([x["depth"] for x in ok])),
                skip_recon=float(100 * np.mean(["skip_recon" in x for x in ok])),
                grid_guard=float(100 * np.mean([x.get("skip_recon") == "grid_guard" for x in ok])),
                frac_anchor_outside_donor_median=float(np.median(fo)) if fo else np.nan,
                deg_mismatch=float(np.mean([x.get("deg_mismatch", 0) for x in ok])),
                ar_mean_outside_support=float(100 * np.mean([(bits(x, "n_far_mean_latent") + bits(x, "n_far_mean_shape")) > 0 for x in ok])),
                unique_sampled_topo=float(100 * len({hashlib.sha1(np.load(gdir_of(stage, k) / "diag" / f"{k}.npz")["par"].tobytes()).hexdigest()
                                                     for k in keys if (gdir_of(stage, k) / "diag" / f"{k}.npz").exists()}) / len(keys)))


def cmd_metrics(a):
    """--stage tau：各 τ 的 G0 与 B0 对 Train 参照集（sel_ref）；
    val：G0（主口径 pv1 / 置零 zero）、B0 对 Val；R1 块（B0′、R1、G0 前 n_R1 个，对同数据集同例数的 Val 子集）；S9；
         各向异性 > 3 的病例（作供体或参照）去掉后的敏感性；Val 中例数 ≥ 20 的数据集逐个的 P1a / P1b（描述）；
    ladder（事后诊断，非预登记）：误差阶梯 B0 → R1 → G0|TG → G0|T → G0，并给逐例配对 CD（同一坐标系，不去质心）。
    全部比较两侧按数据集分层、各数据集例数相同（协调者 2026-10-01 15:16）。"""
    store = Store(); lim = train_max_ext(); out = {}
    tr_all = [u for an_ in G.AN_ORDER for u in G.by_anat("Train")[an_]]
    have_iqr = (G.OUT / "train_iqr.json").exists() or all(meas_path("real", u).exists() for u in tr_all)
    if not have_iqr and a.stage != "tau":
        raise SystemExit("Train 尚未全部测完：P2 的 IQR 与 S9 的训练集一侧都需要它")
    iqr = train_iqr(store) if have_iqr else None
    sel = json.loads((G.OUT / "tau_select.json").read_text()) if a.stage in ("val", "ladder") else None
    tr = G.by_anat("Train"); grec = {}
    if a.stage == "tau":
        for t in G.TAUS:
            grec.update(gen_records(G.OUT / f"gen_tau/t{t:g}"))
    else:
        grec.update(gen_records(G.OUT / "gen_val"))
        if a.stage == "ladder":
            for c in ("T", "TG"):
                grec.update(gen_records(G.OUT / "gen_cond" / c))
    pre_ok = lambda kind, key: not kind.startswith("gen") or (key in grec and validity_pre(grec[key], lim, kind.split("/")[1])["V2"])
    bl = load_blocks()
    for an in a.anat.split(","):
        t0 = time.monotonic(); sets = stage_sets(a.stage, an, sel); gnames = [n for n in sets if n != "ref"]
        s1 = stage_sets("val_r1", an, sel) if a.stage == "val" else None
        items = [k for v in sets.values() for k in v] + ([k for v in s1.values() for k in v] if s1 else [])
        dists = Dists(store, items, pre_ok, a.workers)
        tau_cc = 0.0                                                         # V5 的阈：该解剖 R1 块最大分量占比的 p5
        if a.stage in ("val", "ladder"):
            fr = [float(store.get("r1", r["uid"])["largest_frac"]) for r in bl["r1"][an]
                  if store.get("r1", r["uid"]) is not None and "largest_frac" in store.get("r1", r["uid"])]
            tau_cc = float(np.percentile(fr, 5)) if fr else 0.0
        res = compare_sets(store, sets, "ref", gnames, an, iqr, dists, B=a.boot, pre_ok=pre_ok)
        for n in gnames:                                                     # S6 与生成诊断
            kind = sets[n][0][0]; keys = [k for _, k in sets[n]]
            res[n]["S6"] = validity_cascade(store, kind, keys, grec, lim, tau_cc)
            if kind.startswith("gen"):
                res[n]["gen_diag"] = gen_diag(keys, grec, a.stage)
        if a.stage == "val":
            rb = compare_sets(store, s1, "ref", ["B0p", "R1", "G0_pv1"], an, iqr, dists, B=a.boot, pre_ok=pre_ok)
            for n in ("B0p", "R1"):
                rb[n]["S6"] = validity_cascade(store, s1[n][0][0], [k for _, k in s1[n]], grec, lim, tau_cc)
            res["_r1block"] = dict(n=len(s1["ref"]), ref_is_full_val=len(s1["ref"]) == len(sets["ref"]), **rb)
            # 各向异性 > 3：作供体（生成样本的体素间距取自供体）或参照时去掉，按数据集重新对齐两侧
            hi = lambda k: (lambda sp: sp is not None and G.aniso(sp) > 3.0)(spacing_of(*k, grec))
            if any(hi(k) for v in sets.values() for k in v):
                sens = {}
                for n in ("G0_pv1", "B0"):
                    g_, r_ = balance_by_ds([k for k in sets[n] if not hi(k)], [k for k in sets["ref"] if not hi(k)], grec)
                    rr_ = compare_sets(store, {"ref": r_, n: g_}, "ref", [n], an, iqr, dists, B=200, pre_ok=pre_ok)[n]
                    sens[n] = dict(n=len(r_), P1a=rr_["P1a"]["acc"], P1b=rr_["P1b"]["acc"], M=rr_["P2"]["M"], S1_mmd=rr_["S1_mmd"])
                res["_aniso_gt3_excluded"] = sens
            # 逐数据集（Val 中 ≥ 20 例的，描述）
            per = {}
            for ds, c in G.strata(an, "val"):
                if c < 20:
                    continue
                r_ = [k for k in sets["ref"] if G.ds_of(k[1]) == ds]; per[ds] = {"n": c}
                for n in ("G0_pv1", "B0"):
                    g_ = [k for k in sets[n] if ds_of_item(*k, grec) == ds]
                    rr_ = compare_sets(store, {"ref": r_, n: g_}, "ref", [n], an, None, dists, B=0, pre_ok=pre_ok)[n]
                    per[ds][n] = dict(P1a=rr_["P1a"]["acc"], P1b=rr_["P1b"]["acc"], S1_mmd=rr_["S1_mmd"], S2_cov=rr_["S2_cov"])
            res["_per_dataset"] = per
            # S9：到 Train 最近邻；τ_copy = R1 块往返 CD 的 p95
            sets9 = dict(sets, R1=s1["R1"]); names = ["G0_pv1", "G0_zero", "ref", "B0", "R1"]
            dtr = {n: s9_copy(store, sets9[n], tr[an], a.workers, pre_ok) for n in names}
            rt = []
            for r in bl["r1"][an]:
                x, y = store.get("real", r["uid"]), store.get("r1", r["uid"])
                if x is not None and y is not None and bool(x["ok"]) and bool(y["ok"]):
                    rt.append(cd_pair(ok_cloud(x, "pc"), ok_cloud(y, "pc")))
            tcopy = float(np.percentile(rt, 95)); res["_s9"] = dict(tau_copy=tcopy, roundtrip_median=float(np.median(rt)), n_roundtrip=len(rt))
            for n in names:
                d = dtr[n]; dd = d[np.isfinite(d)]
                tgt = res["_r1block"]["R1"] if n == "R1" else res.setdefault(n, {})
                tgt["S9"] = dict(copy_rate=float(100 * np.mean(np.where(np.isfinite(d), d <= tcopy, False))), n_measured=int(len(dd)),
                                 dtr_q=[float(q) for q in np.percentile(dd, [5, 25, 50, 75, 95])] if len(dd) else None)
        if a.stage == "ladder":                                              # 逐例配对：同一坐标系（不去质心）的 CD，mm
            pair = {}
            for n, kind in (("R1", "r1"), ("G0_TG", "gen/pv1"), ("G0_T", "gen/pv1")):
                v = []
                for (_, u), (_, k) in zip(sets["B0"], sets[n]):
                    x, y = store.get("real", u), (store.get("r1", u) if kind == "r1" else (store.get(kind, k) if pre_ok(kind, k) else None))
                    v.append(cd_pair(x["pc"].astype(np.float64), y["pc"].astype(np.float64) + (grid_shift(k, grec) if kind != "r1" else 0.0))
                             if x is not None and y is not None and bool(x["ok"]) and bool(y["ok"]) else np.nan)
                v = np.asarray(v)
                pair[n] = dict(cd_median=float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan,
                               cd_q=[float(q) for q in np.nanpercentile(v, [25, 75])] if np.isfinite(v).any() else None,
                               n_valid=int(np.isfinite(v).sum()), n=len(v))
            res["_paired"] = pair
        res["_meta"] = dict(n_ref=len(sets["ref"]), small=len(sets["ref"]) < G.SMALL_N, tau_cc=tau_cc, sec=round(time.monotonic() - t0, 1),
                            tree_only=an in ("cerebral", "mesenteric"))
        out[an] = res; print(an, json.dumps(short(res), ensure_ascii=False), flush=True)
        (G.OUT / f"metrics_{a.stage}{a.tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


def grid_shift(sid, grec):
    """生成样本的点云坐标在它自身网格里（网格原点 = 供体坐标系体素 grid_lo）；配对比较时平移回供体（= 条件病例）坐标系，mm。"""
    r = grec[sid]; return np.asarray(r["grid_lo"], np.float64) * np.asarray(r["spacing"], np.float64)


def gdir_of(stage, sid):
    if sid.startswith("tau_"):
        t = sid.split("_t")[1].split("_")[0]; return G.OUT / "gen_tau" / f"t{t}"
    if sid.startswith("cond"):
        return G.OUT / "gen_cond" / sid.split("_")[0][4:]
    return G.OUT / "gen_val"


def short(res):
    o = {}
    for n, r in res.items():
        if n.startswith("_"):
            continue
        o[n] = {k: (round(r[k]["acc"], 1) if isinstance(r.get(k), dict) and "acc" in r[k] else None) for k in ("P1a", "P1b")}
        if "P2" in r:
            o[n]["M"] = round(r["P2"]["M"], 3) if np.isfinite(r["P2"]["M"]) else None
    return o


def cmd_select_tau(a):
    """规则（运行前写定）：主键 = 各解剖 |P1a − 50| 的等权平均（小者优）；并列（差 < 1e-9）依次比 |P1b − 50|、M；仍并列取 τ = 1。
    只读 Train 参照集上的结果（metrics_tau.json），不看 Val。M 只在前两键并列时需要（届时须 Train 全部测完）。"""
    m = json.loads((G.OUT / "metrics_tau.json").read_text()); tab = {}; ans = [an for an in G.AN_ORDER if an in m]
    assert len(ans) == len(G.AN_ORDER), f"metrics_tau 缺解剖：{set(G.AN_ORDER) - set(ans)}"
    for t in G.TAUS:
        n = f"G0_t{t:g}"
        tab[t] = dict(p1a=float(np.mean([abs(m[an][n]["P1a"]["acc"] - 50) for an in ans])),
                      p1b=float(np.mean([abs(m[an][n]["P1b"]["acc"] - 50) for an in ans])),
                      M=float(np.nanmean([m[an][n]["P2"]["M"] for an in ans])) if all(np.isfinite(m[an][n]["P2"]["M"]) for an in ans) else np.nan,
                      per_anat={an: dict(P1a=m[an][n]["P1a"]["acc"], P1b=m[an][n]["P1b"]["acc"], M=m[an][n]["P2"]["M"],
                                         P1a_ci95=m[an][n]["P1a"]["ci95"]) for an in ans})
    r9 = lambda v: round(v, 9)
    best_a = min(r9(tab[t]["p1a"]) for t in G.TAUS); c1 = [t for t in G.TAUS if r9(tab[t]["p1a"]) == best_a]
    decided_by = "P1a"
    if len(c1) > 1:
        best_b = min(r9(tab[t]["p1b"]) for t in c1); c1 = [t for t in c1 if r9(tab[t]["p1b"]) == best_b]; decided_by = "P1b"
    if len(c1) > 1:
        if any(not np.isfinite(tab[t]["M"]) for t in c1):
            raise SystemExit(f"P1a、P1b 在 τ ∈ {c1} 间并列，需要 M：等 Train 全部测完后重跑 metrics --stage tau")
        best_m = min(r9(tab[t]["M"]) for t in c1); c1 = [t for t in c1 if r9(tab[t]["M"]) == best_m]; decided_by = "M"
    if len(c1) > 1:
        c1 = [max(c1)]; decided_by = "默认 τ = 1（全部并列）" if 1.0 in c1 else decided_by
    best = c1[0]
    out = dict(tau=best, decided_by=decided_by, rule=cmd_select_tau.__doc__.strip(), table={str(t): v for t, v in tab.items()},
               B0_sel={an: dict(P1a=m[an]["B0"]["P1a"]["acc"], P1b=m[an]["B0"]["P1b"]["acc"], M=m[an]["B0"]["P2"]["M"]) for an in ans})
    (G.OUT / "tau_select.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


# =================================================================================================
# 表示层诊断（不经掩膜）：拓扑与按深度的分支几何，生成 vs 真实 Train（锚点子集）
# =================================================================================================
DEPTH_BINS = ((0, 0), (1, 1), (2, 3), (4, 7), (8, 10 ** 9))


def branch_geom(curve, rprof, deg, rdeg, basis):
    """逐分支：中心线长度（32 点折线，mm）与平均半径（mm），与 ctx_entropy.GeoFeat 同算法。"""
    sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
    from curve_basis import design
    t = np.linspace(0.0, 1.0, 32); Ac, Ar = design(t, deg, basis), design(t, rdeg, basis); nb = len(curve)
    cur = np.asarray(curve, np.float64).reshape(nb, deg + 1, 3)
    L = np.array([np.linalg.norm(np.diff(Ac @ cur[i], axis=0), axis=1).sum() for i in range(nb)])
    Rm = np.exp(np.clip(np.asarray(rprof, np.float64) @ Ar.T, -6.0, 6.0)).mean(1)
    return L, Rm


def depth_of(par):
    par = np.asarray(par, np.int64); d = np.zeros(len(par), np.int64)
    for c in range(len(par)):
        if par[c] >= 0:
            d[c] = d[par[c]] + 1
    return d


def cmd_repstats(a):
    """拓扑（分支数、深度、叶比例、根的子分支数）与按深度分箱的分支长度 / 平均半径：G0（采样的表示，几何为编解码器解码值）
    对 Train 锚点子集的真实表示（os2s2，未压缩）。W1 按 Train 侧的 IQR 归一。只读 Train 与生成产物。"""
    from scipy.stats import wasserstein_distance
    sys.path.insert(0, str(ROOT / "experiments/mixed"))
    from common import load_rep
    sel = json.loads((G.OUT / "tau_select.json").read_text()); tau = sel["tau"]; s = G.load_subsets(); va = G.by_anat("Val")
    gdir = Path(a.gen_dir); rec = gen_records(gdir); out = {}
    for an in G.AN_ORDER:
        n = len(va[an]); sids = [f"val_{an}_t{tau:g}_{i:04d}" for i in range(n)] if not a.prefix else \
            [k for k in sorted(rec) if k.startswith(a.prefix + "_" + an + "_")]
        real = {"nb": [], "depth": [], "leaf": [], "root_ar": []}; gen = {k: [] for k in real}
        geo_r = {b: ([], []) for b in DEPTH_BINS}; geo_g = {b: ([], []) for b in DEPTH_BINS}
        for u in s["anchor"][an]:
            r = load_rep(u, "os2s2"); par = np.asarray(r["parent_idx"], np.int64); d = depth_of(par)
            ar = np.bincount(par[par >= 0], minlength=len(par))
            real["nb"].append(len(par)); real["depth"].append(int(d.max())); real["leaf"].append(float(np.mean(ar == 0)))
            real["root_ar"].append(int(ar[np.flatnonzero(par < 0)[0]]))
            L, Rm = branch_geom(r["curve"], r["rprof"], r["deg"], r["rdeg"], r["basis"])
            for b in DEPTH_BINS:
                m = (d >= b[0]) & (d <= b[1]); geo_r[b][0].extend(L[m]); geo_r[b][1].extend(Rm[m])
        for sid in sids:
            r = rec.get(sid)
            fd = gdir / "diag" / f"{sid}.npz"
            if r is None or "error" in r or not fd.exists():
                continue
            z = np.load(fd); par = z["par"].astype(np.int64); d = depth_of(par); ar = np.bincount(par[par >= 0], minlength=len(par))
            gen["nb"].append(len(par)); gen["depth"].append(int(d.max())); gen["leaf"].append(float(np.mean(ar == 0)))
            gen["root_ar"].append(int(ar[0]))
            rep = load_rep(r["donor"], "os2s2")
            L, Rm = branch_geom(z["curve"], z["rprof"], rep["deg"], rep["rdeg"], rep["basis"])
            ok = np.isfinite(L) & np.isfinite(Rm)
            for b in DEPTH_BINS:
                m = (d >= b[0]) & (d <= b[1]) & ok; geo_g[b][0].extend(L[m]); geo_g[b][1].extend(Rm[m])
        q = lambda v: [float(x) for x in np.percentile(v, [10, 50, 90])] if len(v) else None
        iqr = lambda v: float(np.subtract(*np.percentile(v, [75, 25]))) or 1.0
        res = dict(topo={k: dict(real=q(real[k]), gen=q(gen[k]), nW1=float(wasserstein_distance(gen[k], real[k]) / iqr(real[k]))
                                 if len(gen[k]) else None) for k in real}, geom={})
        for b in DEPTH_BINS:
            key = f"depth{b[0]}-{b[1] if b[1] < 10 ** 8 else 'inf'}"; e = {}
            for j, nm in enumerate(("length_mm", "radius_mm")):
                xr, xg = np.asarray(geo_r[b][j]), np.asarray(geo_g[b][j])
                e[nm] = dict(real=q(xr), gen=q(xg), n_real=int(len(xr)), n_gen=int(len(xg)),
                             nW1=float(wasserstein_distance(xg, xr) / iqr(xr)) if len(xg) and len(xr) else None)
            res["geom"][key] = e
        out[an] = res
        print(an, json.dumps({k: (v["real"][1] if v["real"] else None, v["gen"][1] if v["gen"] else None) for k, v in res["topo"].items()}), flush=True)
    (G.OUT / f"repstats{('_' + a.prefix) if a.prefix else ''}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


# =================================================================================================
# 汇总与图
# =================================================================================================
def fmt(v, d=1):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def _ci(p):
    return f" [{fmt(p['ci95'][0])}, {fmt(p['ci95'][1])}]" if p.get("ci95") else ""


def _q(v, d=0):
    return "—" if not v else f"{fmt(v[1], d)} [{fmt(v[0], d)}, {fmt(v[2], d)}]"


def cmd_summary(a):
    m = json.loads((G.OUT / "metrics_val.json").read_text()); sel = json.loads((G.OUT / "tau_select.json").read_text())
    lad = json.loads((G.OUT / "metrics_ladder.json").read_text()) if (G.OUT / "metrics_ladder.json").exists() else None
    rs = json.loads((G.OUT / "repstats.json").read_text()) if (G.OUT / "repstats.json").exists() else None
    rows = ("B0", "G0_pv1", "G0_zero"); rrows = ("B0p", "R1", "G0_pv1")
    zh = dict(B0="B0 真实（Train，分层）", R1="R1 本方法重建", B0p="B0′ 真实", G0_pv1="**G0 主口径**",
              G0_zero="G0 分叉码 / FiLM 置零", G0_TG="G0｜真实拓扑 + 几何", G0_T="G0｜真实拓扑")
    H = "| 行 | P1a | P1b | M | S1 | S2 | S6 | S9 | S10 距离比 | S10 拓扑 | 测得分支数中位 |"

    def row_md(x, label):
        s6 = "/".join(fmt(v, 0) for v in x["S6"].values()) if "S6" in x else "—"
        return (f"| {label} | {fmt(x['P1a']['acc'])}{_ci(x['P1a'])} | {fmt(x['P1b']['acc'])}{_ci(x['P1b'])} | {fmt(x['P2']['M'], 3)} | "
                f"{fmt(x['S1_mmd'], 2)} | {fmt(x['S2_cov'])} | {s6} | {fmt(x['S9']['copy_rate']) if 'S9' in x else '—'} | "
                f"{fmt(x['S10_div_ratio'], 2)} | {fmt(x['S10_unique_topo'])} | {fmt(x['n_branch_median'], 0)} |")
    L = ["# G0 无条件生成第 0 关（EXPERIMENT_LOG §82.42.1）：Val 参照集上的结果", "",
         f"- 选定 τ = {sel['tau']:g}（只用 Train 参照集选，由 {sel.get('decided_by', '—')} 决定；规则见 tau_select.json）。证据等级 4（Val、单 seed、开发评估），措辞为初步观察。",
         "- 生成：`experiments/repr/gen_g0.py`；测量与指标：`experiments/repr/gen_eval.py`。网格 = 样本自身 K=3 支撑包围盒外扩 8 体素（只从供体取体素间距与根位姿）；"
         "全部比较按数据集分层（两侧各数据集例数相同）。",
         "- P1a / P1b：1-NNA（%，理想 50；方括号为排除同源副本的病例自助 95% 区间）；M：形态分（7 个量的 W1/IQR 均值，越小越像）；"
         "S1：MMD-match（mm）；S2：COV（%）；S6：逐级累积有效率（%，顺序 V1→V3→V2→V4→V5→V6，末项 = 全部通过）；"
         "S9：到 Train 最近邻 CD ≤ τ_copy 的比例（%）；S10：集内成对距离之比、互不同构拓扑占比（%）。",
         "- 脑动脉与肠系膜标「只生成树」：第 0 关不生成环，而这两类参照掩膜的 β1 中位为 93、58。", "",
         "## τ 选择（Train 参照集 sel_ref）", "",
         "| τ | 平均 abs(P1a − 50) | 平均 abs(P1b − 50) | 平均 M（选定后补算，未用于选择） |", "|---|---|---|---|"]
    mw = json.loads((G.OUT / "metrics_tau_withM.json").read_text()) if (G.OUT / "metrics_tau_withM.json").exists() else None
    for t, v in sel["table"].items():
        mm = float(np.mean([mw[an][f"G0_t{float(t):g}"]["P2"]["M"] for an in mw])) if mw and len(mw) == len(G.AN_ORDER) else np.nan
        L.append(f"| {float(t):g} | {fmt(v['p1a'], 2)} | {fmt(v['p1b'], 2)} | {fmt(mm, 3)} |")
    if mw:
        L += ["", "B0（Train 分层子集对 sel_ref）：" + "，".join(f"{an} P1a {fmt(mw[an]['B0']['P1a']['acc'])}、M {fmt(mw[an]['B0']['P2']['M'], 3)}" for an in G.AN_ORDER if an in mw) + "。"]
    ans = [an for an in G.AN_ORDER if an in m]
    L += ["", "## 各解剖等权平均（Val）", "", "| 行 | P1a | P1b | M | S1 | S2 | S6 全部通过 |", "|---|---|---|---|---|---|---|"]
    for n in rows:
        av = lambda f: float(np.nanmean([f(m[an][n]) for an in ans]))
        L.append(f"| {zh[n]} | {fmt(av(lambda x: x['P1a']['acc']))} | {fmt(av(lambda x: x['P1b']['acc']))} | {fmt(av(lambda x: x['P2']['M']), 3)} | "
                 f"{fmt(av(lambda x: x['S1_mmd']), 2)} | {fmt(av(lambda x: x['S2_cov']))} | {fmt(av(lambda x: list(x['S6'].values())[-1]))} |")
    for n in rrows:
        av = lambda f: float(np.nanmean([f(m[an]["_r1block"][n]) for an in ans]))
        s6 = fmt(av(lambda x: list(x["S6"].values())[-1])) if all("S6" in m[a_]["_r1block"][n] for a_ in ans) else "—"
        L.append(f"| {zh[n]}（R1 块{'，前 n_R1 个' if n == 'G0_pv1' else ''}） | {fmt(av(lambda x: x['P1a']['acc']))} | {fmt(av(lambda x: x['P1b']['acc']))} | "
                 f"{fmt(av(lambda x: x['P2']['M']), 3)} | {fmt(av(lambda x: x['S1_mmd']), 2)} | {fmt(av(lambda x: x['S2_cov']))} | {s6} |")
    L += ["", "## β1（环数）单列：与 R1 比（不与参照掩膜比；第 0 关不生成环）", "",
          "| 解剖 | G0 主口径 β1 中位 [p10, p90] | R1 块 β1 | B0′（R1 块真实）β1 | Val 参照 β1 |", "|---|---|---|---|---|"]
    for an in ans:
        r = m[an]; rb = r["_r1block"]
        L.append(f"| {an}{'（只生成树）' if r['_meta'].get('tree_only') else ''} | {_q(r['G0_pv1'].get('b1_q'))} | {_q(rb['R1'].get('b1_q'))} | "
                 f"{_q(rb['B0p'].get('b1_q'))} | {_q(r['G0_pv1'].get('b1_q_ref'))} |")
    for an in ans:
        r = m[an]; meta = r["_meta"]; rb = r["_r1block"]
        L += ["", f"## {G.AN_ZH[an]}（{an}）：n = {meta['n_ref']}" + ("（< 50：照 GENERATION_PLAN_v1 §4.4 只作描述，不下生成结论）" if meta["small"] else "")
              + ("；只生成树" if meta.get("tree_only") else ""), "", H, "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in rows:
            L.append(row_md(r[n], zh[n]))
        for n in rrows:
            L.append(row_md(rb[n], f"{zh[n]}（R1 块，n = {rb['n']}）"))
        L += ["", f"参照（Val）测得分支数中位 {fmt(r['B0']['n_branch_median_ref'], 0)}；τ_copy = {fmt(r['_s9']['tau_copy'], 2)} mm（R1 块往返 CD 的 p95，"
              f"往返中位 {fmt(r['_s9']['roundtrip_median'], 2)} mm，n = {r['_s9']['n_roundtrip']}）；Val → Train 复制率（对照）{fmt(r['ref']['S9']['copy_rate'])}%；"
              f"到 Train 最近邻 CD 的 p5 / p50 / p95：G0 {'/'.join(fmt(v, 1) for v in (r['G0_pv1']['S9']['dtr_q'] or [np.nan] * 5)[::2])}，"
              f"Val {'/'.join(fmt(v, 1) for v in (r['ref']['S9']['dtr_q'] or [np.nan] * 5)[::2])} mm。", ""]
        if "_aniso_gt3_excluded" in r:
            x = r["_aniso_gt3_excluded"]
            L += [f"各向异性 > 3 的病例（作供体或参照）去掉后（n = {x['G0_pv1']['n']}）：G0 P1a {fmt(x['G0_pv1']['P1a'])}、P1b {fmt(x['G0_pv1']['P1b'])}、"
                  f"M {fmt(x['G0_pv1']['M'], 3)}；B0 P1a {fmt(x['B0']['P1a'])}、M {fmt(x['B0']['M'], 3)}。", ""]
        if r.get("_per_dataset"):
            L += ["| 数据集（Val ≥ 20 例） | n | G0 P1a | G0 P1b | G0 S1 | B0 P1a | B0 S1 |", "|---|---|---|---|---|---|---|"]
            for ds, x in r["_per_dataset"].items():
                L.append(f"| {ds} | {x['n']} | {fmt(x['G0_pv1']['P1a'])} | {fmt(x['G0_pv1']['P1b'])} | {fmt(x['G0_pv1']['S1_mmd'], 2)} | "
                         f"{fmt(x['B0']['P1a'])} | {fmt(x['B0']['S1_mmd'], 2)} |")
            L.append("")
        L += ["| 形态量 W1 / IQR | " + " | ".join(K7_ZH[k] for k in K7) + " |", "|---|" + "---|" * len(K7)]
        for n in rows:
            L.append(f"| {zh[n]} | " + " | ".join(fmt(r[n]["P2"][k], 2) for k in K7) + " |")
        for n in ("B0p", "R1"):
            L.append(f"| {zh[n]}（R1 块） | " + " | ".join(fmt(rb[n]["P2"][k], 2) for k in K7) + " |")
        gd = r["G0_pv1"].get("gen_diag", {})
        L += ["", f"G0 生成诊断：拒绝率 {fmt(100 * gd.get('reject_rate', np.nan), 2)}%（每棵接受的树平均重抽 {fmt(gd.get('mean_rejects_per_tree'), 3)} 次），"
              f"采样分支数中位 {fmt(gd.get('nb_median'), 0)}（p10–p90 {fmt((gd.get('nb_q') or [np.nan] * 4)[0], 0)}–{fmt((gd.get('nb_q') or [np.nan] * 4)[3], 0)}），"
              f"单分支树 {fmt(gd.get('single_branch_frac'))}%，采样拓扑互不相同 {fmt(gd.get('unique_sampled_topo'))}%，"
              f"几何失控未光栅化 {fmt(gd.get('skip_recon'))}%，锚点出供体裁剪框的比例中位 {fmt(100 * gd.get('frac_anchor_outside_donor_median', np.nan))}%，"
              f"自回归均值落到符号支撑外的样本 {fmt(gd.get('ar_mean_outside_support'))}%。"]
    if lad:
        L += ["", "## 误差阶梯（事后诊断，非预登记）：R1 块中按固定种子取的 n = min(20, 行数) 例；参照为同数据集的 Val", "",
              "| 解剖 | 行 | P1a | P1b | M | S1 | 逐例配对 CD 中位（mm，同一坐标系） |", "|---|---|---|---|---|---|---|"]
        for an in [x for x in G.AN_ORDER if x in lad]:
            for n in ("B0", "R1", "G0_TG", "G0_T", "G0_pv1"):
                x = lad[an][n]; pc = lad[an]["_paired"].get(n, {}).get("cd_median")
                L.append(f"| {an} | {zh[n]} | {fmt(x['P1a']['acc'])} | {fmt(x['P1b']['acc'])} | {fmt(x['P2']['M'], 3)} | {fmt(x['S1_mmd'], 2)} | {fmt(pc, 2)} |")
    if rs:
        L += ["", "## 表示层诊断（不经掩膜）：G0 采样的表示 vs Train 锚点子集的真实表示", "",
              "| 解剖 | 分支数中位 真实 / G0 | 最大深度中位 真实 / G0 | 根的子分支数中位 真实 / G0 | 分支长 W1/IQR（深度 0 / 1 / 2–3） | 半径 W1/IQR（深度 0 / 1 / 2–3） |",
              "|---|---|---|---|---|---|"]
        for an in [x for x in G.AN_ORDER if x in rs]:
            t = rs[an]["topo"]; g = rs[an]["geom"]; ks = list(g)[:3]
            md = lambda k: f"{fmt(t[k]['real'][1], 0) if t[k]['real'] else '—'} / {fmt(t[k]['gen'][1], 0) if t[k]['gen'] else '—'}"
            L.append(f"| {an} | {md('nb')} | {md('depth')} | {md('root_ar')} | " + " / ".join(fmt(g[k]['length_mm']['nW1'], 2) for k in ks) +
                     " | " + " / ".join(fmt(g[k]['radius_mm']['nW1'], 2) for k in ks) + " |")
    (G.OUT / "summary.md").write_text("\n".join(L) + "\n")
    (G.OUT / "summary.json").write_text(json.dumps(dict(tau=sel["tau"], tau_select=sel, metrics=m, ladder=lad, repstats=rs), indent=1,
                                                   ensure_ascii=False, default=float))
    print("\n".join(L))


def cmd_figs(a):
    """每解剖：上排生成样例、下排真实（Val）样例，掩膜沿 y 轴（前后向）的最大强度投影，按体素间距保持物理比例。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    if a.stage == "ladder":
        return figs_ladder(a, plt)
    sel = json.loads((G.OUT / "tau_select.json").read_text()) if a.stage == "val" else None
    va = G.by_anat("Val"); fd = G.OUT / "figs" / a.stage; fd.mkdir(parents=True, exist_ok=True)
    for an in a.anat.split(","):
        # 生成：按数据集层轮流、各层按样本序号依次取（不挑选；未光栅化或为空的照样占位标注）；真实：同数据集的 Val 按固定种子取
        strata = G.strata(an, "val"); off = np.cumsum([0] + [c for _, c in strata]); used = defaultdict(int); slots = []
        rng = np.random.default_rng([G.SUBSET_SEED, G.AN_ORDER.index(an), 11]); vds = defaultdict(list)
        for u in va[an]:
            vds[G.ds_of(u)].append(u)
        for d in vds:
            vds[d] = rng.permutation(vds[d]).tolist()
        while len(slots) < min(a.k, len(va[an])):
            progressed = False
            for j, (ds, c) in enumerate(strata):
                if len(slots) >= a.k:
                    break
                if used[ds] < min(c, len(vds[ds])):
                    slots.append((ds, int(off[j] + used[ds]), vds[ds][used[ds]])); used[ds] += 1; progressed = True
            if not progressed:
                break
        if a.stage == "smoke":
            gen = [G.OUT / "smoke" / "pv1" / "masks" / f"smoke_{an}_t1_{i:04d}.npz" for i in range(a.k)]
        else:
            gen = [G.OUT / "gen_val" / "pv1" / "masks" / f"val_{an}_t{sel['tau']:g}_{i:04d}.npz" for _, i, _ in slots]
        real = [u for _, _, u in slots] if a.stage != "smoke" else sorted(rng.choice(va[an], min(a.k, len(va[an])), replace=False).tolist())
        fig, ax = plt.subplots(2, max(len(gen), len(real), 1), figsize=(2.6 * max(len(gen), len(real), 1), 5.6), squeeze=False)
        for j, p in enumerate(gen):
            if not p.exists():
                ax[0, j].set_title(p.stem.split("_")[-1] + "（几何失控，未光栅化）", fontsize=7); continue
            P, z = G.read_mask(p); sp = z["spacing"]; show(ax[0, j], P, sp, p.stem.split("_")[-1])
        for j, u in enumerate(real):
            P, sp = G.bank_mask(u); show(ax[1, j], P, sp, u.split("__")[0])
        for row in ax:
            for x in row:
                x.axis("off")
        ax[0, 0].set_title("生成 " + ax[0, 0].get_title(), fontsize=8); ax[1, 0].set_title("真实 " + ax[1, 0].get_title(), fontsize=8)
        fig.suptitle(f"{an}：上排 G0 生成（{a.stage}），下排 Val 真实；沿前后轴最大强度投影", fontsize=9)
        fig.tight_layout(); fig.savefig(fd / f"{an}.png", dpi=110); plt.close(fig)
        print(fd / f"{an}.png")


def figs_ladder(a, plt):
    """误差阶梯样例（事后诊断）：每解剖前 k 个阶梯病例，行 = 真实 / R1 / G0｜真实拓扑 + 几何 / G0｜真实拓扑（同一病例）。"""
    sel = json.loads((G.OUT / "tau_select.json").read_text()); bl = load_blocks(); fd = G.OUT / "figs" / "ladder"; fd.mkdir(parents=True, exist_ok=True)
    for an in a.anat.split(","):
        rows = bl["ladder"][an][:a.k]; k = len(rows)
        fig, ax = plt.subplots(4, max(k, 1), figsize=(2.6 * max(k, 1), 10.5), squeeze=False)
        for j, r in enumerate(rows):
            P, sp = G.bank_mask(r["uid"]); show(ax[0, j], P, sp, G.ds_of(r["uid"]))
            f1 = G.OUT / "r1" / "masks" / f"{r['uid']}.npz"
            if f1.exists():
                P, _ = G.read_mask(f1); show(ax[1, j], P, sp, "R1")
            for i_, c in ((2, "TG"), (3, "T")):
                f = G.OUT / "gen_cond" / c / "pv1" / "masks" / f"cond{c}_{an}_t{sel['tau']:g}_{j:04d}.npz"
                if f.exists():
                    P, z = G.read_mask(f); show(ax[i_, j], P, z["spacing"], f"G0｜{'真实拓扑+几何' if c == 'TG' else '真实拓扑'}")
                else:
                    ax[i_, j].set_title(f"G0｜{c}（几何失控，未光栅化）", fontsize=7)
        for row in ax:
            for x in row:
                x.axis("off")
        fig.suptitle(f"{an}：误差阶梯（同一 Train 病例）：真实 / R1 / 只抽形状码 / 抽几何 + 形状码；沿前后轴最大强度投影", fontsize=9)
        fig.tight_layout(); fig.savefig(fd / f"{an}.png", dpi=100); plt.close(fig); print(fd / f"{an}.png")


def show(ax, P, sp, title):
    if not P.any():
        ax.set_title(title + "（空）", fontsize=7); return
    mip = P.max(1).astype(float)                                           # (z, x)
    ax.imshow(mip[::-1], cmap="gray_r", aspect=float(sp[0] / sp[2]), interpolation="nearest"); ax.set_title(title, fontsize=7)


# =================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("subsets")
    s = sub.add_parser("measure"); s.add_argument("what", nargs="+", help="train | val | subsets | blocks | r1 | gen:<目录>:<pv1|zero>")
    s.add_argument("--workers", type=int, default=12); s.add_argument("--reverse", action="store_true")
    s.add_argument("--meas-dir", default=None, help="可选：测量的根目录（缺省 outputs/repr/g0/meas）；G1 的生成样本写到 outputs/repr/g1 下，不进 G0 的目录")
    s = sub.add_parser("verify-cache"); s.add_argument("--n", type=int, default=2)
    sub.add_parser("r1subset"); sub.add_parser("blocks")
    s = sub.add_parser("betti"); s.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("r1recon"); s.add_argument("--shards", type=int, default=1); s.add_argument("--shard", type=int, default=0)
    s.add_argument("--device", default="cuda:4"); s.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("metrics"); s.add_argument("--stage", choices=["tau", "val", "ladder"], required=True)
    s.add_argument("--anat", default=",".join(G.AN_ORDER)); s.add_argument("--workers", type=int, default=12); s.add_argument("--boot", type=int, default=1000)
    s.add_argument("--tag", default="", help="输出文件名后缀（如 _withM：选 τ 之后补算 M，不覆盖选 τ 时用的 metrics_tau.json）")
    sub.add_parser("select-tau"); sub.add_parser("summary")
    s = sub.add_parser("repstats"); s.add_argument("--gen-dir", default=str(G.OUT / "gen_val")); s.add_argument("--prefix", default="")
    s = sub.add_parser("figs"); s.add_argument("--stage", choices=["smoke", "val", "ladder"], default="val"); s.add_argument("--anat", default=",".join(G.AN_ORDER))
    s.add_argument("--k", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "subsets":
        out = G.make_subsets(); (G.OUT / "subsets.json").write_text(json.dumps(out, indent=1))
        (G.OUT / "anchor_uids.txt").write_text("\n".join(u for an in G.AN_ORDER for u in out["anchor"][an]) + "\n"); return
    dict(measure=cmd_measure, r1recon=cmd_r1recon, metrics=cmd_metrics, summary=cmd_summary, figs=cmd_figs, repstats=cmd_repstats)[a.cmd](a) \
        if a.cmd in ("measure", "r1recon", "metrics", "summary", "figs", "repstats") else \
        dict(**{"verify-cache": cmd_verify_cache, "select-tau": cmd_select_tau, "r1subset": cmd_r1subset, "blocks": cmd_blocks,
                "betti": cmd_betti})[a.cmd](a)


if __name__ == "__main__":
    main()
