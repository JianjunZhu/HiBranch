#!/usr/bin/env python3
"""G11 第一段：生成缺陷审计（用户 10-30 对 G9-1a 画廊的意见；EXPERIMENT_LOG §82.42.161 起）。只读已落盘产物，CPU，不采样，不读 Test。

两个层面，同一套缺陷量：
  code ：码层（解码锚点 C / R / owner / t + 父指针 par + token）。生成 = 采样目录的 diag/<sid>.npz（g4_sample.decode_case 写的，病人坐标 mm，
         轴序 zyx，供体网格）；真实 = R12s_B4 码库 token + 本例量化位姿，经同一条 build_rr → anchors（= L0，与 g10_val._real_job 相同）。
         另算局部系（根坐标系 Fr）里的量：根分支弦与 e_x 的夹角（真实按定义 ≈ 0；见诊断报告 §4(c)）。
  mask ：掩膜层（gen_eval 的 kimimaro 骨架 → skeleton_tree，根 = 最粗的末端分支），真实 = 库中原掩膜；可作用于任何方法（含 VesselTok）。
坐标统一转到 LPS（scripts/fig_orient.zyx_to_lps：真实用本例方向，生成用供体方向 = 画廊的方向链）：X = 患者左，Y = 患者后，Z = 头侧。

缺陷量（每棵树；多根解剖取最大根树为「主树」，另报两树的相对布局）：
  root_L       根分支弧长（mm）；root_rel = root_L / 主树沿 S 的外框；root_str = 弦 / 弧（直度）；root_tilt = 根弦与 S 轴夹角（度，取 0–90）
  root_dev     （code）局部系里根弦与 e_x 的夹角（度）
  bal_nb / bal_nt / bal_len / bal_vol   根的两大子树（按子树总长排序）的分支数 / 末端数 / 总长 / 体积（Σ π r² L）之比 min / max（1 = 完全平衡）
  lr_len       以根分支末端（主分叉点）的 X 为中线，主树总长落在患者左 / 右的比 min / max
  lr_side      两大子树的质心是否分处中线两侧（1 / 0）
  carina       两大子树起始方向的夹角（度）
  ls_n         长直段个数：弧长 > LS_L（mm，按解剖）且 弦 / 弧 > LS_S 的分支（末端分支除外——只数两端都接分叉的内部段）；ls_any = ls_n > 0
  ls_n_all     同上但含末端分支
  n_loop       （mask）骨架环数；b0 连通分量数
  cc_dx / cc_dz（冠脉）两大树质心之差（大树 − 小树）在 LPS 的 X / Z 分量（mm）；cc_ang = 该向量与 +X（患者左）的夹角
子命令：
  code --set NAME=SPEC ...   SPEC = gen:<目录>（读 diag + samples jsonl 的 donor）| real:<Train|Val>[:sel_ref]
  mask --set NAME=SPEC ...   SPEC = gen:<目录>（u_sample/masks）| real:<Train|Val>[:sel_ref]
  输出 outputs/gen11/audit/<层>_<NAME>.pkl（{sid: dict}）。
  table：读全部 pkl，按解剖给发生率 / 中位 / KS（对指定真实参照）→ outputs/gen11/audit/table_<tag>.{md,json}
解释器 nnunet_v4（code）/ baselines（mask，需 kimimaro、cc3d）。
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr")); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs/gen11/audit"
CODE_BANK = ROOT / "outputs/gen4/bank_R12s_B4"
POSE_FILE = ROOT / "outputs/gen5/pose_model/pose_model.pkl"
AN4 = ("airway", "pulmonary", "coronary", "liver")
LS_L = dict(airway=40.0, pulmonary=60.0, coronary=40.0, liver=60.0, cerebral=40.0, aorta=80.0, mesenteric=60.0)
LS_S = 0.99
TRUNK_F = 0.1


# ------------------------------------------------------------------------------------------------
# 共用：由分支折线 + 父指针算缺陷量
# ------------------------------------------------------------------------------------------------
def _ang(u, v):
    u = np.asarray(u, float); v = np.asarray(v, float); nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1, 1))))


def tree_metrics(P, r, par, an, roots=None):
    """P：每分支折线（LPS mm，起点在近端）；r：每分支平均半径（mm）；par：父指针（-1 = 根）。→ dict。"""
    n = len(P); par = np.asarray(par, np.int64)
    L = np.array([float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0 for p in P])
    ch = np.array([float(np.linalg.norm(p[-1] - p[0])) if len(p) > 1 else 0.0 for p in P])
    kids = [[] for _ in range(n)]
    for i in range(n):
        if par[i] >= 0:
            kids[par[i]].append(i)
    order = []; st = [i for i in range(n) if par[i] < 0]
    while st:
        b = st.pop(); order.append(b); st.extend(kids[b])
    rootof = np.full(n, -1)
    for b in order:
        rootof[b] = b if par[b] < 0 else rootof[par[b]]
    vol = np.pi * np.asarray(r) ** 2 * L
    # 子树累计
    sub_nb = np.ones(n); sub_nt = np.array([1.0 if not kids[i] else 0.0 for i in range(n)]); sub_len = L.copy(); sub_vol = vol.copy()
    cen = np.array([p.mean(0) * max(l, 1e-9) for p, l in zip(P, L)]); sub_cw = cen.copy(); sub_w = np.maximum(L, 1e-9).copy()
    for b in reversed(order):
        if par[b] >= 0:
            q = par[b]; sub_nb[q] += sub_nb[b]; sub_nt[q] += sub_nt[b]; sub_len[q] += sub_len[b]; sub_vol[q] += sub_vol[b]; sub_cw[q] += sub_cw[b]; sub_w[q] += sub_w[b]
    rts = [i for i in range(n) if par[i] < 0] if roots is None else list(roots)
    rts = sorted(rts, key=lambda i: -sub_len[i]); R0 = rts[0]
    out = dict(n_branch=n, n_root=len(rts))
    # 主干：从根往下，只要次大子树 < TRUNK_F × 最大子树（小分支挂在干上），就把最大子树的首段并入主干
    trunk = [R0]
    while True:
        ks_ = sorted(kids[trunk[-1]], key=lambda i: -sub_len[i])
        if len(ks_) >= 1 and (len(ks_) == 1 or sub_len[ks_[1]] < TRUNK_F * sub_len[ks_[0]]) and len(trunk) < 6:
            trunk.append(ks_[0])
        else:
            break
    pr = np.concatenate([P[i] for i in trunk]); out["trunk_n"] = len(trunk); out["root_L"] = float(L[trunk].sum())
    out["root_str"] = float(np.linalg.norm(pr[-1] - pr[0]) / out["root_L"]) if out["root_L"] > 0 else np.nan
    out["root0_L"] = L[R0]; out["root0_str"] = ch[R0] / L[R0] if L[R0] > 0 else np.nan
    out["trunk_v"] = (pr[-1] - pr[0]).astype(np.float32); a = _ang(pr[-1] - pr[0], [0, 0, 1]); out["root_tilt"] = min(a, 180 - a) if np.isfinite(a) else np.nan
    a0 = _ang(P[R0][-1] - P[R0][0], [0, 0, 1]); out["root0_tilt"] = min(a0, 180 - a0) if np.isfinite(a0) else np.nan
    mine = np.flatnonzero(rootof == R0); allp = np.concatenate([P[i] for i in mine])
    out["ext_S"] = float(np.ptp(allp[:, 2])); out["root_rel"] = out["root_L"] / max(out["ext_S"], 1e-6)
    out["tree_len"] = float(L[mine].sum()); out["ext"] = np.ptp(allp, axis=0)
    TE = trunk[-1]; ks = sorted(kids[TE], key=lambda i: -sub_len[i])
    if len(ks) >= 2:
        A, B = ks[0], ks[1]
        for key, arr in (("nb", sub_nb), ("nt", sub_nt), ("len", sub_len), ("vol", sub_vol)):
            out["bal_" + key] = float(min(arr[A], arr[B]) / max(arr[A], arr[B], 1e-9))
        x0 = pr[-1][0]; cA = sub_cw[A] / sub_w[A]; cB = sub_cw[B] / sub_w[B]
        out["lr_side"] = float(np.sign(cA[0] - x0) != np.sign(cB[0] - x0))
        dA = P[A][min(len(P[A]) - 1, max(1, len(P[A]) // 3))] - P[A][0]; dB = P[B][min(len(P[B]) - 1, max(1, len(P[B]) // 3))] - P[B][0]
        out["split_v"] = (cA - cB).astype(np.float32); out["carina"] = _ang(dA, dB); v = cA - cB; a_ = _ang(v, [1, 0, 0]); out["split_ang"] = min(a_, 180 - a_)
        out["split_dz"] = float(abs(v[2]) / max(np.linalg.norm(v), 1e-9))
        lw = np.array([P[i].mean(0)[0] for i in mine]); lft = float(L[mine][lw > x0].sum()); rgt = float(L[mine][lw <= x0].sum())
        out["lr_len"] = min(lft, rgt) / max(lft, rgt, 1e-9)
        out["third"] = float(sub_len[ks[2]] / sub_len[R0]) if len(ks) >= 3 else 0.0
        out["trunk_side"] = float(sum(sub_len[c] for i in trunk[:-1] for c in kids[i] if c not in trunk) / sub_len[R0])
    else:
        for k in ("bal_nb", "bal_nt", "bal_len", "bal_vol", "lr_side", "carina", "lr_len", "third", "trunk_side", "split_ang", "split_dz"):
            out[k] = np.nan
    s = np.where(L > 0, ch / np.maximum(L, 1e-9), 0)
    internal = np.array([len(kids[i]) > 0 for i in range(n)])
    hit = (L > LS_L[an]) & (s > LS_S); hit[trunk] = False
    out["ls_n"] = int((hit & internal).sum()); out["ls_n_all"] = int(hit.sum()); out["ls_any"] = float(out["ls_n"] > 0)
    out["ls_maxL"] = float(L[hit].max()) if hit.any() else 0.0
    out["br_L"] = L.astype(np.float32); out["br_s"] = s.astype(np.float32); out["br_int"] = internal
    rid = [i for i in range(n) if par[i] < 0] if roots is None else list(roots)       # 按身份（码流顺序：第一个根 = 锚点根，冠脉多为左冠）
    if len(rid) >= 2:
        v = sub_cw[rid[0]] / sub_w[rid[0]] - sub_cw[rid[1]] / sub_w[rid[1]]; out.update(ccid_x=float(v[0]), ccid_y=float(v[1]), ccid_z=float(v[2]))
    if len(rts) >= 2:
        R1 = rts[1]; c0 = sub_cw[R0] / sub_w[R0]; c1 = sub_cw[R1] / sub_w[R1]; v = c0 - c1
        out.update(cc_dx=float(v[0]), cc_dy=float(v[1]), cc_dz=float(v[2]), cc_ang=_ang(v, [1, 0, 0]), cc_frac=float(sub_len[R0] / sub_len[rts].sum()))
    return out


# ------------------------------------------------------------------------------------------------
# code 层
# ------------------------------------------------------------------------------------------------
def anchors_to_branches(C, R, own, t, n, K):
    P, r = [], []
    for b in range(n):
        q = own == b
        if q.sum() == 0:
            P.append(np.zeros((1, 3))); r.append(0.0); continue
        o = np.argsort(t[q]); P.append(C[q][o]); r.append(float(np.median(R[q][o])) / K)
    return P, np.asarray(r)


def local_root_dev(tok, par, an):
    import g4_common as G4, r12n_common as RN
    z, sb, _ = G4.split_tok(tok, par); D = RN.decode(z, par, sb, an, G4.VARIANT).reshape(len(par), 4, 3)
    out = []
    for i in np.flatnonzero(np.asarray(par) < 0):
        out.append(_ang(D[i, 0] - D[i, 3], [1, 0, 0]))
    return out


FIX = ""
_PM = None


def rot_min(a, b):
    """把单位向量 a 转到 b 的最小旋转矩阵（列向量约定 R @ a = b）。"""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(a @ b)
    if c < -0.999999:
        ax = np.cross(a, [0, 1, 0]) if abs(a[1]) < 0.9 else np.cross(a, [0, 0, 1]); ax /= np.linalg.norm(ax)
        return 2 * np.outer(ax, ax) - np.eye(3)
    Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + Vx + Vx @ Vx / (1 + c)


def gen_fixed(an, rec, par, tok, K, fix):
    """反事实：重建本样本的位姿（同种子），按 fix 改局部系里的曲线后重新解码锚点。fix = rootalign：整树绕根起点最小旋转，使根弦对齐 e_x。"""
    global _PM
    if "--gpu" not in sys.argv:
        sys.argv += ["--gpu", "cpu"]
    import g5_sample as S5, g4_common as G4, g5_pose_model as PMm
    if _PM is None:
        _PM = PMm.PoseModel.load(POSE_FILE)
    ai = S5.C1.AN_ORDER.index(an); pose = _PM.sample(an, rec["stratum"], S5.rng_of(rec["seed"], ai, S5.TAG_P))
    base = S5.rep_with_pose(G4.load_rep(rec["donor"], "os2s2"), pose)
    z, sb, _ = G4.split_tok(tok, par); rr = G4.build_rr(par, z, sb, an, base, False)
    if fix == "rootalign":
        Dc = np.asarray(rr["curve"], np.float64).reshape(len(par), 4, 3); r0 = int(np.flatnonzero(np.asarray(par) < 0)[0])
        Rm = rot_min(Dc[r0, 0] - Dc[r0, 3], np.array([1.0, 0, 0])); Dc = Dc @ Rm.T; rr["curve"] = Dc.reshape(len(par), 12)
    if fix in ("rootonly", "g11b"):                                                  # 只转根分支（绕其起点，使弦对齐 e_x），子孙整体平移到新的根末端
        Dc = np.asarray(rr["curve"], np.float64).reshape(len(par), 4, 3); par_ = np.asarray(par)
        for r0 in np.flatnonzero(par_ < 0)[:1]:
            Rm = rot_min(Dc[r0, 0] - Dc[r0, 3], np.array([1.0, 0, 0])); old_end = Dc[r0, 0].copy()
            Dc[r0] = (Dc[r0] - Dc[r0, 3]) @ Rm.T + Dc[r0, 3]; delta = Dc[r0, 0] - old_end
            sub = np.zeros(len(par_), bool); sub[r0] = True
            for i in range(len(par_)):                                               # 码流顺序：父在子前
                if par_[i] >= 0 and sub[par_[i]]:
                    sub[i] = True
            sub[r0] = False; Dc[sub] += delta
        rr["curve"] = Dc.reshape(len(par), 12)
    if fix == "g11b":                                                                # G11b：根弦约束之后加采样期布局先验
        import g11b_layout as LB, fig_orient as FO
        rr["curve"] = LB.apply(rr["curve"], rr, par, an, K, FO.zyx_to_lps(rec["donor"]))
    C, R, own, t = G4.anchors(rr, K)
    return C, R, np.asarray(own), np.asarray(t), rr


def code_one(args):
    kind, an, sid, src, ruid, rec = args
    try:
        import fig_orient as FO
        if kind == "gen":
            d = np.load(src, allow_pickle=True); C, R, own, t, par, K = d["C"], d["R"], d["owner"], d["t"], d["par"], float(d["K"]); tok = d["tok_sample"]
            if FIX:
                C, R, own, t, rr = gen_fixed(an, rec, par, tok.astype(np.float64), K, FIX)
                Dc = np.asarray(rr["curve"]).reshape(len(par), 4, 3); r0 = int(np.flatnonzero(np.asarray(par) < 0)[0])
        else:
            import g4_common as G4, g10_val as GV
            b = np.load(src); par = b["par"].astype(np.int64); tok = np.concatenate([b["z"], b["logsb"][:, None], b["u"]], 1).astype(np.float64)
            K = 3.0; rep = G4.load_rep(sid, "os2s2"); C, R, own, t = GV.geom(par, tok, an, rep, K)
        M = FO.zyx_to_lps(ruid); Cl = np.asarray(C, float) @ M.T
        P, r = anchors_to_branches(Cl, np.asarray(R), np.asarray(own), np.asarray(t), len(par), K)
        m = tree_metrics(P, r, par, an)
        dev = local_root_dev(tok, par, an) if not (kind == "gen" and FIX) else [_ang(Dc[r0, 0] - Dc[r0, 3], [1, 0, 0])]
        m["root_dev"] = float(dev[0]) if dev else np.nan; m["root_dev_max"] = float(np.nanmax(dev)) if dev else np.nan
        m.update(an=an, sid=sid, ruid=ruid, ds=ruid.split("__")[0])
        return sid, m
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return sid, dict(error=repr(e)[:200], tb=traceback.format_exc()[-400:], an=an)


def real_uids(split, sub):
    import g0_common as G
    if sub == "sel_ref":
        import g1_common as C1
        return {an: list(C1.load_split()["sel_ref"][an]) for an in AN4}
    if sub.startswith("pool"):                                                      # Train 排除 sel_ref 的固定随机子集（每解剖 n 例，种子 20261030）
        import g1_common as C1
        n = int(sub[4:]); sel = C1.load_split()["sel_ref"]; out = {}
        for k, an in enumerate(AN4):
            us = [u for u in G.by_anat(split)[an] if u not in set(sel[an])]
            rng = np.random.default_rng(20261030 + k); out[an] = [us[i] for i in sorted(rng.choice(len(us), min(n, len(us)), replace=False))]
        return out
    return {an: G.by_anat(split)[an] for an in AN4}


def gen_records(d):
    out = {}
    for f in sorted(Path(d).glob("samples_s*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); out[r["sid"]] = r
    return out


def jobs_of(spec, layer):
    kind, rest = spec.split(":", 1)
    if kind == "gen":
        d = ROOT / rest; recs = gen_records(d); J = []
        for sid, r in recs.items():
            an = r.get("an") or sid.split("_")[1]
            if an not in AN4:
                continue
            ruid = r.get("uid") or r.get("donor") or r.get("render_uid")
            if layer == "code":
                f = d / "diag" / f"{sid}.npz"
                if not f.exists():
                    continue
            else:
                f = d / "u_sample" / "masks" / f"{sid}.npz"
                if not f.exists():
                    continue
            J.append(("gen", an, sid, str(f), ruid, dict(seed=r.get("seed"), stratum=r.get("stratum"), donor=r.get("donor"), uid=r.get("uid"))))
        return J
    split, *sub = rest.split(":"); sub = sub[0] if sub else ""
    U = real_uids(split, sub); J = []
    for an, us in U.items():
        for u in us:
            if layer == "code":
                f = CODE_BANK / split / f"{u}.npz"
                if not f.is_file():
                    raise FileNotFoundError(f"Missing reference code {f}")
                J.append(("real", an, u, str(f), u, None))
            else:
                J.append(("real", an, u, "bank", u, None))
    return J


# ------------------------------------------------------------------------------------------------
# mask 层
# ------------------------------------------------------------------------------------------------
SKEL_DIR = None
SKEL_CACHE = OUT / "skel_cache"


def _cache_path(kind, sid, src):
    """骨架缓存按掩膜文件的真实路径（符号链接解析后）取键：拼合臂与原目录共用同一份缓存。"""
    import hashlib
    key = f"real__{sid}" if kind == "real" else hashlib.sha1(os.path.realpath(src).encode()).hexdigest()[:20] + "__" + sid
    return SKEL_CACHE / f"{key}.pkl"


def mask_one(args):
    kind, an, sid, src, ruid, _ = args
    cf = _cache_path(kind, sid, src) if SKEL_DIR is not None else None
    if cf is not None and cf.exists():
        c = pickle.load(open(cf, "rb"))
        m = tree_metrics(c["P"], c["r"], c["par"], an); m.update(c["extra"]); return sid, m
    try:
        import cc3d
        from scipy import ndimage as ndi
        import gen_eval as GE, g0_common as G, fig_orient as FO
        if kind == "real":
            Pm, sp = G.bank_mask(sid); lo = np.zeros(3)
        else:
            Pm, z = G.read_mask(src); sp = z["spacing"].astype(np.float64); lo = np.asarray(z["lo"], float) if "lo" in z.files else np.zeros(3)
        if not Pm.any():
            return sid, dict(error="空掩膜", an=an, empty=True)
        F = ndi.binary_fill_holes(Pm); lab = cc3d.connected_components(F.astype(np.uint8), connectivity=26); cnt = np.bincount(lab.ravel()); cnt[0] = 0
        b0 = int((cnt > 0).sum()); big = np.argsort(-cnt)
        V, E, rad = GE.kimi(F, sp)
        if len(V) < 2:
            return sid, dict(error="骨架空", an=an)
        vi = np.clip(np.round(V / sp).astype(np.int64), 0, np.array(F.shape) - 1); lv = lab[vi[:, 0], vi[:, 1], vi[:, 2]]
        M = FO.zyx_to_lps(ruid); res = {}
        comps = [c for c in big[:2] if cnt[c] > 0]
        trees = []
        for c in comps:
            keep = lv == c
            if keep.sum() < 2:
                continue
            new = np.full(len(V), -1, np.int64); new[keep] = np.arange(int(keep.sum()))
            Ec = E[keep[E[:, 0]] & keep[E[:, 1]]]; Ec = new[Ec]
            T = GE.skeleton_tree(V[keep], Ec, rad[keep], sp)
            if T is None:
                continue
            trees.append((c, T))
        if not trees:
            return sid, dict(error="骨架树空", an=an)
        # 主树（最大分量）
        c0, T = trees[0]; br = T["br"]; idx = {d["b"]: k for k, d in enumerate(br)}
        # 父指针：由 BFS 顺序重建（skeleton_tree 的 br 按 BFS 顺序，gen 字段 = 代数）——用端点邻接找父
        P = [(np.asarray(d["P"]) @ M.T) for d in br]; r = np.array([d["rbar"] for d in br])
        par = _parents(br)
        nb_main = len(br)
        if an == "coronary" and len(trees) >= 2:
            c1, T1 = trees[1]; br1 = T1["br"]; P1 = [(np.asarray(d["P"]) @ M.T) for d in br1]; par1 = _parents(br1)
            P = P + P1; r = np.r_[r, [d["rbar"] for d in br1]]; par = np.r_[par, np.where(par1 >= 0, par1 + nb_main, -1)]
        extra = dict(an=an, sid=sid, ruid=ruid, ds=ruid.split("__")[0], b0=b0, n_loop=int(T["n_loop"]) + (int(trees[1][1]["n_loop"]) if an == "coronary" and len(trees) >= 2 else 0),
                     n_burr=int(T["n_burr"]), largest_frac=float(cnt[big[0]] / cnt.sum()), n_vox=int(cnt.sum()))
        if cf is not None:
            cf.parent.mkdir(parents=True, exist_ok=True); tmp = cf.with_suffix(".tmp")
            pickle.dump(dict(P=[x.astype(np.float32) for x in P], r=np.asarray(r, np.float32), par=np.asarray(par), extra=extra), open(tmp, "wb")); tmp.replace(cf)
        m = tree_metrics(P, r, par, an); m.update(extra)
        return sid, m
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return sid, dict(error=repr(e)[:200], tb=traceback.format_exc()[-400:], an=an)


def _parents(br):
    """skeleton_tree 的 br（BFS 顺序，折线从近端到远端）→ 父指针：子分支起点 = 某个已出现分支的终点。"""
    par = np.full(len(br), -1, np.int64); ends = {}
    for k, d in enumerate(br):
        s0 = tuple(np.round(d["P"][0], 3))
        if k > 0:
            par[k] = ends.get(s0, -1)
            if par[k] < 0:                                                           # 平滑改了端点：退回最近的已出现终点
                best, bd = -1, np.inf
                for j in range(k):
                    dd = np.linalg.norm(br[j]["P"][-1] - d["P"][0])
                    if dd < bd:
                        best, bd = j, dd
                par[k] = best
        ends[tuple(np.round(d["P"][-1], 3))] = k
    return par


# ------------------------------------------------------------------------------------------------
def cmd_run(a, layer):
    global FIX, SKEL_DIR; FIX = a.fix
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    fn = code_one if layer == "code" else mask_one
    for s in a.set:
        name, spec = s.split("=", 1); f = OUT / f"{layer}{('_' + FIX) if FIX else ''}_{name}.pkl"
        SKEL_DIR = (OUT / "skel" / name) if layer == "mask" else None
        old = pickle.load(open(f, "rb")) if f.exists() else {}
        J = [j for j in jobs_of(spec, layer) if a.recompute or j[2] not in old or "error" in old[j[2]]]
        if a.anat:
            J = [j for j in J if j[1] in a.anat.split(",")]
        if a.limit:
            J = J[:a.limit]
        t0 = time.monotonic(); print(f"[{layer}] {name} {spec}：{len(J)} 例（已有 {len(old)}）", flush=True)
        res = dict(old)
        with Pool(a.workers, maxtasksperchild=20) as pool:
            for k, (sid, m) in enumerate(pool.imap_unordered(fn, J, chunksize=1)):
                res[sid] = m
                if (k + 1) % 100 == 0:
                    pickle.dump(res, open(f, "wb")); print(f"  {k + 1}/{len(J)} {time.monotonic() - t0:.0f}s", flush=True)
        pickle.dump(res, open(f, "wb"))
        bad = sum("error" in v for v in res.values()); print(f"[{layer}] {name} 完成 {len(res)}，失败 {bad}，{time.monotonic() - t0:.0f}s", flush=True)


SCAL = ("root_L", "root_rel", "root_str", "root_tilt", "root_dev", "bal_nb", "bal_nt", "bal_len", "bal_vol", "lr_len", "lr_side", "carina",
        "ls_n", "ls_any", "n_loop", "b0", "cc_dx", "cc_dz", "cc_ang", "cc_frac", "third")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["code", "mask", "table"]); ap.add_argument("--layer", default="code"); ap.add_argument("--ref", default="realtrain")
    ap.add_argument("--ref-excl", default="realsel"); ap.add_argument("--pairs", default=""); ap.add_argument("--tag", default="x"); ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--fix", default="", help="code 层反事实：rootalign"); ap.add_argument("--recompute", action="store_true"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--anat", default=""); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); global FIX; FIX = a.fix
    if a.cmd == "table":
        a.anat = a.anat or ",".join(AN4); return cmd_table(a)
    cmd_run(a, a.cmd)



# ------------------------------------------------------------------------------------------------
# table：缺陷发生率 + KS（阈值取参照真实集的分位；预先写定：单侧 1 % / 99 %）
# ------------------------------------------------------------------------------------------------
RULES = {
    "airway": [("拓扑不对称", "bal_nt", "lo"), ("长度不对称", "bal_len", "lo"), ("左右方向异常", "split_knn", "hi"), ("主干方向异常", "trunk_knn", "hi"),
               ("主干过短", "root_rel", "lo"), ("主干弯", "root_str", "lo"), ("尺度过大", "ext_max", "hi")],
    "pulmonary": [("拓扑不对称", "bal_nt", "lo"), ("长度不对称", "bal_len", "lo"), ("左右方向异常", "split_knn", "hi"), ("主干方向异常", "trunk_knn", "hi"),
                  ("左右总长不平衡", "lr_len", "lo"), ("尺度过大", "ext_max", "hi")],
    "coronary": [("两树相对方位异常", "cc_knn", "hi"), ("两树相对方位异常（按身份）", "ccid_knn", "hi"), ("两树过远", "ccid_dist", "hi"), ("两树过近", "ccid_dist_neg", "hi"),
                 ("主树尺度过大", "ext_max", "hi"), ("主树方向异常", "trunk_knn", "hi"), ("长直桥段", "bridge", "hi"), ("拓扑不对称", "bal_nt", "lo")],
    "liver": [("拓扑不对称", "bal_nt", "lo"), ("长度不对称", "bal_len", "lo"), ("左右方向异常", "split_knn", "hi"), ("主干方向异常", "trunk_knn", "hi"),
              ("尺度过大", "ext_max", "hi")],
}
KNN = 5
# 掩膜层只用与根的认定无关、骨架噪声影响小的规则（真实掩膜骨架的「根」= 最粗末端分支，常不是解剖主干；长直段会被接触点切碎）
MASK_RULES = {
    "airway": [("拓扑不对称", "bal_nt", "lo"), ("长度不对称", "bal_len", "lo"), ("左右方向异常", "split_knn", "hi"), ("左右总长不平衡", "lr_len", "lo"),
               ("尺度过大", "ext_max", "hi")],
    "pulmonary": [("拓扑不对称", "bal_nt", "lo"), ("长度不对称", "bal_len", "lo"), ("左右方向异常", "split_knn", "hi"), ("左右总长不平衡", "lr_len", "lo"),
                  ("尺度过大", "ext_max", "hi")],
    "coronary": [("两树相对方位异常", "cc_knn", "hi"), ("两树过远", "cc_dist", "hi"), ("两树过近", "cc_dist_neg", "hi"), ("主树尺度过大", "ext_max", "hi"),
                 ("拓扑不对称", "bal_nt", "lo"), ("主树跨中线", "lr_len", "hi")],
    "liver": [("拓扑不对称", "bal_nt", "lo"), ("长度不对称", "bal_len", "lo"), ("左右方向异常", "split_knn", "hi"), ("尺度过大", "ext_max", "hi")],
}
Q_LO, Q_HI = 0.01, 0.99
KS_KEYS = ("bal_nt", "bal_len", "split_knn", "trunk_knn", "split_dz", "lr_len", "root_rel", "root_tilt", "root_str", "carina", "cc_knn", "ccid_knn", "ccid_dist", "cc_dist", "ext_max", "cc_dz", "bridge", "n_loop", "b0")


def _unit(v):
    v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-9)


def _knn_ang(v, ref, signed=True, self_idx=None):
    """v 与参照方向集 ref (N, 3)（单位向量）的第 KNN 近夹角（度）；signed = False 时按 ±v 取小。"""
    c = ref @ _unit(v)
    if not signed:
        c = np.abs(c)
    a = np.degrees(np.arccos(np.clip(c, -1, 1)))
    if self_idx is not None:
        a = np.delete(a, self_idx)
    return float(np.partition(a, KNN - 1)[KNN - 1]) if len(a) >= KNN else np.nan


def _vec(m, key, k):
    if key == "cc":
        return np.array([m["cc_dx"], m["cc_dy"], m["cc_dz"]]) if "cc_dx" in m else None
    if key == "ccid":
        return np.array([m["ccid_x"], m["ccid_y"], m["ccid_z"]]) if "ccid_x" in m else None
    return m.get(k)


def _refvecs(R):
    out = {}
    for key, k in (("split", "split_v"), ("trunk", "trunk_v"), ("cc", None), ("ccid", None)):
        V, ids = [], []
        for m in R:
            v = _vec(m, key, k)
            if v is not None and np.all(np.isfinite(v)) and np.linalg.norm(v) > 1e-6:
                V.append(_unit(v)); ids.append(m["sid"])
        out[key] = (np.array(V).reshape(-1, 3), {u: i for i, u in enumerate(ids)})
    return out


def _derive(ms, an, refv, br_thr):
    for m in ms:
        for key, k, sg in (("split", "split_v", False), ("trunk", "trunk_v", True), ("cc", None, True), ("ccid", None, True)):
            v = _vec(m, key, k)
            V, ix = refv[key]
            if v is not None and len(V) > KNN and np.linalg.norm(v) > 1e-6:
                m[key + "_knn"] = _knn_ang(v, V, sg, ix.get(m["sid"]))
        if "ccid_x" in m:
            dd = float(np.linalg.norm([m["ccid_x"], m["ccid_y"], m["ccid_z"]])); m["ccid_dist"] = dd; m["ccid_dist_neg"] = -dd
        if "cc_dx" in m:
            dd = float(np.linalg.norm([m["cc_dx"], m["cc_dy"], m["cc_dz"]])); m["cc_dist"] = dd; m["cc_dist_neg"] = -dd
        if "ext" in m:
            m["ext_max"] = float(np.max(m["ext"]))
        if "br_L" in m:
            m["bridge"] = int(((m["br_L"] > br_thr) & (m["br_s"] > LS_S) & m["br_int"]).sum())
    return ms


def load_set(layer, name, an):
    f = OUT / f"{layer}_{name}.pkl"
    return [dict(m) for m in pickle.load(open(f, "rb")).values() if "error" not in m and m.get("an") == an]


def cmd_table(a):
    from scipy.stats import ks_2samp
    RULES_ = MASK_RULES if a.layer == "mask" else RULES
    pairs = [x.split("=") for x in a.pairs.split(",")]                              # 名=对照真实集名
    rep = {}; lines = [f"# G11 缺陷审计（{a.layer} 层；阈值 = 参照真实集 `{a.ref}` 的 {int(Q_LO * 100)} % / {int(Q_HI * 100)} % 分位，单侧）", ""]
    for an in a.anat.split(","):
        R = load_set(a.layer, a.ref, an)
        if a.ref_excl:
            ex = {m["sid"] for m in load_set(a.layer, a.ref_excl, an)}; R = [m for m in R if m["sid"] not in ex]
        ref_dir = _refvecs(R)
        bl = np.concatenate([m["br_L"][(m["br_s"] > LS_S) & m["br_int"]] for m in R if "br_L" in m]) if any("br_L" in m for m in R) else np.zeros(1)
        br_thr = float(np.quantile(bl, Q_HI)) if len(bl) else np.inf
        _derive(R, an, ref_dir, br_thr)
        thr = {}
        for zh, k, side in RULES_[an]:
            v = np.array([m.get(k, np.nan) for m in R], float); v = v[np.isfinite(v)]
            if k in ("root_rel", "root_L"):
                v = v[v > 0]                                                          # 零长根（分解退化）不进阈值
            thr[k] = float(np.quantile(v, Q_LO if side == "lo" else Q_HI)) if len(v) else np.nan
            if k == "bridge":
                thr[k] = 0.0
        rep[an] = dict(n_ref=len(R), thr=thr, bridge_L=br_thr, sets={})
        hdr = "| 集 | n | " + " | ".join(f"{zh}（{k} {'<' if s == 'lo' else '>'} {thr[k]:.3g}）" for zh, k, s in RULES_[an]) + " | 任一 |"
        lines += [f"## {an}（参照 n = {len(R)}；长直桥段 = 内部分支、弦 / 弧 > {LS_S}、弧长 > {br_thr:.1f} mm）", "", hdr, "|" + "---|" * (len(RULES_[an]) + 3)]
        ks_lines = []
        for name, refn in pairs:
            S = _derive(load_set(a.layer, name, an), an, ref_dir, br_thr)
            if not S:
                continue
            Rr = _derive(load_set(a.layer, refn, an), an, ref_dir, br_thr)
            row = {}; hits = np.zeros(len(S), bool)
            for zh, k, side in RULES_[an]:
                v = np.array([m.get(k, np.nan) for m in S], float); ok = np.isfinite(v)
                h = (v < thr[k]) if side == "lo" else (v > thr[k]); h &= ok; hits |= h; row[k] = float(h.mean())
            row["any"] = float(hits.mean())
            ks = {}
            for k in KS_KEYS:
                x = np.array([m.get(k, np.nan) for m in S], float); y = np.array([m.get(k, np.nan) for m in Rr], float)
                x, y = x[np.isfinite(x)], y[np.isfinite(y)]
                if len(x) > 3 and len(y) > 3:
                    ks[k] = float(ks_2samp(x, y).statistic)
            rep[an]["sets"][name] = dict(n=len(S), ref=refn, rate=row, ks=ks, flagged=[m["sid"] for m, h in zip(S, hits) if h])
            lines.append(f"| {name} | {len(S)} | " + " | ".join(f"{100 * row[k]:.1f}" for _, k, _ in RULES_[an]) + f" | **{100 * row['any']:.1f}** |")
            ks_lines.append(f"| {name}（对 {refn}） | " + " | ".join(f"{ks.get(k, np.nan):.2f}" for k in KS_KEYS) + " |")
        lines += ["", "KS（对同阶段真实）：", "", "| 集 | " + " | ".join(KS_KEYS) + " |", "|" + "---|" * (len(KS_KEYS) + 1)] + ks_lines + [""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"table_{a.tag}.md").write_text("\n".join(lines), encoding="utf-8"); json.dump(rep, open(OUT / f"table_{a.tag}.json", "w"), ensure_ascii=False, indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()


def migrate(names):
    """把旧的按集名缓存（skel/<集>/<sid>.pkl）迁到按真实路径的缓存。"""
    import shutil
    for nm_spec in names:
        nm, spec = nm_spec.split("=", 1)
        for j in jobs_of(spec, "mask"):
            old = OUT / "skel" / nm / f"{j[2]}.pkl"; new = _cache_path(j[0], j[2], j[3])
            if old.exists() and not new.exists():
                new.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(old, new)
