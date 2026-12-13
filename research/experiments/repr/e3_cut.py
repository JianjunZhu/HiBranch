#!/usr/bin/env python3
"""E3 子树补全的输入构造（reports/paper_design_cvpr2027.md §3 E3a；EXPERIMENT_LOG「E3」各节）。新文件，不改任何冻结文件。

规则（预登记 EXPERIMENT_LOG §E3 预登记；随机数与切断点清单冻结在 outputs/e3/cut/<split>/plan.json）：
  树 = os2s2 表征（码流编号 = 码库 B4 的 par；s_b = nr_common.s_b_of 过 float32）。深度：根分支 = 0。
  候选切断点 = 内部分支（有子分支）且深度 ≥ 2 且 s_b < 本树 s_b 的中位数。
  切断 = 删去该分支的全部后代（该分支本身保留为截桩，成为叶）。被删叶数 = 该分支子树内的叶数 lc；缺失比例 f = Σ lc / L。
  三档目标带：t10 = [5 %, 15 %]，t25 = [15 %, 35 %]，t50 = [35 %, 65 %]。每档：rng = default_rng([E3_SEED, 档号, 例序号])；
    目标 f* ~ U(带下沿, 带上沿)；候选随机排列后逐个尝试：与已选切断点无祖孙关系、且加入后 f ≤ 带上沿，则加入；f ≥ f* 即停。
    扫完仍 f < 带下沿 → 本例本档不可行（计数报告，不放宽规则）。单棵树常需多个切断点（气道 / 肺的远端细支很小）。
  掩膜：库中预处理后的掩膜 L（裁剪框）每个前景体素归到「到管面距离」d − r 最小的分支锚点（decode_graph_meta(os2s2 表征)，
    每体素取最近 8 个分支锚点比较；拼接锚点不参与），归属于被删分支的体素删去 → 残缺掩膜 Oraw；V_H = L ∧ 被删体素。
    残缺掩膜随后经与建库相同的预处理（keep_components → binary_fill_holes）得 O（实际输入）；预处理删掉的体素数单独记录。
  残缺例写入私有库（环境变量 ARBOR_BANK = data/e3_bank，不碰共享库）：<uid>~e3t<档>.npz（同 build_bank.one 的字段，
    裁剪框 = 原例的裁剪框，不重新裁剪）与 .rep_os2s2.npz（同 reencode_rep.one_os2s 的分解参数：configs/surface_split*.json 里的解剖按 (d, κ)，
    其余按 build_bank 的 DEG / KAPPA；oversample 2）。
  截桩在新分解里的识别：新树的叶分支中，远端点（r12n 曲线 D[b, 0]，病人系 = 裁剪框 mm）到原截桩中心线（三次 Bézier，64 点）距离最近者
    （同一叶不重复使用）；距离 ≤ 2·s_b(原截桩) + 1 体素才算识别成功，否则记 stub_fail（该截桩丢失：截桩在残缺掩膜的分解里消失，
    如与父分支合并或被骨架剪除；不进补全，计数报告）。近端点不要求一致（截桩可能与父段合并成更长的叶）。
    （10-29 小批量后改：原规则「远端点对远端点」因删去分叉区后骨架端点回缩，大量误判失败；改在建库全量之前、读任何补全结果之前。）
子命令：
  plan  --split sel_ref|val          切断点清单（只用码流 par 与 s_b，CPU）→ outputs/e3/cut/<split>/plan.json
  build --split ... [--workers N]   掩膜删除 + 私有库写入 + 截桩识别 → outputs/e3/cut/<split>/cases/<cid>.npz、cases.jsonl
  check --uids ...                  不切（f = 0）时私有库表征与共享库逐位相同的核对（等级 3）
解释器 nnunet_v4（CPU）。sel_ref ⊂ Train；Val 只在冻结之后读一次；不读 Test。
"""
import argparse, json, os, sys, time
from pathlib import Path

E3_BANK = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank')
os.environ["ARBOR_BANK"] = E3_BANK                                         # 必须在 import nr_common / common 之前
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                                                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr", "experiments/data_prep"):
    sys.path.insert(0, str(ROOT / _p))
import nr_common as NC                                                               # noqa: E402
import build_bank as BB                                                              # noqa: E402

SHARED = Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1'
OUT = ROOT / "outputs/e3/cut"
E3_SEED = 20261029
TIERS = {"t10": (0.05, 0.15), "t25": (0.15, 0.35), "t50": (0.35, 0.65)}
TIER_ID = {"t10": 0, "t25": 1, "t50": 2}
BANK_B4 = {"sel_ref": ROOT / "outputs/gen4/bank_R12s_B4/Train", "val": ROOT / "outputs/gen4/bank_R12s_B4/Val"}
CHOICE = [ROOT / "configs/surface_split.json", ROOT / "configs/surface_split_airway.json"]
GROUP_OF = {"coronary": "coronary", "aorta": "aorta", "mesenteric": "mesenteric", "airway": "airway"}   # = reencode_rep.GROUP_OF


def uids_of(split):
    import g1_common as C1
    if split == "sel_ref":
        sp = C1.load_split()["sel_ref"]
    elif split == "val":
        import g0_common as G
        sp = G.by_anat("Val")
    else:
        raise SystemExit("只允许 sel_ref / val（不读 Test）")
    return [(an, u) for an in C1.AN_ORDER for u in sp[an]]


def tree_info(par):
    par = np.asarray(par, np.int64); n = len(par); dep = np.zeros(n, np.int64)
    for i in range(n):
        dep[i] = dep[par[i]] + 1 if par[i] >= 0 else 0
    nch = np.bincount(par[par >= 0], minlength=n); lc = (nch == 0).astype(np.int64)
    for i in range(n - 1, -1, -1):                                                   # 码流编号父 < 子
        if par[i] >= 0:
            lc[par[i]] += lc[i]
    return dep, nch, lc


def descendants(par, roots):
    par = np.asarray(par, np.int64); n = len(par); mark = np.zeros(n, bool); rs = set(int(r) for r in roots)
    for i in range(n):                                                               # 父 < 子：一遍即可
        p = par[i]
        if p >= 0 and (mark[p] or int(p) in rs):
            mark[i] = True
    return mark


def plan_one(par, sb, tier, idx):
    dep, nch, lc = tree_info(par); L = int((nch == 0).sum()); med = float(np.median(sb))
    cand = np.nonzero((nch > 0) & (dep >= 2) & (sb < med))[0]
    lo, hi = TIERS[tier]; rng = np.random.default_rng([E3_SEED, TIER_ID[tier], idx]); tgt = float(rng.uniform(lo, hi))
    perm = rng.permutation(cand); chosen = []; f = 0.0; anc_cache = {}

    def anc(i):
        if i not in anc_cache:
            s = set(); p = par[i]
            while p >= 0:
                s.add(int(p)); p = par[p]
            anc_cache[i] = s
        return anc_cache[i]
    for c in perm:
        c = int(c)
        if any(c in anc(x) or x in anc(c) for x in chosen):
            continue
        if f + lc[c] / L > hi + 1e-12:
            continue
        chosen.append(c); f += lc[c] / L
        if f >= tgt:
            break
    ok = f >= lo - 1e-12
    return dict(cuts=sorted(chosen), frac=f, target=tgt, L=L, n_cand=int(len(cand)), feasible=bool(ok), removed_leaves=int(sum(lc[c] for c in chosen)),
                sb_median=med)


def cmd_plan(a):
    rows = []; lst = uids_of(a.split)
    for idx, (an, u) in enumerate(lst):
        b = np.load(BANK_B4[a.split] / f"{u}.npz"); par = b["par"].astype(np.int64); sb = b["sb"].astype(np.float64)
        for tier in TIERS:
            r = plan_one(par, sb, tier, idx); r.update(uid=u, an=an, idx=idx, tier=tier, cid=f"{u}~e3{tier}", nb=int(len(par))); rows.append(r)
    o = OUT / a.split; o.mkdir(parents=True, exist_ok=True)
    meta = dict(rule=__doc__.split("子命令：")[0], seed=E3_SEED, tiers=TIERS, split=a.split, n_uid=len(lst), time=time.strftime("%F %T"),
                script_sha256=sha(__file__), rows=rows)
    (o / "plan.json").write_text(json.dumps(meta, indent=0, ensure_ascii=False))
    for tier in TIERS:
        rs = [r for r in rows if r["tier"] == tier]; ok = [r for r in rs if r["feasible"]]
        by = {}
        for r in rs:
            by.setdefault(r["an"], [0, 0]); by[r["an"]][0] += 1; by[r["an"]][1] += r["feasible"]
        print(tier, f"可行 {len(ok)}/{len(rs)}", "均缺失比例 %.3f" % np.mean([r["frac"] for r in ok]), "切断点中位 %.0f" % np.median([len(r["cuts"]) for r in ok]),
              {k: f"{v[1]}/{v[0]}" for k, v in by.items()}, flush=True)


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
def os2s2_params(an):
    ch = {}
    for f in CHOICE:
        ch.update(json.loads(Path(f).read_text()))
    c = ch.get(GROUP_OF.get(an, ""), None)
    return (int(c["d"]), (None if c["kappa"] is None else float(c["kappa"]))) if c is not None else (BB.DEG[an], BB.KAPPA.get(an))


def build_from_mask(mk_raw, sp, uid, ds, an, base, n_pts=60000):
    """= build_bank.one 第 69–101 行（掩膜已在原例裁剪框内；不重新裁剪）+ reencode_rep.one_os2s 的分解（不做与基准版本的断言）。
    → (主 npz dict, os2s2 旁路 dict, 预处理后掩膜)。"""
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    from skimage.measure import marching_cubes
    from tree_reconstruct import keep_components
    from tree_graph import build_anchor_graph
    from graph_rep import encode_anchor_graph, extra_edge_bits
    from prep_treebank import anchor_features, build
    from gate_g1g2 import mesh_distance
    t0 = time.monotonic()
    mk = ndi.binary_fill_holes(keep_components(mk_raw))
    ein = ndi.distance_transform_edt(mk, sampling=sp); eout = ndi.distance_transform_edt(~mk, sampling=sp)
    skel = skeletonize(mk, method="lee").astype(bool)
    G = build_anchor_graph(skel, ein, sp, 1.0, 2.0); C, R = G["C"].astype(np.float64), G["R"].astype(np.float64)
    rep, _ = encode_anchor_graph(C, R / 2.0, G["E_all"], deg=BB.DEG[an], rdeg=1, basis="bern", split_len_r=BB.KAPPA.get(an))
    flat = [np.asarray(g, np.int64).reshape(-1, 2) for g in rep["junc"]]; offs = np.cumsum([0] + [len(f) for f in flat]).astype(np.int64)
    F, centroid, scale = anchor_features(C, R)
    out = dict(uid=uid, ds=ds, anatomy=an, case=str(base["case"]), subject=str(base["subject"]), split="Val",
               curve=rep["curve"].astype(np.float32), rprof=rep["rprof"].astype(np.float32), arity=rep["arity"], parent_idx=rep["parent_idx"], n_anchor=rep["n_anchor"],
               root_pos=rep["root_pos"], root_frame=rep["root_frame"], deg=np.int64(rep["deg"]), rdeg=np.int64(rep["rdeg"]), basis=rep["basis"],
               n_branch=np.int64(rep["n_branch"]), junc_flat=(np.concatenate(flat) if flat else np.zeros((0, 2), np.int64)), junc_off=offs,
               extra=rep["extra"], extra_bits=np.float64(extra_edge_bits(rep["n_branch"], len(rep["extra"]))),
               n_components=np.int64(rep["n_components"]), n_isolated=np.int64(rep["n_isolated"]), n_cuts=np.int64(rep["n_cuts"]),
               C=C.astype(np.float32), R=R.astype(np.float32), E_all=G["E_all"].astype(np.int32), F=F, centroid=centroid, scale=np.float32(scale),
               spacing=np.asarray(base["spacing"]), voxel_mm=np.float32(np.mean(sp)), n_foreground=np.int64(mk.sum()),
               crop_lo=np.asarray(base["crop_lo"]), crop_shape=np.asarray(mk.shape, np.int64), full_shape=np.asarray(base["full_shape"]),
               mask_bits=np.packbits(mk.ravel()))
    sdf = (eout - ein).astype(np.float32)
    P, y, idx, wgt, off, rad = build(sdf, sp, C, R, n_pts)
    verts, faces, _, _ = marching_cubes(mk.astype(np.uint8), level=0.5, spacing=tuple(sp))
    dist = mesh_distance(verts.astype(np.float64), faces.astype(np.int64), P.astype(np.float64))
    inside = ndi.map_coordinates(mk.astype(np.float32), (P / sp).T, order=0, mode="nearest") > 0.5
    out.update(P=P, y=y, y_mesh=np.where(inside, -dist, dist).astype(np.float32), idx=idx, wgt=wgt, off=off, rad=rad)
    d, kap = os2s2_params(an)
    r2, _ = encode_anchor_graph(C, R / 2.0, G["E_all"].astype(np.int64), deg=d, rdeg=1, basis="bern", split_len_r=kap, oversample=2)
    fl2 = [np.asarray(g, np.int64).reshape(-1, 2) for g in r2["junc"]]; of2 = np.cumsum([0] + [len(f) for f in fl2]).astype(np.int64)
    side = dict(curve=r2["curve"].astype(np.float32), rprof=r2["rprof"].astype(np.float32), arity=r2["arity"], parent_idx=r2["parent_idx"], n_anchor=r2["n_anchor"],
                n_branch=np.int64(r2["n_branch"]), deg=np.int64(r2["deg"]), rdeg=np.int64(r2["rdeg"]), basis=r2["basis"], root_pos=r2["root_pos"],
                root_frame=r2["root_frame"], junc_flat=(np.concatenate(fl2) if fl2 else np.zeros((0, 2), np.int64)), junc_off=of2, extra=r2["extra"],
                extra_bits=np.float64(extra_edge_bits(r2["n_branch"], len(r2["extra"]))), n_components=np.int64(r2["n_components"]),
                n_cuts=np.int64(r2["n_cuts"]), fit_oversample=np.int64(2), kappa=np.float64(np.nan if kap is None else kap))
    out["sec"] = np.float32(time.monotonic() - t0)
    return out, side, mk


def spacing64(uid, d):
    """建库实际用的 float64 间距（foundation_check.orig_spacing；库里只存 float32，差 ~1e-8 就会改变锚点并列判定）。"""
    import foundation_check as FC
    sp = np.asarray(FC.orig_spacing(uid), np.float64); assert np.allclose(sp, d["spacing"].astype(np.float64), rtol=1e-5), (sp, d["spacing"])
    return sp


def shared_rep(uid):
    """共享库的 os2s2 表征（不经 common.load_rep：本进程的 ARBOR_BANK 指向私有库）。"""
    from common import REP_KEYS
    d = np.load(SHARED / f"{uid}.npz"); r = {k: d[k] for k in REP_KEYS}; s = np.load(SHARED / f"{uid}.rep_os2s2.npz")
    if "order_fix" in s and bool(s["order_fix"]):
        raise ValueError(f"Expected native branch order for {uid}. Check the mixed_bank_v1 path.")
    for k in REP_KEYS:
        if k in s.files:
            r[k] = s[k]
    r["ds"] = str(d["ds"]); r["anatomy"] = str(d["anatomy"])
    return r, d


def branch_owner(L, sp, rep):
    """每个前景体素 → 分支号（到管面距离 d − r 最小的分支锚点；取最近 8 个锚点比较）。"""
    from graph_rep import decode_graph_meta
    from scipy.spatial import cKDTree
    C, R, own, _ = decode_graph_meta(rep, K=2.0); m = own >= 0; C, r, own = C[m], R[m] / 2.0, own[m]
    vox = np.argwhere(L); X = vox * sp; k = min(8, len(C)); d, j = cKDTree(C).query(X, k=k)
    if k == 1:
        d, j = d[:, None], j[:, None]
    s = d - r[j]; best = j[np.arange(len(j)), np.argmin(s, 1)]
    return vox, own[best]


def r12_curve(rep, an):
    """os2s2 曲线经 r12ns 编码后的解码曲线（病人系 = 裁剪框 mm）：(n, 4, 3)，D[:, 0] = 远端点。"""
    import r12n_common as RN
    n = int(rep["n_branch"]); par = np.asarray(rep["parent_idx"])[:n].astype(np.int64); curve = np.asarray(rep["curve"], np.float64)[:n]
    sb = NC.s_b_of(rep).astype(np.float32).astype(np.float64); z, D, _ = RN.encode(curve, par, sb, an, "r12ns")
    Fr = np.asarray(rep["root_frame"], np.float64); o = np.asarray(rep["root_pos"], np.float64)
    return (D.reshape(n, 4, 3) @ Fr) + o, par, sb


def build_case(args):
    row, split, keep_tmp = args
    try:
        from common import load_mask
        u, an, cid = row["uid"], row["an"], row["cid"]
        rep, d = shared_rep(u); L = load_mask(d); sp = spacing64(u, d)
        n = int(rep["n_branch"]); par = np.asarray(rep["parent_idx"])[:n].astype(np.int64)
        b4 = np.load(BANK_B4[split] / f"{u}.npz"); assert np.array_equal(b4["par"].astype(np.int64), par), "B4 码库与 os2s2 父指针不一致"
        cuts = row["cuts"]; rem = descendants(par, cuts)
        vox, own = branch_owner(L, sp, rep); hid = rem[own]
        H = np.zeros_like(L); H[tuple(vox[hid].T)] = True; Oraw = L & ~H
        base = dict(case=d["case"], subject=d["subject"], spacing=d["spacing"], crop_lo=d["crop_lo"], full_shape=d["full_shape"])
        out, side, O = build_from_mask(Oraw, sp, cid, str(d["ds"]), an, base)
        Ebank = Path(os.environ["ARBOR_BANK"]); Ebank.mkdir(parents=True, exist_ok=True)
        for nm, obj in ((f"{cid}.npz", out), (f"{cid}.rep_os2s2.npz", side)):
            tmp = Ebank / (nm[:-4] + ".tmp.npz"); np.savez_compressed(tmp, **obj); os.replace(tmp, Ebank / nm)
        # 截桩识别
        D0, _, sb0 = r12_curve(rep, an)
        nrep = {k: side[k] for k in side}; nrep.update(rdeg=side["rdeg"], basis=side["basis"])
        D1, par1, sb1 = r12_curve(nrep, an); n1 = len(par1); leaf1 = np.bincount(par1[par1 >= 0], minlength=n1) == 0
        stubs = []; fails = []
        tt = np.linspace(0, 1, 64)[:, None]
        for c in cuts:
            B = D0[c]; Q = (1 - tt) ** 3 * B[0] + 3 * (1 - tt) ** 2 * tt * B[1] + 3 * (1 - tt) * tt ** 2 * B[2] + tt ** 3 * B[3]   # 原截桩中心线（远端 → 近端）
            dist = np.linalg.norm(D1[:, 0][:, None, :] - Q[None], axis=2).min(1); dist[~leaf1] = np.inf
            if stubs:
                dist[[x for x in stubs if x >= 0]] = np.inf
            j = int(np.argmin(dist))
            tol = 2.0 * float(sb0[c]) + float(np.mean(sp))
            if dist[j] <= tol and j not in stubs:
                stubs.append(j)
            else:
                stubs.append(-1); fails.append(dict(cut=int(c), dist=float(dist[j]), tol=tol))
        rec = dict(cid=cid, uid=u, an=an, tier=row["tier"], split=split, cuts=cuts, stubs=stubs, n_stub_fail=len(fails), stub_fails=fails, frac=row["frac"],
                   nb_orig=n, nb_obs=int(n1), vox_L=int(L.sum()), vox_H=int(H.sum()), vox_Oraw=int(Oraw.sum()), vox_O=int(O.sum()),
                   vox_pre_removed=int((Oraw & ~O).sum()), vox_pre_added=int((O & ~Oraw).sum()), sec=float(out["sec"]))
        o = OUT / split / "cases"; o.mkdir(parents=True, exist_ok=True); tmp = o / f"{cid}.tmp.npz"
        np.savez_compressed(tmp, H=np.packbits(H.ravel()), O=np.packbits(O.ravel()), shape=np.array(L.shape), spacing=sp, cuts=np.array(cuts, np.int64),
                            stubs=np.array(stubs, np.int64), uid=np.array(u), an=np.array(an), info=np.array(json.dumps(rec)))
        os.replace(tmp, o / f"{cid}.npz")
        return rec
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return dict(cid=row.get("cid"), uid=row.get("uid"), error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])


def cmd_build(a):
    from multiprocessing import Pool
    plan = json.loads((OUT / a.split / "plan.json").read_text()); rows = [r for r in plan["rows"] if r["feasible"]]
    if a.only:
        keep = set(a.only.split(",")); rows = [r for r in rows if r["uid"] in keep or r["cid"] in keep]
    if a.limit:
        seen = {}; rr = []
        for r in rows:
            k = (r["an"], r["tier"])
            if seen.get(k, 0) < a.limit:
                rr.append(r); seen[k] = seen.get(k, 0) + 1
        rows = rr
    o = OUT / a.split / "cases"; rows = [r for r in rows if not (o / f"{r['cid']}.npz").exists()]
    print(f"build {len(rows)} 例（{a.split}）", flush=True)
    with Pool(a.workers) as pool, open(OUT / a.split / "cases.jsonl", "a", encoding="utf-8") as fh:
        for rec in pool.imap_unordered(build_case, [(r, a.split, False) for r in rows], chunksize=1):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            print(rec.get("cid"), "ERR " + rec["error"] if "error" in rec else f"nb {rec['nb_orig']}→{rec['nb_obs']} stub_fail {rec['n_stub_fail']}/{len(rec['cuts'])} {rec['sec']:.0f}s", flush=True)


def cmd_check(a):
    """不切：私有库重建的表征与共享库逐位相同（裁剪框与预处理相同；L 已是预处理后的掩膜）。"""
    from common import load_mask
    for u in a.uids.split(","):
        rep, d = shared_rep(u); L = load_mask(d); sp = spacing64(u, d); an = str(d["anatomy"])
        base = dict(case=d["case"], subject=d["subject"], spacing=d["spacing"], crop_lo=d["crop_lo"], full_shape=d["full_shape"])
        out, side, mk = build_from_mask(L, sp, u + "~e3chk", str(d["ds"]), an, base)
        res = dict(mask=bool(np.array_equal(mk, L)))
        for k in ("C", "R", "E_all", "curve", "rprof", "parent_idx"):
            res["main_" + k] = bool(np.array_equal(np.asarray(out[k]), np.asarray(d[k])))
        s = np.load(SHARED / f"{u}.rep_os2s2.npz")
        for k in ("curve", "rprof", "parent_idx", "junc_flat", "root_pos", "root_frame"):
            if k in s.files:
                res["os2s2_" + k] = bool(np.array_equal(np.asarray(side[k]), np.asarray(s[k])))
        print(u, an, res, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "build", "check"]); ap.add_argument("--split", default="sel_ref", choices=["sel_ref", "val"])
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--only", default="")
    ap.add_argument("--uids", default="")
    a = ap.parse_args()
    dict(plan=cmd_plan, build=cmd_build, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    main()
