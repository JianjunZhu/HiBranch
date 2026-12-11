#!/usr/bin/env python3
"""G10 Val 一次（EXPERIMENT_LOG §82.42.126；用户 10-28：「不用冻结，直接读 G10 的 Val，只用单种子」）。由 g10_critic.py 派生，只改 chain：
  - --stage val（缺省 tau）：拓扑 = --topo-dir（G5 Val 读数所用 outputs/gen5/g5final/C/topo/s200），逐例种子 seed_of(stage, s, i, m)，样本号 <stage>_<解剖>_t1_<i>（= g5_sample chain，
    g5_val_eval 读这个样本号）；Val 分层 G.strata(an, "val") 由 g5_sample.topo_items 核对。
  - --k-map / --knobs-map / --critic-map：按解剖给 K、采样旋钮、判别器（K = 1 的解剖不调用判别器，取 m = 0）。
  - 不调用 g5_sample.check_val_gate（G10 未冻结；用户明确指示不冻结直接读 Val；读前记录见 §82.42.126）。判别器只用 Train（不读 Val 数据训练）。
原说明：G10 副本（§82.42.123，只改 OUT = outputs/gen10/critic）。原说明：G9（EXPERIMENT_LOG §82.42.111）：码层面判别器的「K 选 1」采样（discriminator rejection / best-of-K；参见 Azadi et al., 2019, DRS——引用待照原文核对，PENDING）。
只读 Train：真实 = G1 训练集中排除 sel_ref 与 B0 的病例（码库 B4 token + 本例位姿，按生成同一条解码 build_rr(real=False) → 锚点）；
          生成 = 同一采样配置在 **s101 / s102**（与评估种子 s100 不同的拓扑与几何种子）上的 L3 码（不渲染）。sel_ref / B0 不进判别器。不读 Val / Test。
特征（逐树，只用解码后的锚点 C、半径 R、所属分支 own、父指针 par；病人坐标 mm）：PCA 三轴、轴比、主轴 / 法轴方向、外框、分支数、深度、总长、半径、
      各相对深度档到质心的距离、多根结构（最大根子树占比、两大根子树质心距与方向）、「挤」代理（锚点到非相邻分支最近锚点的距离 / 半径和）。
子命令：
  real   ：真实池特征 → outputs/gen9/critic/feats_real.pkl（CPU）
  fake   ：--s 101 / 102 的 L3 码特征（GPU）→ outputs/gen9/critic/feats_fake_s<s>.pkl
  fit    ：每解剖 HistGradientBoosting（真实 vs 生成，类权重平衡），5 折 AUC → outputs/gen9/critic/critic.pkl、fit.json
  chain  ：s100 的 L3，每个样本位 i 抽 K 个候选（几何 / 位姿种子 m = 0..K−1，拓扑同 s100 第 i 个），判别器取 p(真实) 最大者渲染（m = 0 即现任样本）
knobs 按解剖给：--knobs-map '{"airway": {...}, ...}'（缺省解剖用 --knobs）。解释器 nnunet_v4。
"""
import argparse, json, pickle, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
if "--gpu" not in sys.argv:
    sys.argv[1:1] = ["--gpu", "cpu"]                                                 # real / fit 子命令不需要卡（g5_sample 的 import 链要 --gpu）
import g5_sample as S5                                                               # noqa: E402
import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

G4, C1, G = S5.G4, S5.C1, S5.G
ARM = "R12s_B4"; OUT = ROOT / "outputs/gen10/critic"                      # G10 §82.42.123：g9_critic 的副本，只改输出目录（冠脉判别器按 G9-1a 的冠脉配置重训）
AN = C1.AN_ORDER


# ------------------------------------------------------------------------------------------------
def feats(C, R, own, t, par, K):
    from scipy.spatial import cKDTree
    par = np.asarray(par, np.int64); n = len(par); m = own >= 0; C = C[m].astype(np.float64); r = (R[m] / K).astype(np.float64); own = own[m]; t = t[m]
    dep = np.zeros(n, np.int64); root = np.zeros(n, np.int64)
    for i in range(n):
        dep[i] = dep[par[i]] + 1 if par[i] >= 0 else 0; root[i] = root[par[i]] if par[i] >= 0 else i
    X = C - C.mean(0); w, U = np.linalg.eigh(np.cov(X.T)); o = np.argsort(-w); w = np.sqrt(np.maximum(w[o], 1e-9)); U = U[:, o]
    ext = X.max(0) - X.min(0)
    L = 0.0
    for b in np.unique(own):
        q = own == b; P = C[q][np.argsort(t[q])]; L += float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0
    md = max(int(dep.max()), 1); bk = np.minimum((dep[own] / md * 5).astype(int), 4); rad = np.linalg.norm(X, axis=1)
    rb = [np.log(rad[bk == k].mean() + 1) if (bk == k).any() else 0.0 for k in range(5)]
    rs = np.unique(root); sizes = np.array([(root[own] == q).sum() for q in rs]); oo = np.argsort(-sizes)
    if len(rs) >= 2:
        c0 = C[root[own] == rs[oo[0]]].mean(0); c1 = C[root[own] == rs[oo[1]]].mean(0); v = c0 - c1; dv = np.linalg.norm(v)
        mr = [sizes[oo[0]] / sizes.sum(), np.log(dv + 1), *(v / max(dv, 1e-9))]
    else:
        mr = [1.0, 0.0, 0.0, 0.0, 0.0]
    # 挤代理：锚点 → 非相邻分支（不是自身 / 父 / 子 / 兄弟）的最近锚点，距离 / 半径和
    adj = {}
    for b in range(n):
        s = {b}
        if par[b] >= 0:
            s.add(int(par[b])); s.update(np.nonzero(par == par[b])[0].tolist())
        s.update(np.nonzero(par == b)[0].tolist()); adj[b] = s
    rng = np.random.default_rng(0); idx = rng.choice(len(C), size=min(600, len(C)), replace=False); tr = cKDTree(C)
    kk = min(32, len(C)); dd, jj = tr.query(C[idx], k=kk); ratio = []
    for a_, ds_, js_ in zip(idx, dd, jj):
        for d_, j_ in zip(ds_, js_):
            if own[j_] not in adj[own[a_]]:
                ratio.append(d_ / (r[a_] + r[j_] + 1e-9)); break
        else:
            ratio.append(dd[0, -1] / (2 * r.mean() + 1e-9) if len(dd) else 10.0)
    ratio = np.array(ratio)
    f = [*np.log(w), w[1] / w[0], w[2] / w[0], *np.abs(U[:, 0]), *np.abs(U[:, 2]), *np.log(ext + 1), np.log(n), float(dep.max()), np.log(L + 1),
         float(np.log(np.median(r) + 1e-6)), *rb, *mr, float(np.median(ratio)), float(np.percentile(ratio, 10)), float((ratio < 2).mean())]
    return np.nan_to_num(np.asarray(f, np.float64))


def geom(par, tok, an, rep, K):
    z, sb, _ = G4.split_tok(tok, par); rr = G4.build_rr(par, z, sb, an, rep, False); C, R, own, t = G4.anchors(rr, K)
    return C, R, np.asarray(own), np.asarray(t)


def K_of():
    return float(torch.load(G4.SHAPE0, map_location="cpu", weights_only=False)["K"])


def pool_uids():
    import g4_eval as GE
    _, _, E, _ = GE._g1x(); bl = E.load_blocks(); sp = C1.load_split(); out = {}
    for an in AN:
        excl = set(sp["sel_ref"][an]) | set(bl["b0_tau"][an])
        out[an] = [u for u in sp["train"][an] if u not in excl]
    return out


def _real_job(args):
    an, u, K = args
    try:
        bank4 = G4.OUT / f"bank_{ARM}" / "Train"; b4 = G4.GB.load_tree(bank4 / f"{u}.npz"); tp = S5.topo_arrays(b4["nchild"])
        em = G4.elem_mask(tp["n"], tp["droot"], b4["tok"].shape[1]); tok = G4.gen_to_stream_tok(b4["tok"].astype(np.float64) * em, tp["order"])
        rep = G4.load_rep(u, "os2s2"); C, R, own, t = geom(tp["par"], tok, an, rep, K)
        return an, u, feats(C, R, own, t, tp["par"], K)
    except Exception as e:                                                           # noqa: BLE001
        return an, u, repr(e)


def cmd_real(a):
    from multiprocessing import Pool
    K = K_of(); P = pool_uids(); jobs = [(an, u, K) for an in a.anat.split(",") for u in P[an]]
    with Pool(a.workers) as pool:
        res = pool.map(_real_job, jobs, chunksize=4)
    out = {}; bad = 0
    for an, u, f in res:
        if isinstance(f, str):
            bad += 1; continue
        out.setdefault(an, {})[u] = f
    OUT.mkdir(parents=True, exist_ok=True); pickle.dump(out, open(OUT / "feats_real.pkl", "wb"))
    print("真实特征", {k: len(v) for k, v in out.items()}, "失败", bad)


# ------------------------------------------------------------------------------------------------
def load_gen(a, dev):
    gen = S5.load_generator(a.gen, S5.ROOT / a.ckpt, dev); return gen


def knobs_for(a, an):
    km = json.loads(a.knobs_map) if a.knobs_map else {}
    return dict(km.get(an, json.loads(a.knobs)))


def make_items(a, an, s, m, gen, pm):
    """拓扑（--topo-dir，缺省 outputs/gen5/p1/topo/s<s>）第 i 个 + 几何 / 位姿种子 seed_of(stage, s, i, m)。"""
    ai = AN.index(an); stage = getattr(a, "stage", "tau"); a2 = argparse.Namespace(topo_dir=getattr(a, "topo_dir", None) or f"outputs/gen5/p1/topo/s{s}", s=s, limit=a.limit)
    items = []; donors_by_ds = G.train_by_ds()
    for i, ds, tp in S5.topo_items(a2, an, stage):
        if "error" in tp or (a.shards > 1 and i % a.shards != a.shard):
            continue
        seed = S5.seed_of(stage, s, i, m); dl = donors_by_ds[ds]; rdon = dl[int(S5.rng_of(seed, ai, S5.TAG_D).integers(len(dl)))]
        pose = pm.sample(an, ds, S5.rng_of(seed, ai, S5.TAG_P))
        it = S5.make_item(f"{stage}_{an}_t1_{i:04d}", an, ds, seed, s, m, tp, pose); it.update(uid=None, rep=G4.load_rep(rdon, "os2s2"), real=False, render_uid=rdon,
                                                                                       known_D=gen.codec.D, i=i)
        items.append(it)
    return items


def sample_feats(a, gen, items, s, K):
    X = []
    for k in range(0, len(items), a.chunk):
        X += gen.sample(items[k:k + a.chunk], s, knobs_for(a, items[0]["an"]))
    out = []
    for it, x in zip(items, X):
        try:
            tk = S5.to_stream(gen, it, x); base = S5.rep_with_pose(it["rep"], it["pose"]); C, R, own, t = geom(it["par"], tk, it["an"], base, K)
            out.append((tk, feats(C, R, own, t, it["par"], K)))
        except Exception as e:                                                       # noqa: BLE001
            out.append((None, repr(e)))
    return out


def setup(a):
    import g5_pose_model as PMm
    dev = torch.device("cpu" if S5.DG.GPU == "cpu" else "cuda:0"); torch.set_num_threads(4)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    return dev, load_gen(a, dev), PMm.PoseModel.load(S5.ROOT / a.pose_model)


def cmd_fake(a):
    dev, gen, pm = setup(a); K = K_of(); out = {}
    f = OUT / f"feats_fake_s{a.s}_sh{a.shard}.pkl"
    for an in a.anat.split(","):
        t0 = time.monotonic(); items = make_items(a, an, a.s, 0, gen, pm); res = sample_feats(a, gen, items, a.s, K)
        out[an] = {it["i"]: r[1] for it, r in zip(items, res) if not isinstance(r[1], str)}
        print(f"[fake s{a.s}] {an} {len(out[an])} / {len(items)}，{time.monotonic() - t0:.0f}s", flush=True)
        OUT.mkdir(parents=True, exist_ok=True); pickle.dump(out, open(f, "wb"))


def cmd_fit(a):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    Rf = pickle.load(open(OUT / "feats_real.pkl", "rb")); Ff = {}
    for f in sorted(OUT.glob("feats_fake_s*_sh*.pkl")):
        for an, d in pickle.load(open(f, "rb")).items():
            Ff.setdefault(an, []).extend(d.values())
    models, rep = {}, {}
    for an in a.anat.split(","):
        Xr = np.array(list(Rf[an].values())); Xf = np.array(Ff[an]); X = np.r_[Xr, Xf]; y = np.r_[np.ones(len(Xr)), np.zeros(len(Xf))]
        wt = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean())); p = np.zeros(len(y))
        mk = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            p[te] = mk().fit(X[tr], y[tr], sample_weight=wt[tr]).predict_proba(X[te])[:, 1]
        models[an] = mk().fit(X, y, sample_weight=wt); rep[an] = dict(n_real=len(Xr), n_fake=len(Xf), cv_auc=float(roc_auc_score(y, p)))
        print(an, rep[an], flush=True)
    pickle.dump(models, open(OUT / "critic.pkl", "wb")); (OUT / "fit.json").write_text(json.dumps(rep, indent=1))


def cmd_chain(a):
    import g4_sample as GS
    dev, gen, pm = setup(a); K = K_of(); Sf = GS.Surf(ARM, dev); GD = GS.Guards()
    cmap = json.loads(a.critic_map) if a.critic_map else {}; kmap = json.loads(a.k_map) if a.k_map else {}; models = {}
    for an_, p_ in cmap.items():
        models[an_] = pickle.load(open(S5.ROOT / p_, "rb"))[an_]
    stage = a.stage
    a.out.mkdir(parents=True, exist_ok=True); meta = dict(section="G10 Val §82.42.126（g10_val.py chain）", script_sha256=S5.sha(__file__), generator=gen.info(),
                                                          K=a.K, k_map=kmap, stage=a.stage, topo_dir=a.topo_dir, critic_map={k: dict(path=v, sha256=S5.sha(S5.ROOT / v)) for k, v in cmap.items()}, knobs=a.knobs, knobs_map=a.knobs_map, choice={}, time=time.strftime("%F %T"))
    for an in a.anat.split(","):
        t0 = time.monotonic(); cands = {}; Kan = int(kmap.get(an, a.K))
        for m in range(Kan):
            items = make_items(a, an, a.s, m, gen, pm); res = sample_feats(a, gen, items, a.s, K)
            for it, (tk, f) in zip(items, res):
                if tk is not None:
                    cands.setdefault(it["i"], []).append((m, it, tk, f))
        rows = []
        for i, cl in sorted(cands.items()):
            sid = f"{stage}_{an}_t1_{i:04d}"
            if (a.out / "u_sample" / "masks" / f"{sid}.npz").exists():
                continue
            if Kan > 1:
                pr = models[an].predict_proba(np.array([c[3] for c in cl]))[:, 1]; j = int(np.argmax(pr))
            else:
                pr = np.array([float("nan")]); j = 0
            m, it, tk, _ = cl[j]
            meta["choice"][sid] = dict(m=int(m), p=[float(x) for x in pr], ms=[int(c[0]) for c in cl])
            try:
                base = S5.rep_with_pose(it["rep"], it["pose"]); _, sp = G4.grid_of(it["render_uid"])
                r = GS.decode_case(Sf, GD, sid, an, it["par"], {"sample": tk}, base, False, sp, None, it["render_uid"], a.out, a.workers, clean=True)
            except Exception as e:                                                   # noqa: BLE001
                r = dict(sid=sid, an=an, uid=None, error=f"{type(e).__name__}: {e}")
            r.update(stratum=it["ds"], topo="prior", pose_source="prior", seed=it["seed"], s=a.s, m=int(m), critic_p=float(pr[j]), stage=stage, generator=gen.kind); rows.append(r)
        with open(a.out / f"samples_s{a.shard:02d}.jsonl", "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        ch = [meta["choice"][f"{stage}_{an}_t1_{i:04d}"]["m"] for i in cands if f"{stage}_{an}_t1_{i:04d}" in meta["choice"]]
        print(f"[critic chain] {an}：{len(rows)} 例，选中 m 分布 {np.bincount(ch, minlength=Kan).tolist()}，{time.monotonic() - t0:.0f}s", flush=True)
        (a.out / f"sampler_{a.shard:02d}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["chain"]); ap.add_argument("--gpu", default="cpu"); ap.add_argument("--anat", default=",".join(AN))   # 只保留 chain：本文件不训练判别器
    ap.add_argument("--s", type=int, default=100); ap.add_argument("--K", type=int, default=4); ap.add_argument("--out", type=Path)
    ap.add_argument("--gen", default="g7_gen"); ap.add_argument("--ckpt", default="outputs/gen7/train/TA03/best.pt")
    ap.add_argument("--knobs", default='{"eta": 1, "guide_w": 12}'); ap.add_argument("--knobs-map", default="")
    ap.add_argument("--pose-model", default="outputs/gen5/pose_model/pose_model.pkl"); ap.add_argument("--critic", type=Path, default=OUT / "critic.pkl")
    ap.add_argument("--stage", default="tau", choices=["tau", "val", "test"]); ap.add_argument("--topo-dir", default=None)
    ap.add_argument("--k-map", default=""); ap.add_argument("--critic-map", default="")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=128); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--mem-gb", type=float, default=10.0)
    a = ap.parse_args()
    dict(real=cmd_real, fake=cmd_fake, fit=cmd_fit, chain=cmd_chain)[a.cmd](a)


if __name__ == "__main__":
    main()
