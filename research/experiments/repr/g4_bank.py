#!/usr/bin/env python3
"""G4 第 2 阶段（EXPERIMENT_LOG §82.42.66）：码库汇编——把定稿表示 θ = (θ_topo, θ_geo = R12n-s, θ_surf = 每分支 B-k) 逐例整理成扩散用的 token 数组。

每例一个 npz：outputs/gen4/bank_<臂>/<split>/<uid>.npz
  码流编号（= os2s2 表征的分支序号 = G1 符号库的码流编号；逐例断言 par 与 G1 符号库相同，Val 例没有符号库则只断言父序号 < 子序号）：
    par (n,) int32；z (n, 12) float32 = r12n_common.encode(..., "r12ns") 的 z（非根分支第 9–11 列恒 0）；sb (n,) float32 = nr_common.s_b_of 过 float32；
    logsb (n,) float32 = log(sb)；u (n, k) float32 = 表面层 (c) 码（<码根>/sbneck_<臂>_c_nq/rep/<uid>.npz 的 "b"）
  生成顺序（G1 的约定：位置 0 = 超根，1..n = 广度优先；g1_common.stream_to_gen）：
    order (n,)：生成位置 i ≥ 1 对应的码流编号 order[i − 1]；nchild / gpar / depth / sib / rootid (n + 1,)；addr (n + 1, 6) float32（g12_common.addr_gen）；
    tok (n + 1, D) float32 = [z(12), log s_b, u(k)]，D = 13 + k，行 0（超根）全 0；droot (n + 1,) bool = 根分支（gpar == 0 且位置 > 0），只有这些行的 z 第 9–11 维有效。
  标量：uid、ds、anatomy、arm、k、n_geo（R12n-s 几何层个数 = 9 × 非根 + 12 × 根，与重建运行记录的 n_geo 对照）、n_root。
几何 z 在 CPU 上现算（同 r12n_common.raw_geometry 的取数：load_rep(uid, "os2s2") 的 curve / parent_idx，s_b = s_b_of 过 float32），
  编码后再解码一次断言与编码端还原逐位相同。另与重建运行记录（--runrec，jsonl 每行 uid + n_geo）逐例核对 n_geo，不符即报错。
统计量（只用 Train；--stats）：对 G1 训练集（outputs/repr/g1/split.json 的 train，与 G1.x 一致；sel_ref 及其同组不进）的全部分支算逐维均值 / 标准差 →
  outputs/gen4/bank_<臂>/stats.json。z 第 9–11 维只在根分支上统计；另给 asinh 压尾版（z 各维先 asinh 再统计；log s_b、u 不变），
  供 g4_diff.py --tail asinh 用（§82.42.63 第 0 步：z 重尾，非根峰度 12–51、根 25–552）。另记逐维峰度、|x| 最大值（描述性）。

用法：
  # Val（704 例，表面码已由 §82.42.65 出完）
  python experiments/repr/g4_bank.py --split Val --arm R12s_B3 --code-root outputs/baselines --runrec 'outputs/mixed/surf_bfinal/run_val/val_s*.jsonl' \
      --geo-side outputs/baselines/sbneck_R12geo_rep_r12ns
  # Train（4,505 例；表面码由第 1 阶段 GPU 作业出到 outputs/gen4/bank_arms，出完后跑；之后算统计量）
  python experiments/repr/g4_bank.py --split Train --arm R12s_B3 --code-root outputs/gen4/bank_arms --runrec 'outputs/gen4/run_train_bank/**/*.jsonl' \
      --geo-side outputs/gen4/bank_arms/sbneck_R12geo_rep_r12ns --stats
  # 冒烟（只用 Val 3 例，统计量也取这 3 例，stats.json 标 smoke）
  python experiments/repr/g4_bank.py --split Val --arm R12s_B3 --code-root outputs/baselines --limit 3 --out <scratch>/bank --stats --stats-split Val --allow-partial
解释器 nnunet_v4（只用 CPU）。只读 Train / Val，不读 Test。
"""
import argparse, glob, hashlib, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))
import nr_common as NC                                                               # noqa: E402（须在 common 之前：ARBOR_BANK）
import r12n_common as RN                                                             # noqa: E402
from common import uids, load_rep                                                    # noqa: E402
import g1_common as C1                                                               # noqa: E402
import g12_common as C2                                                              # noqa: E402

OUT = ROOT / "outputs/gen4"
VARIANT = "r12ns"
ZD = 12                                                                              # 几何 z 维数
ZROOT = (9, 10, 11)                                                                  # 只有根分支有效的 z 维（P3 − Q）


def dim_names(k):
    return [f"z{i}" for i in range(ZD)] + ["logsb"] + [f"u{i}" for i in range(k)]


def bank_dir(out, arm, split):
    return Path(out) / f"bank_{arm}" / split


def code_path(code_root, arm, uid):
    return Path(code_root) / f"sbneck_{arm}_c_nq" / "rep" / f"{uid}.npz"


_LIB = {}


def _g1_par(uid):
    """G1 符号库（只含 Train）里的码流编号父指针；没有则 None。"""
    if not _LIB:
        _LIB.update(C1.load_library())
    r = _LIB.get(uid)
    return None if r is None else r["par"]


def build_one(args):
    """一例 → 写 npz，返回核对用的小 dict（或 dict(uid, error)）。"""
    uid, arm, code_root, out_dir, check_g1, geo_side = args
    try:
        rep = load_rep(uid, "os2s2"); n = int(rep["n_branch"]); par = np.asarray(rep["parent_idx"])[:n].astype(np.int64)
        curve = np.asarray(rep["curve"], np.float64)[:n]; assert curve.shape == (n, 12), curve.shape
        sb = NC.s_b_of(rep).astype(np.float32).astype(np.float64); an = rep["anatomy"]
        z, D, n_geo = RN.encode(curve, par, sb, an, VARIANT)
        assert np.array_equal(D, RN.decode(z, par, sb, an, VARIANT)), "编码端与解码端还原不一致"
        nonroot = par >= 0; assert not np.any(z[nonroot][:, list(ZROOT)]), "非根分支 z 第 9–11 维应恒 0"
        assert n_geo == 9 * int(nonroot.sum()) + 12 * int((~nonroot).sum())
        gs = Path(geo_side) / f"{uid}.npz" if geo_side else None
        geo_chk = None
        if gs is not None and gs.exists():                                           # 重建运行旁存的几何（geo_y = z、s_b）：须逐位相同
            gz = np.load(gs); assert np.array_equal(gz["geo_y"], z) and np.array_equal(gz["s_b"], sb.astype(np.float32)), "与重建旁存几何不一致"
            geo_chk = True
        cp = code_path(code_root, arm, uid)
        if not cp.exists():
            return dict(uid=uid, error=f"缺表面码 {cp}")
        u = np.load(cp)["b"].astype(np.float32); assert u.ndim == 2 and len(u) == n, (u.shape, n)
        if check_g1:
            gp = _g1_par(uid)
            if gp is not None:
                assert np.array_equal(gp, par), "os2s2 父指针与 G1 符号库不一致"
        g = C1.stream_to_gen(par); order = g["order"]; k = u.shape[1]
        tok = np.zeros((n + 1, ZD + 1 + k), np.float32)
        tok[1:, :ZD] = z[order]; tok[1:, ZD] = np.log(sb[order]).astype(np.float32); tok[1:, ZD + 1:] = u[order]
        droot = np.zeros(n + 1, bool); droot[1:] = g["gpar"][1:] == 0
        assert droot.sum() == (~nonroot).sum()
        addr = C2.addr_gen(par)
        dst = Path(out_dir) / f"{uid}.npz"; tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, uid=np.array(uid), ds=np.array(rep["ds"]), anatomy=np.array(an), arm=np.array(arm), k=np.array(k), variant=np.array(VARIANT),
                            par=par.astype(np.int32), z=z.astype(np.float32), sb=sb.astype(np.float32), logsb=np.log(sb).astype(np.float32), u=u,
                            order=order.astype(np.int32), nchild=g["nchild"].astype(np.int16), gpar=g["gpar"].astype(np.int32), depth=g["depth"].astype(np.int16),
                            sib=g["sib"].astype(np.int16), rootid=g["rootid"].astype(np.int16), addr=addr.astype(np.float32), tok=tok, droot=droot,
                            n_geo=np.array(n_geo), n_root=np.array(int((~nonroot).sum())))
        tmp.replace(dst)
        return dict(uid=uid, an=an, ds=str(rep["ds"]), n=n, k=k, n_geo=int(n_geo), n_root=int((~nonroot).sum()), geo_side=geo_chk)
    except Exception as e:                                                           # noqa: BLE001（逐例报错、汇总后整体判失败）
        return dict(uid=uid, error=f"{type(e).__name__}: {e}")


def load_runrec(pattern):
    """重建运行记录（encode_shape 的 jsonl，每行有 uid 与顶层 n_geo）→ {uid: n_geo}。"""
    out = {}
    for f in sorted(glob.glob(pattern, recursive=True)):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ng = r.get("n_geo", (r.get("shape_codec") or {}).get("n_geo")) if isinstance(r, dict) else None   # encode_shape 的行：shape_codec.n_geo
            if "uid" in r and ng is not None:
                out[r["uid"]] = int(ng)
    return out


def load_tree(path):
    """读一个码库 npz → dict（g4_diff / g4_sample 用）。"""
    z = np.load(path, allow_pickle=False); d = {k: z[k] for k in z.files}
    for k in ("uid", "ds", "anatomy", "arm", "variant"):
        d[k] = str(d[k])
    for k in ("k", "n_geo", "n_root"):
        d[k] = int(d[k])
    d["n"] = len(d["par"])
    return d


def compute_stats(paths, k):
    """逐维均值 / 标准差（raw 与 asinh 压尾两版）。z 第 9–11 维只用根分支。"""
    D = ZD + 1 + k; acc = {v: [np.zeros(D), np.zeros(D), np.zeros(D), np.zeros(D)] for v in ("raw", "asinh")}   # n、Σx、Σx²、Σx⁴ 之前先求均值，这里两遍
    rows = []; roots = []
    for p in paths:
        t = load_tree(p); assert t["k"] == k, (p, t["k"], k)
        rows.append(t["tok"][1:].astype(np.float64)); roots.append(t["droot"][1:])
    X = np.concatenate(rows); R = np.concatenate(roots); out = {}
    for v in ("raw", "asinh"):
        Y = X.copy()
        if v == "asinh":
            Y[:, :ZD] = np.arcsinh(Y[:, :ZD])
        mean = np.zeros(D); std = np.ones(D); kurt = np.zeros(D); amax = np.zeros(D); cnt = np.zeros(D, np.int64)
        for j in range(D):
            col = Y[R, j] if j in ZROOT else Y[:, j]; cnt[j] = len(col); mean[j] = col.mean(); std[j] = col.std() + 1e-6
            kurt[j] = float((((col - mean[j]) / std[j]) ** 4).mean()); amax[j] = float(np.abs(col).max())
        out[v] = dict(mean=mean.tolist(), std=std.tolist(), kurtosis=np.round(kurt, 3).tolist(), abs_max=np.round(amax, 3).tolist(), n=cnt.tolist())
    return out, int(len(paths)), int(len(X)), int(R.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["Train", "Val"]); ap.add_argument("--arm", required=True, help="表面层臂名，例 R12s_B3 / R12s_B8")
    ap.add_argument("--code-root", type=Path, required=True, help="其下 sbneck_<臂>_c_nq/rep/<uid>.npz（Val：outputs/baselines；Train：outputs/gen4/bank_arms）")
    ap.add_argument("--out", type=Path, default=OUT); ap.add_argument("--runrec", default="", help="重建运行记录 jsonl 的 glob（核对 n_geo；空 = 不核对）")
    ap.add_argument("--geo-side", default="", help="重建运行旁存几何目录（<uid>.npz 的 geo_y / s_b；Val：outputs/baselines/sbneck_R12geo_rep_r12ns），有则逐位核对")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--limit", type=int, default=0, help="只做前几例（冒烟）"); ap.add_argument("--uids", default="", help="逗号分隔的 uid（冒烟）")
    ap.add_argument("--skip-existing", action="store_true"); ap.add_argument("--allow-missing", action="store_true", help="缺表面码的例子只报告、不判失败（Train 码库未出完时）")
    ap.add_argument("--stats", action="store_true", help="汇编后算统计量（只用 Train）"); ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--stats-split", default="Train", choices=["Train", "Val"], help="统计量取哪个 split（正式 = Train；Val 只用于冒烟，stats.json 标 smoke）")
    ap.add_argument("--allow-partial", action="store_true", help="统计量允许 G1 训练集没出全（只用于冒烟，stats.json 标 smoke）")
    a = ap.parse_args()
    assert a.split in ("Train", "Val") and a.stats_split in ("Train", "Val")                   # 不读 Test
    od = bank_dir(a.out, a.arm, a.split); od.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    if not a.stats_only:
        ids = [u for _, u in uids(a.split)]
        if a.uids:
            want = a.uids.split(","); ids = [u for u in ids if u in want]; assert len(ids) == len(want), "有 uid 不在该 split 里"
        if a.limit:
            ids = ids[:a.limit]
        if a.skip_existing:
            ids = [u for u in ids if not (od / f"{u}.npz").exists()]
        jobs = [(u, a.arm, str(a.code_root), str(od), a.split == "Train", a.geo_side) for u in ids]
        if a.workers > 1 and len(jobs) > 1:
            with Pool(a.workers) as pool:
                res = pool.map(build_one, jobs, chunksize=4)
        else:
            res = [build_one(j) for j in jobs]
        err = [r for r in res if "error" in r]; ok = [r for r in res if "error" not in r]
        miss = [r for r in err if r["error"].startswith("缺表面码")]; hard = [r for r in err if not r["error"].startswith("缺表面码")]
        rr = load_runrec(a.runrec) if a.runrec else {}; ng_bad = [(r["uid"], r["n_geo"], rr[r["uid"]]) for r in ok if r["uid"] in rr and rr[r["uid"]] != r["n_geo"]]
        ng_chk = sum(r["uid"] in rr for r in ok)
        man = dict(section="EXPERIMENT_LOG §82.42.66 第 2 阶段：G4 码库汇编", split=a.split, arm=a.arm, code_root=str(a.code_root), variant=VARIANT, n_requested=len(jobs),
                   n_ok=len(ok), n_missing_code=len(miss), n_error=len(hard), errors=hard[:50], missing=[r["uid"] for r in miss][:50],
                   n_geo_side_checked=sum(bool(r.get("geo_side")) for r in ok), n_geo_checked=ng_chk, n_geo_mismatch=ng_bad[:50], runrec=a.runrec, k=sorted({r["k"] for r in ok}),
                   by_anat={an: sum(r["an"] == an for r in ok) for an in C1.AN_ORDER}, sec=round(time.monotonic() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                   cmd=" ".join(sys.argv), r12n_stats_sha256=hashlib.sha256(RN.STATS_PATH.read_bytes()).hexdigest())
        (od / f"manifest_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[g4_bank] {a.split} {a.arm}：成功 {len(ok)}，缺表面码 {len(miss)}，报错 {len(hard)}；n_geo 核对 {ng_chk} 例、不符 {len(ng_bad)}；旁存几何逐位核对 {man['n_geo_side_checked']} 例；{man['sec']}s", flush=True)
        for r in hard[:5]:
            print("  报错", r["uid"], r["error"], flush=True)
        if hard or ng_bad or (miss and not a.allow_missing):
            raise SystemExit("码库汇编有错（见 manifest）")
    if a.stats or a.stats_only:
        sd = bank_dir(a.out, a.arm, a.stats_split); split = C1.load_split(); smoke = a.stats_split != "Train" or a.allow_partial
        if a.stats_split == "Train":
            want = [u for an in C1.AN_ORDER for u in split["train"][an]]; paths = [sd / f"{u}.npz" for u in want]; have = [p for p in paths if p.exists()]
            if len(have) < len(paths) and not a.allow_partial:
                raise SystemExit(f"G1 训练集 {len(paths)} 例里只有 {len(have)} 例在码库中：Train 码库未出全，不算统计量（冒烟可加 --allow-partial）")
            paths = have
        else:
            paths = sorted(sd.glob("*.npz"))
        k = load_tree(paths[0])["k"]; st, ntree, nbr, nroot = compute_stats(paths, k)
        out = dict(section="EXPERIMENT_LOG §82.42.66 第 2 阶段：G4 码库逐维统计量", arm=a.arm, k=k, D=ZD + 1 + k, dims=dim_names(k), z_root_only_dims=list(ZROOT),
                   source_split=a.stats_split, subset="G1 训练集（split.json 的 train）" if a.stats_split == "Train" else "全部（冒烟）", n_tree=ntree, n_branch=nbr, n_root=nroot,
                   smoke=bool(smoke), note="raw = [z, log s_b, u] 原值；asinh = z 各维取 asinh 后（log s_b、u 不变）。z 第 9–11 维只用根分支统计。std 已加 1e-6。",
                   time=time.strftime("%Y-%m-%d %H:%M:%S"), cmd=" ".join(sys.argv), **st)
        p = Path(a.out) / f"bank_{a.arm}" / ("stats.json" if not smoke else "stats_smoke.json"); p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[g4_bank] 统计量 → {p}（{ntree} 棵、{nbr} 个分支、根 {nroot}；smoke={smoke}）", flush=True)


if __name__ == "__main__":
    main()
