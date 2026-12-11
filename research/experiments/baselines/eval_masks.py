#!/usr/bin/env python3
"""§82.41 统一评估：任何一臂的重建掩膜 → 六项指标 + 解耦拓扑指标，各臂同一口径。

一臂的目录（--arm-dir）约定：
  masks/<uid>.npz   bits = np.packbits(重建掩膜.ravel())，shape = 掩膜形状（与库中预处理后掩膜同形状、同 C 序）
  bytes.jsonl       每行 {uid, bytes, ok, …}：真实码流 / 文件字节，ok = 解码核对通过
输出 metrics.jsonl，每行：
  六项（与项目主口径逐位相同：参照 = 库中预处理掩膜及其 Lee 骨架，metrics_full.score_full）；
  解耦拓扑指标：TD_k / BD_k / clDice_k（参照骨架改用 kimimaro TEASAR，与编码器用的 Lee 骨架无关）；
  β0 / β1 / β2 及其与参照之差（β0：前景 26 连通分量数；β2：封闭空腔数（背景 6 连通、不触边界）；β1 = β0 + β2 − χ）。
kimimaro 骨架与其分支解析缓存在 --cache（不写库目录）。须在 conda 环境 baselines 中运行（kimimaro、cc3d）。

§82.42.39 第 1 条（2026-10-10）：--no-inner-kc = 「全程不做连通域处理」口径。缺省（不给该开关）行为与输出逐键不变。
  给了开关：metrics.jsonl 里的 TD / BD / precision / recall / TD_k / BD_k 改为对**原始预测**直接算（不再先做 keep_components），
  每行带 inner_kc = false；Dice / clDice / clDice_k / β 本来就用原始预测，不变。同一遍计算里把原口径（评估内部先做 KC）的
  同一行另写到 --innerkc-out（缺省 <臂>/metrics_innerkc.jsonl，每行带 inner_kc = true），备查。
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, load_mask                                         # noqa: E402
from metrics_full import reference_full, score_full                        # noqa: E402
from atm_metrics import skeleton_parsing, tree_parsing                     # noqa: E402

K6 = ("DSC", "clDice", "TD", "BD", "precision", "recall")
TEASAR = dict(scale=1.5, const=1.0, pdrf_scale=100000, pdrf_exponent=4)     # 物理单位 mm；运行前定死（§82.41）
CACHE = None
NO_INNER_KC = False                                                         # --no-inner-kc；缺省 False = 原口径
KCDEP = ("TD", "BD", "precision", "recall")                                 # score_full 里先对预测做 keep_components 再算的四项


def lee_skeleton(uid, mk):
    """参照的 Lee 骨架：只读库里已有的缓存（项目主口径）；没有则现算、不写库。"""
    p = BANK / f"{uid}.refskel.npz"
    if p.is_file():
        return np.unpackbits(np.load(p)["bits"])[: mk.size].reshape(mk.shape).astype(bool)
    from skimage.morphology import skeletonize
    return skeletonize(mk, method="lee").astype(bool)


def kimi_reference(uid, mk, sp):
    """kimimaro（TEASAR）骨架体素化 + ATM 分支解析（同 metrics_full.reference_full 的做法），缓存到 CACHE。"""
    f = CACHE / f"{uid}.kimi.npz"
    if f.is_file():
        z = np.load(f); sk = np.unpackbits(z["bits"])[: mk.size].reshape(mk.shape).astype(bool); ids_on = z["ids"]
    else:
        import kimimaro
        skels = kimimaro.skeletonize(mk.astype(np.uint8), teasar_params=TEASAR, anisotropy=tuple(float(x) for x in sp),
                                     dust_threshold=0, fix_branching=True, fix_borders=True, progress=False, parallel=1)
        sk = np.zeros(mk.shape, bool)
        for s in skels.values():
            v = np.round(s.vertices / np.asarray(sp)).astype(np.int64)
            for a, b in s.edges:                                          # 边两端之间按体素直线补全，保证 26 连通
                p, q = v[a], v[b]; n = int(np.abs(q - p).max()) + 1
                for t in np.linspace(0.0, 1.0, n):
                    x = np.round(p + t * (q - p)).astype(np.int64)
                    if np.all(x >= 0) and np.all(x < mk.shape):
                        sk[tuple(x)] = True
        sk &= mk
        parse, cd, _ = skeleton_parsing(sk.astype(np.uint8))
        pars = tree_parsing(parse, mk.astype(np.uint8), cd)
        ids_on = (pars.ravel()[np.flatnonzero(sk)]).astype(np.uint32)
        tmp = CACHE / f"{uid}.kimi.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, bits=np.packbits(sk.ravel()), ids=ids_on); tmp.replace(f)
    idx = np.flatnonzero(sk); counts = np.bincount(ids_on, minlength=1)[1:]
    return dict(label=mk, skeleton=sk, skel_idx=idx, ids_on=ids_on, counts=counts, keep=counts > 0)


def betti(m):
    import cc3d
    from skimage.measure import euler_number
    m = np.asarray(m, bool)
    if not m.any():
        return 0, 0, 0
    b0 = int(cc3d.connected_components(m.astype(np.uint8), connectivity=26).max())
    bg = np.pad(~m, 1, constant_values=True)
    lab = cc3d.connected_components(bg.astype(np.uint8), connectivity=6)
    outer = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    b2 = int(len(set(np.unique(lab).tolist()) - set(outer.tolist()) - {0}))
    chi = int(euler_number(m, connectivity=3))
    return b0, b0 + b2 - chi, b2


def one(args):
    uid, arm_dir = args
    t0 = time.monotonic(); out = dict(uid=uid, ds=uid.split("__")[0])
    try:
        d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d)
        z = np.load(arm_dir / "masks" / f"{uid}.npz")
        P = np.unpackbits(z["bits"])[: L.size].reshape(L.shape).astype(bool)
        assert tuple(z["shape"]) == L.shape, (tuple(z["shape"]), L.shape)
        s = score_full(P, reference_full(uid, L, lee_skeleton(uid, L), BANK), with_raw=NO_INNER_KC)
        out.update({k: s[k] for k in K6})
        rk = kimi_reference(uid, L, sp); sk = score_full(P, rk, with_raw=NO_INNER_KC)
        out.update(TD_k=sk["TD"], BD_k=sk["BD"], clDice_k=sk["clDice"], n_branch_k=sk["n_branch_ref"])
        if NO_INNER_KC:                                                       # 主键换成不做内部 KC 的值；原口径的值放 _innerkc，由 main 另写一行
            out["_innerkc"] = dict({k: s[k] for k in KCDEP}, TD_k=sk["TD"], BD_k=sk["BD"])
            out.update({k: s[k + "_raw"] for k in KCDEP}, TD_k=sk["TD_raw"], BD_k=sk["BD_raw"], inner_kc=False)
        bp, br = betti(P), betti(L)
        out.update(b0=bp[0], b1=bp[1], b2=bp[2], b0_ref=br[0], b1_ref=br[1], b2_ref=br[2],
                   db0=abs(bp[0] - br[0]), db1=abs(bp[1] - br[1]))
    except Exception as ex:
        out["error"] = repr(ex)[:300]
    out["sec"] = round(time.monotonic() - t0, 1)
    return out


def main():
    global CACHE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--uids-file", type=Path, default=None, help="缺省：masks/ 下全部")
    ap.add_argument("--cache", type=Path, default=ROOT / "outputs/baselines/refcache")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-inner-kc", action="store_true", help="全程不做连通域处理：TD / BD / precision / recall / TD_k / BD_k 对原始预测算（§82.42.39）")
    ap.add_argument("--innerkc-out", type=Path, default=None, help="--no-inner-kc 时原口径的同一行另写到这里（缺省 <臂>/metrics_innerkc.jsonl）")
    a = ap.parse_args()
    global NO_INNER_KC
    NO_INNER_KC = bool(a.no_inner_kc)
    CACHE = a.cache; CACHE.mkdir(parents=True, exist_ok=True)
    out = a.out or (a.arm_dir / "metrics.jsonl")
    uids = sorted(p.stem for p in (a.arm_dir / "masks").glob("*.npz"))
    if a.uids_file:
        want = {l.strip() for l in open(a.uids_file) if l.strip()}; uids = [u for u in uids if u in want]
    done = {json.loads(l)["uid"] for l in open(out) if "error" not in json.loads(l)} if out.exists() else set()
    todo = [u for u in uids if u not in done]
    print(f"{a.arm_dir}：{len(uids)} 例，待算 {len(todo)}", flush=True)
    alt = (a.innerkc_out or (a.arm_dir / "metrics_innerkc.jsonl")) if NO_INNER_KC else None
    have = {json.loads(l)["uid"] for l in open(alt) if "error" not in json.loads(l)} if (alt and alt.exists()) else set()
    with Pool(a.workers) as pool, open(out, "a") as fh:
        for r in pool.imap_unordered(one, [(u, a.arm_dir) for u in todo]):
            ik = r.pop("_innerkc", None)
            if ik is not None and r["uid"] not in have:                       # 原口径的同一行（已有的不重复写）
                with open(alt, "a") as fa:
                    fa.write(json.dumps(dict(r, **ik, inner_kc=True)) + "\n")
            fh.write(json.dumps(r) + "\n"); fh.flush()


if __name__ == "__main__":
    main()
