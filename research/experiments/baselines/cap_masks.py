#!/usr/bin/env python3
"""§82.42.2 B5：显式中心线 + 半径模型（未压缩表征 + evaluate.py 的 cap 臂，零学习胶囊），导出统一格式掩膜。

逐例（缺省 Val 全部 704 例，不读 Test）：
  load_rep(uid, "os2s2")
  → evaluate.decode_rep（graph_rep.decode_graph(alpha = 1, K = 2, synth_junc = True)，缝合读 junc 分组，零比特）
  → 锚点 C、R = 2r 与胶囊边 E
  → probe_datasets.rasterise_capsules(C, R / 2, E, shape, sp)（胶囊半径 r；与 evaluate.py cap 臂逐行同口径）
  → tree_reconstruct.keep_components（KC，与本方法、逐例 INR 相同的连通分量保留）
输出（统一格式，eval_masks.py 直接读）：
  <out>/masks/<uid>.npz   np.savez：bits = np.packbits(重建.ravel())，shape = np.array(形状)
  <out>/bytes.jsonl       每行 uid、ds、n_scalars = 14 × n_branch、bytes = 4 × n_scalars、ok，另记诊断量：
    n_scalars：每分支三次 Bernstein 中心线 12 个 + 对数半径一次多项式 2 个（表征里即 float32）；逐例断言表征确为 14 个 / 分支；
    bytes：fp32 名义存储（无码流）。根位姿 12 个 float64、拓扑（父分支、分叉分组、环的额外边）不计入，extra_bits 照表征原值另记；
    ok：重建完成，且存盘掩膜回读与内存中的重建逐位相同（无码流，不涉及解码核对）；
    dice_prekeep / dice：KC 前 / 后对参照掩膜的 Dice（0–1，只作诊断；正式指标一律由 eval_masks.py 算）。
全程 CPU。须用 nnunet_v4 环境运行（evaluate.py 在模块级 import torch）。
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(ROOT / "experiments/data_prep"))
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, load_mask, load_rep, uids                        # noqa: E402
from evaluate import decode_rep                                            # noqa: E402  cap 臂的同一函数（K = 2）
import probe_datasets as PD                                                # noqa: E402
from tree_reconstruct import keep_components                               # noqa: E402

REP = "os2s2"                    # 当前方法的表征版本（codec_os2s2）；七类解剖都是 deg = 3、rdeg = 1
SCALARS_PER_BRANCH = 14          # 3 × (3 + 1) + (1 + 1)
OUT_DIR = None


def dice(P, L):
    s = int(P.sum()) + int(L.sum())
    return 2.0 * int(np.logical_and(P, L).sum()) / s if s else 1.0


def save_mask(d, u, P):
    tmp = d / f"{u}.npz.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape))
    tmp.replace(d / f"{u}.npz")


def one(uid):
    t0 = time.monotonic(); out = dict(uid=uid, ds=uid.split("__")[0], rep=REP)
    try:
        d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d); shape = L.shape
        r = load_rep(uid, REP)
        nb = int(r["n_branch"]); spb = int(r["curve"].shape[1] + r["rprof"].shape[1])
        assert r["curve"].shape[0] == nb and r["rprof"].shape[0] == nb, (r["curve"].shape, r["rprof"].shape, nb)
        assert spb == SCALARS_PER_BRANCH and 3 * (r["deg"] + 1) + (r["rdeg"] + 1) == spb, (r["deg"], r["rdeg"], spb)
        C, R, E = decode_rep(r, r["curve"], r["rprof"])                       # evaluate.py cap 臂：K = 2
        P_raw = PD.rasterise_capsules(C, R / 2.0, E, shape, sp)               # 胶囊半径 r = R / 2
        P = keep_components(P_raw) if P_raw.any() else P_raw
        save_mask(OUT_DIR / "masks", uid, P)
        z = np.load(OUT_DIR / "masks" / f"{uid}.npz")
        back = np.unpackbits(z["bits"])[: P.size].reshape(tuple(int(x) for x in z["shape"])).astype(bool)
        n_scalars = SCALARS_PER_BRANCH * nb
        out.update(n_scalars=n_scalars, bytes=4 * n_scalars, ok=bool(np.array_equal(back, P)),
                   n_branch=nb, deg=int(r["deg"]), rdeg=int(r["rdeg"]), anatomy=str(r["anatomy"]),
                   extra_bits=float(r["extra_bits"]), n_components_rep=int(r["n_components"]),
                   n_anchor=int(len(C)), n_edge=int(len(E)), shape=list(shape),
                   vox_ref=int(L.sum()), vox_raw=int(P_raw.sum()), vox=int(P.sum()), kc_removed=int(P_raw.sum() - P.sum()),
                   dice_prekeep=round(dice(P_raw, L), 6), dice=round(dice(P, L), 6))
    except Exception as ex:
        out.update(ok=False, error=repr(ex)[:300])
    out["sec"] = round(time.monotonic() - t0, 1)
    return out


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/baselines/b5_explicit")
    ap.add_argument("--uids", default="val704", help="val704（Val 全部）或逗号分隔的 uid")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    OUT_DIR = a.out; (OUT_DIR / "masks").mkdir(parents=True, exist_ok=True)
    todo = [u for _, u in uids("Val")] if a.uids == "val704" else [u for u in a.uids.split(",") if u]
    f = OUT_DIR / "bytes.jsonl"
    done = {r["uid"] for r in map(json.loads, open(f)) if r.get("ok")} if f.exists() else set()
    todo = [u for u in todo if u not in done]
    print(f"{OUT_DIR}：待做 {len(todo)} 例（已完成 {len(done)}）", flush=True)
    with Pool(a.workers) as pool, open(f, "a") as fh:
        for r in pool.imap_unordered(one, todo):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
            print(json.dumps({k: r.get(k) for k in ("uid", "n_branch", "bytes", "ok", "dice_prekeep", "dice", "kc_removed", "sec", "error")},
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
