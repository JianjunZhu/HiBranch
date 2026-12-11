#!/usr/bin/env python3
"""B2 0.5 mm 敏感性的数据准备：气道子集（ATM22、CrossAir）的 Train 与 Val 掩膜重采样到 0.5 mm 各向同性，导出前景坐标。

可在 conda 环境 baselines 或 pcgc 中运行（只用 numpy / scipy）。只读库；名单只从 splits_v2.json 取，Test 一律拒绝。
重采样规则见 vs_common.to_iso（体素中心对齐、三线性、≥ 0.5）。不做论文的中心填充（640 × 640 × 832）：稀疏表示下填充只改坐标原点，
不改结构；坐标原点 = 裁剪框原点。另记每例 0.5 mm 下的形状，并判断是否超出论文的填充框（物理范围 > 320 × 320 × 416 mm）。
输出 outputs/baselines/vaessel_work/iso05/pts/<uid>.npz：coords（int16，N×3）、shape（0.5 mm 网格形状）、native_shape、spacing；
     以及 iso05/stats.jsonl。
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vs_common import AIRWAY_DS, WORK, assert_not_test, load_mask, split_uids, to_iso   # noqa: E402

PTS = WORK / "iso05" / "pts"


def one(uid):
    f = PTS / f"{uid}.npz"
    if f.is_file():
        return None
    t0 = time.monotonic()
    L, sp = load_mask(uid)
    M = to_iso(L, sp)
    c = np.argwhere(M).astype(np.int16)
    tmp = PTS / f"{uid}.tmp.npz"
    np.savez(tmp, coords=c, shape=np.array(M.shape, np.int32), native_shape=np.array(L.shape, np.int32), spacing=sp); tmp.replace(f)
    ext = sorted([(n - 1) * s for n, s in zip(L.shape, sp)])
    q = c.astype(np.int64) // 8
    n_blk = int(len(np.unique((q[:, 0] << 22) | (q[:, 1] << 11) | q[:, 2]))) if len(c) else 0     # r_s = 8 的瓶颈坐标数（相位 0）
    return dict(uid=uid, ds=uid.split("__")[0], native_shape=list(L.shape), iso_shape=list(M.shape), n_native=int(L.sum()),
                n_iso=int(len(c)), n_blk=n_blk, extent_mm=[round(float(x), 2) for x in ext],
                exceeds_paper_box=bool(ext[2] > 416 or ext[1] > 320), sec=round(time.monotonic() - t0, 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["Train", "Val"])
    ap.add_argument("--uids-file", type=Path, default=None)
    ap.add_argument("--all", action="store_true", help="§82.42.36 忠实版：全部 21 个数据集（缺省只导出气道子集，行为不变）")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.uids_file:
        uids = [l.strip() for l in open(a.uids_file) if l.strip()]
    else:
        uids = [u for s in a.splits for u in split_uids(s, None if a.all else AIRWAY_DS)]
    assert_not_test(uids)
    PTS.mkdir(parents=True, exist_ok=True)
    print(f"{len(uids)} 例", flush=True)
    with Pool(a.workers) as pool, open(WORK / "iso05" / "stats.jsonl", "a") as fh:
        for i, r in enumerate(pool.imap_unordered(one, uids)):
            if r is not None:
                fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 100 == 0:
                print(i, r, flush=True)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
