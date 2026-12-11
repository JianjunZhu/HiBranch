#!/usr/bin/env python3
"""附表口径：不做连通域处理的主行臂（<臂>）→ 项目统一 tree_reconstruct.keep_components（默认阈值）→ 附表臂（<臂>_kc）。

主行是不做连通域处理的那一臂（§82.42.44 撤回条，用户 2026-10-12）；本脚本只出附表用的掩膜。
与 experiments/baselines/realbytes/rb_common.post_mask 同式：P = keep_components(raw) if raw.any() else raw。
不动 --raw-dir 里的任何文件；输出臂的 bytes.jsonl 逐行照抄原记录，只把 dice / n_fg 换成 KC 后的值并加 dice_prekeep / n_fg_raw。
本机 CPU 运行（conda 环境 baselines）；用法：off_kc.py --raw-dir outputs/baselines/X --arm-dir outputs/baselines/X_kc --workers 6
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from off_common import assert_not_test, load_mask                           # noqa: E402

RAW = ARM = None


def one(rec):
    from tree_reconstruct import keep_components
    uid = rec["uid"]; z = np.load(RAW / "masks" / f"{uid}.npz"); shape = tuple(int(x) for x in z["shape"])
    raw = np.unpackbits(z["bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    P = keep_components(raw) if raw.any() else raw
    L, _ = load_mask(uid); assert L.shape == P.shape
    np.savez(ARM / "masks" / f"{uid}.npz", bits=np.packbits(P.ravel()), shape=np.asarray(shape, np.int64))
    d = lambda a: round(float(2.0 * (a & L).sum() / max(1, a.sum() + L.sum())), 6)
    out = dict(rec); out.update(dice=d(P), dice_prekeep=d(raw), n_fg=int(P.sum()), n_fg_raw=int(raw.sum()), n_fg_ref=int(L.sum()), post="keep_components")
    return out


def main():
    global RAW, ARM
    ap = argparse.ArgumentParser(); ap.add_argument("--raw-dir", type=Path, required=True); ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    RAW, ARM = a.raw_dir, a.arm_dir; (ARM / "masks").mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in open(RAW / "bytes.jsonl")]; assert_not_test([r["uid"] for r in recs])
    done = {json.loads(l)["uid"] for l in open(ARM / "bytes.jsonl")} if (ARM / "bytes.jsonl").exists() else set()
    todo = [r for r in recs if r["uid"] not in done]
    with Pool(a.workers) as pool, open(ARM / "bytes.jsonl", "a") as fh:
        for r in pool.imap_unordered(one, todo):
            fh.write(json.dumps(r) + "\n"); fh.flush()
    print(f"{ARM}：{len(recs)} 例，本次处理 {len(todo)}")


if __name__ == "__main__":
    main()
