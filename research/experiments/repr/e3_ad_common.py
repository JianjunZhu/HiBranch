#!/usr/bin/env python3
"""E3 × 自解码器对比方法（DeepSDF 官方版 / DGCI 128 维）的公用部分（EXPERIMENT_LOG §82.42.156 预登记）。

观测域 D_obs = O⁺ \\ H⁺（O⁺ / H⁺ = O / H 的 26 邻接膨胀 2 次，与 e3_eval.py 同一定义）。拟合点只取 D_obs 内。
坐标约定：库掩膜数组序 (z, y, x)，体素 i 的中心在 i × 间距（mm），与 off_common.voxel_centers_mm、prep_mix_dgci 一致。
"""
import json, os, zlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/e3"
SHARED = ROOT / "data/mixed_bank_v1"
E3_BANK = ROOT / "data/e3_bank"
S26 = np.ones((3, 3, 3), bool)
SPLITS = ("sel_ref", "val")


def seed_of(cid):
    return zlib.crc32(cid.encode()) & 0x7FFFFFFF


def unpack(z, key, shape):
    return np.unpackbits(z[key])[: int(np.prod(shape))].reshape(shape).astype(bool)


def cases(split, only=""):
    assert split in SPLITS, "只允许 sel_ref / val（不读 Test）"
    cs = [json.loads(l) for l in open(OUT / "cut" / split / "cases.jsonl")]
    if only:
        keep = set(only.split(","))
        cs = [c for c in cs if c["cid"] in keep]
    return cs


def load_case(split, cid):
    """返回 O、H、D_obs（bool，数组序）、间距、形状、截桩信息。"""
    z = np.load(OUT / "cut" / split / "cases" / f"{cid}.npz")
    sh = tuple(int(x) for x in z["shape"]); sp = z["spacing"].astype(np.float64)
    O = unpack(z, "O", sh); H = unpack(z, "H", sh)
    Od = ndi.binary_dilation(O, S26, iterations=2); Hd = ndi.binary_dilation(H, S26, iterations=2)
    return dict(O=O, H=H, Od=Od, Hd=Hd, Dobs=Od & ~Hd, sp=sp, shape=sh, uid=str(z["uid"]), an=str(z["an"]))


def full_mask(uid):
    d = np.load(SHARED / f"{uid}.npz")
    sh = tuple(int(x) for x in d["crop_shape"])
    return np.unpackbits(d["mask_bits"])[: int(np.prod(sh))].reshape(sh).astype(bool), d["spacing"].astype(np.float64)


def in_mask(M, pts_mm, sp):
    """点（数组序 mm）所在最近体素是否属于 M；框外记 False。"""
    ijk = np.rint(pts_mm / sp[None]).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < np.asarray(M.shape)[None]), 1)
    out = np.zeros(len(pts_mm), bool)
    out[ok] = M[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    return out


def save_mask(path, P):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.asarray(P.shape, np.int64))
    tmp.replace(path)


def claim(d, key):
    d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / key, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()}\n".encode()); os.close(fd)
    return True


def append_jsonl(path, rec):
    import fcntl
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); fcntl.flock(fh, fcntl.LOCK_UN)
