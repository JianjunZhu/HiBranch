#!/usr/bin/env python3
"""Common part of E3 × VAE-based comparison method (DeepSDF official version / DGCI 128-dimensional) (EXPERIMENT_LOG §82.42.156 pre-registered).

Observation domain D_obs = O⁺ \\ H⁺ (O⁺ / H⁺ = O / H with 26-neighbor dilation twice, same definition as in e3_eval.py). Fitting points are only selected within D_obs.
Coordinate convention: bank mask array index (z, y, x), voxel i center at i × spacing (mm), consistent with off_common.voxel_centers_mm, prep_mix_dgci.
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
    assert split in SPLITS, "Only allow sel_ref / val (do not read Test)"
    cs = [json.loads(l) for l in open(OUT / "cut" / split / "cases.jsonl")]
    if only:
        keep = set(only.split(","))
        cs = [c for c in cs if c["cid"] in keep]
    return cs


def load_case(split, cid):
    """return O, H, D_obs (bool, array idx), spacing, shape, stub information."""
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
    """Whether the nearest voxel of point (array index in mm) belongs to M; outside box: False."""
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
