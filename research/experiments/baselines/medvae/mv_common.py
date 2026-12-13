"""Comparison method B9 MedVAE (official code third_party/MedVAE, official weights): paths, lists, test hard censorship, read bank mask.

Only depends on numpy; conda environment medvae (GPU part) and nnunet_v4 (bitstream part) can import. No library paths specified.
Case list is only retrieved from configs/experiments/splits_v2.json (Train / Val); Test is never read.

Axis convention: bank mask is (z, y, x). The official reconstruction script medvae3d_reconstruction_inference.py rearranges SimpleITK's [D, H, W] to [H, W, D]
Send model (img.permute(1, 2, 0)), do as follows: tensor of sent model = bank_mask.transpose(1, 2, 0), after decoding transpose(2, 0, 1) to recover.
Input mapping (pre-registration hard-coded): background → −1, foreground → +1 (normalized value range [−1, 1] endpoints of official loaders); threshold = midpoint 0.
Padding: pad each axis to the nearest multiple of 16 at the end, with value -1 (same as official MVAERecon._process_3d, 4× and 8× both use 16), then crop back after decoding.
"""
import fcntl, json, os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BANK = (Path(__file__).resolve().parents[3] / "data/mixed_bank_v1")
SPLITS = ROOT / "configs/experiments/splits_v2.json"
BL = ROOT / "outputs/baselines"
MV = BL / "medvae"                                   # Notes, logs, step length subset
WORK = BL / "medvae_work"                            # Hidden tensor, histogram
WEIGHTS = ROOT / "third_party/MedVAE_weights/model_weights"
MODELS = {"4x": dict(name="medvae_4_1_3d", cf=4, cfg=WEIGHTS / "medvae_4x1.yaml", ckpt=WEIGHTS / "vae_4x_1c_3D.ckpt", arm="medvae_4x_pre"),
          "8x": dict(name="medvae_8_1_3d", cf=8, cfg=WEIGHTS / "medvae_8x1.yaml", ckpt=WEIGHTS / "vae_8x_1c_3D.ckpt", arm="medvae_8x_pre"),
          # Arm 2: last weights after 30 training rounds fine-tuning on this project (exported from model.pt via mv_ft_export.py; exists only after training)
          "4x_ft": dict(name="medvae_4_1_3d", cf=4, cfg=WEIGHTS / "medvae_4x1.yaml", ckpt=MV / "ft/full/vae_4x_1c_3D_ft_last.ckpt", arm="medvae_4x_ft")}
PAD_K = 16
FG, BG, THR = 1.0, -1.0, 0.0
TAGS = ("q64", "q32", "q16", "q08", "q04", "q02")


def _split(split):
    if split not in ("Train", "Val"):
        raise SystemExit(f"Refusing to read split {split!r}: Use only Train / Val")
    sp = json.load(open(SPLITS, encoding="utf-8"))["datasets"]
    return [(ds, f"{ds}__{c.replace('/', '~')}") for ds, e in sp.items() for c in e[split]]


_TEST = None


def test_uids():
    global _TEST
    if _TEST is None:
        sp = json.load(open(SPLITS, encoding="utf-8"))["datasets"]
        _TEST = {f"{ds}__{c.replace('/', '~')}" for ds, e in sp.items() for c in e["Test"]}
    return _TEST


def assert_not_test(ids):
    bad = [u for u in ids if u in test_uids()]
    if bad:
        raise SystemExit(f"Refuse to process case Test {len(bad)} cases: {bad[:3]}")
    return list(ids)


def _first(split, n):
    ids = _split(split)
    return [x[1] for ds in sorted({d for d, _ in ids}) for x in [y for y in ids if y[0] == ds][:n]]


def uids_of(split):
    """val: Val 704 case; train: Train 4505 case; sel: selection step subset, same expression as rb_common.uids_of('sel') (= inr_codec.train20())."""
    if split == "val":
        out = [u for _, u in _split("Val")]
    elif split == "train":
        out = [u for _, u in _split("Train")]
    elif split == "sel":
        out = _first("Train", 2)[:20]
    else:
        raise SystemExit(split)
    return assert_not_test(out)


def load_mask(uid):
    assert_not_test([uid])
    d = np.load(BANK / f"{uid}.npz")
    shape = tuple(int(x) for x in d["crop_shape"])
    m = np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    return m, d["spacing"].astype(np.float64)


def grid_of(uid):
    assert_not_test([uid])
    d = np.load(BANK / f"{uid}.npz")
    return tuple(int(x) for x in d["crop_shape"]), tuple(float(x) for x in np.asarray(d["spacing"], np.float32))


def lat_shape(crop_shape, cf):
    """Clip box shape (z, y, x) → Latent tensor shape (model axis order [y, x, z], each axis padded to multiple of 16 then divided by compression factor)."""
    z, y, x = crop_shape
    return tuple((-(-n // PAD_K) * PAD_K) // cf for n in (y, x, z))


def append_jsonl(path, rec):
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); fcntl.flock(fh, fcntl.LOCK_UN)


def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if Path(path).is_file() else []


def dice(P, L):
    s = int(P.sum()) + int(L.sum())
    return 2.0 * int(np.logical_and(P, L).sum()) / s if s else 1.0


def save_mask(arm, uid, P):
    """convention in eval_masks.py (bits = packbits, shape); compress npz."""
    (arm / "masks").mkdir(parents=True, exist_ok=True)
    tmp = arm / "masks" / f".{uid}.{os.getpid()}.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape))
    tmp.replace(arm / "masks" / f"{uid}.npz")


def arm_dir(model, tag, split):
    """Val: outputs/baselines/medvae_<tier>_pre (fp32) or ..._pre_q<step>; select step subset: outputs/baselines/medvae/select/."""
    name = MODELS[model]["arm"] + ("" if tag == "fp32" else f"_{tag}")
    if split == "val":
        return BL / name
    return MV / "select" / (name + ("_fp32" if tag == "fp32" else ""))
