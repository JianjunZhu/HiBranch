"""B2 VAEsselSparse (reimplemented according to arXiv 2605.01382v1, non-official) public components: partitioning, test hard masking, read bank mask, 0.5 mm resampling.

Only depends on numpy / scipy; conda environments pcgc (training, reconstruction) and baselines (post-processing, evaluation) can be imported.
Do not write to library directory; library is read-only.

Hard intercept: Any incoming uid first passes assert_not_test(); Test list comes from configs/experiments/splits_v2.json.
List of all cases is only retrieved from splits_v2.json (Train / Val), never from library directory ls.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BANK = (Path(__file__).resolve().parents[3] / "data/mixed_bank_v1")
SPLITS = ROOT / "configs/experiments/splits_v2.json"
OUT = ROOT / "outputs/baselines"
WORK = OUT / "vaessel_work"
AIRWAY_DS = ("ATM22", "CrossAir")                      # Anatomy from mixed bank = two datasets of airway (build_bank.ANATOMY)
ANATOMY = {"CrossAir": "airway", "ATM22": "airway",     # Identical to experiments/mixed/build_bank.py's ANATOMY (copied here because pcgc environment cannot import build_bank)
           "COSTA": "cerebral", "TopBrain-CT-A": "cerebral", "TopBrain-MR-A": "cerebral",
           "Lung3D-A": "pulmonary", "Lung3D-V": "pulmonary", "AirRC-A": "pulmonary", "AirRC-V": "pulmonary",
           "HiPaS-A": "pulmonary", "HiPaS-V": "pulmonary", "PARSE2022": "pulmonary",
           "ImageCAS": "coronary",
           "HVM-PV": "liver", "HVM-HV": "liver", "HVA-CT-PV": "liver", "HVA-CT-HV": "liver",
           "TS-Aorta": "aorta", "AVT": "aorta",
           "ColonVessels-A": "mesenteric", "ColonVessels-V": "mesenteric"}
ISO = 0.5                                               # isotropic spacing (mm)


def split_uids(split, datasets=None):
    """case → uid (same rule as experiments/mixed/common.uids: replace "/" with "~")."""
    if split not in ("Train", "Val"):
        raise SystemExit(f"Refusing to read split {split!r}: This baseline uses only Train / Val (Test not read before freezing)")
    sp = json.load(open(SPLITS))["datasets"]
    out = []
    for ds, e in sp.items():
        if datasets is None or ds in datasets:
            out += [f"{ds}__{c.replace('/', '~')}" for c in e[split]]
    return out


_TEST = None


def test_uids():
    global _TEST
    if _TEST is None:
        sp = json.load(open(SPLITS))["datasets"]
        _TEST = {f"{ds}__{c.replace('/', '~')}" for ds, e in sp.items() for c in e["Test"]}
    return _TEST


def assert_not_test(ids):
    """Hard intercept: Exit the entire process if any Test case is found in the list (called before reading any files)."""
    bad = [u for u in ids if u in test_uids()]
    if bad:
        raise SystemExit(f"Refuse to process case Test {len(bad)} cases: {bad[:3]}")
    return list(ids)


def read_uids(path):
    return assert_not_test([l.strip() for l in open(path) if l.strip()])


def load_mask(uid):
    """preprocessed mask in bank (same as experiments/mixed/common.load_mask) + spacing."""
    assert_not_test([uid])
    d = np.load(BANK / f"{uid}.npz")
    shape = tuple(int(x) for x in d["crop_shape"])
    m = np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    return m, d["spacing"].astype(np.float64)


# ---------------- 0.5 mm Isotropic resampling (paper preprocessing; used only for airway subset sensitivity analysis) ----------------
# Voxel center convention follows bank: physical coordinate of index i within clipping box = i · spacing (mm). For 0.5 mm grid, physical coordinate of index j = j · 0.5.
# Forward (native → 0.5 mm): Perform trilinear interpolation of the native mask (0/1 float) at the 0.5 mm grid point, consider foreground if ≥ 0.5.
# Reverse (0.5 mm → native): Perform trilinear interpolation of 0.5 mm grid values (probability or 0/1) at native voxel centers; mark as foreground if > 0.5.
# Both directions use scipy.ndimage.affine_transform (3×3 diagonal matrix: input index = matrix · output index; order = 1, border mode = 0).

def iso_shape(shape, sp, iso=ISO):
    return tuple(int(np.floor((n - 1) * s / iso + 1e-6)) + 1 for n, s in zip(shape, sp))


def to_iso(mask, sp, iso=ISO):
    from scipy.ndimage import affine_transform
    out_shape = iso_shape(mask.shape, sp, iso)
    v = affine_transform(mask.astype(np.float32), np.diag([iso / s for s in sp]), offset=0.0,
                         output_shape=out_shape, order=1, mode="constant", cval=0.0, prefilter=False)
    return v >= 0.5


def from_iso(vol, native_shape, sp, iso=ISO, thr=0.5):
    """vol: float or boolean array on 0.5 mm grid → native grid boolean mask."""
    from scipy.ndimage import affine_transform
    v = affine_transform(np.asarray(vol, np.float32), np.diag([s / iso for s in sp]), offset=0.0,
                         output_shape=tuple(native_shape), order=1, mode="constant", cval=0.0, prefilter=False)
    return v > thr


def pack(mask):
    return np.packbits(np.asarray(mask, bool).ravel())


def unpack(bits, shape):
    return np.unpackbits(bits)[: int(np.prod(shape))].reshape(tuple(int(x) for x in shape)).astype(bool)
