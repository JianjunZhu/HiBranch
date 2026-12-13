#!/usr/bin/env python3
"""T2a Stage 0 (G0, EXPERIMENT_LOG §82.42.1) Shared: Path, Anatomy and Segmentation, Train subset, mask read/write.

Depends only on numpy (both conda environments can import: nnunet_v4 sampling/reconstruction / baselines running kimimaro measurement).
Default read-only Train / Val (splits_v2); Test must be explicitly called by a final freeze process with allow_test=True.
"""
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, uids, load_mask                     # noqa: E402
from build_bank import ANATOMY                               # noqa: E402

OUT = ROOT / "outputs/repr/g0"
AN_ORDER = ["airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric"]
AN_ZH = {"airway": "Airway", "cerebral": "Cerebral arteries", "pulmonary": "Pulmonary vessels", "coronary": "Coronary arteries", "liver": "Hepatic vessels",
         "aorta": "Aorta", "mesenteric": "Mesenteric vessels"}
TAUS = (0.7, 0.85, 1.0)
SUBSET_SEED = 20261001                     # Sampling seeds of Train subset (τ-selected reference set / B0·R1 anchor set)
SEED_BASE = {"smoke": 9_000_000, "tau": 0, "val": 1_000_000, "test": 2_000_000}   # Each stage uses non-overlapping seed starting points
SMALL_N = 50                               # Generate <50 anatomy photos, GENERATION_PLAN_v1 §4.4, isolated labeling, descriptive only
# Same patient's arterial/venous (or CT/MR) are grouped together; training subset is mutually disjoint across groups
FAMILY = {"Lung3D-A": "Lung3D", "Lung3D-V": "Lung3D", "AirRC-A": "AirRC", "AirRC-V": "AirRC", "HiPaS-A": "HiPaS",
          "HiPaS-V": "HiPaS", "HVM-PV": "HVM", "HVM-HV": "HVM", "HVA-CT-PV": "HVA-CT", "HVA-CT-HV": "HVA-CT",
          "ColonVessels-A": "ColonVessels", "ColonVessels-V": "ColonVessels", "TopBrain-CT-A": "TopBrain",
          "TopBrain-MR-A": "TopBrain"}


def by_anat(split, allow_test=False):
    """{anatomy: [uid...]} (splits_v2 order). Test allows explicit freeze flow only at final stage."""
    assert split in ("Train", "Val", "Test"), f"Unknown split: {split}"
    assert split != "Test" or allow_test, "G0 defaults to not reading Test; only the final freeze process explicitly allows_test=True"
    out = defaultdict(list)
    for ds, u in uids(split):
        out[ANATOMY[ds]].append(u)
    return {a: out[a] for a in AN_ORDER}


def train_by_ds():
    """{Dataset: [Train uid...]} (splits_v2 order). Donor stratified by dataset."""
    out = defaultdict(list)
    for ds, u in uids("Train"):
        out[ds].append(u)
    return dict(out)


def ds_of(u):
    return u.split("__")[0]


def strata(an, which="val"):
    """Anatomy an layering: [(dataset, count)], ordered by splits_v2 dataset sequence. which = val (number of cases per val dataset) or sel_ref (selected τ reference set)."""
    if which in ("val", "test"):
        lst = by_anat("Val" if which == "val" else "Test", allow_test=(which == "test"))[an]
    else:
        lst = load_subsets()[which][an]
    order = []
    for ds, _ in uids("Test" if which == "test" else "Val"):
        if ANATOMY[ds] == an and ds not in order:
            order.append(ds)
    cnt = defaultdict(int)
    for u in lst:
        cnt[ds_of(u)] += 1
    return [(d, cnt[d]) for d in order if cnt[d] > 0]


def aniso(sp):
    sp = np.asarray(sp, np.float64)
    return float(sp.max() / sp.min())


def group_of(u):
    d = np.load(BANK / f"{u}.npz"); ds = str(d["ds"])
    return f"{FAMILY.get(ds, ds)}/{str(d['subject'])}"


def make_subsets():
    """Each anatomy: Train randomly splits by patient group into two halves, each drawing n_val(a) cases without replacement → sel_ref (selects τ reference set) and anchor (B0 / R1 source)."""
    tr, va = by_anat("Train"), by_anat("Val")
    out = dict(seed=SUBSET_SEED, rule="Randomly split cases (FAMILY + subject) into two halves, each half randomly samples n_val(a) cases without replacement; the two halves are mutually exclusive and group-disjoint",
               n_val={a: len(va[a]) for a in AN_ORDER}, sel_ref={}, anchor={}, n_train={a: len(tr[a]) for a in AN_ORDER})
    for ai, a in enumerate(AN_ORDER):
        rng = np.random.default_rng([SUBSET_SEED, ai]); n = len(va[a])
        grp = defaultdict(list)
        for u in sorted(tr[a]):
            grp[group_of(u)].append(u)
        keys = sorted(grp); perm = rng.permutation(len(keys)); half = len(keys) // 2
        side = [[u for k in perm[:half] for u in grp[keys[k]]], [u for k in perm[half:] for u in grp[keys[k]]]]
        assert min(len(s) for s in side) >= n, f"{a}: Train is not divisible into two parts"
        pick = [sorted(rng.choice(sorted(s), n, replace=False).tolist()) for s in side]
        out["sel_ref"][a], out["anchor"][a] = pick
        assert not set(pick[0]) & set(pick[1])
    return out


def load_subsets():
    return json.loads((OUT / "subsets.json").read_text())


# Encoding source of R1 (2026-10-01 Coordinator request: GPU memory pressure; encoding process reduced to one per card; prioritize reusing existing outputs):
# outputs/mixed/rate13/train_03 final method on Train 413 cases (first 20 cases per dataset) symbol (§82.37)
# outputs/repr/g0/r1_encode         Encoding started from anchor subset anchor (stopped by group, completed parts available)
# outputs/repr/g0/r1_encode_topup coronary top-up (one process per card)
# All three flags are identical (final_method.json's encoder.flags + --split Train --no-score).
R1_RUNS = [ROOT / "outputs/mixed/rate13/train_0.03", OUT / "r1_encode", OUT / "r1_encode_topup"]


def r1_rows():
    """{uid: (run_dir, line)}: cases with successful encoding from three sources, possessing a symbol file with q = 0.1, where the later source covers the same uid as the earlier one."""
    out = {}
    for run in R1_RUNS:
        for f in sorted(run.glob("val_s*.jsonl")):
            for l in open(f):
                r = json.loads(l)
                if "error" not in r and "shape_codec" in r and "0.1" in r["shape_codec"]["res"]:
                    out[r["uid"]] = (str(run), r)
    return out


def load_r1_subset():
    return json.loads((OUT / "r1_subset.json").read_text())


def sid_seed(sid):
    """Point cloud sampling seed: first 8 characters of SHA256 of sample id (GENERATION_PLAN_v1 §3.2)."""
    return int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16)


def save_mask(path, P, **extra):
    """mask (bits = packbits, shape) + auxiliary fields (voxel spacing, etc.), atomic write."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape), **extra)
    tmp.replace(path)


def read_mask(path):
    z = np.load(path); shape = tuple(int(x) for x in z["shape"])
    return np.unpackbits(z["bits"])[: int(np.prod(shape))].reshape(shape).astype(bool), z


def bank_mask(uid):
    d = np.load(BANK / f"{uid}.npz")
    return load_mask(d), d["spacing"].astype(np.float64)
