"""Compute rasterization and measurement limits from the native Train masks."""
import hashlib
import json
from functools import lru_cache

import numpy as np

import g0_common as G


def summarize(values):
    return dict(max=int(max(values)), p99=float(np.percentile(values, 99)),
                median=float(np.median(values)))


def measure(uid):
    mask, spacing = G.bank_mask(uid)
    if mask.ndim != 3 or not mask.any():
        raise ValueError(f"{uid}: expected a nonempty 3-D mask")
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError(f"{uid}: invalid spacing")
    # Project one axis at a time to avoid materializing a large foreground index matrix.
    widths = []
    for axes in ((1, 2), (0, 2), (0, 1)):
        positions = np.flatnonzero(mask.any(axis=axes))
        widths.append(positions[-1] - positions[0] + 1)
    return mask.size, int(mask.sum()), widths * spacing


def fingerprint(groups):
    return hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest()


def main():
    groups = G.by_anat("Train")
    if not any(groups.values()):
        raise ValueError("No training cases in HIBRANCH_SPLITS")
    stats = {key: {} for key in ("crop", "vox", "ext")}
    for anatomy, cases in groups.items():
        if not cases:
            continue
        crops, foreground, extents = zip(*(measure(uid) for uid in cases))
        stats["crop"][anatomy] = summarize(crops)
        stats["vox"][anatomy] = summarize(foreground)
        stats["ext"][anatomy] = np.max(extents, axis=0).tolist()
        print(anatomy, len(cases), flush=True)
    G.OUT.mkdir(parents=True, exist_ok=True)
    for key, values in stats.items():
        path = G.OUT / f"train_{key}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(by_anat=values, train_sha256=fingerprint(groups)),
                                  allow_nan=False, indent=2))
        tmp.replace(path)
    load.cache_clear()


@lru_cache(None)
def load(key):
    path = G.OUT / f"train_{key}.json"
    hint = f"Check {path} and run python experiments/repr/train_limits.py"
    if not path.is_file():
        raise FileNotFoundError(hint)
    doc = json.loads(path.read_text())
    groups = G.by_anat("Train")
    if "train_sha256" in doc and doc["train_sha256"] != fingerprint(groups):
        raise ValueError(f"Training cohort changed. {hint}")
    values = doc["by_anat"]
    if not values or set(values) != {a for a, cases in groups.items() if cases}:
        raise ValueError(f"Inconsistent anatomy coverage. {hint}")
    for anatomy, row in values.items():
        x = np.asarray(row if key == "ext" else row["max"], dtype=float)
        if x.shape != ((3,) if key == "ext" else ()) or not np.all(np.isfinite(x) & (x > 0)):
            raise ValueError(f"Invalid limit for {anatomy}. {hint}")
    return values


if __name__ == "__main__":
    main()
