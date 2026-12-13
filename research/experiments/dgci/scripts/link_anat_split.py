"""Group DGCI training pairs by the anatomy recorded in the native case bank."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
from common import uids

EXPECT = {"airway": 900, "pulmonary": 1894, "coronary": 683, "liver": 380,
          "cerebral": 290, "aorta": 279, "mesenteric": 79}
KINDS = ("surface_pts_n_normal", "free_space_pts")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data/dgci_mix")
    ap.add_argument("--bank", type=Path, default=os.environ.get("ARBOR_BANK", ROOT / "data/mixed_bank_v1"))
    ap.add_argument("--paper-cohort", action="store_true")
    a = ap.parse_args()
    src, dst = a.data.resolve() / "train", a.data.resolve() / "train_anat"
    train = [u for _, u in uids("Train")]
    if not train or len(set(train)) != len(train) or set(train) & {u for s in ("Val", "Test") for _, u in uids(s)}:
        ap.error("Train must be nonempty, unique and disjoint from held-out data")
    counts = Counter()
    links = {}
    for uid in train:
        with np.load(a.bank / (uid + ".npz")) as case:
            cls = str(case["anatomy"])
        if cls not in EXPECT:
            ap.error(f"Unknown anatomy {cls}")
        counts[cls] += 1
        for kind in KINDS:
            target = dst / cls / kind / (uid + ".mat")
            source = (src / kind / target.name).resolve(strict=True)
            if source.stat().st_size == 0:
                ap.error(f"Empty training file {source}")
            links[target] = source
    if a.paper_cohort and counts != EXPECT:
        ap.error(f"Expected {EXPECT}, got {dict(counts)}")
    for target in dst.glob("*/*/*.mat"):
        if target not in links or target.resolve() != links[target]:
            ap.error(f"Unrelated data in {target}. Use a fresh directory.")
    for target, source in links.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(source)
    print(dict(counts))


if __name__ == "__main__":
    main()
