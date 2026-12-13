"""Estimate the anatomical branch cap from all available Train records."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import g0_common as cohort


def main():
    run = ROOT / "outputs/repfix/gen"
    bank = run / "bank_R12s_B4/Train"
    result = {"rule": "1.5 times the 99th percentile of Train branch counts", "by_anat": {}}
    for anatomy, uids in cohort.by_anat("Train").items():
        if not uids:
            continue
        counts = []
        for uid in uids:
            with np.load(bank / f"{uid}.npz") as tree:
                counts.append(len(tree["nchild"]) - 1)
        p99 = float(np.percentile(counts, 99))
        result["by_anat"][anatomy] = {"n": len(counts), "cap": 1.5 * p99, "p99": p99}
    (run / "cap.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
