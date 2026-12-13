"""Fit one DGCI validation arm with the same numerical recipe used for frozen Test."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys

DG = Path(__file__).resolve().parents[1]
ROOT = DG.parents[1]


@lru_cache(maxsize=None)
def instances(ckpt, dim):
    """Read the embedding shape from the training checkpoint without loading it on GPU."""
    import torch
    rows, width = torch.load(ckpt, map_location="meta", weights_only=True)["latent_codes.weight"].shape
    if width != dim or rows < 1:
        raise ValueError(f"Incompatible embedding {rows} x {width} for tier {dim}")
    return rows


def fit_args(ckpt, dim, uid, data, out):
    return [str(DG / "scripts/heldout_latent.py"),
            "--ckpt", str(ckpt), "--case", uid, "--data", str(data), "--out", str(out),
            "--num_instances", str(instances(ckpt, dim)), "--latent_dim", str(dim),
            "--steps", "5000", "--lr", "1e-4", "--batch_size", "32", "--num_workers", "0",
            "--seed", "0", "--init", "randn", "--amp", "bf16", "--no-final-decode"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anatomy", required=True)
    ap.add_argument("--dim", required=True, type=int)
    ap.add_argument("--data", type=Path, default=ROOT / "data/dgci_mix/val")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    import numpy as np
    sys.path.insert(0, str(ROOT / "experiments/mixed"))
    from common import BANK, uids
    val = [u for _, u in uids("Val")]
    if len(set(val)) != len(val) or set(val) & {u for s in ("Train", "Test") for _, u in uids(s)}:
        ap.error("Validation UIDs must be unique and disjoint from Train and Test")
    name = f"anat_{a.anatomy}{a.dim}"
    ckpt = DG / "logs" / name / "checkpoints/model_final.pth"
    count = 0
    for uid in val:
        with np.load(BANK / (uid + ".npz")) as case:
            if str(case["anatomy"]) != a.anatomy:
                continue
        out = DG / "recon" / f"dgci_{name}_valfit" / uid
        for kind in ("surface_pts_n_normal", "free_space_pts"):
            p = a.data / kind / (uid + ".mat")
            if not p.is_file():
                raise FileNotFoundError(p)
        cmd = [sys.executable, *fit_args(ckpt, a.dim, uid, a.data.resolve(), out)]
        count += 1
        if a.dry_run:
            print(json.dumps(cmd))
            continue
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True)
        result = json.loads((out / (uid + "_latent.json")).read_text())
        if result["steps"] != 5000 or result["frozen_max_delta"] != 0:
            raise RuntimeError(f"Unexpected DGCI fit result for {uid}")
    if not count:
        ap.error("No validation cases for the requested anatomy")


if __name__ == "__main__":
    main()
