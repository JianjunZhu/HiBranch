#!/usr/bin/env python3
"""B4 DeepSDF official arm: generated from official examples/sofas/specs.json for this project's specs.json.

Official examples/ below 5 category specs.json entries are identical except for Description / DataSource / TrainSplit / TestSplit (verified by diff on 2026-10-10).
Description: "..." + specs["Description"],
Run directly results in TypeError), DataSource, TrainSplit, TestSplit (data swap), NumEpochs (training volume, user-defined; default = official 2001).
The remaining keys (network, latent code 256, learning rate schedule, SamplesPerScene, ScenesPerBatch, ClampingDistance, latent code regularization, etc.) remain unchanged.
"""
import argparse, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--official", required=True, help="’official examples/sofas/specs.json’")
    ap.add_argument("--exp", required=True); ap.add_argument("--data", required=True); ap.add_argument("--train-split", required=True)
    ap.add_argument("--test-split", required=True); ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args(); s = json.load(open(a.official)); ref = json.loads(json.dumps(s))
    s["Description"] = "ArborCode B4: official DeepSDF (48c19b8), default specs, mixed_bank_v1 Train."
    s["DataSource"], s["TrainSplit"], s["TestSplit"] = (str(Path(v).resolve()) for v in (a.data, a.train_split, a.test_split))
    if a.epochs is not None:
        s["NumEpochs"] = a.epochs
    Path(a.exp).mkdir(parents=True, exist_ok=True)
    json.dump(s, open(Path(a.exp) / "specs.json", "w"), indent=2)
    print("Keys different from official: ", [k for k in s if s[k] != ref[k]])


if __name__ == "__main__":
    main()
