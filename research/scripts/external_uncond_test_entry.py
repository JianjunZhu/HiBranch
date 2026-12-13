"""Generate final test samples with a baseline whose inputs have been frozen locally."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

from freeze_reconstruction import ROOT, digest

METHODS = {
    "occnet": "experiments/baselines/occnet_uncond/onu_gen.py",
    "trind": "experiments/baselines/trind/trind_gen.py",
    "vesseltok": "experiments/baselines/vesseltok/vt_edm_gen.py",
    "vesselgpt": "experiments/baselines/vesselgpt/vg_gen.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=sorted(METHODS))
    parser.add_argument("--freeze", type=Path, required=True)
    args, forwarded = parser.parse_known_args()
    freeze = json.loads(args.freeze.read_text())
    source = METHODS[args.method]
    required = {source, "configs/experiments/splits_v2.json"}
    hashes = freeze.get("sha256", {})
    if freeze.get("split") != "Test" or freeze.get("arm") != args.method or not required.issubset(hashes):
        parser.error("Freeze the method entry and split before generating Test samples.")
    if not any(Path(name).suffix in {".ckpt", ".pth", ".pt", ".bin", ".safetensors"} for name in hashes):
        parser.error("Include the model checkpoint(s) in the freeze.")
    for name, expected in hashes.items():
        if digest(ROOT / name) != expected:
            parser.error(f"Frozen input has changed: {name}")
    split = ROOT / "configs/experiments/splits_v2.json"
    if digest(Path(os.environ.get("HIBRANCH_SPLITS", split))) != hashes["configs/experiments/splits_v2.json"]:
        parser.error("HIBRANCH_SPLITS differs from the frozen split.")
    os.environ["HIBRANCH_FROZEN_GENERATION"] = args.method
    path = ROOT / source
    sys.path.insert(0, str(path.parent))
    sys.argv = [str(path), *forwarded, "--stage", "test"]
    runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
