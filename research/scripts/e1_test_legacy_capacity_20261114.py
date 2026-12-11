#!/usr/bin/env python3
"""Run the registered TrIND and DGCI capacity extensions through the frozen E1 adapter."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "scripts/e1_test_legacy_20261112.py"
TIERS = {
    "trind": ("L5D54", "L1D64", "L1D48", "L1D32"),
    "dgci": ("1152", "2304", "2880", "3072"),
}


def load_legacy():
    spec = importlib.util.spec_from_file_location("e1_capacity_legacy_adapter", LEGACY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=tuple(TIERS))
    parser.add_argument("--tier", required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--validate-freeze-only", action="store_true")
    args, remaining = parser.parse_known_args()
    if args.tier not in TIERS[args.method]:
        parser.error("tier is absent from the registered capacity extension")
    expected_arm = ("trind_{}_nokc" if args.method == "trind" else "dgci_anat{}_hv0").format(args.tier)
    if args.arm and args.arm != expected_arm:
        parser.error("the selected capacity requires arm " + expected_arm)
    legacy = load_legacy()
    own_path = str(Path(__file__).resolve().relative_to(ROOT))
    if args.describe:
        print(json.dumps(dict(method=args.method, tier=args.tier, arm=expected_arm,
                              environment=legacy.ENVIRONMENTS[args.method],
                              required_hash_paths=legacy.source_paths(args.method, args.tier) + [own_path],
                              output_root=str(legacy.ALLOWED_OUTPUT),
                              model_work_directory=("work/dgci/latents/anat_<anatomy>" + args.tier)
                              if args.method == "dgci" else expected_arm + "/weights"), indent=2))
        return
    if args.freeze is None:
        parser.error("--freeze is required to execute the registered capacity")
    frozen = json.loads(args.freeze.read_text())
    registration = frozen["capacity_extension"]
    assert registration["method"] == args.method and args.tier in registration["tiers"]
    assert frozen["sha256"].get(own_path) == digest(Path(__file__).resolve()), "capacity entry changed after freezing"
    if args.method == "dgci":
        assert frozen["protocol"]["latent_fit_steps"] == 5000
    else:
        assert frozen["protocol"]["fit_steps"] == 6000 and frozen["protocol"]["snapshot_iter"] == 5500
    if args.validate_freeze_only:
        freeze_sha = legacy.validate_freeze(args.freeze, args.method, args.tier)
        print(json.dumps(dict(status="FROZEN_DEPENDENCIES_VERIFIED", arm=expected_arm,
                              freeze_sha256=freeze_sha, gpu_execution=False)))
        return
    # Numerical functions, UID validation, locks, serialization, and per-case
    # recovery all use the original adapter's normal entry point.
    sys.argv = [str(LEGACY), "--method", args.method, "--tier", args.tier,
                "--freeze", str(args.freeze), "--arm", expected_arm] + remaining
    legacy.main()


if __name__ == "__main__":
    main()
