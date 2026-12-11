"""Record the selected code, data split, and model/config files before evaluating a test arm."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--capacity-method", choices=["dgci", "trind"])
    parser.add_argument("--tier")
    parser.add_argument("files", type=Path, nargs="+", help="Input paths relative to research/ (or absolute).")
    args = parser.parse_args()
    if args.capacity_method and not args.tier:
        parser.error("--capacity-method requires --tier")
    paths = {Path("configs/experiments/splits_v2.json"), *args.files}
    record = {"split": "Test", "arm": args.arm, "sha256": {str(p): digest(ROOT / p) for p in sorted(paths)}}
    if args.capacity_method:
        record["capacity_extension"] = {"method": args.capacity_method, "tiers": [args.tier]}
        record["protocol"] = ({"latent_fit_steps": 5000} if args.capacity_method == "dgci"
                              else {"fit_steps": 6000, "snapshot_iter": 5500})
    with args.out.open("x") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
