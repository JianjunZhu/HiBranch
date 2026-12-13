"""Bind the paper drivers' relative input paths to one local cohort without copying data."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--corrected", type=Path)
    args = p.parse_args()
    links = {"configs/experiments/splits_v2.json": args.splits,
             "data/mixed_bank_v1": args.native}
    if args.corrected:
        if args.native.resolve() == args.corrected.resolve():
            p.error("Native and corrected banks must be distinct")
        links["data/mixed_bank_v1_fix"] = args.corrected
    datasets = json.loads(args.splits.read_text())["datasets"]
    if not datasets:
        p.error("Empty dataset roster")
    for ds, row in datasets.items():
        seen = set()
        for split in ("Train", "Val", "Test"):
            if not isinstance(row.get(split), list):
                p.error(f"{ds} needs a list for {split}")
            for case in row[split]:
                uid = case.replace("/", "~")
                if uid in seen:
                    p.error(f"Repeated case in {ds} at {split}")
                seen.add(uid)
    for dst, src in links.items():
        path = ROOT / dst
        target = src.resolve(strict=True)
        if dst.startswith("data/") and not target.is_dir():
            p.error(f"Expected bank directory at {target}")
        if (path.exists() or path.is_symlink()) and path.resolve() != target:
            p.error(f"Refusing to replace {path}. Use a fresh checkout for a new cohort.")
    for dst, src in links.items():
        path = ROOT / dst
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(src.resolve())
        print(f"{dst} -> {path.resolve()}")


if __name__ == "__main__":
    main()
