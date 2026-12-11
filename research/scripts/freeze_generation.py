"""Record code and trained inputs for a local held-out generation evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = {
    "generation-val": "outputs/gen5/FREEZE_G5_FINAL.json",
    "generation-test": "configs/experiments/freeze_gen_G11_final.json",
    "control-val": "configs/experiments/freeze_e4_repfix.json",
    "control-test": "configs/experiments/freeze_e4_repfix_test.json",
    "completion-test": "configs/experiments/freeze_e3_repfix_test.json",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=PROTOCOLS)
    parser.add_argument("artifact", type=Path, nargs="+", help="Local checkpoint(s) and training-derived statistics")
    args = parser.parse_args()
    paths = list((ROOT / "experiments/repr").glob("*.py"))
    paths += list((ROOT / "experiments/repfix").glob("*.py"))
    paths += [p.resolve() for p in args.artifact]
    files = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): digest(p) for p in sorted(set(paths))}
    out = ROOT / PROTOCOLS[args.task]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump({"task": args.task, "scope": "local reproduction", "sha256": files}, f, indent=2)


if __name__ == "__main__":
    main()
