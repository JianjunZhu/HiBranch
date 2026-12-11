"""Run the validation-selected MedVAE encoder or decoder on a frozen test roster."""
import argparse
import importlib
import json
import sys
from pathlib import Path

from freeze_reconstruction import digest

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("action", choices=("enc", "dec"))
    args, extra = parser.parse_known_args()
    freeze = json.loads(args.freeze.read_text())
    required = {str(Path(__file__).resolve().relative_to(ROOT)), "configs/experiments/splits_v2.json",
                "experiments/baselines/medvae/mv_common.py", "experiments/baselines/medvae/mv_run.py"}
    if freeze["split"] != "Test" or not required.issubset(freeze["sha256"]):
        raise ValueError(f"Freeze the Test split and MedVAE drivers: {sorted(required)}")
    for path, expected in freeze["sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Changed input: {path}")
    split = json.loads((ROOT / "configs/experiments/splits_v2.json").read_text())["datasets"]
    ids = [ds + "__" + case.replace("/", "~") for ds, parts in split.items() for case in parts["Test"]]
    roster = set(ids)
    if not ids or len(ids) != len(roster):
        raise ValueError("Expected distinct cases in the Test roster")

    def check(batch):
        batch = list(batch)
        if not set(batch) <= roster:
            raise ValueError("Case outside the Test roster")
        return batch

    def test_ids(partition):
        if partition != "val":
            raise ValueError(partition)
        return check(ids)

    sys.path.insert(0, str(ROOT / "experiments/baselines/medvae"))
    common = importlib.import_module("mv_common")
    common.assert_not_test = check
    common.uids_of = test_ids
    common.WORK = ROOT / "outputs/e1_baselines_test/work/medvae"
    runner = importlib.import_module("mv_run")
    sys.argv = [runner.__file__, args.action, *extra, "--split", "val"]
    runner.main()


if __name__ == "__main__":
    main()
