"""Export stage-one TrIND UID lists from the same split used in stage two."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPLIT_JSON = ROOT / "outputs/repr/g1/split.json"


def train_lists(split):
    data = json.loads(split.read_text())
    train = data["train"]
    uids = [u for group in train.values() for u in group]
    refs = {u for group in data.get("sel_ref", {}).values() for u in group}
    if not uids or len(set(uids)) != len(uids) or refs.intersection(uids):
        raise ValueError("Expected unique, nonempty training IDs disjoint from sel_ref")
    return train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=SPLIT_JSON)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/gen6/ext/trind")
    args = parser.parse_args()
    groups = train_lists(args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, uids in groups.items():
        if not name.isidentifier():
            raise ValueError(f"Invalid anatomy key {name!r}")
        (args.out / f"train_{name}.txt").write_text("".join(u + "\n" for u in uids))
        print(name, len(uids))
