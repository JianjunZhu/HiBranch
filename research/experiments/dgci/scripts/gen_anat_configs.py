"""Create local DGCI training configurations from paired files and released study templates."""
import argparse
from pathlib import Path
import yaml

EXP = Path(__file__).resolve().parents[1]
DIMS = (128, 1152, 2304, 2880, 3072)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=EXP.parents[1] / "data/dgci_mix")
    ap.add_argument("--dims", type=int, choices=DIMS, nargs="+", default=DIMS)
    a = ap.parse_args()
    out = a.data.resolve() / "configs"
    out.mkdir(exist_ok=True, parents=True)
    directories = sorted((a.data.resolve() / "train_anat").glob("*/surface_pts_n_normal"))
    if not directories:
        ap.error("Run link_anat_split.py first")
    for pts in directories:
        cls = pts.parent.name
        pairs = {p.name for p in pts.glob("*.mat") if p.is_file()}
        if not pairs or pairs != {p.name for p in (pts.parent / "free_space_pts").glob("*.mat") if p.is_file()}:
            ap.error(f"Missing paired training files for {cls}")
        for dim in a.dims:
            filename = f"configs_anat_{cls}{dim}.yml"
            config = yaml.safe_load((EXP / filename).read_text())
            config.update(num_instances=len(pairs), logging_root=str(EXP / "logs"), point_cloud_path=str(pts))
            (out / filename).write_text(yaml.safe_dump(config))
            print(out / filename, len(pairs))


if __name__ == "__main__":
    main()
