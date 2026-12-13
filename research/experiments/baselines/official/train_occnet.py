"""Write the point-cloud-conditioned study YAML and run the upstream trainer."""
import argparse
from pathlib import Path
import subprocess
import sys

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset from on_layout.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    args = parser.parse_args()
    upstream = Path(__file__).resolve().parents[3] / "third_party/occupancy_networks"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = out / "training.yaml"
    config.write_text(yaml.safe_dump({
        "inherit_from": str(upstream / "configs/pointcloud/onet.yaml"),
        "data": {"path": str(args.data.resolve()), "voxels_file": None},
        "training": {"out_dir": str(out)},
    }))
    subprocess.run([sys.executable, "train.py", str(config), "--max-it", str(args.iterations)],
                   cwd=upstream, check=True)


if __name__ == "__main__":
    main()
