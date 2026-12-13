"""Fetch the upstream source revisions used by the paper, with local compatibility changes."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
PINS = json.loads((ROOT / "upstream.json").read_text())
PATCHES = {
    "DeepSDF": "DeepSDF_48c19b8.patch",
    "occupancy_networks": "occupancy_networks_406f794.patch",
    "vessel_tok": "vessel_tok.patch",
}


def checkout(name, destination):
    target = destination / name
    ref = PINS[name]
    patch = ROOT / "upstream_changes" / PATCHES[name] if name in PATCHES else None
    if target.exists():
        revision = subprocess.check_output(["git", "-C", target, "rev-parse", "HEAD"], text=True).strip()
        if revision != ref["commit"]:
            raise ValueError(f"{target} is at {revision}, expected {ref['commit']}")
        if patch:
            subprocess.run(["git", "-C", target, "apply", "--check", "--reverse", patch], check=True)
        return
    with TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp) / name
        subprocess.run(["git", "init", "-q", stage], check=True)
        subprocess.run(["git", "-C", stage, "remote", "add", "origin", ref["url"]], check=True)
        subprocess.run(["git", "-C", stage, "fetch", "--depth=1", "origin", ref["commit"]], check=True)
        subprocess.run(["git", "-C", stage, "checkout", "-q", "--detach", ref["commit"]], check=True)
        if patch:
            subprocess.run(["git", "-C", stage, "apply", patch], check=True)
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", nargs="+", choices=sorted(PINS))
    parser.add_argument("--directory", type=Path, default=ROOT / "third_party")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    for name in args.projects:
        checkout(name, args.directory)
        if name == "trind":
            from upstream_changes.prepare_trind import prepare
            prepare(args.directory / name)
        if name == "dgci":
            from upstream_changes.prepare_dgci import prepare
            prepare(args.directory / name, ROOT / "experiments/dgci/patched")
        if name == "DeepSDF":
            shim = args.directory / "shim"
            shim.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / "upstream_changes/egl_device_shim.c", shim / "egl_device_shim.c")


if __name__ == "__main__":
    main()
