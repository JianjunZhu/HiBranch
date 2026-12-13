#!/usr/bin/env python3
"""E3 × PoinTr / AdaPoinTr launch script (EXPERIMENT_LOG §82.42.158): append third_party/pointr from official repository to sys.path, register this project's dataset class E3Pairs (override registration with "PCN": official tools/runner.py only recognizes PCN / Completion3D / Projected_ShapeNet / ShapeNet),
Then directly call the official main.main() (the training loop in tools/runner.py, loss, optimizer, scheduler, and checkpoint selection are all from official code). Do not modify official files.
Usage: cd <run directory> && python ptr_main.py --config <current directory cfgs/*.yaml> --exp_name <name> [official other parameters]
E3Pairs: train = IF-Net arm 4,280 trees, each randomly sample a feasible incomplete surface point pool (= PCN per object randomly render);
         test = 225 holdout train trees, fixed using first feasible incomplete (s0t10, s0t25, s0t50, s1... order),
         RandomSamplePoints: set np.random seed via crc32(uid) (fixed input). Transformation and PCN official same."""
import json, os, random, sys, zlib
from pathlib import Path

REPO = (Path(__file__).resolve().parents[3] / "third_party/pointr")
sys.path.insert(0, str(REPO))
import numpy as np                                                                   # noqa: E402
import torch.utils.data as data                                                      # noqa: E402
from datasets.build import DATASETS                                                  # noqa: E402
from datasets import data_transforms                                                 # noqa: E402

DATA = (Path(__file__).resolve().parents[3] / "data/e3_pointr")
ORDER = [f"s{si}{t}" for si in range(2) for t in ("t10", "t25", "t50")]


@DATASETS.register_module(name="PCN", force=True)   # Official runner takes branch (partial, gt) if NAME == "PCN"; register this class as "PCN" (override official PCN class), data follows official PCN code path
class E3Pairs(data.Dataset):
    def __init__(self, config):
        self.subset = config.subset; self.npoints = config.N_POINTS
        sp = json.loads(Path(config.SPLIT_FILE).read_text()); keep = set(sp["train" if self.subset == "train" else "val"])
        recs = {}
        for l in open(DATA / "train.jsonl"):
            r = json.loads(l)
            if "error" in r or r["uid"] not in keep or not r["partials"] or not (DATA / "gt" / f"{r['uid']}.npy").exists():
                continue
            recs[r["uid"]] = r
        self.items = []
        for u in sorted(recs):
            ps = sorted({p["path"] for p in recs[u]["partials"]}, key=lambda p: ORDER.index(Path(p).stem.split("~")[-1]))
            self.items.append(dict(uid=u, an=recs[u]["an"], partials=ps, gt=str(DATA / "gt" / f"{u}.npy")))
        if int(config.get("LIMIT", 0)):
            self.items = self.items[: int(config.LIMIT)]
        if self.subset == "train":
            self.transforms = data_transforms.Compose([
                {"callback": "RandomSamplePoints", "parameters": {"n_points": 2048}, "objects": ["partial"]},
                {"callback": "RandomMirrorPoints", "objects": ["partial", "gt"]},
                {"callback": "ToTensor", "objects": ["partial", "gt"]}])
        else:
            self.transforms = data_transforms.Compose([
                {"callback": "RandomSamplePoints", "parameters": {"n_points": 2048}, "objects": ["partial"]},
                {"callback": "ToTensor", "objects": ["partial", "gt"]}])
        print(f"E3Pairs[{self.subset}] {len(self.items)} trees, {sum(len(i['partials']) for i in self.items)} partials", flush=True)

    def __getitem__(self, idx):
        it = self.items[idx]
        if self.subset == "train":
            p = it["partials"][random.randint(0, len(it["partials"]) - 1)]
        else:
            p = it["partials"][0]; np.random.seed(zlib.crc32(it["uid"].encode()))
        d = dict(partial=np.load(p).astype(np.float32), gt=np.load(it["gt"]).astype(np.float32))
        assert d["gt"].shape[0] == self.npoints
        d = self.transforms(d)
        return it["an"], it["uid"], (d["partial"], d["gt"])

    def __len__(self):
        return len(self.items)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[3])  # Resolve nested YAML paths from research/.
    import main as M                                                                 # official main.py
    M.main()
