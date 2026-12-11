#!/usr/bin/env python3
"""E3 × PoinTr / AdaPoinTr 启动脚本（EXPERIMENT_LOG §82.42.158）：把官方仓库 third_party/pointr 放上 sys.path，注册本项目数据集类 E3Pairs（以 "PCN" 之名覆盖注册：官方 tools/runner.py 只认 PCN / Completion3D / Projected_ShapeNet / ShapeNet 这几个名字），
然后原样调用官方 main.main()（训练循环 tools/runner.py、损失、优化器、调度、选 ckpt-best 全部是官方代码）。不改官方文件。
用法：cd <运行目录> && python ptr_main.py --config <本目录 cfgs/*.yaml> --exp_name <名> [官方其余参数]
E3Pairs：train = IF-Net 臂 4,280 棵训练树，每次随机取一份可行残缺的表面点池（= PCN 每物体随机取一份渲染）；
         test（官方把 test 当 val 用）= 225 棵留出 Train 树，固定用第一份可行残缺（s0t10、s0t25、s0t50、s1… 顺序），
         RandomSamplePoints 前按 crc32(uid) 设 np.random 种子（固定输入）。变换与 PCN 官方相同。"""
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


@DATASETS.register_module(name="PCN", force=True)   # 官方 runner 按 NAME == "PCN" 走 (partial, gt) 分支；以 PCN 之名注册本类（覆盖官方 PCN 类），数据走 PCN 官方代码路径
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
    import main as M                                                                 # 官方 main.py
    M.main()
