#!/usr/bin/env python3
"""B4 DeepSDF 官方臂：由官方 examples/sofas/specs.json 生成本项目的 specs.json。

官方 examples/ 下 5 个类别的 specs.json 除 Description / DataSource / TrainSplit / TestSplit 外逐字相同（2026-10-10 diff 核对）。
这里只改：Description（改成一个字符串：官方 train_deep_sdf.py 用 "…" + specs["Description"] 拼接，官方示例里它是列表，
直接运行即 TypeError）、DataSource、TrainSplit、TestSplit（换数据）、NumEpochs（训练量，由用户定；缺省 = 官方 2001）。
其余键（网络、潜码 256、学习率日程、SamplesPerScene、ScenesPerBatch、ClampingDistance、潜码正则等）原样。
"""
import argparse, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--official", required=True, help="官方 examples/sofas/specs.json")
    ap.add_argument("--exp", required=True); ap.add_argument("--data", required=True); ap.add_argument("--train-split", required=True)
    ap.add_argument("--test-split", required=True); ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args(); s = json.load(open(a.official)); ref = json.loads(json.dumps(s))
    s["Description"] = "ArborCode B4: official DeepSDF (48c19b8), default specs, mixed_bank_v1 Train."
    s["DataSource"], s["TrainSplit"], s["TestSplit"] = (str(Path(v).resolve()) for v in (a.data, a.train_split, a.test_split))
    if a.epochs is not None:
        s["NumEpochs"] = a.epochs
    Path(a.exp).mkdir(parents=True, exist_ok=True)
    json.dump(s, open(Path(a.exp) / "specs.json", "w"), indent=2)
    print("与官方不同的键：", [k for k in s if s[k] != ref[k]])


if __name__ == "__main__":
    main()
