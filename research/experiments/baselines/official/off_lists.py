#!/usr/bin/env python3
"""生成名单与两个官方仓库各自的划分文件（名单只从 splits_v2.json 取）。

  --mini：Train 轮转前 128 例（DeepSDF 官方 ScenesPerBatch = 64 且 drop_last，少于 64 例一轮没有迭代）、
          Train 轮转第 129–144 例（只给 OccNet 官方训练循环的 val 划分用，不进训练）、Val 轮转前 16 例。
  全量：  Train 全部 / Val 全部；OccNet 官方训练循环的 val 划分另由 --onet-val-from-train N 指定（待用户定，见 NOTES）。
输出 OFF_WORK/lists/<tag>/{train,onet_train,onet_val,val,all}.txt（train = DeepSDF 的训练名单；onet_train = train 扣掉 onet_val） 与 DeepSDF 划分 json（{源名: {数据集: [uid…]}}）。
"""
import argparse, json

from off_common import WORK, split_pairs, round_robin, assert_not_test

SRC = "mixed"                                   # DeepSDF 数据源名（preprocess_data.py --name）


def ds_split(ids):
    out = {}
    for u in ids:
        out.setdefault(u.split("__")[0], []).append(u)
    return {SRC: out}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mini", action="store_true")
    ap.add_argument("--onet-val-from-train", type=int, default=0); ap.add_argument("--tag", required=True)
    ap.add_argument("--onet-val-even-in-train", type=int, default=0,
                    help="§82.42.39 训练量定稿：Train 按 uid 排序后等间隔取 N 例作 OccNet 官方循环的 val（下标 floor(i·n/N)），仍留在训练集内")
    a = ap.parse_args()
    if a.mini:
        train = round_robin("Train", 128); onet_val = round_robin("Train", 16, skip=128); val = round_robin("Val", 16)
        onet_train = list(train)
    else:
        allt = [u for _, u in split_pairs("Train")]; val = [u for _, u in split_pairs("Val")]
        onet_val = round_robin("Train", a.onet_val_from_train) if a.onet_val_from_train else []
        if a.onet_val_even_in_train:
            srt = sorted(allt); N = a.onet_val_even_in_train
            onet_val = [srt[(i * len(srt)) // N] for i in range(N)]; hold = set()
        else:
            hold = set(onet_val)
        train = allt; onet_train = [u for u in allt if u not in hold]      # DeepSDF 用全部 Train；OccNet 扣掉它的 val
    assert not (set(train) & set(val)) and not (set(onet_val) & set(val)) and (a.onet_val_even_in_train or not (set(onet_train) & set(onet_val)))
    assert_not_test(train + onet_val + val)
    allids = list(dict.fromkeys(train + onet_val + val))
    d = WORK / "lists" / a.tag; d.mkdir(parents=True, exist_ok=True)
    for name, ids in (("train", train), ("onet_train", onet_train), ("onet_val", onet_val), ("val", val), ("all", allids)):
        (d / f"{name}.txt").write_text("".join(u + "\n" for u in ids))
    json.dump(ds_split(train), open(d / "deepsdf_train.json", "w"), indent=1)
    json.dump(ds_split(val), open(d / "deepsdf_val.json", "w"), indent=1)
    print(a.tag, dict(train=len(train), onet_train=len(onet_train), onet_val=len(onet_val), val=len(val), all=len(allids)))


if __name__ == "__main__":
    main()
