#!/usr/bin/env python3
"""Generate a list and split files for each of the two official banks, using the list solely from splits_v2.json.

  --mini: 128 cases before training rotation (DeepSDF official ScenesPerBatch = 64 and drop_last, no iteration when fewer than 64 cases per epoch),
          Train rotation cases 129–144 (only for OccNet official training loop val split, not for training), Val rotation first 16 cases.
  Full: Train all / Val all; OccNet's official validation split is separately specified by --onet-val-from-train N (to be determined by user, see NOTES).
Output OFF_WORK/lists/<tag>/{train,onet_train,onet_val,val,all}.txt (train = training list for DeepSDF; onet_train = train minus onet_val) and DeepSDF split JSON ({source: {dataset: [uid...]}}).
"""
import argparse, json

from off_common import WORK, split_pairs, round_robin, assert_not_test

SRC = "mixed"                                   # DeepSDF data source name (preprocess_data.py --name)


def ds_split(ids):
    out = {}
    for u in ids:
        out.setdefault(u.split("__")[0], []).append(u)
    return {SRC: out}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mini", action="store_true")
    ap.add_argument("--onet-val-from-train", type=int, default=0); ap.add_argument("--tag", required=True)
    ap.add_argument("--onet-val-even-in-train", type=int, default=0,
                    help="Sort training cases by UID. Reserve N evenly spaced cases at indices floor(i·n/N) for validation in the official OccNet loop and train on the rest")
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
        train = allt; onet_train = [u for u in allt if u not in hold]      # DeepSDF train all; OccNet exclude val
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
