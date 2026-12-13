#!/usr/bin/env python3
"""E3 × IF-Net inference (EXPERIMENT_LOG E3-IF-Net pre-registration node): E3 missing input 128³ grid (ifn_data.py inputs) → official ShapeNetPoints forward
(Official forward calls original, query points by block → query at center of each voxel within original case bounding box → logit > 0 (= official threshold 0.5) → mask.
Deterministic method, K = 1 (filename k0). Output outputs/e3/runs/<split>/<arm>/masks/<cid>_k0.npz (bits / shape, same format as other arms) and rows_s<shard>.jsonl.
Interpreter nnunet_v4; CUDA_VISIBLE_DEVICES set by caller.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/baselines/ifnet"))
import ifn_common as IC                                                              # noqa: E402
import torch                                                                         # noqa: E402


def predict(net, occ, shape, sp, center, scale, chunk):
    dev = torch.device("cuda"); x = torch.from_numpy(occ.astype(np.float32))[None].to(dev)
    sh = tuple(int(s) for s in shape); out = np.zeros(sh, bool)
    a1, a2 = np.meshgrid(np.arange(sh[1]), np.arange(sh[2]), indexing="ij"); plane = np.stack([a1.ravel(), a2.ravel()], 1)
    per = max(1, chunk // len(plane)); i0 = 0
    while i0 < sh[0]:
        i1 = min(sh[0], i0 + per)
        ijk = np.concatenate([np.concatenate([np.full((len(plane), 1), i), plane], 1) for i in range(i0, i1)])
        g = IC.grid_coords(IC.vox_to_norm(ijk, sp, center, scale))
        with torch.no_grad():
            lg = net(torch.from_numpy(g)[None].to(dev), x)[0]
        out[i0:i1] = (lg > 0).cpu().numpy().reshape(i1 - i0, sh[1], sh[2])
        i0 = i1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["sel_ref", "val"]); ap.add_argument("--ckpt", required=True); ap.add_argument("--arm", default="ifnet")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--only", default="")
    ap.add_argument("--chunk", type=int, default=1_000_000); ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    net = IC.load_net(); c = torch.load(a.ckpt, map_location="cuda", weights_only=False); net.load_state_dict(c["model_state_dict"]); net.eval()
    O = ROOT / "outputs/e3/runs" / a.split / a.arm; (O / "masks").mkdir(parents=True, exist_ok=True)
    cids = [json.loads(l)["cid"] for l in open(ROOT / "outputs/e3/cut" / a.split / "cases.jsonl")]
    cids = sorted(c_ for c_ in cids if (IC.DATA / "inputs" / a.split / f"{c_}.npz").exists())
    if a.only:
        keep = set(a.only.split(",")); cids = [c_ for c_ in cids if c_ in keep or c_.split("~")[0] in keep]
    cids = cids[a.shard::a.nshard]
    if a.reverse:
        cids = cids[::-1]
    meta = dict(ckpt=a.ckpt, ckpt_sha256=IC.sha256(a.ckpt), epoch=int(c["epoch"]), threshold="logit > 0 (p > 0.5)", query="center of all voxels within clipping box", K=1)
    (O / f"meta_s{a.shard}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    with open(O / f"rows_s{a.shard}.jsonl", "a") as fh:
        for cid in cids:
            mp = O / "masks" / f"{cid}_k0.npz"
            if mp.exists():
                continue
            t0 = time.time(); z = np.load(IC.DATA / "inputs" / a.split / f"{cid}.npz")
            occ = np.unpackbits(z["occ"])[: IC.RES ** 3].reshape((IC.RES,) * 3)
            P = predict(net, occ, z["shape"], z["spacing"], z["center"], float(z["scale"]), a.chunk)
            tmp = mp.with_suffix(".tmp.npz"); np.savez_compressed(tmp, bits=np.packbits(P.ravel()), shape=np.array(P.shape)); os.replace(tmp, mp)
            r = dict(cid=cid, sid=f"{cid}_k0", k=0, vox_P=int(P.sum()), n_query=int(np.prod(P.shape)), sec=round(time.time() - t0, 1))
            fh.write(json.dumps(r) + "\n"); fh.flush(); print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
