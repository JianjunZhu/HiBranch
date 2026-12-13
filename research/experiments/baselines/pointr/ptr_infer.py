#!/usr/bin/env python3
"""E3 × PoinTr / AdaPoinTr inference → mask (EXPERIMENT_LOG §82.42.158).
  model --split S --cfg <cfgs/*.yaml> --ckpt <ckpt-best.pth> --arm <name>: sample the E3 input surface pool from ptr_data.py with np.random.seed(crc32(cid))
        RandomSamplePoints(2,048) → official model → dense output ret[-1] → ptr_convert.points_to_mask(f = convert_select.json's chosen_f) → mask. K = 1.
  gt --split S --arm ptr_gt: transform upper limit reference — complete ground truth mask L's surface 16,384 points (seeds crc32(uid), same sampling as training ground truth) → same transformation → mask.
outputs/e3/runs/<split>/<arm>/masks/<cid>_k0.npz (bits / shape), points/<cid>.npy (model output points, normalized coordinates), rows_s<shard>.jsonl.
Interpreter pointr (model) / nnunet_v4 or pointr (gt, CPU)."""
import argparse, json, os, sys, time, zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
ROOT = Path(__file__).resolve().parents[3]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr", "experiments/baselines/ifnet", "experiments/baselines/pointr"):
    sys.path.insert(0, str(ROOT / _p))
import numpy as np                                                                   # noqa: E402
import ifn_common as IC                                                              # noqa: E402
import ptr_convert as PC                                                             # noqa: E402

DATA = (Path(__file__).resolve().parents[3] / "data/e3_pointr")


def chosen_f():
    return float(json.loads((ROOT / "outputs/e3/pointr/convert_select.json").read_text())["chosen_f"])


def cases(split, shard, nshard, only):
    cs = [json.loads(l) for l in open(ROOT / "outputs/e3/cut" / split / "cases.jsonl")]
    cs = sorted([c for c in cs if (ROOT / "outputs/e3/cut" / split / "cases" / f"{c['cid']}.npz").exists()], key=lambda c: c["cid"])
    if only:
        keep = set(only.split(",")); cs = [c for c in cs if c["cid"] in keep or c["uid"] in keep]
    return cs[shard::nshard]


def frame(split, cid):
    z = np.load(ROOT / "outputs/e3/cut" / split / "cases" / f"{cid}.npz"); sh = tuple(int(x) for x in z["shape"]); sp = z["spacing"].astype(np.float64)
    c, s = IC.norm_frame(sh, sp)
    return sh, sp, c, s


def save(O, cid, P_norm, M, rec, fh):
    mp = O / "masks" / f"{cid}_k0.npz"; tmp = mp.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, bits=np.packbits(M.ravel()), shape=np.array(M.shape)); os.replace(tmp, mp)
    if P_norm is not None:
        np.save(O / "points" / f"{cid}.npy", P_norm.astype(np.float32))
    fh.write(json.dumps(rec) + "\n"); fh.flush(); print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["model", "gt"]); ap.add_argument("--split", required=True, choices=["sel_ref", "val"]); ap.add_argument("--arm", required=True)
    ap.add_argument("--cfg", default=""); ap.add_argument("--ckpt", default=""); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    f = chosen_f(); O = ROOT / "outputs/e3/runs" / a.split / a.arm; (O / "masks").mkdir(parents=True, exist_ok=True); (O / "points").mkdir(exist_ok=True)
    meta = dict(cmd=a.cmd, f=f, convert="ptr_convert.points_to_mask dilation_operation", K=1)
    if a.cmd == "model":
        import torch
        sys.path.insert(0, str(ROOT / "third_party/pointr"))
        from tools import builder
        from utils.config import cfg_from_yaml_file
        from datasets import data_transforms
        cfg = cfg_from_yaml_file(a.cfg); net = builder.model_builder(cfg.model); builder.load_model(net, a.ckpt); net = net.cuda().eval()
        tf = data_transforms.Compose([{"callback": "RandomSamplePoints", "parameters": {"n_points": 2048}, "objects": ["partial"]},
                                      {"callback": "ToTensor", "objects": ["partial"]}])
        meta.update(cfg=a.cfg, ckpt=a.ckpt, ckpt_sha256=IC.sha256(a.ckpt))
    (O / f"meta_s{a.shard}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    with open(O / f"rows_s{a.shard}.jsonl", "a") as fh:
        for c in cases(a.split, a.shard, a.nshard, a.only):
            cid = c["cid"]
            if (O / "masks" / f"{cid}_k0.npz").exists():
                continue
            t0 = time.time(); sh, sp, cen, sc = frame(a.split, cid)
            if a.cmd == "model":
                np.random.seed(zlib.crc32(cid.encode()))
                x = tf(dict(partial=np.load(DATA / "inputs" / a.split / f"{cid}.npy").astype(np.float32)))["partial"][None].cuda()
                with torch.no_grad():
                    P = net(x)[-1][0].float().cpu().numpy()
            else:
                import ptr_data as PD, e3_cut as EC
                from common import load_mask
                d = np.load(PD.SHARED / f"{c['uid']}.npz"); L = load_mask(d); assert L.shape == sh
                P = (PD.surface_points(L, EC.spacing64(c["uid"], d), PD.N_GT, zlib.crc32(c["uid"].encode())) - cen) / sc
            M, rho = PC.points_to_mask(P, sh, sp, cen, sc, f)
            save(O, cid, P if a.cmd == "model" else None, M, dict(cid=cid, sid=f"{cid}_k0", k=0, n_pts=int(len(P)), rho=rho, vox_P=int(M.sum()),
                                                                  sec=round(time.time() - t0, 1)), fh)


if __name__ == "__main__":
    main()
