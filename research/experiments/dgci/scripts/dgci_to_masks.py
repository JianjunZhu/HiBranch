#!/usr/bin/env python3
"""DGCI mixed bank protocol: heldout latent → all voxel centers SDF → KC → masks npz + bytes.jsonl (§82.42.24 D).

per case (--uids val704 or comma-separated uid):
  <latents>/<uid>/<uid>_latent.json's z → DCI (--ckpt freeze) swap 1 row embedding
  → BANK this case mask shape (Z,Y,X) center of all voxels (array index mm, same as prep_mix_dgci normalization formula)
  → inference block → sdf_n < 0 → tree_reconstruct.keep_components(/same method / b02 arm)
  → masks/<uid>.npz (bits = packbits, shape, evaluated by eval_masks.py)
bytes.jsonl: uid, ds, n_scalars = latent_dim, bytes = 4 × latent_dim (pre-registered: write exact 4×D value),
  Do not round by tier name; fp32 nominal bytes, super-network amortization not counted), ok;
  dice_prekeep / dice is KC front / back reference mask Dice (only for diagnosis; official metrics calculated by eval_masks.py).

Voxel center (corrected 2026-10-14, §82.42.47 / §82.42.55): center of voxel i is at i × spacing (--voxel-offset default 0.0, consistent with training agreement);
  Previously all products were placed at (i + 0.5) × spacing, replicating prior behavior with --voxel-offset 0.5. Corrected outputs are now placed in outputs/baselines/dgci_anat<D>_hv0/.

Axial ordering discipline (consistent with prep_mix_dgci): BANK mask / spacing as array order (z,y,x) mm;
Normalization: c = (shape−1)⊙sp/2 (array order), s = max axis half-length; transform coordinates to spatial order (x,y,z) before feeding network;
Output field reshape (Z,Y,X) in array order, KC input array order.

Usage: python dgci_to_masks.py --ckpt logs/mix1152/checkpoints/model_final.pth
  --latents recon/mix1152_valfit --out outputs/baselines/dgci_mix1152 --latent-dim 1152 \
  --num-instances 4505 --uids val704 [--limit K] [--gpu 7]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(ROOT / "experiments/data_prep"))
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, load_mask, uids                      # noqa: E402
from tree_reconstruct import keep_components                  # noqa: E402

_EXP = ROOT / "experiments/dgci"
for _p in reversed([str(_EXP / "patched"), str(ROOT / "third_party/dgci"), str(_EXP / "vendor")]):
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import torch                                                    # noqa: E402
from torch import nn                                             # noqa: E402
from dcinet import DCI                                           # noqa: E402

NORM_FACTOR = 0.95                                              # prep_mix_dgci same_protocol
MAX_BATCH = 64 ** 3                                             # decode_eval.sample_field same_block
OUT_DIR = None


def frame(shape, sp):
    """deepsdf_global.frame: c = (shape−1)⊙sp/2, s = max axis half-length (mm)."""
    ext = (np.asarray(shape, np.float64) - 1.0) * np.asarray(sp, np.float64)
    return ext / 2.0, float(ext.max() / 2.0)


def dice(P, L):
    s = int(P.sum()) + int(L.sum())
    return 2.0 * int(np.logical_and(P, L).sum()) / s if s else 1.0


def save_mask(d, u, P):
    tmp = d / f"{u}.npz.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape))
    tmp.replace(d / f"{u}.npz")


def load_model(a):
    model = DCI(num_instances=a.num_instances, latent_dim=a.latent_dim, hidden_num=128,
                hyper_hidden_layers=3, model_type='sine')
    sd = torch.load(a.ckpt, map_location='cpu', weights_only=True)
    sd = {k: v for k, v in sd.items() if k.find('detach') == -1}
    model.load_state_dict(sd, strict=True)                     # ckpt is model.module.state_dict() (without the "module." prefix)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


def one(uid, model, a):
    t0 = time.monotonic(); out = dict(uid=uid, ds=uid.split("__")[0])
    try:
        d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d)
        shape = L.shape
        c, s = frame(shape, sp)

        zj = json.load(open(Path(a.latents) / uid / f"{uid}_latent.json"))
        z = torch.tensor(zj["z"], dtype=torch.float32)          # (D,)
        emb = nn.Embedding(1, a.latent_dim)
        with torch.no_grad():
            emb.weight.copy_(z)

        # All voxel centers (array index in mm) → normalize (array index) → spatial order fed to network
        # Correction: the center of voxel i is at i × spacing (and training prep_mix_dgci's marching_cubes(spacing=sp) and
        # normalized center c = (shape−1)⊙sp/2 (same convention). Products before 2026-10-14 used (i + 0.5) × spacing (half-integer voxel);
        # Reproduce old product with --voxel-offset 0.5. Default 0.0.
        off = float(getattr(a, "voxel_offset", 0.0))
        zz = (np.arange(shape[0], dtype=np.float64) + off) * sp[0]
        yy = (np.arange(shape[1], dtype=np.float64) + off) * sp[1]
        xx = (np.arange(shape[2], dtype=np.float64) + off) * sp[2]
        Zc, Yc, Xc = np.meshgrid(zz, yy, xx, indexing="ij")     # Array index (Z,Y,X), iz outermost layer
        n_pts = int(np.prod(shape))
        coords = np.empty((n_pts, 3), np.float32)
        for k, Cc in enumerate((Zc, Yc, Xc)):
            coords[:, k] = ((Cc.ravel() - c[k]) / s * NORM_FACTOR).astype(np.float32)
        dev = torch.device("cuda")
        model.to(dev); emb.to(dev)
        sdf = np.empty(n_pts, np.float32)
        with torch.no_grad():
            for head in range(0, n_pts, MAX_BATCH):
                sub = torch.from_numpy(coords[head:head + MAX_BATCH, [2, 1, 0]])[None].to(dev)
                sdf[head:head + MAX_BATCH] = model.inference(sub, emb.weight).squeeze().cpu().numpy()
        P_raw = (sdf.reshape(shape) < 0.0)
        no_kc = bool(getattr(a, "no_kc", False))                # --no-kc skips connected component filtering. Default behavior is unchanged
        P = P_raw if (no_kc or not P_raw.any()) else keep_components(P_raw)
        save_mask(OUT_DIR / "masks", uid, P)
        bz = np.load(OUT_DIR / "masks" / f"{uid}.npz")
        back = np.unpackbits(bz["bits"])[: P.size].reshape(tuple(int(x) for x in bz["shape"])).astype(bool)
        out.update(n_scalars=int(a.latent_dim), bytes=4 * a.latent_dim, ok=bool(np.array_equal(back, P)),
                   shape=list(shape), vox_ref=int(L.sum()), vox_raw=int(P_raw.sum()), vox=int(P.sum()),
                   kc_removed=int(P_raw.sum() - P.sum()),
                   dice_prekeep=round(dice(P_raw, L), 6), dice=round(dice(P, L), 6),
                   frac_below=round(float((sdf < 0.0).mean()), 6))
        if no_kc:
            out["kc"] = False
        out["voxel_offset"] = off
    except Exception as ex:
        out.update(ok=False, error=repr(ex)[:300])
    out["sec"] = round(time.monotonic() - t0, 1)
    return out


def _worker(args):
    return one(*args)


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--latents", required=True, help="heldout_latent output root (<uid>/<uid>_latent.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--latent-dim", type=int, required=True)
    ap.add_argument("--num-instances", type=int, required=True, help="Training embedding table rows (for loading ckpt)")
    ap.add_argument("--uids", default="val704", help="val704 (Val all) or comma-separated uid")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="One GPU process per worker; single card set to 1")
    ap.add_argument("--gpu", type=int, default=7)
    ap.add_argument("--no-kc", action="store_true", help="No connected component processing: directly store the original mask where sdf < 0 (§82.42.39; default still applies keep_components)")
    ap.add_argument("--voxel-offset", type=float, default=0.0,
                    help="Voxel center = (i + offset) × spacing. Default 0.0 = consistent with training agreement (§82.42.47 amendment); 0.5 = previous behavior before 2026-10-14")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    test = {u for _, u in uids("Test")}
    todo = [u for _, u in uids("Val")] if a.uids == "val704" else [u for u in a.uids.split(",") if u]
    bad = [u for u in todo if u in test]
    assert not bad, f"Refuse to process case Test {bad[:3]}"
    if a.limit:
        todo = todo[:a.limit]
    missing = [u for u in todo if not (Path(a.latents) / u / f"{u}_latent.json").is_file()]
    assert not missing, f"missing latent json: {missing[:5]}"

    OUT_DIR = a.out; (OUT_DIR / "masks").mkdir(parents=True, exist_ok=True)
    f = OUT_DIR / "bytes.jsonl"
    done = {r["uid"] for r in map(json.loads, open(f)) if r.get("ok")} if f.exists() else set()
    todo = [u for u in todo if u not in done]
    print(f"{OUT_DIR}: pending {len(todo)} cases (completed {len(done)})", flush=True)

    model = load_model(a)
    if a.workers == 1:
        for u in todo:
            r = one(u, model, a)
            with open(f, "a") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(json.dumps({k: r.get(k) for k in ("uid", "bytes", "ok", "dice_prekeep", "dice", "kc_removed", "vox_ref", "vox", "sec", "error")},
                             ensure_ascii=False), flush=True)
    else:                                                       # Multiple workers load models individually (small VRAM, feasible)
        with Pool(a.workers) as pool, open(f, "a") as fh:
            for r in pool.imap_unordered(_worker, [(u, load_model(a), a) for u in todo]):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
                print(json.dumps({k: r.get(k) for k in ("uid", "bytes", "ok", "dice_prekeep", "dice", "kc_removed", "vox_ref", "vox", "sec", "error")},
                                 ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
