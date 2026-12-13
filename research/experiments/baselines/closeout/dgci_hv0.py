#!/usr/bin/env python3
"""§82.42.55 Tail 1: DGCI half-pixel correction re-encoding (only re-encoding, no re-fitting; no connected component processing).

For each latent dimension D (128 / 1152 / 2304 / 2880 / 3072) and 7 anatomy:
  Holdout case latent code experiments/dgci/recon/dgci_anat_<anatomy><D>_valfit/<uid>/<uid>_latent.json (merged with existing arm)
  fit_steps verified per case consistent) + frozen model for this anatomy and dimension: experiments/dgci/logs/anat_<anatomy><D>/checkpoints/model_final.pth
  → dgci_to_masks.one (original call; --no-kc; --voxel-offset 0.0 i.e. voxel i center at i × spacing, consistent with training agreement)
  → outputs/baselines/dgci_anat<D>_hv0/masks/<uid>.npz (compressed npz, directly read by eval_masks.py) + bytes.jsonl + MANIFEST.json.
The only behavioral difference = voxel center offset 0.5 → 0 (§82.42.47). All previous products (dgci_anat128, dgci_anat<D>_nokc, etc.) remain unchanged.

Multi-process: same job table, atomic claim by <arm>/claims/<uid> (O_CREAT) | O_EXCL); model loaded lazily by (D, anatomy).
Set CUDA_VISIBLE_DEVICES (nnunet_v4 environment). Read-only Val; hard block Test.
Usage: CUDA_VISIBLE_DEVICES=5 nnunet_v4/python dgci_hv0.py --dims 128 1152 2304 2880 3072 [--limit-per-anat K] [--mem-gb 6]
     dgci_hv0.py --manifest-only --dims ... (generate MANIFEST.json after all components are aligned)
"""
import argparse, fcntl, hashlib, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DG = ROOT / "experiments/dgci"
BL = ROOT / "outputs/baselines"
sys.path.insert(0, str(DG / "scripts"))
from fit_anat_orchestrator import instances
import dgci_to_masks as T                                                       # noqa: E402

CLS = ("airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric")
OFFSET = 0.0


def save_mask_compressed(d, u, P):
    """Replace T.save_mask: same bits/shape agreement, save compressed npz (T.one is subsequently read from this file for voxel-by-voxel verification)."""
    tmp = d / f".{u}.{os.getpid()}.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape))
    tmp.replace(d / f"{u}.npz")


T.save_mask = save_mask_compressed


def ckpt(cls, D):
    return DG / "logs" / f"anat_{cls}{D}" / "checkpoints" / "model_final.pth"


def latents(cls, D):
    return DG / "recon" / f"dgci_anat_{cls}{D}_valfit"


def out_arm(D):
    return BL / f"dgci_anat{D}_hv0"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def val_and_test():
    sys.path.insert(0, str(ROOT / "experiments/mixed"))
    from common import uids
    val = [u for _, u in uids("Val")]; test = {u for _, u in uids("Test")}
    assert val and len(set(val)) == len(val) and not (set(val) & test)
    return val, test


def append_jsonl(path, rec):
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); fcntl.flock(fh, fcntl.LOCK_UN)


def done(arm):
    f = arm / "bytes.jsonl"
    return {r["uid"] for r in map(json.loads, open(f)) if r.get("ok")} if f.is_file() else set()


def claim(arm, uid):
    d = arm / "claims"; d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / uid, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {os.environ.get('CUDA_VISIBLE_DEVICES')} {time.strftime('%F %T')}\n".encode()); os.close(fd)
    return True


def jobs_for(D, val, limit):
    """Read validation anatomy directly from the native bank."""
    anat = {}
    for uid in val:
        with np.load(T.BANK / f"{uid}.npz") as case:
            anat[uid] = str(case["anatomy"])
    if not set(anat.values()) <= set(CLS):
        raise ValueError("Unknown anatomy in validation bank")
    out = []
    for c in CLS:
        us = [u for u in val if anat[u] == c]
        out += [(c, u) for u in (us[:limit] if limit else us)]
    return out


def run(a):
    import torch
    if a.mem_gb:
        torch.cuda.set_per_process_memory_fraction(a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory, 0)
    val, test = val_and_test()
    cur, model = None, None
    for D in a.dims:
        arm = out_arm(D); (arm / "masks").mkdir(parents=True, exist_ok=True)
        T.OUT_DIR = arm
        fin = done(arm)
        for c, u in jobs_for(D, val, a.limit_per_anat):
            assert u not in test
            if u in fin or (not claim(arm, u) and not a.ignore_claims):
                continue
            if cur != (c, D):
                del model; torch.cuda.empty_cache()
                ns = SimpleNamespace(ckpt=str(ckpt(c, D)), latent_dim=D, num_instances=instances(ckpt(c, D), D), latents=str(latents(c, D)),
                                     no_kc=True, voxel_offset=OFFSET)
                model = T.load_model(ns); cur = (c, D)
            lj = latents(c, D) / u / f"{u}_latent.json"
            r = T.one(u, model, ns)
            r.update(anat=c, fit_steps=int(json.load(open(lj))["steps"]), latent_sha256=sha(lj), gpu=os.getenv("CUDA_VISIBLE_DEVICES", "default"),
                     peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
            if r.get("ok"):
                assert r["kc"] is False and r["vox"] == r["vox_raw"] and r["voxel_offset"] == OFFSET, r
            append_jsonl(arm / "bytes.jsonl", r)
            print(json.dumps({k: r.get(k) for k in ("uid", "anat", "ok", "dice", "vox_ref", "vox", "sec", "peak_mem_gb", "error")}, ensure_ascii=False),
                  flush=True)


def manifest(a):
    val, _ = val_and_test()
    for D in a.dims:
        arm = out_arm(D); rows = {}
        for r in map(json.loads, open(arm / "bytes.jsonl")):
            if r.get("ok"):
                rows[r["uid"]] = r
        assert set(rows) == set(val), (D, len(rows))
        masks = {p.stem for p in (arm / "masks").glob("*.npz")}
        assert masks == set(val), (D, len(masks))
        classes = sorted({r["anat"] for r in rows.values()})
        for c, u in jobs_for(D, val, 0):
            lj = latents(c, D) / u / f"{u}_latent.json"
            assert rows[u]["anat"] == c and rows[u]["latent_sha256"] == sha(lj), u
        fs = {}
        for r in rows.values():
            fs[str(r["fit_steps"])] = fs.get(str(r["fit_steps"]), 0) + 1
        man = dict(dim=D, n=len(rows), kc=False, voxel_offset=OFFSET, bytes_per_tree=4 * D,
                   note="§82.42.55 Closure 1: Re-decoding after half-voxel correction (voxel i center at i × spacing, §82.42.47); re-decode only, no re-fitting; "
                        "No connected component processing; evaluation using eval_masks.py --no-inner-kc.",
                   fit_steps=dict(sorted(fs.items())),
                   ckpt={c: dict(path=str(ckpt(c, D).relative_to(ROOT)), sha256=sha(ckpt(c, D))) for c in classes},
                   latents={c: str(latents(c, D).relative_to(ROOT)) for c in classes},
                   code={str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__).resolve(), DG / "scripts/dgci_to_masks.py")},
                   written=time.strftime("%F %T"))
        (arm / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
        print(D, "MANIFEST ok", man["fit_steps"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", type=int, nargs="+", required=True)
    ap.add_argument("--limit-per-anat", type=int, default=0, help="Only for continuity check")
    ap.add_argument("--mem-gb", type=float, default=0.0, help="Process VRAM limit (torch allocator protocol); 0 = none")
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--ignore-claims", action="store_true", help="Case of failed supplementary running (single process): cases already claimed but not OK are also processed")
    a = ap.parse_args()
    (manifest if a.manifest_only else run)(a)


if __name__ == "__main__":
    main()
