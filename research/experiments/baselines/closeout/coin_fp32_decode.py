#!/usr/bin/env python3
"""§82.42.55 Finishing 3: COIN's fp32 main branch — decode using the fp32 weights saved during fitting ("selected step") (official best_model, weights_fp32/<uid>.pt/best_model).

No change to COIN's fitting, monitoring, and full-batch comparison chain: read only a copy of data/coin/out/coin_<tier>/weights_fp32/
(First rsync to local outputs/baselines/coin_<tier>_fp32/weights_fp32/ (read-only on a6000) and local coin_<tier>/bytes.jsonl.
decode = coin_fit.decode(..., half=False): fp32 network, fp32 coordinates, all voxel centers with output > 0.5, no connected component processing (same function as P_fp in the fitting script).
outputs/baselines/coin_<tier>_fp32/: masks/<uid>.npz (compressed), bytes.jsonl (n_scalars = network parameter count, side_scalars = 3),
bytes = 4 × n_scalars + 2 × 3; dice; dice_fp32_fit = fitting script's recorded fp32 Dice, should be the same; hp_from_fp32_ok = this fp32 weights .half()
Same as official half-precision weight file per tensor), MANIFEST.json. Set CUDA_VISIBLE_DEVICES (nnunet_v4 environment). Read-only Val.
Usage: coin_fp32_decode.py --tier L5W20 [--limit K] ; --manifest-only --tier L5W20
"""
import argparse, hashlib, json, os, sys, time
from collections import OrderedDict
from pathlib import Path

import numpy as np

assert os.environ.get("CUDA_VISIBLE_DEVICES", "") != "", "Set CUDA_VISIBLE_DEVICES first"
ROOT = Path(__file__).resolve().parents[3]
BL = ROOT / "outputs/baselines"
sys.path.insert(0, str(ROOT / "experiments/baselines/coin"))
import coin_fit as F                                                            # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda"); Siren = F.official_siren()
    src = BL / f"coin_{a.tier}"; arm = BL / f"coin_{a.tier}_fp32"; (arm / "masks").mkdir(parents=True, exist_ok=True)
    val = [u for _, u in F.uids("Val")]; test = set()   # coin_fit.uids reject read Test; list only from Val
    fit = {r["uid"]: r for r in map(json.loads, open(src / "bytes.jsonl")) if r.get("ok")}
    done = {r["uid"] for r in map(json.loads, open(arm / "bytes.jsonl")) if r.get("ok")} if (arm / "bytes.jsonl").is_file() else set()
    todo = [u for u in val if u in fit and u not in done and (arm / "weights_fp32" / f"{u}.pt").is_file()]
    todo = todo[:a.limit] if a.limit else todo
    print(f"{arm.name}: pending {len(todo)}(fit ok {len(fit)}, completed {len(done)})", flush=True)
    for u in todo:
        assert u not in test
        t0 = time.monotonic(); f = fit[u]
        z = torch.load(arm / "weights_fp32" / f"{u}.pt", map_location="cpu")
        L, W, shape = z["num_layers"], z["layer_size"], tuple(z["shape"])
        best = OrderedDict((k, v.float()) for k, v in z["best_model"].items())
        assert all(v.dtype == torch.float32 for v in z["best_model"].values()) and (L, W) == F.TIERS[a.tier]
        hp = torch.load(src / "weights" / f"{u}.pt", map_location="cpu")["state_dict"]
        hp_ok = all(torch.equal(best[k].half(), hp[k]) for k in hp) and set(hp) == set(best)
        P = F.decode(Siren, best, L, W, shape, dev, half=False)
        mk = F.load_mask(u); assert P.shape == mk.shape
        tmp = arm / "masks" / f".{u}.{os.getpid()}.tmp.npz"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, bits=np.packbits(P.ravel()), shape=np.array(P.shape))
        tmp.replace(arm / "masks" / f"{u}.npz")
        zb = np.load(arm / "masks" / f"{u}.npz"); back = np.unpackbits(zb["bits"])[: P.size].reshape(P.shape).astype(bool)
        n_par = F.n_params_of(L, W); d = round(F.dice(P, mk), 6)
        rec = dict(uid=u, ds=u.split("__")[0], tier=a.tier, precision="fp32", n_scalars=n_par, side_scalars=F.SIDE_SCALARS,
                   bytes=4 * n_par + 2 * F.SIDE_SCALARS, bytes_kind="Name: fp32 network parameters 4 × n + array shape 3 × uint16; not entropy encoded",
                   ok=bool(np.array_equal(back, P) and hp_ok), mask_roundtrip_ok=bool(np.array_equal(back, P)), hp_from_fp32_ok=bool(hp_ok),
                   dice=d, dice_fp32_fit=f.get("dice_fp32"), dice_hp_fit=f.get("dice"), dice_match_fit=bool(d == f.get("dice_fp32")),
                   best_iter=z.get("best_iter"), weights_sha256=sha(arm / "weights_fp32" / f"{u}.pt"), shape=list(shape),
                   sec=round(time.monotonic() - t0, 2), gpu=os.environ["CUDA_VISIBLE_DEVICES"])
        with open(arm / "bytes.jsonl", "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps({k: rec[k] for k in ("uid", "ok", "dice", "dice_fp32_fit", "dice_match_fit", "sec")}), flush=True)


def manifest(a):
    arm = BL / f"coin_{a.tier}_fp32"; val = [u for _, u in F.uids("Val")]
    rows = {r["uid"]: r for r in map(json.loads, open(arm / "bytes.jsonl")) if r.get("ok")}
    assert set(rows) == set(val), len(rows)
    man = dict(tier=a.tier, n=len(rows), precision="fp32", kc=False, source_weights=str(arm / "weights_fp32"),
               n_dice_match_fit=sum(r["dice_match_fit"] for r in rows.values()), n_hp_from_fp32_ok=sum(r["hp_from_fp32_ok"] for r in rows.values()),
               code={str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__).resolve(), ROOT / "experiments/baselines/coin/coin_fit.py",
                                                               ROOT / "third_party/coin/siren.py")},
               written=time.strftime("%F %T"))
    (arm / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1)); print(man)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", required=True, choices=["L5W20", "L5W30", "L10W28"])
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args()
    (manifest if a.manifest_only else run)(a)


if __name__ == "__main__":
    main()
