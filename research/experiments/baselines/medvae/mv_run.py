#!/usr/bin/env python3
"""§82.42.37 MedVAE arm 1 "pre-trained for direct use" GPU section: original call of encode / decode from official MVAERecon (third_party/MedVAE).

conda environment medvae. Set CUDA_VISIBLE_DEVICES first, then run (script checks before import torch).
  enc  --model 4x|8x --split val|train|sel     bank mask → ±1 → pad to multiple of 16 (−1) → official encode (sliding window, posterior sampling, default)
                                               → latent tensor float32 stored at medvae_work/<tier>/lat/<uid>.npy, recorded in enc.jsonl
  dec  --model 4x|8x --split val|sel --tag fp32|q64|... readonly stored latent tensors (fp32: lat/; quantized tier: arm directory deq/, recovered from bitstream)
                                               → official decode (sliding window) → crop → threshold 0 → mask (no connected component retention) → masks/ & bytes.jsonl
Posterior: official forward default sample_posterior=True (sampling during inference). --posterior mode is for small-batch diagnostics only, not for main pipeline.
Sampling seed: per case = crc32(uid) (independent of processing order, resume points).
VRAM: process limit = VRAM idle at startup − 8 GB; when VRAM insufficient, gradually reduce official gpu_dim (160 → 128 → 96 → 64) and redo this case, record.
"""
import argparse, os, sys, time, zlib
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES", "") != "", "Set CUDA_VISIBLE_DEVICES first"
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")     # Official init_from_ckpt uses torch.load with default parameters to load its own ckpt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_common as C                                              # noqa: E402

GPU_DIMS = (160, 128, 96, 64)


def build(model, gpu_dim, threads):
    import torch
    from medvae.medvae3d_reconstruction_inference import MVAERecon
    torch.set_num_threads(threads)
    M = C.MODELS[model]; dev = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info(0)
    cap = max(free - 8 * 2 ** 30, 4 * 2 ** 30)
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), 0)
    net = MVAERecon(model_name=M["name"], config_fpath=str(M["cfg"]), ckpt_fpath=str(M["ckpt"]), gpu_dim=gpu_dim).to(dev)
    net.requires_grad_(False); net.eval()
    npar = {k: sum(p.numel() for p in getattr(net.model, k).parameters()) for k in
            ("encoder", "decoder", "quant_conv", "post_quant_conv", "channel_ds", "channel_proj")}
    npar["total"] = sum(p.numel() for p in net.model.parameters())
    print(f"[build] {M['name']} parameter count {npar}; GPU {os.environ['CUDA_VISIBLE_DEVICES']} free {free / 2 ** 30:.1f} GB, process upper limit {cap / 2 ** 30:.1f} GB", flush=True)
    return net, dev, npar


def with_fallback(fn, net, gpu_dim0):
    """Insufficient VRAM → reduce official gpu_dim and redo (determinism: same seed). Return (result, actual gpu_dim)."""
    import torch
    dims = [g for g in GPU_DIMS if g <= gpu_dim0] or [gpu_dim0]
    for i, g in enumerate(dims):
        net.gpu_dim = g
        try:
            return fn(), g
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if i == len(dims) - 1:
                raise
            print(f"  Insufficient VRAM, gpu_dim {g} → {dims[i + 1]}", flush=True)
        finally:
            net.gpu_dim = gpu_dim0


def enc_main(a):
    import torch
    import torch.nn.functional as F
    from medvae.medvae3d_reconstruction_inference import get_pad_size
    from monai.inferers import sliding_window_inference
    from medvae.utils.extras import roi_size_calc
    net, dev, npar = build(a.model, a.gpu_dim, a.threads); cf = C.MODELS[a.model]["cf"]
    W = C.WORK / a.model if a.posterior == "sample" else C.WORK / f"{a.model}_mode"
    (W / "lat").mkdir(parents=True, exist_ok=True)
    ids = C.uids_of(a.split); ids = ids[:a.limit] if a.limit else ids
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/")); ids = ids[k::n]
    if a.reverse:
        ids = ids[::-1]
    t0 = time.monotonic(); nd = 0
    for i, uid in enumerate(ids, 1):
        f = W / "lat" / f"{uid}.npy"
        if f.is_file():
            continue
        m, sp = C.load_mask(uid); t1 = time.monotonic()
        x = torch.from_numpy(np.where(m, np.float32(C.FG), np.float32(C.BG))).to(dev).permute(1, 2, 0)[None, None]   # [1,1,y,x,z]
        h, w, d = x.shape[-3:]
        pad = (0, get_pad_size(d, C.PAD_K), 0, get_pad_size(w, C.PAD_K), 0, get_pad_size(h, C.PAD_K))
        if any(pad):
            x = F.pad(x, pad, mode="constant", value=C.BG)
        seed = zlib.crc32(uid.encode())

        def run():
            torch.manual_seed(seed)
            with torch.no_grad():
                if a.posterior == "sample":
                    return net.encode(x)                                       # Official: Sliding window + Gaussian fusion, posterior sampling
                roi = roi_size_calc(x.shape[-3:], target_gpu_dim=net.gpu_dim); roi = [(r // cf) * cf for r in roi]
                return sliding_window_inference(inputs=x, roi_size=roi, sw_batch_size=1, mode="gaussian",
                                                predictor=lambda p: net.model(p, sample_posterior=False, decode=False)[0])
        torch.cuda.reset_peak_memory_stats()
        z, g = with_fallback(run, net, a.gpu_dim)
        z = z[0, 0].float().cpu().numpy()
        assert z.shape == C.lat_shape(m.shape, cf), (z.shape, m.shape)
        tmp = W / "lat" / f".{uid}.{os.getpid()}.tmp.npy"; np.save(tmp, z); tmp.replace(f)
        C.append_jsonl(W / "enc.jsonl", dict(uid=uid, ds=uid.split("__")[0], split=a.split, shape=list(m.shape), in_shape=list(x.shape[-3:]),
                                             lat_shape=list(z.shape), n_lat=int(z.size), bytes_fp32=int(4 * z.size), n_fg_ref=int(m.sum()),
                                             lat_mean=round(float(z.mean()), 5), lat_std=round(float(z.std()), 5), lat_absmax=round(float(np.abs(z).max()), 4),
                                             gpu_dim=g, seed=seed, posterior=a.posterior, enc_sec=round(time.monotonic() - t1, 2),
                                             peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), gpu=os.environ["CUDA_VISIBLE_DEVICES"]))
        nd += 1; del z; torch.cuda.empty_cache()                                # No cache memory (shared across cards)
        if nd % 20 == 0 or i == len(ids):
            print(f"  enc {a.model} {a.split} {i}/{len(ids)}(this process {nd}){time.monotonic() - t0:.0f}s", flush=True)
    print("[enc] DONE", flush=True)


def dec_main(a):
    import torch
    net, dev, npar = build(a.model, a.gpu_dim, a.threads); cf = C.MODELS[a.model]["cf"]
    W = C.WORK / a.model if a.posterior == "sample" else C.WORK / f"{a.model}_mode"
    arm = Path(a.arm_dir) if a.arm_dir else C.arm_dir(a.model, a.tag, a.split); arm.mkdir(parents=True, exist_ok=True)
    ids = C.uids_of(a.split); ids = ids[:a.limit] if a.limit else ids
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/")); ids = ids[k::n]
    done = {r["uid"] for r in C.read_jsonl(arm / "bytes.jsonl") if r.get("ok")}
    codec = {r["uid"]: r for r in C.read_jsonl(arm / "codec.jsonl")} if a.tag != "fp32" else None
    (arm / "params.json").write_text(__import__("json").dumps(dict(model=C.MODELS[a.model]["name"], params=npar, tag=a.tag, posterior=a.posterior,
                                                                     fg=C.FG, bg=C.BG, thr=C.THR, pad_k=C.PAD_K, gpu_dim=a.gpu_dim), ensure_ascii=False))
    t0 = time.monotonic(); nd = 0
    for i, uid in enumerate(ids, 1):
        if uid in done:
            continue
        t1 = time.monotonic()
        if a.tag == "fp32":                                                   # Only relying on the saved latent tensor + cropping box shape (edge information)
            z = np.load(W / "lat" / f"{uid}.npy"); shape, _ = C.grid_of(uid)
            rec = dict(uid=uid, ds=uid.split("__")[0], bytes=int(4 * z.size), n_lat=int(z.size), lat_shape=list(z.shape), ints_ok=True,
                       note="fp32 nominal bytes = element_count × 4")
        else:                                                                 # The latent tensor recovered solely from bitstream versus the shape stored in the head
            if uid not in codec:
                continue
            q = np.load(arm / "deq" / f"{uid}.npz"); z = q["z"]; shape = tuple(int(v) for v in q["shape"])
            rec = dict(codec[uid])
        assert z.shape == C.lat_shape(shape, cf), (z.shape, shape)
        zt = torch.from_numpy(np.ascontiguousarray(z, np.float32)).to(dev)[None, None]

        def run():
            with torch.no_grad():
                return net.decode(zt)                                          # Official: Sliding window + Gaussian fusion
        torch.cuda.reset_peak_memory_stats()
        y, g = with_fallback(run, net, a.gpu_dim)
        y = y[0, 0, : shape[1], : shape[2], : shape[0]]                        # Trim fill (model axis order [y, x, z])
        P = (y > C.THR).permute(2, 0, 1).cpu().numpy()                         # Swap back bank axis order (z, y, x)
        omin, omax = float(y.min()), float(y.max())
        L, _ = C.load_mask(uid); assert P.shape == L.shape
        C.save_mask(arm, uid, P)
        rec.update(dice=round(C.dice(P, L), 6), n_fg=int(P.sum()), n_fg_ref=int(L.sum()), out_min=round(omin, 3), out_max=round(omax, 3),
                   dec_gpu_dim=g, dec_sec=round(time.monotonic() - t1, 2), dec_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                   gpu=os.environ["CUDA_VISIBLE_DEVICES"], mask_ok=True)
        rec["ok"] = bool(rec.get("ints_ok")) and True
        C.append_jsonl(arm / "bytes.jsonl", rec); nd += 1
        del y, zt; torch.cuda.empty_cache()                                    # No cache memory (shared across cards)
        if nd % 20 == 0 or i == len(ids):
            print(f"  dec {arm.name} {i}/{len(ids)}(this process {nd}){time.monotonic() - t0:.0f}s", flush=True)
    print("[dec] DONE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["enc", "dec"])
    ap.add_argument("--model", required=True, choices=list(C.MODELS)); ap.add_argument("--split", default="val", choices=["val", "train", "sel"])
    ap.add_argument("--tag", default="fp32", choices=["fp32"] + list(C.TAGS)); ap.add_argument("--arm-dir", default=None)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--shard", default=None, help="k/n: subscript only for cases where ≡ k (mod n)")
    ap.add_argument("--reverse", action="store_true"); ap.add_argument("--gpu-dim", type=int, default=160, help="Official default 160")
    ap.add_argument("--posterior", default="sample", choices=["sample", "mode"]); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    enc_main(a) if a.cmd == "enc" else dec_main(a)


if __name__ == "__main__":
    main()
