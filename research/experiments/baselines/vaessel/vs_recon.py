#!/usr/bin/env python3
"""B2 VAEsselSparse 重建（按论文重写，非官方实现）：编码 → 存潜码 → 只凭存下的潜码解码 → 原始掩膜。

须在 conda 环境 pcgc 中运行。病例名单只从 splits_v2.json 取（--split Val [--datasets …] 或 --uids-file），Test 一律拒绝。

每例
  1. 原生网格（--data bank）：库中预处理后掩膜的前景坐标；0.5 mm（--data iso05）：vs_iso05.py 导出的 0.5 mm 前景坐标。不翻转、不平移。
  2. 编码，取 μ（不采样）。存 codes/<uid>.npz：q（瓶颈格整数坐标，int16，N×3）、mu（float32，N×c）。这就是该例的表示。
  3. 重新读 codes/<uid>.npz，只凭 (q, μ) 解码；logit > 0 为前景（= 概率 > 0.5），超出裁剪框的求值坐标丢掉。
     原生网格：直接得原始掩膜。0.5 mm：在 0.5 mm 网格上铺概率（未求值处为 0），再按 vs_common.from_iso 三线性插回原生网格、> 0.5。
  4. 存 raw/<uid>.npz（bits = packbits、shape = 原生裁剪框形状），0.5 mm 另存 raw_iso/<uid>.npz（0.5 mm 网格上的掩膜，诊断用）。
     记一行 recon.jsonl：uid、ds、n_coords、c、n_scalars = n_coords·c、bytes = 4·n_scalars、耗时等。
连通分量保留、bytes.jsonl 与 masks/ 由 vs_post.py 在 conda 环境 baselines 里做（与本方法同一个 keep_components）。
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vs_common import BANK, WORK, assert_not_test, from_iso, pack, read_uids, split_uids   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--data", choices=["bank", "iso05"], default="bank")
    ap.add_argument("--split", default="Val")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--uids-file", type=Path, default=None)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    uids = read_uids(a.uids_file) if a.uids_file else split_uids(a.split, a.datasets)
    assert_not_test(uids)
    uids = uids[a.shard::a.nshard]

    import torch
    import MinkowskiEngine as ME
    from vs_model import VAEsselSparse, latent_tensor
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    s = torch.load(a.ckpt, map_location=dev)
    model = VAEsselSparse(c=int(s["c"]), window=int(s["window"]), widths=tuple(s["widths"]),
                          down4=bool(s.get("down4", False)), extra=s.get("extra")).to(dev)
    model.load_state_dict(s["model"]); model.eval()
    rs, c = model.rs, model.c
    for sub in ("codes", "raw") + (("raw_iso",) if a.data == "iso05" else ()):
        (a.arm_dir / sub).mkdir(parents=True, exist_ok=True)
    out = a.arm_dir / f"recon{'' if a.nshard == 1 else f'_{a.shard}of{a.nshard}'}.jsonl"
    done = {json.loads(l)["uid"] for l in open(out)} if out.is_file() else set()
    fh = open(out, "a")
    for n, uid in enumerate(uids):
        if uid in done:
            continue
        t0 = time.monotonic()
        d = np.load(BANK / f"{uid}.npz"); shape = tuple(int(x) for x in d["crop_shape"]); sp = d["spacing"].astype(np.float64)
        if a.data == "bank":
            m = np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape)
            P = np.argwhere(m).astype(np.int32); gshape = shape
        else:
            z = np.load(WORK / "iso05" / "pts" / f"{uid}.npz"); P = z["coords"].astype(np.int32); gshape = tuple(int(x) for x in z["shape"])
        def _enc(d_):
            with torch.no_grad():
                coords = ME.utils.batched_coordinates([torch.from_numpy(P)], dtype=torch.int32, device=d_)
                x = ME.SparseTensor(torch.ones(len(coords), 1, device=d_), coordinates=coords, device=d_)
                h, mu, logvar = model.encode(x)
                return (torch.div(h.C[:, 1:], rs, rounding_mode="floor").cpu().numpy().astype(np.int16),
                        mu.float().cpu().numpy().astype(np.float32), float(torch.exp(0.5 * logvar).mean()))
        cpu_fb = []
        q, mu_np, sig = _oom_cpu(_enc, model, dev, cpu_fb, "enc")
        torch.cuda.synchronize(); t_enc = time.monotonic() - t0
        f = a.arm_dir / "codes" / f"{uid}.npz"; tmp = a.arm_dir / "codes" / f"{uid}.tmp.npz"
        np.savez(tmp, q=q, mu=mu_np, rs=np.int32(rs)); tmp.replace(f)
        t1 = time.monotonic()
        zc = np.load(f)                                                        # 只凭存下的潜码解码
        def _dec(d_):
            with torch.no_grad():
                lat = latent_tensor([zc["q"].astype(np.int32)], [zc["mu"]], int(zc["rs"]), d_)
                lo = model.decode(lat.F, lat)
                return lo.C[:, 1:].cpu().numpy(), lo.F.squeeze(1).float().cpu().numpy()
        Co, L = _oom_cpu(_dec, model, dev, cpu_fb, "dec")
        torch.cuda.synchronize(); t_dec = time.monotonic() - t1
        inb = np.all((Co >= 0) & (Co < np.array(gshape)), 1)
        if a.data == "bank":
            raw = np.zeros(shape, bool); keep = inb & (L > 0); raw[tuple(Co[keep].T)] = True
            n_iso = None
        else:
            prob = np.zeros(gshape, np.float32); prob[tuple(Co[inb].T)] = 1.0 / (1.0 + np.exp(-L[inb]))
            riso = prob > 0.5
            tmp = a.arm_dir / "raw_iso" / f"{uid}.tmp.npz"
            np.savez(tmp, bits=pack(riso), shape=np.array(gshape)); tmp.replace(a.arm_dir / "raw_iso" / f"{uid}.npz")
            raw = from_iso(prob, shape, sp); n_iso = int(riso.sum())
        tmp = a.arm_dir / "raw" / f"{uid}.tmp.npz"
        np.savez(tmp, bits=pack(raw), shape=np.array(shape)); tmp.replace(a.arm_dir / "raw" / f"{uid}.npz")
        n_coords = int(len(q))
        rec = dict(uid=uid, ds=uid.split("__")[0], data=a.data, c=c, rs=rs, n_coords=n_coords, n_scalars=n_coords * c,
                   bytes=4 * n_coords * c, n_in=int(len(P)), n_eval=int(len(Co)), n_eval_inbox=int(inb.sum()),
                   n_fg_raw=int(raw.sum()), n_fg_iso_raw=n_iso, sigma_mean=round(sig, 6),
                   mu_absmax=round(float(np.abs(mu_np).max()), 4), enc_sec=round(t_enc, 3), dec_sec=round(t_dec, 3),
                   total_sec=round(time.monotonic() - t0, 3), ckpt=str(a.ckpt), ckpt_step=int(s["step"]),
                   gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), cpu_fallback=cpu_fb)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        if n % 50 == 0:
            print(n, json.dumps(rec), flush=True)
    print("FINISHED", flush=True)


def _oom_cpu(fn, model, dev, log, tag):
    """10-23 收尾加：GPU 显存不足（单卡 80 GB 仍溢出）时，本例改在 CPU 上算，模型与权重不变；记入 cpu_fallback。"""
    import gc
    import torch
    oom = False
    try:
        return fn(dev)
    except (MemoryError, RuntimeError) as e:
        if "out of memory" not in str(e):
            raise
        oom = True
    # 10-23 修：异常对象持有失败尝试的 GPU 张量；离开 except 后再回收，否则模型挪回 GPU 时仍 OOM
    gc.collect(); torch.cuda.empty_cache(); model.cpu(); log.append(tag)
    try:
        return fn(torch.device("cpu"))
    finally:
        gc.collect(); torch.cuda.empty_cache(); model.to(dev)


if __name__ == "__main__":
    main()
