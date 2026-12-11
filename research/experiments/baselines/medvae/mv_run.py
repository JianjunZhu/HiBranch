#!/usr/bin/env python3
"""§82.42.37 MedVAE 臂 1「预训练直用」的 GPU 段：官方 MVAERecon（third_party/MedVAE）的 encode / decode 原样调用。

conda 环境 medvae。先设 CUDA_VISIBLE_DEVICES 再运行（脚本在 import torch 之前检查）。
  enc  --model 4x|8x --split val|train|sel     库掩膜 → ±1 → 补到 16 的倍数（−1）→ 官方 encode（滑窗、后验采样，官方缺省）
                                               → 潜张量 float32 存 medvae_work/<档>/lat/<uid>.npy，记录 enc.jsonl
  dec  --model 4x|8x --split val|sel --tag fp32|q64|…   只读存下的潜张量（fp32：lat/；量化档：臂目录 deq/，由码流解出）
                                               → 官方 decode（滑窗）→ 裁回 → 阈值 0 → 掩膜（不做连通分量保留）→ masks/ 与 bytes.jsonl
后验：官方 forward 缺省 sample_posterior=True（推理时也采样）。--posterior mode 只作小批量诊断用，不进主行。
采样种子：每例 = crc32(uid)（与处理顺序、断点续跑无关）。
显存：进程上限 = 启动时该卡空闲 − 8 GB；显存不足时把官方的 gpu_dim 逐级调小（160 → 128 → 96 → 64）重做该例并记录。
"""
import argparse, os, sys, time, zlib
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES", "") != "", "先设 CUDA_VISIBLE_DEVICES"
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")     # 官方 init_from_ckpt 用 torch.load 缺省参数读自己的 ckpt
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
    print(f"[build] {M['name']} 参数量 {npar}；卡 {os.environ['CUDA_VISIBLE_DEVICES']} 空闲 {free / 2 ** 30:.1f} GB，进程上限 {cap / 2 ** 30:.1f} GB", flush=True)
    return net, dev, npar


def with_fallback(fn, net, gpu_dim0):
    """显存不足 → 调小官方 gpu_dim 重做（确定性：同一种子）。返回 (结果, 实际 gpu_dim)。"""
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
            print(f"  显存不足，gpu_dim {g} → {dims[i + 1]}", flush=True)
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
                    return net.encode(x)                                       # 官方：滑窗 + 高斯融合，后验采样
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
        nd += 1; del z; torch.cuda.empty_cache()                                # 不囤缓存显存（共卡）
        if nd % 20 == 0 or i == len(ids):
            print(f"  enc {a.model} {a.split} {i}/{len(ids)}（本进程 {nd}）{time.monotonic() - t0:.0f}s", flush=True)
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
        if a.tag == "fp32":                                                   # 只凭存下的潜张量 + 裁剪框形状（边信息）
            z = np.load(W / "lat" / f"{uid}.npy"); shape, _ = C.grid_of(uid)
            rec = dict(uid=uid, ds=uid.split("__")[0], bytes=int(4 * z.size), n_lat=int(z.size), lat_shape=list(z.shape), ints_ok=True,
                       note="fp32 名义字节 = 潜元素数 × 4")
        else:                                                                 # 只凭码流解出的潜张量与头部里的形状
            if uid not in codec:
                continue
            q = np.load(arm / "deq" / f"{uid}.npz"); z = q["z"]; shape = tuple(int(v) for v in q["shape"])
            rec = dict(codec[uid])
        assert z.shape == C.lat_shape(shape, cf), (z.shape, shape)
        zt = torch.from_numpy(np.ascontiguousarray(z, np.float32)).to(dev)[None, None]

        def run():
            with torch.no_grad():
                return net.decode(zt)                                          # 官方：滑窗 + 高斯融合
        torch.cuda.reset_peak_memory_stats()
        y, g = with_fallback(run, net, a.gpu_dim)
        y = y[0, 0, : shape[1], : shape[2], : shape[0]]                        # 裁掉填充（模型轴序 [y, x, z]）
        P = (y > C.THR).permute(2, 0, 1).cpu().numpy()                         # 换回库轴序 (z, y, x)
        omin, omax = float(y.min()), float(y.max())
        L, _ = C.load_mask(uid); assert P.shape == L.shape
        C.save_mask(arm, uid, P)
        rec.update(dice=round(C.dice(P, L), 6), n_fg=int(P.sum()), n_fg_ref=int(L.sum()), out_min=round(omin, 3), out_max=round(omax, 3),
                   dec_gpu_dim=g, dec_sec=round(time.monotonic() - t1, 2), dec_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                   gpu=os.environ["CUDA_VISIBLE_DEVICES"], mask_ok=True)
        rec["ok"] = bool(rec.get("ints_ok")) and True
        C.append_jsonl(arm / "bytes.jsonl", rec); nd += 1
        del y, zt; torch.cuda.empty_cache()                                    # 不囤缓存显存（共卡）
        if nd % 20 == 0 or i == len(ids):
            print(f"  dec {arm.name} {i}/{len(ids)}（本进程 {nd}）{time.monotonic() - t0:.0f}s", flush=True)
    print("[dec] DONE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["enc", "dec"])
    ap.add_argument("--model", required=True, choices=list(C.MODELS)); ap.add_argument("--split", default="val", choices=["val", "train", "sel"])
    ap.add_argument("--tag", default="fp32", choices=["fp32"] + list(C.TAGS)); ap.add_argument("--arm-dir", default=None)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--shard", default=None, help="k/n：只做下标 ≡ k (mod n) 的病例")
    ap.add_argument("--reverse", action="store_true"); ap.add_argument("--gpu-dim", type=int, default=160, help="官方缺省 160")
    ap.add_argument("--posterior", default="sample", choices=["sample", "mode"]); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    enc_main(a) if a.cmd == "enc" else dec_main(a)


if __name__ == "__main__":
    main()
