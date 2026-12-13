#!/usr/bin/env python3
"""B4 DeepSDF 官方臂：整理潜码并在各例原生体素中心解码落掩膜（使用官方环境）。

  1. 读官方 reconstruct.py 写出的潜码 <exp>/Reconstructions/<epoch>/Codes/<源>/<数据集>/<uid>.pth，
     连同该例的归一化参数（中心 3 + 尺度 1）存成 <arm>/codes/<uid>.npz —— 每例表示 = 256 + 4 个 fp32。
     归一化参数按官方 src/Utils.cpp::BoundingCubeNormalization 同式从该例网格顶点算出
     （中心 = 包围盒中心；尺度 = 顶点到中心的最大距离 × 1.03，fp32）：官方预处理在程序内部做这一步但不落盘。
  2. 只凭 codes/<uid>.npz 与库网格元数据（crop_shape、spacing）解码：体素中心（mm）→ (x − 中心) / 尺度 →
     官方解码器（ws.load_decoder，eval，deep_sdf.utils.decode_sdf）→ SDF < 0 为前景。不做任何连通域处理。
  输出 <arm>/masks/<uid>.npz（bits、shape）、<arm>/bytes.jsonl。
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

UPSTREAM = Path(os.environ.get("HIBRANCH_OFFICIAL_ROOT", Path(__file__).resolve().parents[3] / "third_party")).resolve() / "DeepSDF"
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from off_common import WORK, read_uids, load_mask, voxel_centers_mm       # noqa: E402

SRC = "mixed"; CHUNK = 1 << 20


def official_norm(uid):
    """BoundingCubeNormalization(geom, fitToUnitSphere = true, buffer = 1.03) 同式（fp32）。"""
    ds = uid.split("__")[0]; v = []
    with open(WORK / "mesh/obj" / ds / uid / "model.obj") as fh:
        for l in fh:
            if l[0] != "v":
                break
            v.append(l[2:].split())
    v = np.asarray(v, np.float32)
    c = ((v.max(0) + v.min(0)) / np.float32(2.0)).astype(np.float32)
    s = np.float32(np.linalg.norm(v - c, axis=1).max().astype(np.float32) * np.float32(1.03))
    return c, s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", "-e", required=True); ap.add_argument("--checkpoint", "-c", default="latest")
    ap.add_argument("--uids-file", required=True); ap.add_argument("--arm-dir", required=True)
    a = ap.parse_args()
    import deep_sdf, deep_sdf.workspace as ws
    arm = Path(a.arm_dir); (arm / "codes").mkdir(parents=True, exist_ok=True); (arm / "masks").mkdir(exist_ok=True)
    specs = ws.load_experiment_specifications(a.experiment)
    decoder, epoch = ws.load_decoder(a.experiment, specs, a.checkpoint)        # DataParallel 包着的官方解码器
    decoder = decoder.module.cuda().eval()                                      # 同 reconstruct.py
    D = specs["CodeLength"]
    done = {json.loads(l)["uid"] for l in open(arm / "bytes.jsonl")} if (arm / "bytes.jsonl").exists() else set()
    for uid in read_uids(a.uids_file):
        if uid in done:
            continue
        ds = uid.split("__")[0]
        f = ws.get_reconstructed_code_filename(a.experiment, epoch, SRC, ds, uid)
        z = torch.load(f, map_location="cpu").detach().reshape(-1).numpy().astype(np.float32); assert z.shape == (D,)
        c, s = official_norm(uid)
        np.savez(arm / "codes" / f"{uid}.npz", z=z, center=c, scale=np.float32(s))
        # ---- 以下只用存盘的表示 ----
        r = np.load(arm / "codes" / f"{uid}.npz"); t0 = time.monotonic()
        lat = torch.from_numpy(r["z"]).cuda()[None]; cc = r["center"].astype(np.float64); ss = float(r["scale"])
        m, sp = load_mask(uid)                                                  # 只取形状与间距（网格元数据）；m 仅用于附带的 Dice 自检
        out = np.zeros(m.size, bool)
        with torch.no_grad():
            for lo in range(0, m.size, CHUNK):
                hi = min(lo + CHUNK, m.size)
                q = torch.from_numpy(((voxel_centers_mm(m.shape, sp, lo, hi) - cc) / ss).astype(np.float32)).cuda()
                out[lo:hi] = (deep_sdf.utils.decode_sdf(decoder, lat, q).squeeze(1) < 0).cpu().numpy()
        P = out.reshape(m.shape)
        np.savez(arm / "masks" / f"{uid}.npz", bits=np.packbits(P.ravel()), shape=np.asarray(m.shape, np.int64))
        dice = 2.0 * (P & m).sum() / max(1, P.sum() + m.sum())
        rec = dict(uid=uid, ds=ds, n_scalars=D + 4, bytes=4 * (D + 4), latent_scalars=D, norm_scalars=4, ckpt_epoch=int(epoch),
                   decode_sec=round(time.monotonic() - t0, 2), n_vox=int(m.size), n_fg=int(P.sum()), n_fg_ref=int(m.sum()),
                   dice=round(float(dice), 6), ok=True)
        with open(arm / "bytes.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(uid, rec["dice"], rec["decode_sec"], flush=True)
    print("peak_mem_MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
