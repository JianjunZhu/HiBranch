#!/usr/bin/env python3
"""§82.42.55 收尾 1：DGCI 半体素改正后的重解码（只重解码、不重拟合；不做连通域处理）。

对每个潜码维数 D（128 / 1152 / 2304 / 2880 / 3072）与 7 个解剖：
  已存留出例潜码 experiments/dgci/recon/dgci_anat_<解剖><D>_valfit/<uid>/<uid>_latent.json（与现有合并臂
  dgci_anat<D>/bytes.jsonl 的 fit_steps 逐例核对过一致）+ 该解剖该维数的冻结模型 experiments/dgci/logs/anat_<解剖><D>/checkpoints/model_final.pth
  → dgci_to_masks.one（原样调用；--no-kc；--voxel-offset 0.0 即体素 i 的中心在 i × 间距，与训练约定一致）
  → outputs/baselines/dgci_anat<D>_hv0/masks/<uid>.npz（压缩 npz，eval_masks.py 直接读）+ bytes.jsonl + MANIFEST.json。
唯一的行为差别 = 体素中心偏移 0.5 → 0（§82.42.47）。旧产物（dgci_anat128、dgci_anat<D>_nokc 等）一律不动。

多进程：同一作业表，按 <臂>/claims/<uid> 原子认领（O_CREAT | O_EXCL）；模型按 (D, 解剖) 懒加载。
先设 CUDA_VISIBLE_DEVICES（nnunet_v4 环境）。只读 Val；Test 硬拦截。
用法：CUDA_VISIBLE_DEVICES=5 nnunet_v4/python dgci_hv0.py --dims 128 1152 2304 2880 3072 [--limit-per-anat K] [--mem-gb 6]
     dgci_hv0.py --manifest-only --dims …   （全部齐后写 MANIFEST.json）
"""
import argparse, fcntl, hashlib, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

assert os.environ.get("CUDA_VISIBLE_DEVICES", "") != "", "先设 CUDA_VISIBLE_DEVICES"
ROOT = Path(__file__).resolve().parents[3]
DG = ROOT / "experiments/dgci"
BL = ROOT / "outputs/baselines"
sys.path.insert(0, str(DG / "scripts"))
import dgci_to_masks as T                                                       # noqa: E402

CLS = ("airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric")
NI = {"airway": 900, "pulmonary": 1894, "coronary": 683, "liver": 380, "cerebral": 290, "aorta": 279, "mesenteric": 79}
OFFSET = 0.0


def save_mask_compressed(d, u, P):
    """替换 T.save_mask：同一 bits / shape 约定，改存压缩 npz（T.one 随后从这个文件读回逐体素核对）。"""
    tmp = d / f".{u}.{os.getpid()}.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape))
    tmp.replace(d / f"{u}.npz")


T.save_mask = save_mask_compressed


def ckpt(cls, D):
    return DG / "logs" / f"anat_{cls}{D}" / "checkpoints" / "model_final.pth"


def latents(cls, D):
    return DG / "recon" / f"dgci_anat_{cls}{D}_valfit"


def old_arm(D):
    return BL / ("dgci_anat128" if D == 128 else f"dgci_anat{D}")


def out_arm(D):
    return BL / f"dgci_anat{D}_hv0"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def val_and_test():
    sys.path.insert(0, str(ROOT / "experiments/mixed"))
    from common import uids
    val = [u for _, u in uids("Val")]; test = {u for _, u in uids("Test")}
    assert len(val) == 704 and not (set(val) & test)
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
    """(解剖, uid) 按合并臂 bytes.jsonl 的 anat 字段分组，顺序同 Val 名单。"""
    anat = {r["uid"]: r["anat"] for r in map(json.loads, open(old_arm(D) / "bytes.jsonl"))}
    assert set(anat) == set(val), (D, len(anat))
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
                ns = SimpleNamespace(ckpt=str(ckpt(c, D)), latent_dim=D, num_instances=NI[c], latents=str(latents(c, D)),
                                     no_kc=True, voxel_offset=OFFSET)
                model = T.load_model(ns); cur = (c, D)
            lj = latents(c, D) / u / f"{u}_latent.json"
            r = T.one(u, model, ns)
            r.update(anat=c, fit_steps=int(json.load(open(lj))["steps"]), latent_sha256=sha(lj), gpu=os.environ["CUDA_VISIBLE_DEVICES"],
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
        old = {r["uid"]: r for r in map(json.loads, open(old_arm(D) / "bytes.jsonl"))}
        assert all(old[u]["fit_steps"] == rows[u]["fit_steps"] and old[u]["anat"] == rows[u]["anat"] for u in val), D
        fs = {}
        for r in rows.values():
            fs[str(r["fit_steps"])] = fs.get(str(r["fit_steps"]), 0) + 1
        man = dict(dim=D, n=len(rows), kc=False, voxel_offset=OFFSET, bytes_per_tree=4 * D,
                   note="§82.42.55 收尾 1：半体素改正后的重解码（体素 i 的中心在 i × 间距，§82.42.47）；只重解码、不重拟合；"
                        "潜码与模型同旧合并臂；不做任何连通域处理；评估用 eval_masks.py --no-inner-kc。",
                   old_arm=str(old_arm(D).relative_to(ROOT)), fit_steps=dict(sorted(fs.items())),
                   ckpt={c: dict(path=str(ckpt(c, D).relative_to(ROOT)), sha256=sha(ckpt(c, D))) for c in CLS},
                   latents={c: str(latents(c, D).relative_to(ROOT)) for c in CLS},
                   code={str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__).resolve(), DG / "scripts/dgci_to_masks.py")},
                   written=time.strftime("%F %T"))
        (arm / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
        print(D, "MANIFEST ok", man["fit_steps"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", type=int, nargs="+", required=True)
    ap.add_argument("--limit-per-anat", type=int, default=0, help="只给贯通检查用")
    ap.add_argument("--mem-gb", type=float, default=0.0, help="进程显存上限（torch 分配器口径）；0 = 不设")
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--ignore-claims", action="store_true", help="补跑失败例用（单进程）：已认领但未 ok 的病例也做")
    a = ap.parse_args()
    (manifest if a.manifest_only else run)(a)


if __name__ == "__main__":
    main()
