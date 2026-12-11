#!/usr/bin/env python3
"""§82.42.55 收尾 3：COIN 的 fp32 主行——用拟合时另存的「所选步」fp32 权重（官方 best_model，weights_fp32/<uid>.pt 的 best_model）重解码。

不改 COIN 的拟合、监察与全批对照链：只读 a6000 data/coin/out/coin_<档>/weights_fp32/ 的副本
（先 rsync 到本机 outputs/baselines/coin_<档>_fp32/weights_fp32/，a6000 上只读）与本机 coin_<档>/bytes.jsonl。
解码 = coin_fit.decode(..., half=False)：fp32 网络、fp32 坐标、全部体素中心输出 > 0.5，不做连通域处理（与拟合脚本里诊断用的 P_fp 同一函数）。
输出 outputs/baselines/coin_<档>_fp32/：masks/<uid>.npz（压缩）、bytes.jsonl（n_scalars = 网络参数个数，side_scalars = 3，
bytes = 4 × n_scalars + 2 × 3 名义；dice；dice_fp32_fit = 拟合脚本当时记的 fp32 Dice，应相同；hp_from_fp32_ok = 该 fp32 权重 .half()
与官方半精度权重文件逐张量相同）、MANIFEST.json。先设 CUDA_VISIBLE_DEVICES（nnunet_v4 环境）。只读 Val。
用法：coin_fp32_decode.py --tier L5W20 [--limit K]   ；   --manifest-only --tier L5W20
"""
import argparse, hashlib, json, os, sys, time
from collections import OrderedDict
from pathlib import Path

import numpy as np

assert os.environ.get("CUDA_VISIBLE_DEVICES", "") != "", "先设 CUDA_VISIBLE_DEVICES"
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
    val = [u for _, u in F.uids("Val")]; test = set()   # coin_fit.uids 拒绝读 Test；名单只从 Val 取
    fit = {r["uid"]: r for r in map(json.loads, open(src / "bytes.jsonl")) if r.get("ok")}
    done = {r["uid"] for r in map(json.loads, open(arm / "bytes.jsonl")) if r.get("ok")} if (arm / "bytes.jsonl").is_file() else set()
    todo = [u for u in val if u in fit and u not in done and (arm / "weights_fp32" / f"{u}.pt").is_file()]
    todo = todo[:a.limit] if a.limit else todo
    print(f"{arm.name}：待做 {len(todo)}（拟合 ok {len(fit)}，已做 {len(done)}）", flush=True)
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
                   bytes=4 * n_par + 2 * F.SIDE_SCALARS, bytes_kind="名义：fp32 网络参数 4 × n + 阵列形状 3 × uint16；未熵编码",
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
    man = dict(tier=a.tier, n=len(rows), precision="fp32", kc=False, source_weights="a6000:data/coin/out/coin_%s/weights_fp32/ 的 best_model" % a.tier,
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
