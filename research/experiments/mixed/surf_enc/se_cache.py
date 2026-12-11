#!/usr/bin/env python3
"""表面层编码器（§82.42.41）：逐例预计算训练缓存（Train；小批量时也可取 Val 的几例只作贯通，不用于任何选择）。

每例与逐例拟合 ③ 的准备完全同路径（encode_shape.codec_tree：几何取自真实码流的解码结果，逐例全字段核对；--deg-cap、阶数上限 3）：
  编码器输入（se_common.enc_inputs）、薄壳点（库里的 P / y_mesh 前 keep_band 个，与 codec_tree 同）、
  全域离表面点（支撑内 |SDF| ≥ 2 体素，至多 --far 个；encode_shape.sign_points，seed 2）、
  表层体素内外号点（支撑内 |SDF| < 2 体素，至多 --band 个；seed 1）、中心线点（锚点自身的补丁）、
补丁只存「点坐标 + 覆盖锚点下标」（query_patches 的 idx）；off / wgt / rad 由 (P − C[idx]) / R[idx]、(1 − t²)²、R[idx] 在 GPU 上按同式现算
（与 query_patches 同一规则；float32 现算与原 float64 → float32 的差在 1e-7 量级，只用于训练）。
CPU 运行（编解码器在 CPU 上前向）；每进程 kd-tree 2 线程。只读 Train / Val，不读 Test。
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

torch.backends.mha.set_fastpath_enabled(False)   # §82.42.43：几何层一律走训练时的普通路径（关 Transformer fast path）

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
sys.path.insert(0, str(ROOT / "experiments/mixed/surf_enc"))
import encode_sizes  # noqa: E402,F401
import encode_shape as ES  # noqa: E402
import se_common as SC  # noqa: E402
from common import BANK, uids, load_mask, support_mask  # noqa: E402
from evaluate import load_codec  # noqa: E402
from build_bank import ANATOMY as ANAT_OF  # noqa: E402

SHAPE = ROOT / "outputs/mixed/shape_v1/shape_150000.pt"
CODEC = ROOT / "outputs/mixed/codec_os2s2/codec_l1e-3/ckpt_300000.pt"
GEOCFG = ROOT / "outputs/mixed/geo/geo_cfg.json"
DEGC = 3


def one(u, S, a):
    from scipy import ndimage as ndi
    t0 = time.monotonic(); dev = torch.device("cpu"); A = S["A"]; K = S["K"]
    d = np.load(BANK / f"{u}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d)
    seen, orig = {}, None
    import graph_rep as GR
    orig = GR.decode_graph_meta

    def wrap(rep, *x, **k):
        out = orig(rep, *x, **k); seen["t"] = out[3]
        return out
    GR.decode_graph_meta = wrap
    try:
        raw, C, R, gb = ES.codec_tree(u, S["codec"], S["stats"], K, A["keep_band"], A["keep_far"], dev, DEGC, S["GEO"], True)
    finally:
        GR.decode_graph_meta = orig
    sdf = ndi.distance_transform_edt(~L, sampling=sp) - ndi.distance_transform_edt(L, sampling=sp)
    sup = support_mask(C, R, L.shape, sp)
    sb = ES.sign_points(sdf, sup, sp, C, R, 0.0, 2.0, a.band, 1)
    sf = ES.sign_points(sdf, sup, sp, C, R, 2.0, np.inf, a.far, 2)
    # sign_points 不返回点坐标：按同一规则重取候选得到坐标（同一随机数、同一顺序、同一覆盖筛选）
    def pts(lo, hi, cap, seed, idx_ref):
        vox = float(np.mean(sp)); aa = np.abs(sdf); cand = np.argwhere(sup & (aa >= lo * vox) & (aa < hi * vox))
        if len(cand) > cap:
            cand = cand[np.sort(np.random.default_rng(seed).choice(len(cand), cap, replace=False))]
        from tree_graph import query_patches
        idx, _, _, _ = query_patches(cand * sp, C, R, warn=False, workers=ES.QW); k = (idx >= 0).any(1)
        assert np.array_equal(idx[k], idx_ref)
        return (cand[k] * sp).astype(np.float32)
    Pb_s, Pf_s = pts(0.0, 2.0, a.band, 1, sb[0]), pts(2.0, np.inf, a.far, 2, sf[0])
    # 薄壳点：codec_tree 里 kb 筛过的 P[:keep_b]
    from tree_graph import query_patches
    P = d["P"][:A["keep_band"]].astype(np.float64); ib, _, _, _ = query_patches(P, C, R, warn=False, workers=ES.QW); kb = (ib >= 0).any(1)
    assert np.array_equal(ib[kb], raw["b"][0])
    an = ANAT_OF[u.split("__")[0]]
    inp = SC.enc_inputs(raw, C, R, sdf, sp, seen["t"], K)
    out = dict(inp, r=raw["r"], anatomy=an, geo_bytes=np.float32(gb),
               b_P=P[kb].astype(np.float32), b_idx=raw["b"][0].astype(np.int32), b_y=raw["b"][4].astype(np.float32),
               s_P=Pb_s, s_idx=sb[0].astype(np.int32), s_sgn=np.sign(sb[4]).astype(np.int8),
               f_P=Pf_s, f_idx=sf[0].astype(np.int32), f_sgn=np.sign(sf[4]).astype(np.int8),
               c_idx=raw["c"][0].astype(np.int32))
    tmp = a.out / f"{u}.npz.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **out)
    tmp.replace(a.out / f"{u}.npz")
    return dict(uid=u, n_anchor=int(len(C)), n_branch=int(raw["n_branch"]), n_junc=int(raw["n_junc"]), n_b=int(kb.sum()), n_s=int(len(Pb_s)), n_f=int(len(Pf_s)),
                mb=round((a.out / f"{u}.npz").stat().st_size / 2 ** 20, 2), sec=round(time.monotonic() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--split", default="Train", choices=["Train", "Val"])
    ap.add_argument("--band", type=int, default=100_000); ap.add_argument("--far", type=int, default=50_000)
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="每个数据集前几例（小批量）"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--nq", action="store_true", help="§82.42.49：不量化版几何（nq_geo：连续潜码直接解码）；缺省关，行为与原来相同")
    a = ap.parse_args()
    if a.nq:
        import nq_geo
        nq_geo.install(); print("[se_cache] 不量化几何（nq_geo）", flush=True)
    print(f"[se_cache] fastpath_enabled={torch.backends.mha.get_fastpath_enabled()} torch={torch.__version__}", flush=True)
    torch.set_num_threads(1); ES.QW = a.workers; a.out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(SHAPE, map_location="cpu", weights_only=False)
    codec, stats = load_codec(CODEC, torch.device("cpu"))
    from geo_bitstream import load_cfg, Prior64
    cfg = load_cfg(GEOCFG, codec)
    S = dict(A=ck["args"], K=float(ck["K"]), codec=codec, stats=stats, GEO=(cfg, Prior64(codec)))
    ids = uids(a.split)
    if a.limit:
        ids = [x for ds in sorted({d for d, _ in ids}) for x in [y for y in ids if y[0] == ds][:a.limit]]
    ids = [u for i, (_, u) in enumerate(ids) if i % a.shards == a.shard]
    log = a.out / f"cache_s{a.shard:02d}.jsonl"
    done = {json.loads(l)["uid"] for l in open(log) if "error" not in json.loads(l)} if log.exists() else set()
    with open(log, "a") as fh:
        for u in ids:
            if u in done and (a.out / f"{u}.npz").exists():
                continue
            try:
                row = one(u, S, a)
            except Exception as ex:
                row = dict(uid=u, error=repr(ex)[:300])
            fh.write(json.dumps(row) + "\n"); fh.flush()


if __name__ == "__main__":
    main()
