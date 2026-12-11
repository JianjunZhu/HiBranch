#!/usr/bin/env python3
"""§82.42.49 不量化版几何层：geo_bitstream.honest_geometry 原样执行（头部、拓扑、补边、位姿、体素网格照旧走真实码流并全字段核对），
只把「几何潜码取整后解码」换成「连续潜码 y（fp32）直接解码」：out = codec.decode(y, g = 0, …)。
数学上 decode(yq, g) = head(embed + from_pb(yq · exp(−g)))，不取整时 yq · exp(−g) = y，增益不再起作用——所以不量化版解码只需要 y 的 24 × 分支数个 fp32；
增益符号（每分支 1 个整数）在不量化版里是冗余的，参数个数仍按预登记口径把它计在几何层里（25 × 分支数），另报不计它的数。
用法：import nq_geo; nq_geo.install()（之后 encode_shape.codec_tree(..., geo=...) 得到的就是不量化几何）。info 里另记 mae_nq（系数级误差，管半径单位）与 _y（连续潜码）。
Transformer fast path 关（mixed_codec 的缺省，另在此显式关）。"""
import sys
from pathlib import Path

import numpy as np
import torch

torch.backends.mha.set_fastpath_enabled(False)
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
import geo_bitstream as GB  # noqa: E402

_honest, _cv = GB.honest_geometry, GB.codec_variants
INSTALLED = False
LAST_Y = {}                                              # uid → 连续潜码 y（fp32，(分支数, 24)）；调用方取走后自行清理


def nq_geometry(codec, stats, cfg, P64, r, dev):
    seen = {}

    def cv(*a, **k):
        out = _cv(*a, **k); seen["x"], seen["A"], seen["mk"], seen["w"], seen["y"] = out[0], out[1], out[2], out[3], out[4]
        return out
    GB.codec_variants = cv
    try:
        rr, info = _honest(codec, stats, cfg, P64, r, dev)
    finally:
        GB.codec_variants = _cv
    an = r["anatomy"]; y = (seen["y"] * seen["mk"][..., None]).float()
    with torch.no_grad():
        out = codec.decode(y, torch.zeros_like(y[..., :1]), seen["A"], seen["mk"], an)
    s = stats[an]; cd = 3 * (r["deg"] + 1); v = out[0].cpu().numpy().astype(np.float64) * s["sd"] + s["mu"]
    rr = dict(rr, curve=v[:, :cd], rprof=v[:, cd:])
    info = dict(info, mae_nq=float(((out - seen["x"]) * seen["w"]).abs()[seen["mk"]].mean()), nq=True)
    info["_y"] = y[0].cpu().numpy().astype(np.float32); LAST_Y[r["uid"]] = info["_y"]
    return rr, info


def install():
    global INSTALLED
    GB.honest_geometry = nq_geometry; INSTALLED = True
