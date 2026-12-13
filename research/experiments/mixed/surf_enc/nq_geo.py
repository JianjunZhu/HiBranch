#!/usr/bin/env python3
"""§82.42.49 Unquantized geometry layer: geo_bitstream.honest_geometry executes literally (head, topology, edge filling, pose, voxel grid follow real bitstream with full field validation),
Replace "decode geometry latent code after rounding" with "directly decode continuous latent code y (fp32)": out = codec.decode(y, g = 0, ...).
mathematically, decode(yq, g) = head(embed + from_pb(yq · exp(−g))), without quantization, yq · exp(−g) = y, gain no longer takes effect — thus, the non-quantized decode requires only y's 24 × branch count in fp32;
Gain symbol (one integer per branch) is redundant in the non-quantified version; parameter count is still counted in the geometry layer according to the pre-registered protocol (25 × branch number), and the number excluding it is separately reported.
Usage: import nq_geo; nq_geo.install() (after encode_shape.codec_tree(..., geo=...) yields unquantized geometry). Note mae_nq (coefficient-level error, in radius units) and _y (continuous latent code) in info.
Transformer fast path disabled (mixed_codec default, explicitly disabled here)."""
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
LAST_Y = {}                                              # uid → continuous latent code y (fp32, (branch_count, 24)); caller retains and cleans up afterward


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
