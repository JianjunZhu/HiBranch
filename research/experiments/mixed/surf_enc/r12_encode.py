#!/usr/bin/env python3
"""§82.42.62 Addendum 1: Evaluation end of R12 geometry base (copied from mix_nr_encode.py, replace geometry with r12_common.raw_geometry, change protocol count to R12 protocol):
  n_total = head 18 + topology + 12 × branch_count + branch_count (s_b) + surface_layer; geo/<uid>.npz stores 12-dimensional curve and s_b to sbneck_R12geo_rep).Below is the original description:
§82.42.62: Evaluate the radial geometry base end of N18, additive arm (sb_model.BNeck, arm name in sb_model.ARMS) and cross-attention arm (xa_model.XNeck, arm name in xa_model.ARMS) are processed in the same pass.
Copied from xa_nr_encode.py, only modified network class selection: assign by arm name (arm names in two tables do not overlap, asserted). Below is the original comment:
§82.42.56 Additional pre-registration A: N18 evaluation end of the radius geometry base. sb_encode.py's (b)(c) process unchanged (network class replaced with xa_model.XNeck),
Only replace "geometry" with nr_common.norad_geometry (N18 centerline codec without decoding + per-branch s_b; same as nr_encode.py), and change the parameter count to N18 protocol:
  n_total = 18 (head) + topology + 18 × branch_count(geometry layer, gain ignored) + branch_count(s_b) + surface bottleneck.
Per-case representation: sb_encode stores b (latent code set μ) in rep/<uid>.npz; also saves geo/<uid>.npz (N18 geometry latent code y, s_b).
Additional parameters: --nr-codec <checkpoint>; rest same as sb_encode.py (must --sb-skip-R --sb-skip-S)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/norad"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/surf_enc"))
import nr_common as NC  # noqa: E402  (must precede common:ARBOR_BANK)
import r12_common as R12  # noqa: E402

if __name__ == "__main__" and any(flag in sys.argv for flag in ("-h", "--help")):
    import argparse
    parser = argparse.ArgumentParser(description="Encode anatomical masks with the paper surface models and refine each case's branch codes.", epilog="The full reconstruction command with geometry, readout and sampling arguments is in docs/surface_workflow.md.")
    parser.add_argument("--sb-ckpts", required=True, help="Directory containing one checkpoint subdirectory per arm.")
    parser.add_argument("--sb-arms", required=True, help="Comma-separated arms such as R12s_B4,R12s_B16.")
    parser.add_argument("--arm-root", required=True, help="Output directory for encoded masks and representations.")
    parser.add_argument("--sb-skip-R", action="store_true", required=True, help="Skip the legacy free-code diagnostic.")
    parser.add_argument("--sb-skip-S", action="store_true", required=True, help="Skip the centerline-only reference.")
    parser.add_argument("--shape", required=True, help="Pretrained readout checkpoint.")
    parser.add_argument("--codec", required=True, help="Geometry codec checkpoint.")
    parser.add_argument("--geo-cfg", required=True, help="Training-derived geometry configuration.")
    parser.add_argument("--split", choices=["Train", "Val", "Test"], default="Val")
    parser.add_argument("--out", required=True, help="Destination for per-case JSONL results.")
    parser.print_help()
    raise SystemExit(0)

NR_CODEC = None
assert "--sb-skip-R" in sys.argv and "--sb-skip-S" in sys.argv
import sb_model  # noqa: E402
import sb_encode  # noqa: E402 (import when nq_geo.install(); below replaced with N18 geometry)
import nq_geo  # noqa: E402
import geo_bitstream as GB  # noqa: E402

NEW, GEO = {}, {}


def norad_geometry(codec, stats, cfg, P64, r, dev):
    rr, info, g = R12.raw_geometry(codec, stats, cfg, P64, r, dev)
    nq_geo.LAST_Y[r["uid"]] = g["y"]; GEO[r["uid"]] = g                     # sb_encode.codec_tree take geometry latent code from LAST_Y
    return rr, info


GB.honest_geometry = norad_geometry
_eval = sb_encode.ES.evaluate_item


def evaluate_item(it, *a, **k):
    u = it["u"]; g = GEO.pop(u); out = _eval(it, *a, **k); nb = out["n_branch"]
    ng = g.get("n_geo", g["P"] * nb)                                        # §82.42.63: The number of geometry layers of R12n-s is given by r12n_common; R12 when = 12 × branch count
    for row in out["rows"].values():
        row["n_total"] = row["n_total"] - 25 * nb + ng + nb; row["n_geo"] = ng; row["n_sb"] = nb
    out.update(n_geo=ng, n_geo_latent=ng, n_sb=nb, geo_dim=g["P"], s_b_med=float(np.median(g["sb"])), cl_new=g["cl_new"], r12n=g.get("variant"))
    d = sb_encode.ARM_ROOT / ("sbneck_R12geo_rep" + (f"_{g['variant']}" if g.get("variant") else "")); d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{u}.npz", geo_y=g["y"], s_b=g["sb"])
    return out


sb_encode.ES.evaluate_item = evaluate_item

# Row prefix (environment variable R12_ROW_PREFIX): When re-generating the old arm trained on N18 base onto R12 geometry, the mask directory must not conflict with the original sbneck_N18_*_nq
import os  # noqa: E402
PFX = os.environ.get("R12_ROW_PREFIX", "")
if PFX:
    _sm, _sr = sb_encode.save_mask, sb_encode.save_rep
    sb_encode.save_mask = lambda row, u, P: _sm(PFX + row, u, P)
    sb_encode.save_rep = lambda row, u, **k: _sr(PFX + row, u, **k)

if __name__ == "__main__":
    import torch
    print(f"[r12_encode] fastpath_enabled={torch.backends.mha.get_fastpath_enabled()} N18={NR_CODEC} arm ={sb_encode.ARMS} prefix_name={PFX!r} bank ={NC.BANK}", flush=True)
    sb_encode.ES.main()
