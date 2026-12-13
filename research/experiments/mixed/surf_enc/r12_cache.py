#!/usr/bin/env python3
"""§82.42.62 Addendum 1: R12 geometry base training cache (copied from xa_nr_cache.py, only replace geometry with r12_common.raw_geometry; --nr-codec is no longer needed). Below is the original description:
§82.42.56 Additional pre-registration A: N18 radius geometry base training cache. se_cache.py executed verbatim (without --nq), only geometry replaced
nr_common.norad_geometry (N18 centerline codec no-quantize decode + per_branch s_b), read parameters (K, keep_band, keep_far) from --nr-shape.
Extra parameters: --nr-codec <centerline codec checkpoint> --nr-shape <readout network checkpoint>; rest same as se_cache.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/norad"))
import nr_common as NC  # noqa: E402  (must precede common:ARBOR_BANK)


def _pop(flag):
    i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]
    return v


if __name__ == "__main__" and any(flag in sys.argv for flag in ("-h", "--help")):
    import argparse
    parser = argparse.ArgumentParser(description="Build training caches for the branch surface encoder.")
    parser.add_argument("--nr-shape", required=True, help="Pretrained readout checkpoint.")
    parser.add_argument("--out", required=True, help="Directory for one NPZ per record.")
    parser.add_argument("--split", choices=["Train", "Val"], default="Train")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.print_help()
    raise SystemExit(0)

NR_SHAPE = Path(_pop("--nr-shape"))
import r12_common as R12  # noqa: E402
import nq_geo  # # noqa: E402,F401   (not install)
import geo_bitstream as GB  # noqa: E402
NEW = {}


def norad_geometry(codec, stats, cfg, P64, r, dev):
    rr, info, g = R12.raw_geometry(codec, stats, cfg, P64, r, dev)
    return rr, info


GB.honest_geometry = norad_geometry
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/surf_enc"))
import se_cache  # noqa: E402

se_cache.SHAPE = NR_SHAPE
if __name__ == "__main__":
    print(f"[r12_cache] R12 geometry (original curve control points + s_b); read parameter take {NR_SHAPE}; bank {NC.BANK}", flush=True)
    se_cache.main()
