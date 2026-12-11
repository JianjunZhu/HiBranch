#!/usr/bin/env python3
"""§82.42.62 追加 1：R12 几何底座的训练缓存（由 xa_nr_cache.py 复制，只把几何换成 r12_common.raw_geometry；--nr-codec 不再需要）。以下为原说明：
§82.42.56 追加预登记 A：N18 去半径几何底座的训练缓存。se_cache.py 原样执行（不加 --nq），只把几何换成
nr_common.norad_geometry（N18 中心线编解码器不量化解码 + 每分支 s_b），读出参数（K、keep_band、keep_far）取 --nr-shape。
额外参数：--nr-codec <中心线编解码器检查点> --nr-shape <读出网络检查点>；其余同 se_cache.py。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/norad"))
import nr_common as NC  # noqa: E402  （须先于 common：ARBOR_BANK）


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
import nq_geo  # noqa: E402,F401  （不 install）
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
    print(f"[r12_cache] R12 几何（原曲线控制点 + s_b）；读出参数取 {NR_SHAPE}；库 {NC.BANK}", flush=True)
    se_cache.main()
