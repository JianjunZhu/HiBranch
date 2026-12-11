#!/usr/bin/env python3
"""§82.42.62 追加 1：R12 几何底座的评估端（由 mix_nr_encode.py 复制，只把几何换成 r12_common.raw_geometry，参数个数改 R12 口径：
  n_total = 头部 18 + 拓扑 + 12 × 分支数 + 分支数（s_b）+ 表面层；geo/<uid>.npz 存 12 维曲线与 s_b 到 sbneck_R12geo_rep）。以下为原说明：
§82.42.62：N18 去半径几何底座的评估端，加性臂（sb_model.BNeck，臂名在 sb_model.ARMS）与交叉注意力臂（xa_model.XNeck，臂名在 xa_model.ARMS）同一遍出。
由 xa_nr_encode.py 复制，只改网络类的选择：按臂名分派（两表臂名不重叠，断言）。以下为原说明：
§82.42.56 追加预登记 A：N18 去半径几何底座的评估端。sb_encode.py 的 (b)(c) 流程原样（网络类换成 xa_model.XNeck），
只把几何换成 nr_common.norad_geometry（N18 中心线编解码器不量化解码 + 每分支 s_b；同 nr_encode.py），并把参数个数改成 N18 口径：
  n_total = 头部 18 + 拓扑 + 18 × 分支数（几何层，增益不计）+ 分支数（s_b）+ 表面瓶颈。
逐例表示：sb_encode 存 rep/<uid>.npz 的 b（潜码集合 μ）；另存 geo/<uid>.npz（N18 几何潜码 y、s_b）。
额外参数：--nr-codec <检查点>；其余同 sb_encode.py（须 --sb-skip-R --sb-skip-S）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/norad"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/surf_enc"))
import nr_common as NC  # noqa: E402  （须先于 common：ARBOR_BANK）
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
import sb_encode  # noqa: E402  （import 时 nq_geo.install()；下面再换成 N18 几何）
import nq_geo  # noqa: E402
import geo_bitstream as GB  # noqa: E402

NEW, GEO = {}, {}


def norad_geometry(codec, stats, cfg, P64, r, dev):
    rr, info, g = R12.raw_geometry(codec, stats, cfg, P64, r, dev)
    nq_geo.LAST_Y[r["uid"]] = g["y"]; GEO[r["uid"]] = g                     # sb_encode.codec_tree 从 LAST_Y 取几何潜码
    return rr, info


GB.honest_geometry = norad_geometry
_eval = sb_encode.ES.evaluate_item


def evaluate_item(it, *a, **k):
    u = it["u"]; g = GEO.pop(u); out = _eval(it, *a, **k); nb = out["n_branch"]
    ng = g.get("n_geo", g["P"] * nb)                                        # §82.42.63：R12n-s 的几何层个数由 r12n_common 给出；R12 时 = 12 × 分支数
    for row in out["rows"].values():
        row["n_total"] = row["n_total"] - 25 * nb + ng + nb; row["n_geo"] = ng; row["n_sb"] = nb
    out.update(n_geo=ng, n_geo_latent=ng, n_sb=nb, geo_dim=g["P"], s_b_med=float(np.median(g["sb"])), cl_new=g["cl_new"], r12n=g.get("variant"))
    d = sb_encode.ARM_ROOT / ("sbneck_R12geo_rep" + (f"_{g['variant']}" if g.get("variant") else "")); d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{u}.npz", geo_y=g["y"], s_b=g["sb"])
    return out


sb_encode.ES.evaluate_item = evaluate_item

# 行名前缀（环境变量 R12_ROW_PREFIX）：用 N18 底座训练的旧臂在 R12 几何上重出时，掩膜目录不得与原 sbneck_N18_*_nq 重名
import os  # noqa: E402
PFX = os.environ.get("R12_ROW_PREFIX", "")
if PFX:
    _sm, _sr = sb_encode.save_mask, sb_encode.save_rep
    sb_encode.save_mask = lambda row, u, P: _sm(PFX + row, u, P)
    sb_encode.save_rep = lambda row, u, **k: _sr(PFX + row, u, **k)

if __name__ == "__main__":
    import torch
    print(f"[r12_encode] fastpath_enabled={torch.backends.mha.get_fastpath_enabled()} N18={NR_CODEC} 臂={sb_encode.ARMS} 行名前缀={PFX!r} 库={NC.BANK}", flush=True)
    sb_encode.ES.main()
