#!/usr/bin/env python3
"""§82.42.87 冠脉读数口径 (b)（协调者 10-26）：把同一 sel_ref 例槽 j 生成的 k 棵单棵树样本拼回一例，得到与 sel_ref 冠脉同数（96）的整例样本，
再走冻结 measure + 不配对 P1a（参照 B0）+ 特征 KS（与其余解剖同口径）。只读 Train 产物。

拼回规则（数据适配，写明）：
  - 对齐：vg_gen.py 已把例槽 j 的第 k 棵树放到同一个供体例（按 j 抽）的第 k 大连通树的掩膜分量包围盒处，所有树共用该供体的体素坐标系与间距；
    这里不再移动，只在供体体素坐标系里取各树掩膜的并集（逻辑或）。重叠处直接并（体素级 OR，不做任何去重 / 平滑）。
  - 缺失：例槽中任一棵树解码失败 / 无掩膜 / skip_recon → 整例按缺失计（mask_vox 0，§82.42.88 第 5 条）；另记「至少一棵有掩膜」的例数供参考。
  - 存盘网格 = 并集前景包围盒外扩 8 体素；grid_lo 为供体体素坐标系下标。记录：n_anchor = 各树节点数之和；finite = 各树均有限；
    tube_ext_mm = 各树胶囊包围盒（tube_lo_mm / tube_hi_mm）之并的边长；mask_ext_mm = 并集掩膜包围盒。
  - 样本名 tau_coronary_t1_<j:04d>（j = sel_ref 冠脉例序，0..95），同本方法 Train 读数口径。
用法：vg_combine.py <单棵树目录 s100_coronary_trees> <输出目录 s100_coronary>
"""
import json, sys
from pathlib import Path

import numpy as np

MARGIN = 8


def rd(p):
    z = np.load(p, allow_pickle=False); shp = tuple(int(x) for x in z["shape"])
    return np.unpackbits(z["bits"])[: int(np.prod(shp))].reshape(shp).astype(bool), np.asarray(z["grid_lo"], np.int64), np.asarray(z["spacing"], float), str(z["donor"])


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2]); pre = sys.argv[3] if len(sys.argv) > 3 else "tau"   # 10-28 §82.42.127：可选第 3 参 val（样本名前缀）
    (dst / "u_sample" / "masks").mkdir(parents=True, exist_ok=True)
    R = {}
    for f in sorted(src.glob("samples_s*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[r["sid"]] = r
    by_j = {}
    for r in R.values():
        by_j.setdefault(int(r["slot"]["j"]), []).append(r)
    out = []; n_partial = 0
    for j in sorted(by_j):
        T = sorted(by_j[j], key=lambda r: r["slot"]["k"])
        sid = f"{pre}_coronary_t1_{j:04d}"
        donor = T[0]["donor"]; assert all(t["donor"] == donor for t in T)
        has = [((t.get("mask_vox") or {}).get("u_sample", 0) > 0) and (src / "u_sample" / "masks" / f"{t['sid']}.npz").exists() for t in T]
        rec = dict(sid=sid, an="coronary", uid=None, donor=donor, s=T[0]["s"], j=j, trees=[t["sid"] for t in T], n_trees=len(T), n_trees_with_mask=int(sum(has)),
                   generator="vesselgpt_official", combined_from_single_trees=True, n_anchor=int(sum(t.get("n_anchor", 0) for t in T)),
                   finite=bool(all(t.get("finite", False) for t in T)))
        if not all(has):
            n_partial += int(any(has))
            rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=None, mask_ext_mm_by={"u_sample": None}, tube_ext_mm=None,
                       missing_reason="例槽中有树解码失败 / 无掩膜 / skip_recon")
            out.append(rec); continue
        parts = [rd(src / "u_sample" / "masks" / f"{t['sid']}.npz") for t in T]
        sp = parts[0][2]; assert all(np.allclose(p[2], sp) for p in parts)
        lo = np.min([p[1] for p in parts], 0); hi = np.max([p[1] + np.array(p[0].shape) for p in parts], 0)
        U = np.zeros(tuple(int(x) for x in hi - lo), bool)
        for P, g, _, _ in parts:
            o = g - lo; U[o[0]:o[0] + P.shape[0], o[1]:o[1] + P.shape[1], o[2]:o[2] + P.shape[2]] |= P
        nz = np.argwhere(U); a0 = np.maximum(nz.min(0) - MARGIN, 0); a1 = np.minimum(nz.max(0) + 1 + MARGIN, U.shape)
        Q = U[a0[0]:a1[0], a0[1]:a1[1], a0[2]:a1[2]]; glo = (lo + a0).tolist(); ext = ((nz.max(0) - nz.min(0) + 1) * sp).tolist()
        tlo = np.min([t["tube_lo_mm"] for t in T], 0); thi = np.max([t["tube_hi_mm"] for t in T], 0)
        p = dst / "u_sample" / "masks" / f"{sid}.npz"; tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, bits=np.packbits(Q.ravel()), shape=np.array(Q.shape), spacing=sp, donor=donor, grid_lo=np.asarray(glo, np.int64)); tmp.replace(p)
        ov = int(sum(P.sum() for P, _, _, _ in parts) - U.sum())
        rec.update(spacing=sp.tolist(), grid_lo=glo, grid_shape=list(Q.shape), mask_vox={"u_sample": int(U.sum())}, mask_ext_mm=ext, mask_ext_mm_by={"u_sample": ext},
                   tube_ext_mm=(thi - tlo).tolist(), overlap_vox=ov)
        out.append(rec)
    tmp = dst / "samples_s00.jsonl.tmp"
    with open(tmp, "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    tmp.replace(dst / "samples_s00.jsonl")
    ok = sum((r["mask_vox"] or {}).get("u_sample", 0) > 0 for r in out)
    print(f"拼回 {len(out)} 例；有掩膜 {ok}；部分树有掩膜（按缺失计）{n_partial}；重叠体素中位 "
          f"{np.median([r['overlap_vox'] for r in out if 'overlap_vox' in r]) if ok else 'NA'}", flush=True)


if __name__ == "__main__":
    main()
