#!/usr/bin/env python3
"""掩膜 → 网格文件（两个官方预处理共同的输入）。

输出（OFF_WORK/mesh/）：
  obj/<数据集>/<uid>/model.obj   DeepSDF 官方 preprocess_data.py 的数据源布局（<source>/<class>/<instance>/*.obj）
  off/<uid>.off                  OccNet 官方 scripts/sample_mesh.py 的输入（in_folder/*.off）
  meta.jsonl                     每例顶点 / 面数、是否闭合、耗时、文件字节
用法：off_mesh.py --uids-file LIST --workers N
"""
import argparse, json, time
from multiprocessing import Pool

import numpy as np

from off_common import WORK, read_uids, load_mask, mask_to_mesh

MESH = WORK / "mesh"


def one(uid):
    ds = uid.split("__")[0]
    obj = MESH / "obj" / ds / uid / "model.obj"; off = MESH / "off" / f"{uid}.off"
    if obj.is_file() and off.is_file():
        return None
    t0 = time.monotonic()
    m, sp = load_mask(uid)
    v, f = mask_to_mesh(m, sp)
    obj.parent.mkdir(parents=True, exist_ok=True); off.parent.mkdir(parents=True, exist_ok=True)
    tmp = obj.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        np.savetxt(fh, v, fmt="v %.6f %.6f %.6f"); np.savetxt(fh, f + 1, fmt="f %d %d %d")
    tmp.replace(obj)
    tmp = off.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        fh.write(f"OFF\n{len(v)} {len(f)} 0\n"); np.savetxt(fh, v, fmt="%.6f %.6f %.6f"); np.savetxt(fh, f, fmt="3 %d %d %d")
    tmp.replace(off)
    import trimesh
    wt = bool(trimesh.Trimesh(v, f, process=False).is_watertight)
    return dict(uid=uid, n_fg=int(m.sum()), n_vox=int(m.size), n_verts=len(v), n_faces=len(f), watertight=wt,
                obj_bytes=obj.stat().st_size, off_bytes=off.stat().st_size, sec=round(time.monotonic() - t0, 2))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--uids-file", required=True); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); ids = read_uids(a.uids_file); MESH.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool, open(MESH / "meta.jsonl", "a") as fh:
        for r in pool.imap_unordered(one, ids):
            if r:
                fh.write(json.dumps(r) + "\n"); fh.flush()
    print("done", len(ids))


if __name__ == "__main__":
    main()
