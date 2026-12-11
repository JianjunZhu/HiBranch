#!/usr/bin/env python3
"""表征 os2（EXPERIMENT_LOG §81.13）：短分支按过采样规则拟合，写旁路文件 `<uid>.rep_os2.npz`，主库不动。

从主库已存的锚点 C、R、E_all 重新编码（不重做 EDT / 骨架）：同一分解（U1 入口根、切段），
同一解剖阶，只把 `curve_basis.fit` 的有效阶压到 max(1, n // 2 - 1)（每个系数至少 2 个不同的点），再精确升阶。
断言分解与 v1 逐项相同（分支数、父指针、arity、锚点数、接缝、额外边、根坐标系），只有 curve / rprof 可以变；
不相同就写 FAILED_os2_<uid>.txt，不静默写入。另存逐例的系数条件数统计，新旧并列，供 §81.13 汇报。
"""
import argparse, os, sys, time, traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/mixed"))
from common import BANK, uids                                  # noqa: E402
from build_bank import ANATOMY, DEG, KAPPA                     # noqa: E402

OVERSAMPLE = 2


def wild_stats(curve, deg, n):
    cp = np.asarray(curve, np.float64).reshape(n, deg + 1, 3)
    ends = cp[:, [0, -1]]
    chord = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    t = np.linspace(0, 1, deg + 1)[None, :, None]
    dev = np.linalg.norm(cp - (ends[:, :1] * (1 - t) + ends[:, 1:] * t), axis=2).max(1)
    return dict(frac_wild2=float((dev > 2 * np.maximum(chord, 1e-6)).mean()), max_abs=float(np.abs(cp).max()),
                p99_dev_mm=float(np.percentile(dev, 99)))


def one(uid):
    from graph_rep import encode_anchor_graph
    d = np.load(BANK / f"{uid}.npz")
    an = str(d["anatomy"]); C = d["C"].astype(np.float64); R = d["R"].astype(np.float64)
    rep, _ = encode_anchor_graph(C, R / 2.0, d["E_all"].astype(np.int64), deg=DEG[an], rdeg=1, basis="bern",
                                 split_len_r=KAPPA.get(an), oversample=OVERSAMPLE)
    n = int(d["n_branch"])
    assert rep["n_branch"] == n, "n_branch"
    for k in ("parent_idx", "arity", "n_anchor", "extra"):
        assert np.array_equal(np.asarray(rep[k]), np.asarray(d[k])), k
    flat = [np.asarray(g, np.int64).reshape(-1, 2) for g in rep["junc"]]
    jf = np.concatenate(flat) if flat else np.zeros((0, 2), np.int64)
    assert np.array_equal(jf, d["junc_flat"]), "junc"
    assert np.allclose(rep["root_pos"], d["root_pos"]) and np.allclose(rep["root_frame"], d["root_frame"]), "root"
    deg = int(d["deg"])
    old, new = wild_stats(d["curve"], deg, n), wild_stats(rep["curve"], deg, n)
    return dict(curve=rep["curve"].astype(np.float32), rprof=rep["rprof"].astype(np.float32),
                fit_oversample=np.int64(OVERSAMPLE),
                rprof_changed=np.float64(np.abs(rep["rprof"] - d["rprof"]).max()),
                **{f"old_{k}": np.float64(v) for k, v in old.items()}, **{f"new_{k}": np.float64(v) for k, v in new.items()})


GROUP_OF = {"coronary": "coronary", "aorta": "aorta", "mesenteric": "mesenteric", "airway": "airway"}   # §81.14 / §81.15 重选的解剖
VERSIONS = {"os2s": dict(base="os2", changed={"coronary", "aorta", "mesenteric"}),     # §81.14
            "os2s2": dict(base="os2s", changed={"airway"})}                             # §81.15：os2s + 气道 (3, 20)


def one_os2s(uid, choice, version="os2s"):
    """os2s（§81.14）/ os2s2（§81.15）：choice 里的解剖按 (d, kappa) 重新分解 + os2 拟合，旁路带全部表征字段；
    本版本未改动的解剖断言与基准版本（os2s 对 os2，os2s2 对 os2s）的旁路逐项一致。"""
    from graph_rep import encode_anchor_graph, extra_edge_bits
    d = np.load(BANK / f"{uid}.npz")
    an = str(d["anatomy"]); C = d["C"].astype(np.float64); R = d["R"].astype(np.float64)
    ch = choice.get(GROUP_OF.get(an, ""), None)
    deg, kap = (ch["d"], ch["kappa"]) if ch is not None else (DEG[an], KAPPA.get(an))
    rep, _ = encode_anchor_graph(C, R / 2.0, d["E_all"].astype(np.int64), deg=deg, rdeg=1, basis="bern",
                                 split_len_r=kap, oversample=OVERSAMPLE)
    flat = [np.asarray(g, np.int64).reshape(-1, 2) for g in rep["junc"]]
    offs = np.cumsum([0] + [len(f) for f in flat]).astype(np.int64)
    out = dict(curve=rep["curve"].astype(np.float32), rprof=rep["rprof"].astype(np.float32),
               arity=rep["arity"], parent_idx=rep["parent_idx"], n_anchor=rep["n_anchor"],
               n_branch=np.int64(rep["n_branch"]), deg=np.int64(rep["deg"]), rdeg=np.int64(rep["rdeg"]), basis=rep["basis"],
               root_pos=rep["root_pos"], root_frame=rep["root_frame"],
               junc_flat=(np.concatenate(flat) if flat else np.zeros((0, 2), np.int64)), junc_off=offs,
               extra=rep["extra"], extra_bits=np.float64(extra_edge_bits(rep["n_branch"], len(rep["extra"]))),
               n_components=np.int64(rep["n_components"]), n_cuts=np.int64(rep["n_cuts"]),
               fit_oversample=np.int64(OVERSAMPLE), kappa=np.float64(np.nan if kap is None else kap),
               **{f"new_{k}": np.float64(v) for k, v in wild_stats(rep["curve"], deg, int(rep["n_branch"])).items()})
    v = VERSIONS[version]
    if GROUP_OF.get(an) not in v["changed"]:              # 本版本未改动的解剖：必须与基准版本逐项相同
        b = np.load(BANK / f"{uid}.rep_{v['base']}.npz")
        assert np.array_equal(out["curve"], b["curve"]) and np.array_equal(out["rprof"], b["rprof"]), f"{version} != {v['base']}"
        ref = b if "parent_idx" in b.files else d        # os2 旁路只有 curve / rprof，拓扑字段看主库
        for k in ("parent_idx", "arity", "n_anchor", "extra", "junc_flat"):
            assert np.array_equal(np.asarray(out[k]), np.asarray(ref[k])), k
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--version", default="os2", choices=["os2", "os2s", "os2s2"])
    ap.add_argument("--choice", type=Path, nargs="+",
                    default=[(Path(__file__).resolve().parents[2] / "configs/surface_split.json")],
                    help="一个或多个 choice.json，合并（os2s2 = §81.14 的 choice + §81.15 气道的 choice）")
    a = ap.parse_args()
    import json
    choice = {}
    if a.version != "os2":
        for f in a.choice:
            choice.update(json.loads(f.read_text()))
    ids = [u for s in ("Train", "Val", "Test") for _, u in uids(s)]
    ids = [u for i, u in enumerate(ids) if i % a.shards == a.shard]
    for u in ids:
        dst = BANK / f"{u}.rep_{a.version}.npz"
        if dst.is_file():
            continue
        t0 = time.monotonic()
        try:
            if a.version in ("os2s", "os2s2"):
                out = one_os2s(u, choice, a.version)
                tmp = BANK / f"{u}.rep_{a.version}.{os.getpid()}.tmp.npz"
                np.savez_compressed(tmp, **out); tmp.replace(dst)
                print(f"{u} d={int(out['deg'])} 段 {int(out['n_branch'])} 切点 {int(out['n_cuts'])} "
                      f"失控 {float(out['new_frac_wild2']):.3f} {time.monotonic()-t0:.1f}s", flush=True)
                continue
            out = one(u)
            tmp = BANK / f"{u}.rep_os2.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **out); tmp.replace(dst)
            print(f"{u} 失控 {float(out['old_frac_wild2']):.3f}->{float(out['new_frac_wild2']):.3f} "
                  f"最大系数 {float(out['old_max_abs']):.0f}->{float(out['new_max_abs']):.0f} {time.monotonic()-t0:.1f}s", flush=True)
        except Exception:
            (BANK / f"FAILED_{a.version}_{u}.txt").write_text(traceback.format_exc())
            print(f"{u} FAILED", flush=True)


if __name__ == "__main__":
    main()
