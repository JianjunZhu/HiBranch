#!/usr/bin/env python3
"""§82.42.78 C：Val 整链的拓扑符号（冻结 v3 独立版，τ = 1）。新文件；冻结的 g5_topo_prior_v3.py 不改，只调用它的函数。

为什么需要：g5_topo_prior_v3.py sample 的作业表写死为 g0_common.strata(an, 'sel_ref')；Val 的分层 strata(an, 'val') 与之不同
（气道 / 脑 / 肺 / 肝的数据集例数不同），而 g5_sample chain 在 Val 阶段按 strata(an, 'val') 核对每个符号文件的数据集。
本脚本与冻结 CLI 的 cmd_sample(variant = standalone) 逐行同法（同一 load_ckpt3 / sample_all3 / build_events3 / tree_bits3、同一 L ~ p(L | 数据集)、
同一随机流 default_rng([基种子, 解剖序号, i, 尝试号])、同一文件格式与文件名 tau_<解剖>_tp_<i>.npz），只把作业表换成 Val 的分层，
基种子 = 20261023 + 1000·s（s = 200 → 20461023，与 g5_sample.check_topo_dir 的核对一致）。
只读 Val 的分层计数（每个 (解剖, 数据集) 的例数），不读 Val 病例本身。要求 outputs/gen5/FREEZE_G5_FINAL.json 已存在。
用法（解释器 nnunet_v4，CPU）：python experiments/repr/g5_topo_val.py --s 200 --out outputs/gen5/g5final/C/topo/s200
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g5_topo_prior_v3 as V3                                                        # noqa: E402（导入时按 --gpu 决定设备；缺省 CPU）
import torch                                                                         # noqa: E402

V2, V1, C1 = V3.V2, V3.V1, V3.C1
ROOT = Path(__file__).resolve().parents[2]
TOPO_BASE = 20261023


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--s", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=str(V3.OUT3 / "best.pt")); ap.add_argument("--max-tries", type=int, default=200); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--stage", choices=["val", "test"], default="val")
    a = ap.parse_args()
    import g0_common as G
    if not (ROOT / "outputs/gen5/FREEZE_G5_FINAL.json").exists():
        raise SystemExit("FREEZE_G5_FINAL.json 不存在：Val 的拓扑符号要在全部冻结之后抽")
    assert a.s in (range(200, 207) if a.stage == "val" else range(300, 307)), "种子与阶段不匹配"
    seed = TOPO_BASE + 1000 * a.s
    t_start = time.time(); dev = torch.device("cpu"); torch.set_num_threads(a.threads)
    model, ck = V3.load_ckpt3(a.ckpt, dev); ds_names = ck["ds_names"]; lpL, lwid = ck["lpL"], ck["lwid"]
    caps = {an: v["cap"] for an, v in json.loads(V2.CAPF.read_text())["by_anat"].items()}
    sym = Path(a.out) / "symbols"; sym.mkdir(parents=True, exist_ok=True); jobs = []
    for ai, an in enumerate(C1.AN_ORDER):
        dl = [d for d, c in G.strata(an, a.stage) for _ in range(c)]
        for i, ds in enumerate(dl[:a.limit] if a.limit else dl):
            jobs.append(dict(an=an, ai=ai, i=i, ds=ds, di=ds_names.index(ds), L=None))
    print(f"作业 {len(jobs)}（standalone，{a.stage} 分层），基种子 {seed}", flush=True)
    t0 = time.time(); res, ntype = V3.sample_all3(model, jobs, seed, caps, lpL, lwid, a.max_tries); t_samp = time.time() - t0
    ok = [(jb, r) for jb, r in zip(jobs, res) if "error" not in r]; failed = [dict(an=jb["an"], i=jb["i"], n_reject=r["n_reject"]) for jb, r in zip(jobs, res) if "error" in r]
    trees = []
    for jb, r in ok:
        nc = r["nchild"]; assert int(nc.sum()) == r["N"] and len(nc) == r["N"] + 1 and nc[0] >= 1 and r["N"] <= caps[jb["an"]]
        assert np.array_equal(r["gpar"][1:], np.repeat(np.arange(r["N"] + 1), nc)) and V2.n_leaves(nc) == r["L"]
        C1.gen_to_stream(nc); trees.append(dict(nchild=nc, ai=jb["ai"], ds=jb["ds"]))
    ev = V3.build_events3(trees, model.kmax, ds_names); bt = V3.tree_bits3(model, ev, len(trees), dev); bs = np.array([-r["logp"] / V3.LN2 for _, r in ok])
    dmax = float(np.max(np.abs(bt - bs))) if len(ok) else 0.0; assert dmax < 1e-6, f"采样累计与教师强制的对数概率不一致：{dmax}"
    for (jb, r), b in zip(ok, bt):
        f = sym / f"tau_{jb['an']}_tp_{jb['i']:04d}.npz"; tmp = Path(str(f)[:-4] + ".tmp.npz")
        np.savez_compressed(tmp, nchild=r["nchild"].astype(np.int16), gpar=r["gpar"].astype(np.int32), N=np.array(r["N"]), L=np.array(r["L"]),
                            logp_topo=np.array(-b), bits_topo=np.array(b), logp_unit=np.array("bit"), bits_L=np.array(r["bits_L"]), n_reject=np.array(r["n_reject"]),
                            an=np.array(jb["an"]), ds=np.array(jb["ds"]), seed=np.array([seed, jb["ai"], jb["i"], r["n_reject"]]), variant=np.array("standalone"),
                            L_src=np.array("p(L | 数据集)"))
        os.replace(tmp, f)
    for x in failed:
        f = sym / f"tau_{x['an']}_tp_{x['i']:04d}.npz"; tmp = Path(str(f)[:-4] + ".tmp.npz")
        np.savez(tmp, error=np.array("连续 %d 次超过分支数上限" % a.max_tries), n_reject=np.array(x["n_reject"])); os.replace(tmp, f)
    by = {}
    for an in C1.AN_ORDER:
        rs = [(jb, r) for jb, r in zip(jobs, res) if jb["an"] == an]
        if rs:
            g = [(jb, r) for jb, r in rs if "error" not in r]; rej = sum(r["n_reject"] for _, r in rs)
            by[an] = dict(n=len(rs), n_failed=len(rs) - len(g), n_reject_total=int(rej), reject_rate=float(rej / (rej + len(g))) if g else None,
                          L_median=float(np.median([r["L"] for _, r in g])) if g else None, N_median=float(np.median([r["N"] for _, r in g])) if g else None)
    meta = dict(section="EXPERIMENT_LOG §82.42.78 C（Val 整链拓扑；冻结 v3 独立版函数原样调用，作业表 = Val 分层）", variant="standalone", ckpt=str(a.ckpt),
                ckpt_sha256=V1.sha256(a.ckpt), ckpt_epoch=int(ck["epoch"]), seed=seed, tau=1.0, L_source="p(L | 数据集)（同 v2）",
                ds_rule=f"g0_common.strata(an, '{a.stage}') 展开", cap=str(V2.CAPF), max_tries=a.max_tries, n_jobs=len(jobs), n_failed=len(failed), failed=failed, by_anat=by,
                split_type_draws=dict(A=int(ntype[0]), B=int(ntype[1])), max_abs_bits_diff_sample_vs_teacher=dmax, sec_sample=round(t_samp, 2),
                sec_total=round(time.time() - t_start, 2), cmd=" ".join(sys.argv), v3_sha256=V1.sha256(V3.__file__), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (Path(a.out) / "sampler.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in meta.items() if k != "failed"}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
