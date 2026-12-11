#!/usr/bin/env python3
"""G11 第二段（开发，只读 Train）：解剖合理性截断（规则拒绝）——在同一样本位的多条整链候选里取第一个通过全部合理性规则的候选。
p_G11(x) ∝ p_G9-1a(x) · 1[x ∈ A]，A = 由 Train 真实（排除 sel_ref）分位数定义的合理集（g11_audit.RULES，单侧 q / 1 − q）。
不是按判别器或 P1a 挑选：候选按固定顺序检查，取第一个通过者；全部不通过时取「超阈量之和」最小者（各规则超阈量按参照真实的 IQR 归一）。

候选 = 同一配置（G9-1a）、不同种子流的同号样本位（同一数据集分层；拓扑 / 位姿 / 几何 / 供体全按该流种子抽）。
  --streams 名=代码 pkl 名[+代码 pkl 名…]:掩膜目录（顺序即检查顺序；代码 pkl 由 g11_audit.py code [--fix …] 产出）
产出：--out 目录（符号链接拼合：u_sample/masks、meas/gen/u_sample、samples_s00.jsonl，与 g9_compose 同格式，可直接进 g10_unpaired / g7_feats），
      select.json（每个样本位选中的流、各候选的违规规则）。
解释器：任意（numpy / scipy）；只读 Train。"""
import argparse, json, os, pickle, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import g11_audit as A  # noqa: E402


def load_code(names, an):
    out = {}
    for n in names.split("+"):
        for m in A.load_set("code", n, an):
            out[m["sid"]] = m
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--q", type=float, default=0.01); ap.add_argument("--anat", default="airway,pulmonary,coronary,liver")
    ap.add_argument("--base-dir", type=Path, default=None, help="非 --anat 解剖取自该目录（第 1 条流的掩膜目录缺省）")
    ap.add_argument("--rules", default="", help="只用这些规则键（逗号分隔；缺省全部）")
    a = ap.parse_args(); A.Q_LO, A.Q_HI = a.q, 1 - a.q
    streams = []
    for s in a.streams:
        nm, rest = s.split("=", 1); codes, mdir = rest.split(":", 1); streams.append((nm, codes, ROOT / mdir))
    sel = {}; report = {}
    for an in a.anat.split(","):
        R = [m for m in A.load_set("code", "realtrain", an) if m["sid"] not in {x["sid"] for x in A.load_set("code", "realsel", an)}]
        refv = A._refvecs(R)
        bl = np.concatenate([m["br_L"][(m["br_s"] > A.LS_S) & m["br_int"]] for m in R]); br_thr = float(np.quantile(bl, A.Q_HI))
        A._derive(R, an, refv, br_thr)
        rules = [r for r in A.RULES[an] if not a.rules or r[1] in a.rules.split(",")]
        thr, iqr = {}, {}
        for zh, k, side in rules:
            v = np.array([m.get(k, np.nan) for m in R], float); v = v[np.isfinite(v)]
            if k in ("root_rel", "root_L"):
                v = v[v > 0]
            thr[k] = 0.0 if k == "bridge" else float(np.quantile(v, A.Q_LO if side == "lo" else A.Q_HI))
            iqr[k] = 1.0 if k == "bridge" else float(max(np.subtract(*np.percentile(v, [75, 25])), 1e-6))
        cand = [(nm, A._derive(list(load_code(codes, an).values()), an, refv, br_thr), mdir) for nm, codes, mdir in streams]
        byslot = [{m["sid"]: m for m in c} for _, c, _ in cand]
        sids = sorted(byslot[0]); n_first = 0; rep_an = dict(thr=thr, n=len(sids), chosen={}, fail_all=0)
        for sid in sids:
            info = []
            for j, (nm, _, mdir) in enumerate(cand):
                m = byslot[j].get(sid)
                if m is None or not (mdir / "u_sample/masks" / f"{sid}.npz").exists():
                    info.append((nm, None, np.inf)); continue
                viol, exc = [], 0.0
                for zh, k, side in rules:
                    x = m.get(k, np.nan)
                    if not np.isfinite(x):
                        continue
                    d = (thr[k] - x) if side == "lo" else (x - thr[k])
                    if d > 0:
                        viol.append(k); exc += d / iqr[k]
                info.append((nm, viol, exc))
            ok = [j for j, (_, v, _) in enumerate(info) if v is not None and not v]
            if ok:
                j = ok[0]
            else:
                j = int(np.argmin([e for _, _, e in info])); rep_an["fail_all"] += 1
            sel[sid] = (cand[j][0], cand[j][2]); rep_an["chosen"][sid] = dict(stream=cand[j][0], cands=[(nm, v) for nm, v, _ in info])
            n_first += j == 0
        rep_an["frac_first"] = n_first / max(len(sids), 1)
        rep_an["by_stream"] = {nm: sum(1 for v in rep_an["chosen"].values() if v["stream"] == nm) for nm, _, _ in cand}
        report[an] = rep_an
        print(an, "首选比例 %.3f" % rep_an["frac_first"], rep_an["by_stream"], "全不过", rep_an["fail_all"], flush=True)
    # 拼合目录
    base = a.base_dir or streams[0][2]
    o = a.out; (o / "u_sample/masks").mkdir(parents=True, exist_ok=True); (o / "meas/gen/u_sample").mkdir(parents=True, exist_ok=True)
    recs = {}
    for d in {base, *[s[2] for s in streams]}:
        for f in sorted(d.glob("samples_s*.jsonl")):
            for l in open(f):
                if l.strip():
                    r = json.loads(l); recs.setdefault(str(d), {})[r["sid"]] = r
    rows = {}
    for sid, r in recs[str(base)].items():
        src = sel[sid][1] if sid in sel else base; rr = recs[str(src)][sid]
        rr = dict(rr, g11_stream=sel[sid][0] if sid in sel else "base"); rows[sid] = rr
        for sub in ("u_sample/masks", "meas/gen/u_sample"):
            f = (src / sub / f"{sid}.npz").resolve(); t = o / sub / f"{sid}.npz"
            if f.exists() and not t.exists():
                os.symlink(f, t)
    with open(o / "samples_s00.jsonl", "w") as fh:
        for sid in sorted(rows):
            fh.write(json.dumps(rows[sid], ensure_ascii=False) + "\n")
    json.dump(dict(args=vars(a), report=report), open(o / "select.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(o, len(rows), "行")


if __name__ == "__main__":
    main()
