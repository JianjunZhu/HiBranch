#!/usr/bin/env python3
"""修正表示（EXPERIMENT_LOG §82.42.195 / §82.42.197）下运行冻结的 E3 脚本：不改任何冻结文件，只在本进程内替换依赖表示的硬编码输入，再调用原入口。
方案 reports/repfix_e3e4_plan.md §1、§7。用法（nnunet_v4）：
  python rf_e3.py complete {bank|topo|geo} [e3_complete 原参数…]   GPU 命令须同时给 CUDA_VISIBLE_DEVICES=<物理卡> 与 --gpu <同一物理卡>（pin_gpu 按 --gpu 设 CVD）
  python rf_e3.py nn [e3_nn 原参数…]
  python rf_e3.py topo_fix fit
  python rf_e3.py crossref [原参数…] | eval [原参数…] | summary [原参数…] | cl_all {run|summary|diff} [原参数…]
  python rf_e3.py cl_merge --split val --pairs ...   新旧两版 + 对比方法并入同一次 summary / diff（见 cmd_cl_merge）
替换（全部在 import 之后、调用 main 之前完成；fork 出的 Pool 子进程继承）：
  ARBOR_BANK / common.BANK          data/e3_bank → data/e3_bank_fix（主 npz 链回原私有库，rep_os2s2 旁路 = 修正排序，rf_e3_side.py）
  各模块 OUT                        outputs/e3 → outputs/repfix/e3（cut/val 带原 plan.json 与原 O / H、新截桩）
  e3_complete.BANK_B4 / GEN_CKPT    原码库 / TA03 → outputs/repfix/gen/bank_R12s_B4/{Train,Val} / outputs/repfix/gen/train/TA03/best.pt
  g5_topo_subtree.CKPT、V2.CAPF     原拓扑先验 v3 / cap → outputs/repfix/gen/topo_prior_v3/best.pt / outputs/repfix/gen/cap.json
  e3_topo_fix.OUT / BANK_TR / load  → outputs/repfix/e3/topofix、修正 Train 码库（同规则重拟合）
  e3_nn.BANK_TR / SHARED            → 修正 Train 码库 / 修正视图 data/mixed_bank_v1_fix（模板位姿）
  oracle（true_subtrees）           原切断分支按两端点几何匹配到修正 Val 全树（同 e3_nn 截桩对应规则，只在有后代的分支里找），取其后代结构；匹配不上记 oracle_fail、按不补
  crossref 的 orig 一侧             修正 Val 全树（修正码库 + 修正视图旁路）
不变（真值侧 / 输入定义）：e3_cut.SHARED（原库：H / O / 原截桩曲线 / 真值缺失分支）、e3_eval / e3_vt.SHARED（真值掩膜 L）、refcache（真值骨架，链到原目录）、
  KNOBS（G10 旋钮）、表面网络 R12s_B4、拓扑变体 tf、K、种子规则。
"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEW = ROOT / "outputs/repfix/e3"
GENN = ROOT / "outputs/repfix/gen"
FIXB = Path(__file__).resolve().parents[2] / 'data' / 'e3_bank_fix'
FIXV = Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1_fix'
OLDE3 = ROOT / "outputs/e3"
BANKF = {"sel_ref": GENN / "bank_R12s_B4/Train", "val": GENN / "bank_R12s_B4/Val"}
TA03F = GENN / "train/TA03/best.pt"; TOPOF = GENN / "topo_prior_v3/best.pt"; CAPF = GENN / "cap.json"
if "E3_NEW" in os.environ:                                                    # 小批量：另一个命名空间（outputs/repfix/e3_smoke）
    NEW = Path(os.environ["E3_NEW"]); assert NEW.is_absolute() and "repfix" in str(NEW), NEW
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["ARBOR_BANK"] = str(FIXB)
for _p in ("experiments/repr", "experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts"):
    sys.path.insert(0, str(ROOT / _p))
import nr_common as _NC                                                       # noqa: E402（先于 common：按 ARBOR_BANK 设 build_bank.BANK）
import common as _CM                                                          # noqa: E402
assert Path(_CM.BANK) == FIXB and Path(_NC._BB.BANK) == FIXB, (_CM.BANK, _NC._BB.BANK)
assert "torch" not in sys.modules, "外壳不得先 import torch（否则 pin_gpu 失效）"

target = sys.argv.pop(1) if len(sys.argv) > 1 else ""
REPORT = {}


def _fix_env():
    os.environ["ARBOR_BANK"] = str(FIXB)                                      # 各模块顶部写死 e3_bank；运行时读环境变量的地方要改回修正私有库


def patch_cut():
    """e3_cut：只改 OUT（新命名空间）；SHARED、BANK_B4 保持原值（真值侧 / 输入定义）。"""
    import e3_cut as ECt
    ECt.OUT = NEW / "cut"; _fix_env(); REPORT["e3_cut.OUT"] = ECt.OUT; REPORT["e3_cut.SHARED(不变)"] = ECt.SHARED
    return ECt


def patch_complete():
    import e3_complete as EC
    import g5_topo_subtree as TS
    _fix_env()
    EC.OUT = NEW; EC.BANK_B4 = dict(BANKF); EC.GEN_CKPT = str(TA03F); TS.CKPT = TOPOF; TS.V2.CAPF = CAPF
    import e3_topo_fix as TF
    TF.OUT = NEW / "topofix"; TF.BANK_TR = BANKF["sel_ref"]
    TF.load = lambda: TF.TopoFix(NEW / "topofix" / "model.pkl")                # TopoFix 的缺省参数在定义时绑定原路径，必须换掉 load
    EC.true_subtrees = true_subtrees_fix
    global _ORIG_TOPO_JOB
    if _ORIG_TOPO_JOB is None:
        _ORIG_TOPO_JOB = EC.topo_job
    EC.topo_job = topo_job_wrap                                               # 模块级函数：Pool 按 __main__.topo_job_wrap 序列化
    REPORT.update({"e3_complete.OUT": EC.OUT, "e3_complete.BANK_B4": EC.BANK_B4, "e3_complete.GEN_CKPT": EC.GEN_CKPT, "g5_topo_subtree.CKPT": TS.CKPT,
                   "V2.CAPF": TS.V2.CAPF, "e3_topo_fix.OUT": TF.OUT, "e3_topo_fix.BANK_TR": TF.BANK_TR, "ARBOR_BANK": os.environ["ARBOR_BANK"]})
    return EC


_LAST = {}
_ORIG_TOPO_JOB = None


def topo_job_wrap(args):
    """原 topo_job + 把 oracle 几何匹配的计数（true_subtrees_fix 在同一进程里写进 _LAST）并入结果行。"""
    r = _ORIG_TOPO_JOB(args)
    if "error" not in r and "oracle" in r:
        r["oracle"].update(_LAST.get(args[1]["cid"], {}))
    return r


def fixview_rep(uid):
    """修正视图的完整树 os2s2 表征（rep_os2s2 → rep_os2s2fix）。"""
    import numpy as np
    from common import REP_KEYS
    d = np.load(FIXV / f"{uid}.npz"); r = {k: d[k] for k in REP_KEYS}; sp = FIXV / f"{uid}.rep_os2s2.npz"
    assert os.path.realpath(sp).endswith(".rep_os2s2fix.npz"), sp
    s = np.load(sp)
    for k in REP_KEYS:
        if k in s.files:
            r[k] = s[k]
    r["ds"] = str(d["ds"]); r["anatomy"] = str(d["anatomy"])
    return r


def true_subtrees_fix(split, c, z, pos_obs, stubs_ok_mask):
    """oracle 重定义（方案 §1.3 ②）：原切断分支 cut（原树码流编号）→ 修正全树中有后代的分支里 |远端点差| + |近端点差| 最小者
    （同 e3_nn 的截桩对应规则；两端各 ≤ 2·s_b(原切断分支) + 1 体素才算匹配；同一分支不重复用）；取其在修正全树中的后代结构，接到新截桩上。
    （小批量后改，读任何补全指标之前：第一版「远端点到切断分支中心线的最近距离」会匹配到切断分支的父分支——父分支远端 = 切断分支近端，
     脑动脉一例参照子树叶数约为原版 3 倍。）"""
    import numpy as np
    import e3_cut as ECt
    import g5_topo_subtree as TS
    u, an = c["uid"], c["an"]
    ob = np.load(BANKF[split] / f"{u}.npz"); nco = ob["nchild"].astype(np.int64); ordo = ob["order"].astype(np.int64)
    po = np.empty(len(ordo), np.int64); po[ordo] = np.arange(1, len(ordo) + 1)
    rf = fixview_rep(u); Df, parf, _ = ECt.r12_curve(rf, an)
    assert np.array_equal(ob["par"].astype(np.int64), parf), "修正码库与修正视图父指针不一致"
    ro, d0 = ECt.shared_rep(u); D0, _, sb0 = ECt.r12_curve(ro, an); sp = np.load(ECt.SHARED / f"{u}.npz")["spacing"].astype(np.float64)
    haskid = np.bincount(parf[parf >= 0], minlength=len(parf)) > 0
    used = []; subs = {}; nfail = 0; nmatch = 0
    for cut, st in zip(z["cuts"], z["stubs"]):
        if st < 0:
            continue
        B = D0[int(cut)]                                                      # [0] 远端、[3] 近端（r12ns 解码，病人系）
        dd = np.linalg.norm(Df[:, 0] - B[0], axis=1); dp = np.linalg.norm(Df[:, 3] - B[3], axis=1)
        score = dd + dp; score[~haskid] = np.inf
        if used:
            score[used] = np.inf
        j = int(np.argmin(score)); tol = 2.0 * float(sb0[int(cut)]) + float(np.mean(sp))
        if np.isfinite(score[j]) and dd[j] <= tol and dp[j] <= tol:
            used.append(j); loc, _ = TS.subtree_local(nco, int(po[j])); subs[int(pos_obs[st])] = loc; nmatch += 1
        else:
            nfail += 1
    _LAST[c["cid"]] = dict(oracle_match=nmatch, oracle_fail=nfail, oracle_def="geom_match_fixfull")
    return subs


def patch_nn():
    EC = patch_complete()
    import e3_nn as NN
    _fix_env(); NN.OUT = NEW; NN.BANK_TR = BANKF["sel_ref"]; NN.SHARED = FIXV
    REPORT.update({"e3_nn.OUT": NN.OUT, "e3_nn.BANK_TR": NN.BANK_TR, "e3_nn.SHARED": NN.SHARED})
    return NN


def patch_eval():
    EC = patch_complete()
    import e3_eval as EV
    ECt = patch_cut(); ECt.OUT = OLDE3 / "cut"                                 # e3_eval.true_removed 只用 e3_cut.shared_rep / r12_curve（原库，真值侧）
    _fix_env(); EV.OUT = NEW; REPORT.update({"e3_eval.OUT": EV.OUT, "e3_eval.SHARED(不变)": EV.SHARED})
    rc = NEW / "eval" / "refcache"
    assert rc.is_symlink() and os.path.realpath(rc) == str(OLDE3 / "eval" / "refcache"), "refcache 须链到原目录（真值骨架）"
    return EV


def patch_crossref():
    EC = patch_complete()
    import e3_crossref as XR
    import e3_cut as ECt
    ECt.BANK_B4 = dict(BANKF); ECt.shared_rep = lambda uid: (fixview_rep(uid), None)   # orig 一侧 = 修正全树
    src = Path(XR.__file__).read_text(encoding="utf-8"); old = 'ROOT / "outputs/e3/bank"'; assert src.count(old) == 2
    src = src.replace(old, f'Path("{NEW}") / "bank"').replace('ROOT / "outputs/e3/eval"', f'Path("{NEW}") / "eval"')
    oe = next(line for line in src.splitlines() if line.startswith('os.environ["ARBOR_BANK"] =')); assert src.count(oe) == 1; src = src.replace(oe, f'os.environ["ARBOR_BANK"] = "{FIXB}"')
    _fix_env(); REPORT.update({"e3_crossref.bank": NEW / "bank", "e3_cut.BANK_B4(crossref)": ECt.BANK_B4})
    return src, XR.__file__


def patch_cl_all():
    patch_eval()
    import e3_cl_all as CA
    _fix_env(); CA.OUT = NEW; CA.DST = NEW / "cl_all"; REPORT.update({"e3_cl_all.OUT": CA.OUT, "e3_cl_all.DST": CA.DST})
    return CA


def cmd_cl_merge(argv):
    """新版 rows（outputs/repfix/e3/cl_all/val/rows.jsonl）+ 原版本方法 rows（outputs/e3/cl_all/val，臂名加 _orig；none 只取新版）
    + 对比方法 rows（outputs/e3/cl_ext/{ifnet,ptr,ad}/val，只取对比方法臂）→ outputs/repfix/e3/cl_merge/val/rows.jsonl，用 e3_cl_all 原函数出表。"""
    import argparse, json
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); ap.add_argument("--pairs", required=True)
    a = ap.parse_args(argv); CA = patch_cl_all()
    new = [json.loads(l) for l in open(NEW / "cl_all" / a.split / "rows.jsonl") if l.strip()]
    old = [json.loads(l) for l in open(OLDE3 / "cl_all" / a.split / "rows.jsonl") if l.strip()]
    rows = [r for r in new if "error" not in r]
    rows += [dict(r, arm=r["arm"] + "_orig") for r in old if "error" not in r and r["arm"] != "none"]
    ext = []
    for tag, arms in (("ifnet", {"ifnet"}), ("ptr", {"pointr", "adapointr", "ptr_gt"}), ("ad", {"deepsdf", "dgci"})):
        f = OLDE3 / "cl_ext" / tag / a.split / "rows.jsonl"
        if f.exists():
            got = [json.loads(l) for l in open(f) if l.strip()]; got = [r for r in got if "error" not in r and r.get("arm") in arms]
            ext += got; REPORT[f"ext_{tag}"] = len(got)
    rows += ext
    o = NEW / "cl_merge" / a.split; o.mkdir(parents=True, exist_ok=True)
    with open(o / "rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ka = sorted({r["arm"] for r in rows} - {"none", "direct"}); kmax = {}
    for r in rows:
        kmax[r["arm"]] = max(kmax.get(r["arm"], 0), int(r.get("k", 0)) + 1)
    CA.ARMS[a.split] = [(x, kmax[x]) for x in ka]; CA.DST = NEW / "cl_merge"
    print("[cl_merge] 臂", CA.ARMS[a.split], REPORT, flush=True)
    CA.cmd_summary(argparse.Namespace(split=a.split)); CA.cmd_diff(argparse.Namespace(split=a.split, pairs=a.pairs))


def show():
    print("[rf_e3] " + target + " | " + " | ".join(f"{k}={v}" for k, v in REPORT.items()), flush=True)


def main():
    argv0 = list(sys.argv)                                                    # e3_complete 在 import 时会往 sys.argv 插 --gpu cpu；其余入口的 argparse 不认，调用前还原

    def _argv(f):
        sys.argv = [f] + argv0[1:]
    if target == "complete":
        EC = patch_complete(); show(); _argv(EC.__file__); EC.main()
    elif target == "nn":
        NN = patch_nn(); show(); _argv(NN.__file__); NN.main()
    elif target == "topo_fix":
        patch_complete(); import e3_topo_fix as TF
        assert argv0[1:] == ["fit"], "用法：rf_e3.py topo_fix fit"
        assert not (TF.OUT / "model.pkl").exists(), "topofix 已拟合（冻结后不重拟合）"
        show(); TF.cmd_fit()
    elif target == "crossref":
        src, f = patch_crossref(); show(); _argv(f)
        import types
        mod = types.ModuleType("e3_crossref_fix"); mod.__file__ = f; sys.modules["e3_crossref_fix"] = mod   # 注册成模块：Pool 按 e3_crossref_fix.job 序列化
        exec(compile(src, f, "exec"), mod.__dict__); mod.main()
    elif target == "eval":
        EV = patch_eval(); show(); _argv(EV.__file__); EV.main()
    elif target == "summary":
        import e3_summary as SM
        SM.OUT = NEW; REPORT["e3_summary.OUT"] = SM.OUT; show(); _argv(SM.__file__); SM.main()
    elif target == "cl_all":
        CA = patch_cl_all(); show(); _argv(CA.__file__); CA.main()
    elif target == "cl_merge":
        cmd_cl_merge(argv0[1:])
    else:
        raise SystemExit("complete | nn | topo_fix | crossref | eval | summary | cl_all | cl_merge")


if __name__ == "__main__":
    main()
