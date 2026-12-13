#!/usr/bin/env python3
"""E3（修正表示）与 E3-gap 的 Test 闸门外壳（EXPERIMENT_LOG §82.42.201 第 2 项、§82.42.202；用户 11-07「1-6都立马开始做」第 1 项 = 读 Test）。
新文件；不改任何冻结文件（被调用的冻结脚本 sha256 不变，Test 冻结记录逐个核对）。只做三件事：
  (1) 闸门：configs/experiments/freeze_e3_repfix_test.json（任务 e3）或 freeze_e3gap_test.json（任务 gap）必须存在，且其中列出的全部文件 sha256 逐个一致，
      否则拒绝运行；
  (2) 把冻结脚本里写死的「只允许 sel_ref / val」放开一个 test：argparse 中含 val 的 --split choices 追加 test；e3_cut.uids_of / e3_ad_common.SPLITS
      / e3_cl_all.ARMS 增加 test（臂表同 val）；
  (3) 补上 test 所需的、与 Val 同规则的常量 / 输入路径（Val 原值一律不动）：
      · e3_cut.BANK_B4["test"]   = outputs/e3/cut/test_parsb（只含 par、sb：与 g4_bank.build_one 同式由原库 os2s2 表征算出；Val 704 例逐位复现见 parsb 子命令）
      · gap_cut.BANKF["test"]    = outputs/repfix/e3gap/cut/test_parf（par、sb：修正视图 os2s2 父指针与 s_b，同式；Val 逐位复现同上）
      · rf_e3.BANKF["test"]      = outputs/repfix/gen/bank_R12s_B4/Test（修正全树码库，g4_bank.build_one 原函数；oracle 与穿插比参照用）
      · e3_complete.BASE["test"] = 70,000,000；gap_complete.BASE["test"] = 80,000,000（种子规则 BASE[split] + 1,000,000·档号 + 10,000·k + 例序号 不变，
        只给 Test 一个与 sel_ref / val 及另一任务都不重叠的起点；写在任何 Test 运行之前）
      其余（切断 / 断口随机数 default_rng([SEED, 档号, 例序号])、对比方法 crc32(cid) 种子、DGCI 次序种子 20261030）本来就不依赖 split。
用法（nnunet_v4 或 pointr 解释器）：
  python rf_test.py <e3|gap> gate                              只核对冻结记录
  python rf_test.py <e3|gap> parsb [--workers N]               生成 test_parsb / test_parf（并先在 Val 上逐位复现 B4 码库的 par / sb）
  python rf_test.py <e3|gap> mod <脚本.py> [原参数…]            以模块方式 import 冻结脚本（Pool 序列化按模块名），打补丁后调用其 main()
  python rf_test.py e3 rf_e3 <target> [原参数…]                 同上，对 experiments/repfix/rf_e3.py（target = complete|nn|crossref|eval|summary|cl_all）
  python rf_test.py e3 cl_ext --arms a,b --tag T [--workers N]  对比方法缺失区中心线 rows（= e3_cl_ext.py 第 1 步，原命名空间 outputs/e3）
  python rf_test.py e3 cl_merge --pairs ...                      修正版 rows + 对比方法 rows → outputs/repfix/e3/cl_merge/test（= rf_e3.cmd_cl_merge，Test 无原表示版）
  python rf_test.py e3 bankf [--workers N]                       修正全树 Test 码库（g4_bank.build_one；表面码占位 0，见 cmd_bankf）
"""
import argparse, hashlib, importlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE = {"e3": ROOT / "configs/experiments/freeze_e3_repfix_test.json"}
E3_TEST_BASE = 70_000_000
GAP_TEST_BASE = 80_000_000
PARSB_ORIG = ROOT / "outputs/e3/cut/test_parsb"
PARF_TEST = ROOT / "outputs/repfix/e3gap/cut/test_parf"
BANKF_TEST = ROOT / "outputs/repfix/gen/bank_R12s_B4/Test"
U0_CODES = ROOT / "outputs/repfix/gen/bank_R12s_B4/Test_u0codes"   # 表面码占位（全 0）：oracle′ 只用 par / nchild / order，穿插比只用 z / s_b
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate(task):
    f = FREEZE[task]
    assert f.exists(), f"缺 Test 冻结记录 {f}（拒绝读 Test）"
    fz = json.loads(f.read_text())
    bad = [p for p, h in fz["sha256"].items() if sha(p if p.startswith("/") else ROOT / p) != h]
    assert not bad, f"Test 冻结 sha256 不一致：{bad}"
    print(f"[rf_test] 闸门通过：{f.name} sha256 {sha(f)[:16]}…，{len(fz['sha256'])} 个文件逐个一致", flush=True)
    return fz


def patch_argparse():
    _orig = argparse.ArgumentParser.add_argument

    def _add(self, *a, **k):
        if "--split" in a and k.get("choices") is not None and "val" in list(k["choices"]) and "test" not in list(k["choices"]):
            k["choices"] = list(k["choices"]) + ["test"]
        return _orig(self, *a, **k)
    argparse.ArgumentParser.add_argument = _add


def test_uids():
    import g0_common as G
    import g1_common as C1
    sp = G.by_anat("Test", allow_test=True)
    return [(an, u) for an in C1.AN_ORDER for u in sp[an]]


def _paths():
    for p in ("experiments/repr", "experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/data_prep",
              "experiments/repfix"):
        if str(ROOT / p) not in sys.path:
            sys.path.append(str(ROOT / p))


def post_patch(name, m):
    """按模块名补 test 的路径 / 常量（Val 原值不动）。"""
    if name == "e3_cut" or hasattr(m, "EC") and getattr(m.EC, "__name__", "") == "e3_cut":
        ec = m if name == "e3_cut" else m.EC
        _orig_uids = ec.uids_of
        if not getattr(_orig_uids, "_rf_test", False):
            def uids_of(split, _o=_orig_uids):
                return test_uids() if split == "test" else _o(split)
            uids_of._rf_test = True; ec.uids_of = uids_of
        ec.BANK_B4["test"] = PARSB_ORIG
    if name == "e3_complete":
        m.BASE["test"] = E3_TEST_BASE
    for mod in ("e3_ad_common",):
        if mod in sys.modules and "test" not in sys.modules[mod].SPLITS:
            sys.modules[mod].SPLITS = tuple(sys.modules[mod].SPLITS) + ("test",)
    if "e3_cl_all" in sys.modules:
        sys.modules["e3_cl_all"].ARMS.setdefault("test", list(sys.modules["e3_cl_all"].ARMS["val"]))
    if "e3_complete" in sys.modules:
        sys.modules["e3_complete"].BASE.setdefault("test", E3_TEST_BASE)


def run_mod(task, script, args):
    p = Path(script); p = p if p.is_absolute() else ROOT / p
    sys.path.insert(0, str(p.parent)); _paths()
    sys.argv = [str(p)] + list(args)
    if task == "e3" and p.stem.startswith("e3_ad_"):
        import e3_ad_common  # noqa: F401（先 import 以便放开 SPLITS）
        post_patch("e3_ad_common", e3_ad_common)
    m = importlib.import_module(p.stem)
    sys.argv = [str(p)] + list(args)                                           # e3_complete 等在 import 时会改 sys.argv：调用 main 前还原
    for n in list(sys.modules):
        if n in ("e3_cut", "e3_complete", "e3_ad_common", "e3_cl_all"):
            post_patch(n, sys.modules[n])
    post_patch(p.stem, m)
    print(f"[rf_test] {task} mod {p.name} {' '.join(args)}", flush=True)
    m.main()


def run_rf_e3(target, args):
    _paths()
    sys.argv = [str(ROOT / "experiments/repfix/rf_e3.py"), target] + list(args)
    import rf_e3 as RF
    RF.BANKF["test"] = BANKF_TEST
    _pc, _pcl = RF.patch_complete, RF.patch_cl_all

    def patch_complete():
        EC = _pc(); EC.BASE["test"] = E3_TEST_BASE; return EC

    def patch_cl_all():
        CA = _pcl(); CA.ARMS.setdefault("test", list(CA.ARMS["val"])); return CA
    RF.patch_complete = patch_complete; RF.patch_cl_all = patch_cl_all
    import e3_cut
    post_patch("e3_cut", e3_cut)
    print(f"[rf_test] e3 rf_e3 {target} {' '.join(args)}", flush=True)
    RF.main()


def cmd_native(workers):
    """Compute original-order cut metadata only. Never substitute corrected B4 codes."""
    _paths()
    import numpy as np
    import g0_common as G
    import e3_cut as EC
    from multiprocessing import Pool
    with Pool(workers) as pool:
        for split, target in (("Train", "sel_ref"), ("Val", "val")):
            uids = [u for us in G.by_anat(split).values() for u in us]
            dst = EC.BANK_B4[target]
            if dst.resolve() == (BANKF_TEST.parent / split).resolve():
                raise ValueError(f"Native and corrected banks must be separate: {dst}")
            dst.mkdir(parents=True, exist_ok=True)
            results = pool.imap(_parsb_one, (("e3", u) for u in uids), chunksize=4)
            for uid, (par, sb) in zip(uids, results):
                path = dst / f"{uid}.npz"
                if path.exists():
                    with np.load(path) as bank:
                        if not (np.array_equal(bank["par"], par) and np.array_equal(bank["sb"], sb)):
                            raise ValueError(f"Native order mismatch in {path}")
                    continue
                tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez(tmp, par=par.astype(np.int32), sb=sb)
                tmp.replace(path)
            print(f"{split}: verified {len(uids)} original-order records in {dst}")


def cmd_parsb(task, workers):
    """Test 输入构造用的父指针 / s_b（只读表征，不编码）。先在 Val 704 例上逐位复现码库，再写 Test。"""
    _paths(); os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank')
    import numpy as np
    from multiprocessing import Pool
    import g0_common as G
    import g1_common as C1
    val = [u for an in C1.AN_ORDER for u in G.by_anat("Val")[an]]
    tst = [u for _, u in test_uids()]
    ref = ROOT / "outputs/gen4/bank_R12s_B4/Val"; dst = PARSB_ORIG
    with Pool(workers) as p:
        res = p.map(_parsb_one, [(task, u) for u in val], chunksize=4)
    bad = []
    for u, (par, sb) in zip(val, res):
        b = np.load(ref / f"{u}.npz")
        if not np.array_equal(b["par"].astype(np.int64), par) or not np.array_equal(b["sb"], sb):
            bad.append(u)
    print(f"[parsb {task}] Val 复现：{len(val) - len(bad)}/{len(val)} 例与 {ref.relative_to(ROOT)} 的 par、sb 逐位相同", flush=True)
    assert not bad, bad[:5]
    dst.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as p:
        res = p.map(_parsb_one, [(task, u) for u in tst], chunksize=4)
    for u, (par, sb) in zip(tst, res):
        np.savez(dst / f"{u}.npz", par=par.astype(np.int32), sb=sb)
    print(f"[parsb {task}] Test {len(tst)} 例 → {dst}", flush=True)


def _parsb_one(args):
    task, u = args
    import numpy as np
    import nr_common as NC
    import e3_cut as EC
    rep, _ = EC.shared_rep(u)
    n = int(rep["n_branch"]); par = np.asarray(rep["parent_idx"])[:n].astype(np.int64)
    sb = NC.s_b_of(rep).astype(np.float32)
    return par, sb


def cmd_bankf(workers):
    """修正全树 Test 码库：g4_bank.build_one 原函数（表征 = 修正视图；表面码占位 0——oracle′ 只用 par / nchild / order，穿插比只用 z / s_b）。"""
    _paths(); os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1_fix')
    from multiprocessing import Pool
    import g4_bank as GB
    assert Path(GB.NC._BB.BANK) == Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1_fix', GB.NC._BB.BANK
    import numpy as np, tempfile
    import g0_common as G
    vu = [u for v in G.by_anat("Val").values() for u in v][::35]                 # 先在 Val 上复现已有修正码库（同函数、同表面码根）
    with tempfile.TemporaryDirectory() as td:
        with Pool(workers) as p:
            rv = p.map(GB.build_one, [(u, "R12s_B4", str(ROOT / "outputs/repfix/gen/val_arms_B4"), td, False, None) for u in vu])
        assert not [r for r in rv if "error" in r], rv
        bad = []
        for u in vu:
            a_, b_ = np.load(Path(td) / f"{u}.npz"), np.load(ROOT / "outputs/repfix/gen/bank_R12s_B4/Val" / f"{u}.npz")
            bad += [(u, k) for k in b_.files if not np.array_equal(a_[k], b_[k])]
        print(f"[bankf] Val 复现 {len(vu)} 例：不一致字段 {bad[:5]}", flush=True)
        assert not bad
    tst = [u for _, u in test_uids()]; BANKF_TEST.mkdir(parents=True, exist_ok=True)
    cdir = U0_CODES / "sbneck_R12s_B4_c_nq" / "rep"; cdir.mkdir(parents=True, exist_ok=True)
    import common as CM
    for u in tst:                                                              # 表面码占位 u = 0（k = 4）：不进入 oracle′ 匹配与穿插比的任何计算
        if not (cdir / f"{u}.npz").exists():
            np.savez(cdir / f"{u}.npz", b=np.zeros((int(CM.load_rep(u, "os2s2")["n_branch"]), 4), np.float32))
    (BANKF_TEST / "README.json").write_text(json.dumps(dict(
        note="修正全树 Test 码库（rf_test.py bankf）：par / z / s_b / order / nchild 等 = g4_bank.build_one 原函数（修正视图表征）；表面码 u 与 tok 末 4 列为占位 0"
             "（修正视图上的重建链 Test 出码在 11-07 不可用）。只供 rf_e3 的 oracle′ 几何匹配（par / nchild / order）与穿插比参照（z / s_b）使用，二者都不读 u。"), ensure_ascii=False, indent=1))
    todo = [u for u in tst if not (BANKF_TEST / f"{u}.npz").exists()]
    with Pool(workers) as p:
        res = p.map(GB.build_one, [(u, "R12s_B4", str(U0_CODES), str(BANKF_TEST), False, None) for u in todo], chunksize=2)
    err = [r for r in res if "error" in r]
    print(f"[bankf] Test {len(tst)} 例，本次 {len(todo)}，错误 {len(err)} {err[:3]}", flush=True)
    assert not err
    (BANKF_TEST / ".DONE").write_text(f"{len(tst)}\n")


def cmd_cl_ext(arms, tag, workers):
    """对比方法的缺失区中心线 rows：= e3_cl_ext.py 第 1 步（e3_cl_all.cmd_run 原函数，原命名空间 outputs/e3，臂表只换成对比方法）。"""
    _paths(); patch_argparse()
    import e3_cl_all as CA
    new = [(x, 1) for x in arms.split(",")]
    CA.ARMS["test"] = new; CA.DST = CA.OUT / "cl_ext" / tag / "new"
    CA.cmd_run(argparse.Namespace(split="test", only="", workers=workers))
    print(f"[cl_ext] {tag} → {CA.DST / 'test' / 'rows.jsonl'}", flush=True)


def cmd_cl_merge(pairs):
    """= rf_e3.cmd_cl_merge，Test 版：修正版 rows（none / direct / nn / ours_tf / oracle）+ 对比方法 rows（outputs/e3/cl_ext/<tag>/new/test，只取对比方法臂）。
    Test 上没有原表示版（_orig 臂），其余同 Val。"""
    _paths()
    sys.argv = [str(ROOT / "experiments/repfix/rf_e3.py"), "cl_all"]
    import rf_e3 as RF
    CA = RF.patch_cl_all(); CA.ARMS.setdefault("test", list(CA.ARMS["val"]))
    new = [json.loads(l) for l in open(RF.NEW / "cl_all" / "test" / "rows.jsonl") if l.strip()]
    rows = [r for r in new if "error" not in r]; rep = {}
    for tag, arms in (("ifnet", {"ifnet"}), ("ptr", {"pointr", "adapointr", "ptr_gt"}), ("ad", {"deepsdf", "dgci"})):
        f = RF.OLDE3 / "cl_ext" / tag / "new" / "test" / "rows.jsonl"
        got = [json.loads(l) for l in open(f) if l.strip()] if f.exists() else []
        got = [r for r in got if "error" not in r and r.get("arm") in arms]; rows += got; rep[tag] = len(got)
    o = RF.NEW / "cl_merge" / "test"; o.mkdir(parents=True, exist_ok=True)
    with open(o / "rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ka = sorted({r["arm"] for r in rows} - {"none", "direct"}); kmax = {}
    for r in rows:
        kmax[r["arm"]] = max(kmax.get(r["arm"], 0), int(r.get("k", 0)) + 1)
    CA.ARMS["test"] = [(x, kmax[x]) for x in ka]; CA.DST = RF.NEW / "cl_merge"
    print("[cl_merge test] 臂", CA.ARMS["test"], rep, flush=True)
    CA.cmd_summary(argparse.Namespace(split="test")); CA.cmd_diff(argparse.Namespace(split="test", pairs=pairs))


def main():
    task = sys.argv[1]; cmd = sys.argv[2]; rest = sys.argv[3:]
    assert task == "e3", "This release supports subtree completion (e3)."
    if cmd == "native":
        ap = argparse.ArgumentParser(description=cmd_native.__doc__)
        ap.add_argument("--workers", type=int, default=4)
        return cmd_native(ap.parse_args(rest).workers)
    gate(task)
    if cmd == "gate":
        return
    patch_argparse()
    if cmd == "parsb":
        ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=32); a = ap.parse_args(rest); cmd_parsb(task, a.workers)
    elif cmd == "mod":
        run_mod(task, rest[0], rest[1:])
    elif cmd == "rf_e3":
        assert task == "e3"; run_rf_e3(rest[0], rest[1:])
    elif cmd == "bankf":
        ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=32); a = ap.parse_args(rest); cmd_bankf(a.workers)
    elif cmd == "cl_ext":
        ap = argparse.ArgumentParser(); ap.add_argument("--arms", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--workers", type=int, default=32)
        a = ap.parse_args(rest); cmd_cl_ext(a.arms, a.tag, a.workers)
    elif cmd == "table":
        from completion_table import build_table
        ap = argparse.ArgumentParser(description=build_table.__doc__)
        ap.add_argument("--matched", type=int, default=210)
        build_table(ROOT, ap.parse_args(rest).matched)
    elif cmd == "cl_merge":
        ap = argparse.ArgumentParser(); ap.add_argument("--pairs", required=True); a = ap.parse_args(rest); cmd_cl_merge(a.pairs)
    else:
        raise SystemExit("native | gate | parsb | mod | rf_e3 | bankf | cl_ext | cl_merge | table")


if __name__ == "__main__":
    main()
