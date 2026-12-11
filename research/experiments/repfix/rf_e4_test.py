#!/usr/bin/env python3
"""修正表示 E4 的冻结 Test 一次（EXPERIMENT_LOG §82.42.201 第 2 项；用户 11-07 授权）：Test 闸门外壳。由 experiments/repfix/rf_e4.py 改写，
冻结文件一律不改；方法、γ*、旋钮、臂、种子规则、读数口径全部沿用 configs/experiments/freeze_e4_repfix.json（Val 冻结），只把参照 / 条件集合换成 Test。
用法：ARBOR_BANK=data/mixed_bank_v1_fix python rf_e4_test.py <子命令> [参数…]
要求 configs/experiments/freeze_e4_repfix_test.json 已存在，且本文件 sha256 与其中记录一致（每个进程启动时核对）。

Test 闸门（进程内补丁，不改源码）：
  g0_common.by_anat("Test") 显式放行（allow_test=True）；g0_common.strata(an, "test") 由此可用（Test 各数据集计数）。
  g5_sample.stage_of：s ∈ 300..315 → "test"（种子 seed_of("test", 300, i, m) = SEED_BASE["test"] + …，与 §89 修正链 Test s300 同规则）。
  argparse：冻结脚本里 --stage 的 choices 含 "val" 时追加 "test"（只影响 sid 前缀 test_<解剖>_t1_<i> 与上面的种子 / 分层分支）。
与 rf_e4.py 相同的替换：码库 outputs/gen4/bank_R12s_B4 → outputs/repfix/gen/bank_R12s_B4；e4_attr.OUT / STATS、e4_read.RD / stats / real_attrs、
  e4_vt_rej.OUT / RD → outputs/repfix/e4（σ 仍为 Train 池，attr_stats.json / vt/mattr_stats.json 不变）。
子命令：
  e4_chain <原参数>         冻结 e4_chain.main()；断言 --stage test、--s 300、--topo-dir outputs/repfix/gen/test/topo/s300、TA03′ / 位姿′、输出在 outputs/repfix/e4/test 下。
  e4_read <原参数>          冻结 e4_read.main()（control / compose；--real-set test 读 attrs_real_test.json）。
  attr_real                 码层真实属性（Test，4 主解剖）→ outputs/repfix/e4/attrs_real_test.json。
                            --source rep：由修正视图的 os2s2 旁路按 g4_bank.build_one 同一算式现算 z、s_b（float32，同码库 tok 前 13 维；属性只用这 13 维），
                                          Test 码库（需表面码）尚未汇编时用；--source bank：读 outputs/repfix/gen/bank_R12s_B4/Test（e4_attr._real_one 原样）。
                            --check：两种来源逐例逐属性完全相等的核对（不写目标）。
  attr_targets              码层目标：同 e4_attr cmd_targets 的 val 分支（pair_slots 按数据集分层配对），集合换 Test → targets_test.json / targets_test_src.json。
  mreal                     掩膜层真实属性（冻结 CMP 测量，e4_vt_rej.mask_attrs）→ vt/mattrs_real_test.json；目标 vt/mtargets_test.json（配对 = targets_test_src.json）。
  vt_control <同 e4_vt_rej control 参数>   e4_vt_rej.cmd_control 的 Test 版（只把 mode / 样本位集合换成 test；control_table / reject / arm_attrs 原函数）。
  vt_copy <同 e4_vt_rej copy 参数>         e4_vt_rej.cmd_copy 原样。
  cross --dirs 名=目录 …    码层穿插（e4_read.crossing 原函数）；Test 真实参照取 attr_real 同源 token（--source rep|bank）→ read/cross_real_test.json、cross_<名>.json。
  bank                      Test 码库汇编：g4_bank.build_one 原函数（关 G1 符号库核对，同 g4_bank_nog1），表面码取重建 Test 链的 R12s_B4 (c) 码
                            （outputs/repfix/recon_full/Test/arms），几何旁存逐位核对、n_geo 与运行记录核对 → outputs/repfix/gen/bank_R12s_B4/Test。
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; NEW = ROOT / "outputs/repfix/e4"; GEN = ROOT / "outputs/repfix/gen"
FZ = ROOT / "configs/experiments/freeze_e4_repfix_test.json"
sys.path.insert(0, str(ROOT / "experiments/repr"))
assert os.environ.get("ARBOR_BANK", "").rstrip("/").endswith("_fix"), "ARBOR_BANK 须指向修正视图"
assert FZ.exists(), "Test 闸门：冻结记录 freeze_e4_repfix_test.json 不存在，不得读 Test"
_me = "experiments/repfix/rf_e4_test.py"
assert hashlib.sha256((ROOT / _me).read_bytes()).hexdigest() == json.loads(FZ.read_text())["sha256"][_me], "rf_e4_test.py 与冻结记录不一致"
MAIN = ["airway", "pulmonary", "coronary", "liver"]
S_TEST = 300; TOPO = "outputs/repfix/gen/test/topo/s300"

# ---------------------------------------------------------------- argparse：--stage 放行 test
import argparse as _ap                                                 # noqa: E402
_add = _ap.ArgumentParser.add_argument


def _add_argument(self, *args, **kw):
    if "--stage" in args and kw.get("choices") and "val" in kw["choices"] and "test" not in kw["choices"]:
        kw["choices"] = list(kw["choices"]) + ["test"]
    return _add(self, *args, **kw)


_ap.ArgumentParser.add_argument = _add_argument

target = sys.argv.pop(1)
TARGETS = ("e4_chain", "e4_read", "attr_real", "attr_targets", "mreal", "vt_control", "vt_copy", "cross", "bank")
assert target in TARGETS, target
if target == "e4_chain":                                               # GPU 绑卡：g5_sample 的 import 链在 import torch 之前按 --gpu 设卡
    g = sys.argv[sys.argv.index("--gpu") + 1]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == g, f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} 与 --gpu {g} 不一致"


    def val(k):
        return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    assert val("--stage") == "test" and val("--s") == str(S_TEST), (val("--stage"), val("--s"))
    assert val("--ckpt") == "outputs/repfix/gen/train/TA03/best.pt", val("--ckpt")
    assert val("--pose-model") == "outputs/repfix/gen/pose_model/pose_model.pkl", val("--pose-model")
    assert val("--topo-dir") == TOPO, val("--topo-dir")
    kn = json.loads(val("--knobs") or "{}")
    if "attr" in kn:
        assert kn["attr_targets"] == "outputs/repfix/e4/targets_test.json" and kn["attr_stats"] == "outputs/repfix/e4/attr_stats.json", kn
    if val("--targets") is not None:
        assert val("--targets") == "outputs/repfix/e4/targets_test.json", val("--targets")
    for k in ("--from", "--out"):
        v = val(k)
        assert v is None or v.startswith("outputs/repfix/e4/test/"), (k, v)
    import g5_sample                                                   # noqa: F401,E402（先完成绑卡）

import g0_common as G0                                                 # noqa: E402
_by_anat = G0.by_anat


def _by_anat_test(split, allow_test=False):
    return _by_anat(split, allow_test=(allow_test or split == "Test"))


G0.by_anat = _by_anat_test
if "g5_sample" in sys.modules:
    S5 = sys.modules["g5_sample"]; _so = S5.stage_of
    S5.stage_of = lambda s: "test" if 300 <= int(s) <= 315 else _so(s)

import g4_bank as GB                                                   # noqa: E402
OLDB, NEWB = str(ROOT / "outputs/gen4/bank_R12s_B4"), str(GEN / "bank_R12s_B4")
_load_tree = GB.load_tree


def load_tree(path):
    p = str(path) if str(path).startswith("/") else str(ROOT / path)
    if p.startswith(OLDB):
        p = p.replace(OLDB, NEWB, 1)
    assert not p.startswith(str(ROOT / "outputs/gen4")), f"修正链不读原码库：{path}"
    assert p.startswith(NEWB) and Path(p).exists(), p
    return _load_tree(p)


GB.load_tree = load_tree
import g4_common as G4                                                 # noqa: E402
G4.GB.load_tree = load_tree
import numpy as np                                                     # noqa: E402
import e4_attr as EA                                                   # noqa: E402
EA.OUT = NEW; EA.STATS = NEW / "attr_stats.json"
rep = dict(ARBOR_BANK=os.environ["ARBOR_BANK"], bank=NEWB, e4_attr_OUT=str(EA.OUT), STATS=str(EA.STATS), freeze=str(FZ.relative_to(ROOT)))


def test_uids():
    """{解剖: [Test uid…]}（splits_v2 顺序；4 主解剖）。"""
    T = G0.by_anat("Test", allow_test=True)
    return {an: list(T[an]) for an in MAIN}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- 码层真实属性
def tok_from_rep(u):
    """= g4_bank.build_one 的几何部分（同一算式、同一 float32 取整）：→ (tok (n + 1, 13) float32，gpar, n)。表面码 u 不参与属性，不需要。"""
    r = GB.load_rep(u, "os2s2"); n = int(r["n_branch"]); par = np.asarray(r["parent_idx"])[:n].astype(np.int64)
    curve = np.asarray(r["curve"], np.float64)[:n]; assert curve.shape == (n, 12), curve.shape
    sb = GB.NC.s_b_of(r).astype(np.float32).astype(np.float64); an = r["anatomy"]
    z, D, n_geo = GB.RN.encode(curve, par, sb, an, GB.VARIANT)
    assert np.array_equal(D, GB.RN.decode(z, par, sb, an, GB.VARIANT)), "编码端与解码端还原不一致"
    g = GB.C1.stream_to_gen(par); order = g["order"]
    tok = np.zeros((n + 1, GB.ZD + 1), np.float32)
    tok[1:, :GB.ZD] = z[order]; tok[1:, GB.ZD] = np.log(sb[order]).astype(np.float32)
    return tok, g["gpar"], n


def _real_rep(args):
    u, an = args
    try:
        tok, gpar, n = tok_from_rep(u); a = EA.attrs_raw(tok, gpar, an)
        a.update(n=int(n), L=int((np.bincount(np.asarray(gpar)[1:], minlength=len(gpar))[1:] == 0).sum()))
        return u, an, a
    except Exception as e:                                                           # noqa: BLE001
        return u, an, repr(e)


def _real_bank(args):
    u, an = args
    _, u2, an2, a = EA._real_one(("Test", u, an))
    return u2, an2, a


def cmd_attr_real(argv):
    from multiprocessing import Pool
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--source", choices=["rep", "bank"], required=True); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--check", action="store_true"); a = ap.parse_args(argv)
    torch.set_num_threads(1); U = test_uids(); jobs = [(u, an) for an in MAIN for u in U[an]]
    with Pool(a.workers) as p:
        res = p.map(_real_rep if a.source == "rep" else _real_bank, jobs, chunksize=4)
    out = {}; bad = []
    for u, an, r in res:
        if isinstance(r, str):
            bad.append((u, r)); continue
        out.setdefault(an, {})[u] = r
    if a.check:
        ref = json.loads((NEW / "attrs_real_test.json").read_text())
        diff = [(an, u, k, ref["attrs"][an][u][k], v) for an in out for u, r in out[an].items() for k, v in r.items()
                if not (ref["attrs"][an][u][k] == v or (isinstance(v, float) and np.isnan(v) and np.isnan(ref["attrs"][an][u][k])))]
        rpt = dict(time=time.strftime("%F %T"), ref_source=ref.get("source"), check_source=a.source, n=sum(len(v) for v in out.values()), bad=bad, n_diff=len(diff), diff=diff[:50])
        (NEW / "read/attrs_real_test_check.json").write_text(json.dumps(rpt, indent=1, ensure_ascii=False)); print("核对", rpt["n"], "例；不等", len(diff), "；失败", len(bad))
        assert not diff and not bad
        return
    f = NEW / "attrs_real_test.json"; assert not f.exists(), f"{f} 已存在（Test 只读一次）"
    f.write_text(json.dumps(dict(set="test", split="Test", source=a.source, time=time.strftime("%F %T"), script_sha256=_sha(EA.__file__), gate_sha256=_sha(ROOT / _me),
                                 bad=bad, attrs=out), indent=0))
    print("test", {an: len(v) for an, v in out.items()}, "失败", len(bad), bad[:3])
    assert not bad, "真实属性有失败（配对会错位）"


def cmd_attr_targets(argv):
    """= e4_attr.cmd_targets 的 val 分支，集合换 Test（sid 前缀 test、分层 strata(an, 'test')）。"""
    R = json.loads((NEW / "attrs_real_test.json").read_text())["attrs"]; tg = {}; src = {}
    for an in MAIN:
        for i, ds, u in EA.pair_slots(an, "test", list(R[an].keys())):
            sid = f"test_{an}_t1_{i:04d}"; tg[sid] = {n: R[an][u][n] for n in EA.ATTRS}; src[sid] = u
    for nm, d in (("targets_test.json", tg), ("targets_test_src.json", src)):
        assert not (NEW / nm).exists(), nm
        (NEW / nm).write_text(json.dumps(d, indent=0))
    print("targets_test", len(tg), {an: sum(s.split("_")[1] == an for s in tg) for an in MAIN})


# ---------------------------------------------------------------- 掩膜层
def _vr():
    import e4_vt_rej as VR
    VR.OUT = NEW / "vt"; VR.RD = VR.OUT / "read"
    assert (VR.OUT / "mattr_stats.json").exists()
    return VR


def _mreal_job(u):
    VR = _vr(); return u, VR.mask_attrs(VR.REALMEAS / f"{u}.npz")


def cmd_mreal(argv):
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=24); a = ap.parse_args(argv)
    VR = _vr(); U = test_uids()
    with Pool(a.workers) as p:
        res = {an: dict(p.map(_mreal_job, U[an], chunksize=8)) for an in MAIN}
    f = VR.OUT / "mattrs_real_test.json"; assert not f.exists(), f
    f.write_text(json.dumps(dict(set="test", time=time.strftime("%F %T"), script_sha256=_sha(VR.__file__), attrs=res)))
    print("test", {an: (len(v), sum(r["ok"] for r in v.values())) for an, v in res.items()})
    src = json.loads((NEW / "targets_test_src.json").read_text()); flat = {u: r for d in res.values() for u, r in d.items()}
    tg = {sid: {n: flat[u][n] for n in VR.ATTRS} for sid, u in src.items()}
    (VR.OUT / "mtargets_test.json").write_text(json.dumps(tg, indent=0)); print("mtargets_test", len(tg), "目标非有限：", {n: sum(not np.isfinite(t[n]) for t in tg.values()) for n in VR.ATTRS})


def slots_test():
    return [f"test_{an}_t1_{i:04d}" for an in MAIN for i in range(sum(c for _, c in G0.strata(an, "test")))]


def cmd_vt_control(argv):
    """= e4_vt_rej.cmd_control，只把 mode / 样本位集合换成 test（其余逐行相同，原函数 control_table / reject / arm_attrs）。"""
    VR = _vr()
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="test", choices=["test"]); ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--cands", nargs="*", default=[]); ap.add_argument("--K", default="2,4,8"); ap.add_argument("--tag", default="test"); a = ap.parse_args(argv)
    ATTRS = VR.ATTRS; OUT = VR.OUT; RD = VR.RD
    st = json.loads((OUT / "mattr_stats.json").read_text())["by_anat"]; mode = "test"
    T = json.loads((OUT / f"mtargets_{mode}.json").read_text()); real = json.loads((OUT / f"mattrs_real_{mode}.json").read_text())["attrs"]
    S = slots_test(); assert set(S) == set(T), (len(S), len(T)); res = {}; choices = {}
    for spec in a.arms:
        nm, rest = spec.split("=", 1); d, _, at = rest.partition(":"); ctrl = [x for x in at.split(",") if x]
        A = VR.arm_attrs(d, S); res[nm] = dict(dir=d, ctrl=ctrl, n_ok=sum(r["ok"] for r in A.values()), table=VR.control_table(A, T, st, ctrl, real))
        print(nm, res[nm]["n_ok"], flush=True)
    for spec in a.cands:
        nm, pre = spec.split("=", 1); C = []
        for m in range(8):
            d = f"{pre}{m}"
            if not (ROOT / d).exists():
                break
            C.append(VR.arm_attrs(d, S))
        print(nm, "候选", len(C), [sum(r["ok"] for r in c.values()) for c in C], flush=True)
        res[f"{nm}_cand_ok"] = dict(per_m=[sum(r["ok"] for r in c.values()) for c in C])
        for n in ATTRS:
            for K in map(int, a.K.split(",")):
                if K > len(C):
                    continue
                A, ch = VR.reject(C, K, [n], T, st); k = f"{nm}_REJ{K}_{n}"
                res[k] = dict(dir=f"{pre}*", ctrl=[n], K=K, n_ok=sum(r["ok"] for r in A.values()), table=VR.control_table(A, T, st, [n], real),
                              m_hist=np.bincount(list(ch.values()), minlength=8).tolist()); choices[k] = ch
    RD.mkdir(parents=True, exist_ok=True)
    (RD / f"control_{a.tag}.json").write_text(json.dumps(dict(time=time.strftime("%F %T"), script_sha256=_sha(VR.__file__), gate_sha256=_sha(ROOT / _me), stage="test", arms=res),
                                                          indent=1, ensure_ascii=False))
    (RD / f"choice_{a.tag}.json").write_text(json.dumps(choices))
    L = [f"# E4-VT 掩膜层控制读数 {a.tag}（stage test；目标 mtargets_test；σ = 池真实掩膜）", "",
         "| 臂 | 属性 | 有效测量 | " + " | ".join(f"{an} ρ / 误差÷σ" for an in MAIN) + " | 未控属性 KS 均值（气 / 肺 / 冠 / 肝） |", "|---|---|---:|" + "---|" * 5]
    for nm, r in res.items():
        if "table" not in r:
            continue
        for n in (r["ctrl"] or ["—"]):
            cells = [r["table"][an][n] if n != "—" else None for an in MAIN]
            ks = [np.mean([r["table"][an][x]["ks_real"] for x in ATTRS if x not in r["ctrl"] and r["table"][an][x]["ks_real"] is not None]) for an in MAIN]
            L.append(f"| {nm} | {n} | {r['n_ok']} | " + " | ".join("—" if c is None else f"{c['rho']:.2f} / {c['err_mean']:.2f}" for c in cells)
                     + " | " + " / ".join(f"{k:.3f}" for k in ks) + " |")
    (RD / f"control_{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


# ---------------------------------------------------------------- 穿插
def _cross_job(args):
    kind, key, an, src = args
    import e4_read as ER
    try:
        if kind == "realtest":
            if src == "rep":
                tok, gpar, _ = tok_from_rep(key)
            else:
                t = load_tree(NEWB + f"/Test/{key}.npz"); tok, gpar = t["tok"], t["gpar"]
            c, n = ER.crossing(tok, gpar, an)
        else:
            z = np.load(key); tg = EA.stream_to_gen_tok(z["tok"], z["order"]); c, n = ER.crossing(tg, z["gpar"], an)
        return kind, key, an, (c, n)
    except Exception as e:                                                           # noqa: BLE001
        return kind, key, an, repr(e)


def cmd_cross(argv):
    """= e4_read.cmd_cross 的 Test 版：真实参照换 Test（token 同 attr_real 的来源），生成臂同原式。"""
    from multiprocessing import Pool
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--dirs", nargs="*", default=[]); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--source", choices=["rep", "bank"], default="rep"); a = ap.parse_args(argv)
    torch.set_num_threads(1); RD = NEW / "read"; RD.mkdir(parents=True, exist_ok=True); U = test_uids()
    jobs = [("realtest", u, an, a.source) for an in MAIN for u in U[an]]
    for spec in a.dirs:
        nm, d = spec.split("=", 1)
        for f in sorted((ROOT / d / "codes").glob("*.npz")):
            an = f.stem.split("_")[1]
            if an in MAIN:
                jobs.append((nm, str(f), an, a.source))
    with Pool(a.workers) as p:
        res = p.map(_cross_job, jobs, chunksize=2)
    out = {}
    for kind, key, an, v in res:
        out.setdefault(kind, {}).setdefault(an, {})[Path(key).stem if kind != "realtest" else key] = v
    for kind, d in out.items():
        nm = "real_test" if kind == "realtest" else kind
        (RD / f"cross_{nm}.json").write_text(json.dumps(d))
        print(nm, {an: float(np.mean([100 * c / n for c, n in (v for v in dd.values() if not isinstance(v, str))])) for an, dd in d.items()})


# ---------------------------------------------------------------- Test 码库
def cmd_bank(argv):
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument("--code-root", default="outputs/repfix/recon_full/Test/arms"); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--runrec", default="outputs/repfix/recon_full/Test/run/val_s*.jsonl"); ap.add_argument("--anat", default=",".join(MAIN)); a = ap.parse_args(argv)
    od = GEN / "bank_R12s_B4" / "Test"; od.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    T = G0.by_anat("Test", allow_test=True); ids = [u for an in a.anat.split(",") for u in T[an]]
    gs = str(ROOT / a.code_root / "sbneck_R12geo_rep_r12ns")
    jobs = [(u, "R12s_B4", str(ROOT / a.code_root), str(od), False, gs) for u in ids if not (od / f"{u}.npz").exists()]
    with Pool(a.workers) as pool:
        res = pool.map(GB.build_one, jobs, chunksize=4)
    err = [r for r in res if "error" in r]; ok = [r for r in res if "error" not in r]
    rr = GB.load_runrec(str(ROOT / a.runrec)); ng_bad = [(r["uid"], r["n_geo"], rr[r["uid"]]) for r in ok if r["uid"] in rr and rr[r["uid"]] != r["n_geo"]]
    man = dict(section="EXPERIMENT_LOG §82.42.201 E4 Test：Test 码库汇编（g4_bank.build_one 原函数，关 G1 符号库核对）", split="Test", arm="R12s_B4", code_root=a.code_root,
               n_requested=len(jobs), n_ok=len(ok), n_error=len(err), errors=err[:50], n_geo_side_checked=sum(bool(r.get("geo_side")) for r in ok),
               n_geo_checked=sum(r["uid"] in rr for r in ok), n_geo_mismatch=ng_bad[:50], runrec=a.runrec, anat=a.anat, sec=round(time.monotonic() - t0, 1),
               time=time.strftime("%F %T"), gate_sha256=_sha(ROOT / _me))
    (od / f"manifest_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(f"[bank Test] 成功 {len(ok)}，报错 {len(err)}；n_geo 核对 {man['n_geo_checked']}、不符 {len(ng_bad)}；旁存几何逐位 {man['n_geo_side_checked']}；{man['sec']}s", flush=True)
    for r in err[:5]:
        print("  报错", r["uid"], r["error"], flush=True)
    assert not err and not ng_bad and man["n_geo_side_checked"] == len(ok)


if target in ("e4_chain", "e4_read"):
    if target == "e4_read":
        import e4_read as ER                                           # noqa: E402
        ER.RD = NEW / "read"
        ER.stats = lambda: json.loads((NEW / "attr_stats.json").read_text())["by_anat"]
        ER.real_attrs = lambda which="sel_ref": json.loads((NEW / f"attrs_real_{which}.json").read_text())["attrs"]
        rep.update(RD=str(ER.RD))
    import importlib                                                   # noqa: E402
    M = importlib.import_module(target)
    print(f"[rf_e4_test] {target} " + " ".join(f"{k}={v}" for k, v in rep.items()), flush=True)
    sys.argv[0] = M.__file__; M.main()
else:
    print(f"[rf_e4_test] {target} " + " ".join(f"{k}={v}" for k, v in rep.items()), flush=True)
    dict(attr_real=cmd_attr_real, attr_targets=cmd_attr_targets, mreal=cmd_mreal, vt_control=cmd_vt_control, cross=cmd_cross, bank=cmd_bank,
         vt_copy=lambda argv: (_vr(), sys.argv.__setitem__(slice(1, None), ["copy"] + argv), sys.modules["e4_vt_rej"].main()))[target](sys.argv[1:])
