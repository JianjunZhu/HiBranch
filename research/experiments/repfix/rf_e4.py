#!/usr/bin/env python3
"""修正表示（EXPERIMENT_LOG §82.42.197，方案 reports/repfix_e3e4_plan.md 第 2 节）下运行冻结的 E4 脚本：不改任何冻结文件，只在本进程内替换依赖表示的硬编码输入，再调用原 main()。
用法：ARBOR_BANK=data/mixed_bank_v1_fix python rf_e4.py <模块> [原参数…]，模块 ∈ e4_attr / e4_read / e4_chain / e4_vt_rej
替换：
  码库树读取 g4_bank.load_tree：outputs/gen4/bank_R12s_B4/<split> → outputs/repfix/gen/bank_R12s_B4/<split>（修正码库）；读 outputs/gen4 下其他码库一律报错。
  e4_attr.OUT / STATS → outputs/repfix/e4（真实属性、σ、码层目标按原规则在修正码库上重算）。
  e4_read.RD / stats() / real_attrs() → outputs/repfix/e4（读数、选择、穿插）。
  e4_vt_rej.OUT / RD → outputs/repfix/e4/vt（掩膜层统计 mattr_stats / mtargets / mattrs_real 与表示无关，由驱动从 outputs/e4/vt 复制；本模块只改读数输出位置）。
  e4_chain：参数里的 --ckpt / --pose-model / --topo-dir、knobs 的 attr_targets / attr_stats 必须指向修正链（断言）；供体表示经 ARBOR_BANK 指向修正视图。
不受表示影响、照旧：表面层网络 R12s_B4、G10 / G9-1a 旋钮、γ*、cap、样本位 ↔ 真实病例配对、真实掩膜、VesselTok 全部产物。
GPU：命令前显式写 CUDA_VISIBLE_DEVICES=<物理卡>，--gpu 写同一物理卡号（pin_gpu 会用 --gpu 覆盖环境变量）。
"""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; NEW = ROOT / "outputs/repfix/e4"; GEN = ROOT / "outputs/repfix/gen"
sys.path.insert(0, str(ROOT / "experiments/repr"))
assert os.environ.get("ARBOR_BANK", "").rstrip("/").endswith("_fix"), "ARBOR_BANK 须指向修正视图"
target = sys.argv.pop(1)
assert target in ("e4_attr", "e4_read", "e4_chain", "e4_vt_rej"), target
if target == "e4_chain":                                               # GPU 绑卡：g5_sample 的 import 链在 import torch 之前按 --gpu 设卡，所以这里绝不先导入 torch
    i = sys.argv.index("--gpu"); g = sys.argv[i + 1]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == g, f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} 与 --gpu {g} 不一致"

    def val(k):
        return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    assert val("--ckpt") == "outputs/repfix/gen/train/TA03/best.pt", val("--ckpt")
    assert val("--pose-model") == "outputs/repfix/gen/pose_model/pose_model.pkl", val("--pose-model")
    assert val("--topo-dir") == "outputs/repfix/gen/val/topo/s200", val("--topo-dir")
    kn = json.loads(val("--knobs") or "{}")
    if "attr" in kn:
        assert kn["attr_targets"].startswith("outputs/repfix/e4/") and kn["attr_stats"].startswith("outputs/repfix/e4/"), kn
    for k in ("--targets", "--from", "--from-pre", "--choice", "--out"):
        v = val(k)
        assert v is None or v.startswith("outputs/repfix/e4"), (k, v)
    import g5_sample                                                   # noqa: F401,E402（先完成绑卡）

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
NEW.mkdir(parents=True, exist_ok=True)
rep = dict(ARBOR_BANK=os.environ["ARBOR_BANK"], bank=NEWB)

if target in ("e4_attr", "e4_read", "e4_chain"):
    import e4_attr as EA                                               # noqa: E402
    EA.OUT = NEW; EA.STATS = NEW / "attr_stats.json"; rep.update(e4_attr_OUT=str(EA.OUT), STATS=str(EA.STATS))
if target == "e4_read":
    import e4_read as ER                                               # noqa: E402
    ER.RD = NEW / "read"
    ER.stats = lambda: json.loads((NEW / "attr_stats.json").read_text())["by_anat"]
    ER.real_attrs = lambda which="sel_ref": json.loads((NEW / f"attrs_real_{which}.json").read_text())["attrs"]
    rep.update(RD=str(ER.RD))
if target == "e4_vt_rej":
    import e4_vt_rej as VR                                             # noqa: E402
    VR.OUT = NEW / "vt"; VR.RD = VR.OUT / "read"; rep.update(vt_OUT=str(VR.OUT))
    for f in ("mattr_stats.json", "mtargets_val.json", "mattrs_real_val.json"):
        assert (VR.OUT / f).exists(), f"缺 {VR.OUT / f}（驱动应从 outputs/e4/vt 复制）"

import importlib                                                       # noqa: E402
M = importlib.import_module(target)
print(f"[rf_e4] {target} " + " ".join(f"{k}={v}" for k, v in rep.items()), flush=True)
sys.argv[0] = M.__file__; M.main()
