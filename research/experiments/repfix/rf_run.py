#!/usr/bin/env python3
"""修正表示（EXPERIMENT_LOG §82.42.195）下运行冻结的生成 / 审计脚本：不改任何冻结文件，只在本进程内替换依赖表示的硬编码输入，再调用原 main()。
用法：ARBOR_BANK=data/mixed_bank_v1_fix python rf_run.py <模块名> [原参数…]   模块名 ∈ g10_val / g11_audit / g11_select / g11_render
替换：
  g5_pose_model.PoseModel.load(outputs/gen5/pose_model/pose_model.pkl) → outputs/repfix/gen/pose_model/pose_model.pkl（修正码库重建的位姿模型）
  g11_audit.OUT  outputs/gen11/audit → outputs/repfix/gen/gen11/audit（含 SKEL_CACHE；旧审计 pkl 一律不写）
  gen12_layout.STATS outputs/gen12/layout_stats.json → outputs/repfix/gen/gen12/layout_stats.json（G12 冠脉布局罚项阈值）
  g11_audit 真实码层作业的码库 outputs/gen4/bank_R12s_B4/<split> → outputs/repfix/gen/bank_R12s_B4/<split>
  供体 / 真实表示 G4.load_rep(…, "os2s2") 经 ARBOR_BANK 指向修正视图（rep_os2s2 → rep_os2s2fix）。
不受表示影响、照旧使用的：真实掩膜（掩膜层审计、P1a、s9 复制参照 ref_prep.json）、表面层网络、G10 旋钮、规则定义与 q。
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; NEW = ROOT / "outputs/repfix/gen"
sys.path.insert(0, str(ROOT / "experiments/repr"))
assert os.environ.get("ARBOR_BANK", "").rstrip("/").endswith("_fix"), "ARBOR_BANK 须指向修正视图"
target = sys.argv.pop(1)
OLD_POSE = ROOT / "outputs/gen5/pose_model/pose_model.pkl"; NEW_POSE = NEW / "pose_model/pose_model.pkl"

if target in ("g10_val", "g11_render"):                                # 只有这两个用到位姿模型（baselines 环境导入不了 g5_pose_model）
    import g5_pose_model as PM                                             # noqa: E402
    _orig_load = PM.PoseModel.load.__func__
    def _load(cls, path):
        p = Path(path)
        if p.resolve() == OLD_POSE.resolve():
            p = NEW_POSE
        assert p.resolve() == NEW_POSE.resolve(), f"修正链只用修正位姿模型，收到 {path}"
        return _orig_load(cls, p)
    PM.PoseModel.load = classmethod(_load)

if target in ("g11_audit", "g11_select", "g11_render"):
    import g11_audit as A                                              # noqa: E402
    A.OUT = NEW / "gen11/audit"; A.SKEL_CACHE = A.OUT / "skel_cache"; A.OUT.mkdir(parents=True, exist_ok=True)
    _jobs = A.jobs_of
    OLDB, NEWB = str(ROOT / "outputs/gen4/bank_R12s_B4"), str(NEW / "bank_R12s_B4")
    def jobs_of(spec, layer):
        J = _jobs(spec, layer)
        if layer == "code" and not spec.startswith("gen:"):
            J2 = []
            for j in J:
                f = j[3].replace(OLDB, NEWB); assert f.startswith(NEWB) and Path(f).exists(), f
                J2.append((j[0], j[1], j[2], f, j[4], j[5]))
            return J2
        return J
    A.jobs_of = jobs_of

if target == "g10_val":
    import gen12_layout as GL                                          # noqa: E402（G12 布局罚项阈值：修正码库上同规则重算，rf_layout.py）
    GL.STATS = NEW / "gen12/layout_stats.json"; assert GL.STATS.exists(), GL.STATS

import importlib                                                       # noqa: E402
M = importlib.import_module(target)
print(f"[rf_run] {target}  ARBOR_BANK={os.environ['ARBOR_BANK']}  pose={NEW_POSE}" + (f"  audit_out={sys.modules['g11_audit'].OUT}" if 'g11_audit' in sys.modules else ""), flush=True)
sys.argv[0] = M.__file__; M.main()
