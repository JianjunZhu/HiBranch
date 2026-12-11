#!/usr/bin/env python3
"""修正表示（§82.42.195）下的 TA03 几何扩散重训：不改冻结的 g5_diff.py，只把位姿库 POSE_NPZ 换成修正码库视图上重建的
outputs/repfix/gen/pose/Train.npz；码库 / 统计量由命令行 --bank 给（outputs/repfix/gen/bank_R12s_B4）。其余参数与 TA03 原命令相同。"""
import sys
from pathlib import Path
sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g5_diff as D                                                    # noqa: E402（导入时按 --gpu 绑卡）
D.POSE_NPZ = Path(str((Path(__file__).resolve().parents[2] / 'outputs/repfix/gen/pose/Train.npz')))
print(f"[rf_diff] POSE_NPZ={D.POSE_NPZ}", flush=True)
sys.argv[0] = D.__file__; D.main()
