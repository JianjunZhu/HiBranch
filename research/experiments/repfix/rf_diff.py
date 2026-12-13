#!/usr/bin/env python3
"""Correct TA03 geometry diffusion retraining under §82.42.195: do not modify frozen g5_diff.py, only replace pose bank POSE_NPZ with the reconstructed view from the corrected code bank
outputs/repfix/gen/pose/Train.npz; code bank/statistics provided via command line --bank (outputs/repfix/gen/bank_R12s_B4). Other parameters identical to original TA03 command."""
import sys
from pathlib import Path
sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g5_diff as D                                                    # noqa: E402 (import with --gpu binding)
D.POSE_NPZ = Path(str((Path(__file__).resolve().parents[2] / 'outputs/repfix/gen/pose/Train.npz')))
print(f"[rf_diff] POSE_NPZ={D.POSE_NPZ}", flush=True)
sys.argv[0] = D.__file__; D.main()
