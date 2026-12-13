#!/usr/bin/env python3
"""Explicit Test-access shim for the hash-frozen g5_val_eval metric implementation.

The frozen evaluator calls G.by_anat("Test") without forwarding the explicit
allow_test flag. This wrapper opens only that guard for the dedicated final-Test
invocation; metric code remains the frozen g5_val_eval.py implementation.
"""
import os
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/repr"))

freeze = json.loads(Path(os.environ["HIBRANCH_EVAL_FREEZE"]).read_text())
if freeze.get("split") != "Test":
    raise SystemExit("Use a Test freeze for the final generation evaluator.")


def verify(path, key):
    expected = freeze["sha256"][key]
    actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"File hash mismatch detected: {path}: {actual} != {expected}")


verify("experiments/repr/g0_common.py", "experiments/repr/g0_common.py")
verify("experiments/repr/g5_val_eval.py", "experiments/repr/g5_val_eval.py")
if "--split" not in sys.argv or sys.argv[sys.argv.index("--split") + 1] != "test":
    raise SystemExit("This entry is solely for explicit --split test final evaluation")

import g0_common as G0  # noqa: E402

_by_anat = G0.by_anat


def _final_test_by_anat(split, allow_test=False):
    return _by_anat(split, allow_test=(allow_test or split == "Test"))


G0.by_anat = _final_test_by_anat
import g5_val_eval  # noqa: E402

g5_val_eval.main()
