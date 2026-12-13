#!/usr/bin/env python3
"""Fix assembly of code bank for representation (EXPERIMENT_LOG §82.42.195): call frozen experiments/repr/g4_bank.py, disable only "os2s2 parent pointer vs old G1 symbol bank" check.
Cause: G1 symbol bank (outputs/repr/g1/symbols) is built on original sorted representation; corrected sorting alters the topology of approximately half Train cases, causing parent pointers to differ necessarily.
Remaining checks (encoding/decoding consistency, n_geo, bit-wise identical reconstructed geometry) remain unchanged. Must be run under ARBOR_BANK = corrected_view. Parameters identical to g4_bank.py.
"""
from pathlib import Path
import os, sys
sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
assert os.environ.get("ARBOR_BANK", "").rstrip("/").endswith("_fix"), "ARBOR_BANK must point to the corrected bank view"
import g4_bank as B                                                   # noqa: E402
B._g1_par = lambda uid: None                                          # Pool subprocesses forked inherit this replacement
sys.argv[0] = B.__file__
B.main()
