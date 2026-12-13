#!/usr/bin/env python3
"""Correct G12 coronary layout statistics under §82.42.195: read in frozen experiments/repr/gen12_layout.py source code, replace two paths only, then execute literally
(Same as gen12_topo_val.py's shell approach; freeze files unchanged):
  Train code bank outputs/gen4/bank_R12s_B4 → outputs/repfix/gen/bank_R12s_B4; output outputs/gen12/layout_stats.json → outputs/repfix/gen/gen12/layout_stats.json
Quantile rule Q, exclusion sel_ref, definition unchanged. Usage same as gen12_layout.py (stats --anat coronary)."""
import sys
from pathlib import Path
SRC = Path(str((Path(__file__).resolve().parents[2] / 'experiments/repr/gen12_layout.py')))
code = SRC.read_text(encoding="utf-8")
for old, new in (('"outputs/gen4/bank_R12s_B4"', '"outputs/repfix/gen/bank_R12s_B4"'), ('"outputs/gen12/layout_stats.json"', '"outputs/repfix/gen/gen12/layout_stats.json"')):
    assert code.count(old) == 1, old; code = code.replace(old, new)
sys.argv[0] = str(SRC)
exec(compile(code, str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
