#!/usr/bin/env python3
"""修正表示（§82.42.195）下的 G12 冠脉布局统计：读入冻结的 experiments/repr/gen12_layout.py 源码，只替换两处路径后逐字执行
（同 gen12_topo_val.py 的外壳做法；冻结文件不改）：
  Train 真实码库 outputs/gen4/bank_R12s_B4 → outputs/repfix/gen/bank_R12s_B4；输出 outputs/gen12/layout_stats.json → outputs/repfix/gen/gen12/layout_stats.json
分位规则 Q、排除 sel_ref、量的定义均不变。用法同 gen12_layout.py（stats --anat coronary）。"""
import sys
from pathlib import Path
SRC = Path(str((Path(__file__).resolve().parents[2] / 'experiments/repr/gen12_layout.py')))
code = SRC.read_text(encoding="utf-8")
for old, new in (('"outputs/gen4/bank_R12s_B4"', '"outputs/repfix/gen/bank_R12s_B4"'), ('"outputs/gen12/layout_stats.json"', '"outputs/repfix/gen/gen12/layout_stats.json"')):
    assert code.count(old) == 1, old; code = code.replace(old, new)
sys.argv[0] = str(SRC)
exec(compile(code, str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
