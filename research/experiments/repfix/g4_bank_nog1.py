#!/usr/bin/env python3
"""修正表示（EXPERIMENT_LOG §82.42.195）的码库汇编：调用冻结的 experiments/repr/g4_bank.py，只关掉「os2s2 父指针 vs 旧 G1 符号库」核对。
原因：G1 符号库（outputs/repr/g1/symbols）建在原排序表示上；修正排序改变了约一半 Train 例的拓扑，父指针必然与之不同。
其余核对（编解码一致、n_geo、与重建旁存几何逐位相同）照旧。须在 ARBOR_BANK = 修正视图 下运行。参数与 g4_bank.py 相同。
"""
from pathlib import Path
import os, sys
sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
assert os.environ.get("ARBOR_BANK", "").rstrip("/").endswith("_fix"), "ARBOR_BANK 须指向修正视图"
import g4_bank as B                                                   # noqa: E402
B._g1_par = lambda uid: None                                          # fork 出的 Pool 子进程继承此替换
sys.argv[0] = B.__file__
B.main()
