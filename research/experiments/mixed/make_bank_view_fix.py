#!/usr/bin/env python3
"""锚点排序修正的「库视图」（EXPERIMENT_LOG §82.42.191）：新目录下对原库每个文件建符号链接，唯一例外是 <uid>.rep_os2s2.npz
指向同例的 <uid>.rep_os2s2fix.npz（rebuild_anchor_fix.py 产出）。下游一律设 ARBOR_BANK=<视图> 即透明改用修正表示（含写死路径的读法）；原库不改。
只对 --splits 中已有 fix 旁路的例替换；其余例 rep_os2s2 仍指向原文件，并在 view_manifest.json 里列出。可重复运行（覆盖视图内的链接，不碰原库）。"""
import argparse, json, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--src", default="work/mixed_bank_v1"); ap.add_argument("--out", default="work/mixed_bank_v1_fix")
a = ap.parse_args(); SRC = Path(a.src).resolve(); O = Path(a.out).resolve()
if SRC == O:
    ap.error("Source and output bank must be distinct directories.")
O.mkdir(parents=True, exist_ok=True)
n = rep = 0; missing = []
for f in os.scandir(SRC):
    if not f.is_file() or ".tmp." in f.name or f.name.startswith("FAILED_"):
        continue
    t = O / f.name; target = Path(f.path)
    if f.name.endswith(".rep_os2s2.npz"):
        fx = SRC / f.name.replace(".rep_os2s2.npz", ".rep_os2s2fix.npz")
        if fx.exists():
            target = fx; rep += 1
        else:
            missing.append(f.name)
    if t.is_symlink() or t.exists():
        t.unlink()
    t.symlink_to(target); n += 1
json.dump(dict(src=str(SRC), n_links=n, n_rep_os2s2_replaced=rep, not_replaced=sorted(missing)), open(O / "view_manifest.json", "w"), indent=1)
print("链接", n, "rep_os2s2 替换为 fix", rep, "未替换", len(missing))
