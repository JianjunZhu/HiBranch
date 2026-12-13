#!/usr/bin/env python3
"""Anchor sorting correction's "Bank View" (EXPERIMENT_LOG §82.42.191): create symbolic links for each file in the original bank under the new directory, except <uid>.rep_os2s2.npz
Point to <uid>.rep_os2s2fix.npz (output of rebuild_anchor_fix.py). Downstream set ARBOR_BANK=<view> for transparent use of corrected representation (including hardcoded path reading); original bank unchanged.
Replace only the cases with existing fix sidecar in --splits; other cases' rep_os2s2 still point to original files and are listed in view_manifest.json. Can be run repeatedly (overwrites links in view, does not modify original bank)."""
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
print("links", n, "rep_os2s2 → fix", rep, "unchanged", len(missing))
