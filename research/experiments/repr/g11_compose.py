#!/usr/bin/env python3
"""G11: merge arm directories according to g11_select.select.json, selected samples from "re-render directory" (after root string constraint), unlisted anatomy from --base.
--remap stream_name=directory ...: rendering directories for each candidate stream (including u_sample/masks, meas/gen/u_sample, samples_s*.jsonl). symbolic links, no copy.
Usage: python g11_compose.py --select outputs/gen11/dev/sel_G114_q01/select.json --remap s100=outputs/gen11/dev/RO_100 s103=... --base outputs/gen9/comp/AM3 --out ..."""
import argparse, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def recs(d):
    out = {}
    for f in sorted(Path(d).glob("samples_s*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); out[r["sid"]] = r
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--select", type=Path, required=True); ap.add_argument("--remap", nargs="+", required=True)
    ap.add_argument("--base", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); js = json.load(open(a.select)); rm = {x.split("=")[0]: ROOT / x.split("=")[1] for x in a.remap}
    chosen = {sid: c["stream"] for rep in js["report"].values() for sid, c in rep["chosen"].items()}
    base = ROOT / a.base; R = {k: recs(v) for k, v in rm.items()}; B = recs(base); o = a.out
    (o / "u_sample/masks").mkdir(parents=True, exist_ok=True); (o / "meas/gen/u_sample").mkdir(parents=True, exist_ok=True); rows = {}; miss = []
    for sid, r in B.items():
        if sid in chosen:
            st = chosen[sid]; src = rm[st]
            if sid not in R[st]:
                miss.append(sid); continue
            r = dict(R[st][sid], g11_stream=st)
        else:
            src = base
        rows[sid] = r
        for sub in ("u_sample/masks", "meas/gen/u_sample"):
            f = (src / sub / f"{sid}.npz").resolve(); t = o / sub / f"{sid}.npz"
            if f.exists() and not t.exists():
                os.symlink(f, t)
    with open(o / "samples_s00.jsonl", "w") as fh:
        for sid in sorted(rows):
            fh.write(json.dumps(rows[sid], ensure_ascii=False) + "\n")
    (o / "compose.json").write_text(json.dumps(dict(select=str(a.select), remap=a.remap, base=str(a.base), missing=miss), ensure_ascii=False, indent=1))
    print(o, len(rows), "row; missing", len(miss))


if __name__ == "__main__":
    main()
