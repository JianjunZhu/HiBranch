#!/usr/bin/env python3
"""§82.42.37 / §82.42.34 Step size selection: use only Train fixed subset (20 cases, mv_common.uids_of('sel')) Dice (mv_run.py dec written bytes.jsonl),
Main protocol: no connectivity component retention). Rules identical to rb_summary.select: maximum step size when J-layer Dice relative unquantified decrease ≤ 0.5 points;
When no tier satisfies the condition, take the minimum step size and annotate. Save the result to outputs/baselines/medvae/select/medvae_<tier>_pre_select.json and print the selected labels."""
import collections, json, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_common as C


def J(rs, key):
    by = collections.defaultdict(list)
    for r in rs:
        by[r["ds"]].append(r[key])
    return sum(st.median(v) for v in by.values()) / len(by), len(by)


def main(model):
    ids = set(C.uids_of("sel"))
    ref = {r["uid"]: r for r in C.read_jsonl(C.arm_dir(model, "fp32", "sel") / "bytes.jsonl") if r.get("ok")}
    out = dict(model=model, n_sel=len(ids), n_ref=len(ref), steps={})
    if set(ref) != ids:
        out["status"] = "INCOMPLETE"
    else:
        out["dice_fp32"], out["n_ds"] = 100 * J(list(ref.values()), "dice")[0], J(list(ref.values()), "dice")[1]
        for t in C.TAGS:
            q = {r["uid"]: r for r in C.read_jsonl(C.arm_dir(model, t, "sel") / "bytes.jsonl") if r.get("ok")}
            if set(q) != ids:
                out["steps"][t] = dict(status="INCOMPLETE", n=len(q)); continue
            dj = 100 * J(list(q.values()), "dice")[0]
            out["steps"][t] = dict(dice=dj, drop=out["dice_fp32"] - dj, bytes=J(list(q.values()), "bytes")[0],
                                   ints_ok=sum(bool(r.get("ints_ok")) for r in q.values()))
        if all("dice" in v for v in out["steps"].values()):
            ok = [t for t in C.TAGS if out["steps"][t]["drop"] <= 0.5]
            out.update(chosen=ok[-1] if ok else C.TAGS[0], rule_met=bool(ok), status="OK")
        else:
            out["status"] = "INCOMPLETE"
    (C.MV / "select").mkdir(parents=True, exist_ok=True)
    (C.MV / "select" / f"{C.MODELS[model]['arm']}_select.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(out.get("chosen", "NONE"))


if __name__ == "__main__":
    main(sys.argv[1])
