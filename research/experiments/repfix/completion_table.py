"""Aggregate held-out subtree completion scores on the full and matched cohorts."""
import csv
import json
import math
from collections import defaultdict
from statistics import mean


METHODS = {
    "nn": ("NN retrieval", 1, "main"),
    "pointr": ("PoinTr", 1, "ptr"),
    "adapointr": ("AdaPoinTr", 1, "ptr"),
    "ifnet": ("IF-Net", 1, "ifnet"),
    "deepsdf": ("DeepSDF", 1, "ad"),
    "dgci": ("DGCI", 1, "ad"),
    "ours_tf": ("HiBranch", 4, "main"),
    "oracle": ("GT topology", 4, "main"),
}
TIERS = ("t10", "t25", "t50")


def average(values):
    finite = [x for x in values if x is not None and math.isfinite(x)]
    return mean(finite) if finite else None


def build_table(root, matched=210):
    """Require complete per-candidate rows for all feasible cuts and the first N DGCI IDs."""
    native = root / "outputs/e3"
    fixed = root / "outputs/repfix/e3"
    out = fixed / "table/test"
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((native / "cut/test/plan.json").read_text())
    cases = {x["cid"]: x for x in plan["rows"] if x["feasible"]}
    order = (native / "runs/test/dgci_order.txt").read_text().splitlines()
    if not 0 < matched <= len(order) or len(order) != len(cases) or set(order) != set(cases):
        raise ValueError("DGCI order must cover all feasible cuts once. Check --matched and cut logs.")
    inputs = {"full": sorted(cases), "DGCI-matched": order[:matched]}
    scores = {}
    for tag in ("main", "ifnet", "ptr", "ad"):
        path = fixed / "cl_all" if tag == "main" else native / "cl_ext" / tag / "new"
        path = path / "test/rows.jsonl"
        if not path.exists():
            continue
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                arm = row.get("arm")
                if arm not in METHODS or METHODS[arm][2] != tag or "error" in row:
                    continue
                cid, k = row["cid"], row["k"]
                key = (cid, arm, k)
                if key in scores or cid not in cases or k not in range(METHODS[arm][1]):
                    raise ValueError(f"Duplicate or unexpected score {key}")
                if any(row[a] != cases[cid][a] for a in ("uid", "an", "tier")):
                    raise ValueError(f"Cut metadata mismatch {key}")
                if "Dice_O" not in row:
                    raise ValueError(f"Re-run centerline scoring to include Dice_O in {path}")
                scores[key] = row
    coverage = {}
    table = []
    for cohort, ids in inputs.items():
        coverage[cohort] = {}
        defined_f1 = None
        for arm, (method, count, _) in METHODS.items():
            if arm == "dgci" and cohort == "full":
                continue
            missing = [[c, k] for c in ids for k in range(count) if (c, arm, k) not in scores]
            info = dict(inputs=len(ids), expected=len(ids)*count, scored=len(ids)*count-len(missing),
                        missing=missing)
            coverage[cohort][arm] = info
            if missing:
                continue
            tiers = defaultdict(list)
            valid = set()
            for c in ids:
                candidates = [scores[c, arm, k] for k in range(count)]
                for metric in ("CL_F1_H", "Dice_O"):
                    value = average(r[metric] for r in candidates)
                    tiers[metric, cases[c]["tier"]].append(value)
                    if metric == "CL_F1_H" and value is not None:
                        valid.add(c)
            if defined_f1 is not None and valid != defined_f1:
                raise ValueError(f"Inconsistent valid F1 inputs for {cohort}, {arm}")
            defined_f1 = valid
            info["finite_f1"] = len(valid)
            f1 = [average(tiers["CL_F1_H", t]) for t in TIERS]
            dice = [average(tiers["Dice_O", t]) for t in TIERS]
            if None in f1 + dice:
                raise ValueError(f"Each tier needs at least one valid score for {cohort}, {arm}")
            table.append([cohort, method, count, *(f"{v:.2f}" for v in [*f1, mean(f1), mean(dice)])])
    report = out / "coverage.json"
    report.write_text(json.dumps(coverage, indent=2))
    if any(s["missing"] for group in coverage.values() for s in group.values()):
        raise ValueError(f"Incomplete coverage. No new table written. See {report}")
    dst = out / "subtree_completion_test.csv"
    with dst.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cohort", "method", "candidates", "mild_F1_pct", "moderate_F1_pct",
                         "severe_F1_pct", "mean_F1_pct", "observed_Dice_pct"])
        writer.writerows(table)
    print(f"Full {len(cases)}, matched {matched}. Wrote {dst}")
