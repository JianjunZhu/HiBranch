#!/usr/bin/env python3
"""G5 determination script (EXPERIMENT_LOG §82.42.70 Pre-registration "G5 Assessment and Determination Protocol" P0; design draft experiments/repr/g5_DESIGN.md §4–§5).
Read only Train (sel_ref, G1 training set, Train all); do not read Val / Test. This script does not train, sample, or render. Interpreter: baselines (same as g4_eval gen-sel; scipy version written in output).

Subcommands
  ref-prep   unilateral reference quantity → outputs/gen5/decide/ref_prep.json:
             S6 for R1′(sel_ref): render the reference geometry codes with the same cap renderer as G1 render_select/gen_real_selref, with tau_cc = 0 as in g4_eval gen-sel;
             · sel_ref: for each case, compute distance to all anatomy train (excluding itself) and to nearest neighbor in G1 training set (mm, decentered; = g1_eval.dist_to_train);
             · τ_copy (per anatomy) = G0 R1 block (Train case: true vs R1 reconstruction) p95 round-trip CD, recalculated on Train using the same formula as in gen_eval.cmd_metrics (no Val files read).
  s9: a pattern for generating a directory (e.g., u_sample) → nearest neighbor CD from each sample to the entire Train / G1 training set (NaN for invalid samples), replication rate → --out JSON.
             Sample generation requires prior measurement (g4_eval measure); reject if any sample is unmeasured (same as g1_eval.Ctx.assert_complete).
  decide → read manifest JSON (format see MANIFEST_DOC) → posture/layout layer NLL selection, P3 framework selection, P4 qualification validation, P5 D vs V, P5b vs incumbent
             → --out directory decision.json / decision.md. --stage val: P6 (Val read only once), no selection, no validation, only report chain comparison (R15).

Determine protocol (item by item corresponding to §82.42.70; for unspecified cases, refer to RESOLUTIONS, and include in the freeze file):
  L2 primary key: condT, energy fraction of M samples per case (g5_eval_l2 eval's per_case.ES, mm); 4 main anatomy (airway, pulmonary, coronary, liver) weighted by case count
            = Simple average of ES across 4 anatomies for all cases; skill score = 1 − ES / ES_current (same group of cases); paired Wilcoxon (by case, 4 main anatomies combined, two-sided α = 0.05).
  Primary key for the entire chain: one value per seed: 4 main anatomies |P1a − 50| equal-weight average (P1a takes g4_eval gen-sel's <anatomy>.json[<set>].P1a.acc).
  validation check anatomy cerebral, aorta, mesenteric each |P1a − 50|: mean_seed − current_mean_seed ≤ 2 × combined_seed_std_dev (combined_std_dev = √(((n1−1)s1² + (n2−1)s2²)/(n1+n2−2))).
  1-SE: each configuration ≥ 2 seeds, one L2 primary key per seed; optimal = minimum mean; candidates = mean ≤ optimal mean + optimal seed SE; select candidate with fewest non-simple tiers,
            Take the average of the smaller values (simple tier: λ_abs = 0, η = 0, temperature 1).
  D vs V: 7 vs 7 bilateral Mann–Whitney U (exact), U = min(U1, U2) ≤ 8 is significant; Cliff δ = P(D > V) − P(D < V) (smaller key is better, δ < 0 indicates bias toward D);
            Bootstrap 95% CI of mean difference (D − V) (with replacement across arms, B = 10000, seed 20261022); L2 gate: winner not significantly worse on L2.
  Current control vs. winner (or L2-point-estimated main frame): entire chain U ≤ 8 and smaller mean, L2 paired Wilcoxon p < 0.05 and smaller ES, small anatomy validation passed throughout → G5 superior to current;
            Otherwise G5 records negative result (retain G4, switch v3 topology).
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
OUT = ROOT / "outputs/gen5/decide"
REF_PREP = OUT / "ref_prep.json"
OUT1 = ROOT / "outputs/repr/g1"
MAIN_AN = ("airway", "pulmonary", "coronary", "liver")
SMALL_AN = ("cerebral", "aorta", "mesenteric")
ALPHA = 0.05
U_CRIT_7v7 = 8
BOOT_B, BOOT_SEED = 10000, 20261022
M_PREREG = 4
SEEDS_SELECT = tuple(range(0, 7)); SEEDS_FINAL = tuple(range(100, 107)); SEEDS_VAL = tuple(range(200, 207))
SIMPLE = dict(lambda_abs=0, eta=0, l_temp=1.0)
GLOBAL_L2 = ("ES", "nna_centred", "nna_rigid", "cross_W1", "sibling_absdiff", "split_geo_vol_W1")

PROTOCOL = dict(
    source="EXPERIMENT_LOG §82.42.70 (pre-registered, 2026-10-22 13:5x); design draft experiments/repr/g5_DESIGN.md v1 §4–§5",
    seeds=dict(select=list(SEEDS_SELECT), final=list(SEEDS_FINAL), val=list(SEEDS_VAL),
               rule="Case i seed = SEED_BASE + 100000·s + i; D, V, current share the same donor / stratified flow",
               seed_base="g0_common.SEED_BASE[phase]: Train (selection and decision, s ∈ {0..6} ∪ {100..106}) use ’tau’ = 0; Val (s ∈ {200..206}) use ’val’ = 1,000,000",
               m_samples="condT each case M = 4 samples: seed of the m-th (m = 0..3) = SEED_BASE + 100000·s + 10000·m + i (i < 10000; m = 0 follows original rule)"),
    knob_layer_table={
        "L1": "No settings (topology layer = frozen v3 standalone, τ = 1)",
        "pose_layout": "p(t, o | a, d) Negative log-likelihood selection of multi-root layout model (model family with ≤ 2 tiers) by sel_ref",
        "L2": "λ_abs ∈ {0, 1}; sampling settings: 1 each, 2 tiers (D: η ∈ {0, 1}; V: l temperature ∈ {1, 0.85}); select L2 main key, ≥2 seeds, 1-SE rule favors simple tier (λ_abs = 0, η = 0, temperature 1)",
        "global_arm": "A0 / A1 / A2 follow the retention rules as specified in §1.5 of the design draft (≥ 7 seeds)",
        "fixed": "Externally fixed (topology τ = 1, g temperature = 1)"},
    L2_key=f"condT (pose of each case; A2’s g is sampled from p(g via self-normalized importance sampling)| N, T, a, d) sampled, K = 256) per case M = {M_PREREG} energy fraction of a sample, "
           "Weighted average by number of cases across 4 main anatomy groups: current skill score 1 − ES/ES_current; paired Wilcoxon (by case)",
    chain_key="4 main anatomy averages |P1a − 50|(Each seed has a value); brain, aorta, mesenteric arteries undergo validation (seed mean must not be worse than current by more than 2 combined seed standard deviations)",
    gates=dict(S6="Efficiency S6(+V6) ≥ 0.8 × R1′(sel_ref)", J4="Copy rate ≤ 10% (to all Train, τ_copy) and nearest neighbor ratio (generated→G1 median in training set ÷ sel_ref→G1 median in training set) ≥ 0.5",
               data_copy="Generate → G1 training set nearest neighbor CD not less than sel_ref → G1 training set: one-sided Mann–Whitney (alternative: generated smaller) not significant (α = 0.05)",
               g_space="A2’s g-space nearest neighbor ratio ≥ 0.8", maturity_V="V: ELBO is finite and decreasing, active units ≥ 50% (additional A2 g-probe)",
               g_intervention="D / A2’s g intervention response", immature="Mark as INCOMPLETE due to immaturity; does not count as opponent’s win"),
    thresholds=dict(S6_ratio=0.8, copy_rate_max=10.0, nn_ratio_min=0.5, g_nn_ratio_min=0.8, active_units_min=0.5, alpha=ALPHA,
                    mw_7v7_U_crit=U_CRIT_7v7, small_guard_k_pooled_sd=2.0, one_se=1.0, min_seeds_select=2, min_seeds_global=7, n_seeds_final=7,
                    M=M_PREREG, boot_B=BOOT_B, boot_seed=BOOT_SEED),
    D_vs_V="The optimal freezing configuration for each framework was evaluated on 7 new seeds for full chain primary keys; bilateral Mann–Whitney U (7 pairs, U ≤ 8 significant), reporting Cliff δ and mean difference with seed intervals; "
           "L2 key pairing Wilcoxon test (winner cannot be significantly worse at L2). Not significant → record ’no significant difference’; main frame uses point estimate from L2 key (note NOT VERIFIED)",
    incumbent="Current = G4 frozen geometry / surface (B3, 14k, DDIM 50) + frozen v3 topology + donor pose; 7 seeds under the same protocol (also serving as noise calibration). G5 winner must significantly outperform the current on both the main key of the entire chain and the L2 main key, "
              "Otherwise G5 records negative result, generate retained G4 (swap v3 topology)",
    val="Freeze all then read once; D, V, current use 7 seeds (s ∈ {200..206}), same script; evidence level 5, note ’Val has been adaptively reused (9th generation read)’; Val does not alter selection, reverse report faithfully. Test reading time decided by user",
    bits="Only report the upper bound, no selection or judgment entered")

RESOLUTIONS = [
    "R1 L2 ’case-weighted’ = simple average of 4 main anatomy cases’ ES (mm, not ES/scale); ES/scale used only for secondary reading.",
    "R2 Relationship between seed and M: a seed s is a single condT run containing four samples per example M = 4, where the seed of the m-th sample is SEED_BASE + 100000·s + 10000·m + i; "
    "SE of 1-SE = sample standard deviation of L2 primary keys per seed / √number of seeds. SEED_BASE is taken from g0_common.SEED_BASE: Training phase ’tau’ = 0, Validation phase ’val’ = 1,000,000.",
    "R3 When M samples partially fail in a case, ES is calculated using successful samples (g5_eval_l2 original); cases with all failures are excluded from ES. Paired comparison takes the intersection of cases with ES in both arms; failure counts are reported per arm; "
    "Failure rate is validated by S6 gate. Number of cases with M < 4 is recorded as protocol deviation (dry run M = 1 necessarily occurs).",
    "R4 When multiple L2 seeds exist, paired Wilcoxon value per case = average ES across seeds for that case; 4 main anatomy cases combined into one test.",
    "R5 validation checks each of the 4 main anatomies sequentially; if any main anatomy fails, the validation fails; minor anatomies are only described. When multiple seeds are present: S6 takes the seed mean; replication rate takes the seed mean; nearest neighbor median takes the merged sample; "
    "Data replication check performed sequentially by seed using one-sided Mann–Whitney; if the median p value among seeds < 0.05 (i.e., more than half of seeds significant), record as not passed.",
    "R6 R1′(sel_ref) = G1’s render_select/gen_real_selref (sel_ref true geometry code, cap renderer); S6 uses tau_cc = 0 (same as g4_eval gen-sel)."
    "It is not part of the G4/G5 rendering chain (the G4 chain does not render with sel_ref real code), noted in the output.",
    "R7 τ_copy recompute according to G0 original definition (R1 block’s p95 for CD round trip) on Train cases; all these cases belong to Train (all uid of R1 block are in Train).",
    "Criterion not specified in g intervention response or g probe threshold pre-registration: this script only reads the boolean conclusions (g_intervention_ok / g_probe_ok) from input JSON; the criterion must be pre-registered before reading; "
    "Validation check for arm (D’s A2 arm: g intervention; V’s A2 arm: g probe; all A2 arms: g spatial ratio; all V arms: maturity) marks as MISSING if input is missing (incomplete), "
    "Arm is ’not applicable’. ’ELBO decrease’ = all finite and last value < first value (sequence of negative ELBO or ELBO loss without free bits, lower is better).",
    "R9 P3 to P4: select a configuration by L2 within each framework, freeze it and check eligibility. Do not reselect on failure. Mark immature runs INCOMPLETE.",
    "Global arm retention rule (§1.5) in R10: ’Global L2 indicator’ takes 6 tree-level quantities from g5_eval_l2: ES mean, |L2-1NNA uncenter - 50|, |L2-1NNA Rigid - 50|, Interleave W1, sibling same side |Δ|, "
    "Main branch outer frame volume proportion W1 (the smaller, the better); ’Beyond noise band’ = paired Wilcoxon two-sided p < 0.05 and median direction of difference favoring the seed pair; "
    "’’No significant variation’ = gradual branch W1/IQR mean shows no significant variation across any primary anatomy (same test), L1 is inapplicable due to topological sharing, replication rate is inapplicable at selection stage (condT) and determined by P4’s J4 check."
    "When both A1 and A2 are retained, select 1-SE between them (consider A1 as simpler).",
    "R11 D shows significant effect on V but winner is significantly worse on L2 → record ’conflict, no winner’, main framework takes L2 point estimate and annotate NOT VERIFIED (same as non-significant treatment)."
    "One side fails maturity qualification → conclusion INCOMPLETE, opponent not declared winner; one side fails other validation → the other side gains eligibility as main framework (not significant victory).",
    "R12 Anatomy validation applies only during current term (P5b); D to V applies only for description. Current term itself is only a reference; its S6/J4 is only described.",
    "R13 Mean difference seed interval = percentile 95% interval from with-replacement resampling (B = 10000, seed 20261022) of arm seeds; Cliff δ = P(A > B) − P(A < B).",
    "R15 Val stage (--stage val): seed s ∈ {200..206}; no P3/P4; freeze config and train stage validation decisions given by frozen / train_gate_status; primary key of the chain output via g4_eval gen-val formula"
    "(Reference = Val, same <anatomy>.json[<collection>].P1a.acc); L2 suite is only implemented on Train sel_ref, L2 is not applicable during Val; conclusion is reported but does not alter selection.",
    "R16 condT’s M = 4 samples with 4 generation directories (one per m, in m order) passed to g5_eval_l2 eval --gen-dir; all arms (including current) use the same transmission method."
    "Reason: When multiple directories are involved, the point cloud sampling seed uses ’sid@directory_index’, differing from the single directory case, leading to sampling level variations in L2-1NNA (ES is unaffected as bits remain identical).",
    "R14 Mann–Whitney using scipy.stats.mannwhitneyu(method=’exact’, alternative=’two-sided’), U = min(U1, n1·n2 − U1); significant when U ≤ 8 for 7 vs. 7"
    "(Equivalent to exact two-sided p ≤ 0.038); when seed number is not 7 vs 7 (only in dry run) use exact p < 0.05 and note.",
]

MANIFEST_DOC = """{"list":[]}:
{ "label": str, "synthetic": bool, "incumbent": "<configuration name>" }
  "configs": { "<config name>": {
      "framework": "D" | "V" | "incumbent" | "standin",
      "global_arm": "A0" | "A1" | "A2",
      "knobs": {"lambda_abs": 0|1, "eta": 0|1 (D), "l_temp": 1|0.85 (V)},
      "select": { "<s>": {"l2": "<g5_eval_l2 eval JSON>"} , ... },            # selection seed s ∈ {0..6}
      "final": { "<s>": {"chain": "<gen-sel output directory>", "chain_set": "g4_sample", "gen_dir": "<generation directory, optional for layer stream verification>"},
                          "s9": "<g5_decide s9's JSON>", "l2": "<g5_eval_l2 JSON, optional>"} , ... },   # decision for seed s ∈ {100..106}
      "extra": {"g_nn_ratio": float, "elbo_nofb": [..], "active_units_frac": float, "g_probe_ok": bool, "g_intervention_ok": bool} } },
  "pose_layout_nll": {"pose": {"<model>": sel_ref NLL, ...}, "layout": {...}},          # optional; each ≤ 2 tiers, take minimum
  "frozen": {"D": "<config_name>", "V": "<config_name>"}, "train_gate_status": {"D": "ELIGIBLE", ...}, "main_framework": "D" | "V" }
                                                                        # The last three items are only used when --stage val (determine seed changed to s ∈ {200..206})"""


# =================================================================================================
# General
# =================================================================================================
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jdump(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(p.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_js), encoding="utf-8"); tmp.replace(p)


def _js(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def fin(x):
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def r_(x, d=4):
    return None if not fin(x) else round(float(x), d)


def scipy_ver():
    import scipy
    return scipy.__version__


# =================================================================================================
# ref-prep / s9 (baselines interpreter; using g1_eval measurement indices and dist_to_train)
# =================================================================================================
def _ctx():
    import g1_eval as V
    import gen_eval as E
    import g0_common as G
    return V, E, G


def nn_rows(V, c, keys, an, workers):
    """→ (d_all, d_g1): distance from each entry to the nearest neighbor in the entire anatomy training set (excluding itself) / nearest neighbor in G1 training set; NaN for invalid entries. Same as g12_eval.s9_of."""
    import g0_common as G
    tr_all = G.by_anat("Train")[an]; g1tr = set(jload(OUT1 / "split.json")["train"][an]); col_g1 = np.array([u in g1tr for u in tr_all])
    Dt = V.dist_to_train(c, keys, tr_all, workers)
    with np.errstate(all="ignore"):
        d_all = np.where(np.isnan(Dt).all(1), np.nan, np.nanmin(np.where(np.isnan(Dt), np.inf, Dt), 1))
        d_g1 = np.where(np.isnan(Dt).all(1), np.nan, np.nanmin(np.where(np.isnan(Dt[:, col_g1]), np.inf, Dt[:, col_g1]), 1))
    return d_all, d_g1, int(len(tr_all)), int(col_g1.sum())


def s9_summary(d_all, d_g1, tcopy):
    d_all, d_g1 = np.asarray(d_all, float), np.asarray(d_g1, float); fa, fg = d_all[np.isfinite(d_all)], d_g1[np.isfinite(d_g1)]
    return dict(copy_rate=float(100 * np.mean(np.where(np.isfinite(d_all), d_all <= tcopy, False))) if len(d_all) else float("nan"),
                n=int(len(d_all)), n_measured=int(len(fa)), nn_g1train_median=float(np.median(fg)) if len(fg) else float("nan"),
                nn_g1train_q=[float(q) for q in np.percentile(fg, [5, 25, 50, 75, 95])] if len(fg) else None)


def cmd_ref_prep(a):
    V, E, G = _ctx(); c = V.Ctx(); s = G.load_subsets(); bl = E.load_blocks(); t0 = time.time()
    kr = c.add("rsel", "cap", OUT1 / "render_select/meas", [OUT1 / "render_select/gen_real_selref"])
    out = dict(section="G5 P0 reference preparation: recompute nearest-neighbor CD and τ_copy on Train", by_anat={},
               r1p_source="outputs/repr/g1/render_select/gen_real_selref (sel_ref real geometry code, cap renderer; G1 period, not G4 / G5 rendering chain); S6 uses tau_cc = 0 (same as g4_eval gen-sel)",
               script_sha256=sha(__file__), scipy=scipy_ver())
    tr = G.by_anat("Train")
    for an in a.anat.split(","):
        t1 = time.time(); n = len(s["sel_ref"][an]); keys = [f"real_{an}_t1_{i:04d}" for i in range(n)]
        c.assert_complete({"R1p": [(kr, k) for k in keys]}, an)
        recs = [c.rec[kr][k] for k in keys]                              # The donor of true rendering record = this sel_ref case itself
        assert [r.get("donor") for r in recs] == list(s["sel_ref"][an]), f"{an}: R1′ records inconsistent order with sel_ref"
        s6 = E.validity_cascade(c.store, kr, keys, c.rec[kr], c.lim, 0.0)
        # τ_copy: R1 block (Train case) true vs R1 reconstructed CD p95 (= gen_eval.cmd_metrics._s9.tau_copy)
        trs = set(tr[an]); rt = []
        for r in bl["r1"][an]:
            assert r["uid"] in trs, f"R1 block case {r['uid']} Not in Train"
            x, y = c.store.get("real", r["uid"]), c.store.get("r1", r["uid"])
            if x is not None and y is not None and bool(x["ok"]) and bool(y["ok"]):
                rt.append(E.cd_pair(E.ok_cloud(x, "pc"), E.ok_cloud(y, "pc")))
        tcopy = float(np.percentile(rt, 95))
        d_all, d_g1, ntr, ng1 = nn_rows(V, c, [("real", u) for u in s["sel_ref"][an]], an, a.workers)
        out["by_anat"][an] = dict(n_sel_ref=n, S6_R1p=s6, tau_copy=tcopy, n_roundtrip=len(rt), n_train=ntr, n_g1train=ng1,
                                  sel_ref=dict(uid=list(s["sel_ref"][an]), d_all=d_all.tolist(), d_g1=d_g1.tolist(), **s9_summary(d_all, d_g1, tcopy)),
                                  sec=round(time.time() - t1, 1))
        print(an, "S6(+V6)", round(s6["+V6"], 2), "τ_copy", round(tcopy, 4), "sel_ref nn_g1 median", round(out["by_anat"][an]["sel_ref"]["nn_g1train_median"], 3),
              f"{time.time() - t1:.0f}s", flush=True)
    old = jload(REF_PREP)["by_anat"] if REF_PREP.exists() else {}
    out["by_anat"] = {**old, **out["by_anat"]}; out["wall_s"] = round(time.time() - t0, 1); out["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    jdump(REF_PREP, out); print("→", REF_PREP)


def cmd_s9(a):
    V, E, G = _ctx(); c = V.Ctx(); rp = jload(REF_PREP)["by_anat"]; t0 = time.time()
    kd = c.add(a.name, f"u_{a.mode}", Path(a.gen_dir) / "meas", [Path(a.gen_dir)]); rec = c.rec[kd]
    out = dict(section="G5 P0 s9: Generate sample nearest neighbor CD (replication rate / J4 / data replication check input)", gen_dir=str(a.gen_dir), mode=a.mode, by_anat={},
               script_sha256=sha(__file__), ref_prep_sha256=sha(REF_PREP))
    for an in a.anat.split(","):
        sids = sorted(k for k, r in rec.items() if r.get("an") == an)
        if not sids:
            continue
        keys = [(kd, k) for k in sids]; c.assert_complete({"gen": keys}, an)
        valid_pre = [c.pre_ok(*k) for k in keys]
        d_all, d_g1, _, _ = nn_rows(V, c, keys, an, a.workers); tc = rp[an]["tau_copy"]
        out["by_anat"][an] = dict(sid=sids, stratum=[rec[k].get("stratum") for k in sids], donor=[rec[k].get("donor") for k in sids],
                                  pre_ok=valid_pre, d_all=d_all.tolist(), d_g1=d_g1.tolist(), tau_copy=tc, **s9_summary(d_all, d_g1, tc))
        print(an, len(sids), "copy", round(out["by_anat"][an]["copy_rate"], 2), "nn_g1 median", round(out["by_anat"][an]["nn_g1train_median"], 3), flush=True)
    out["wall_s"] = round(time.time() - t0, 1); out["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); jdump(a.out, out); print("→", a.out)


# =================================================================================================
# Count part
# =================================================================================================
def mw_two_sided(x, y):
    """Two-sided Mann–Whitney: → dict(U = min(U1, U2), U1, p_exact, sig). For 7 vs. 7, sig ⇔ U ≤ 8; otherwise, sig ⇔ p < α (R14)."""
    from scipy.stats import mannwhitneyu
    x, y = np.asarray(x, float), np.asarray(y, float); n1, n2 = len(x), len(y)
    ties = len(np.unique(np.r_[x, y])) < n1 + n2
    r = mannwhitneyu(x, y, alternative="two-sided", method="asymptotic" if ties else "exact")
    U1 = float(r.statistic); U = min(U1, n1 * n2 - U1)
    sig = (U <= U_CRIT_7v7) if (n1 == 7 and n2 == 7) else bool(r.pvalue < ALPHA)
    return dict(U=U, U1=U1, n1=n1, n2=n2, p=float(r.pvalue), method="asymptotic (with branching)" if ties else "exact",
                rule="7 vs 7: U ≤ 8" if (n1 == 7 and n2 == 7) else f"Non 7 pairs 7 ({n1} vs. {n2}): p < {ALPHA}(only appears in stem run)", sig=bool(sig))


def cliff_delta(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); d = np.sign(x[:, None] - y[None, :])
    return float(d.mean())                                            # = P(x > y) − P(x < y)


def boot_mean_diff(x, y, B=BOOT_B, seed=BOOT_SEED):
    x, y = np.asarray(x, float), np.asarray(y, float); rng = np.random.default_rng(seed)
    bx = x[rng.integers(len(x), size=(B, len(x)))].mean(1); by = y[rng.integers(len(y), size=(B, len(y)))].mean(1); d = bx - by
    return dict(diff=float(x.mean() - y.mean()), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], B=B, seed=seed)


def wilcoxon_paired(d):
    """Two-sided Wilcoxon signed-rank statistic for paired difference d (a − b); all zeros → p = 1."""
    from scipy.stats import wilcoxon
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if not len(d) or not np.any(d != 0):
        return dict(n=int(len(d)), p=1.0, median_diff=float(np.median(d)) if len(d) else None, mean_diff=float(d.mean()) if len(d) else None, note="Differences are 0 or no data")
    r = wilcoxon(d)
    return dict(n=int(len(d)), p=float(r.pvalue), median_diff=float(np.median(d)), mean_diff=float(d.mean()))


def mw_less(x, y):
    """One-sided Mann-Whitney: alternative x is randomly less than y."""
    from scipy.stats import mannwhitneyu
    x, y = np.asarray(x, float), np.asarray(y, float); x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if not len(x) or not len(y):
        return dict(p=None, n_gen=int(len(x)), n_ref=int(len(y)))
    r = mannwhitneyu(x, y, alternative="less")
    return dict(p=float(r.pvalue), U=float(r.statistic), n_gen=int(len(x)), n_ref=int(len(y)), median_gen=float(np.median(x)), median_ref=float(np.median(y)))


def pooled_sd(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); n1, n2 = len(x), len(y)
    if n1 + n2 - 2 <= 0:
        return float("nan")
    v = ((n1 - 1) * (x.var(ddof=1) if n1 > 1 else 0.0) + (n2 - 1) * (y.var(ddof=1) if n2 > 1 else 0.0)) / (n1 + n2 - 2)
    return float(np.sqrt(v))


# =================================================================================================
# Read input
# =================================================================================================
_L2_CACHE = {}


def load_l2(p):
    p = str(p)
    if p not in _L2_CACHE:
        _L2_CACHE[p] = jload(ROOT / p if not Path(p).is_absolute() else p)
    return _L2_CACHE[p]


def l2_cases(paths):
    """One or more (seed) L2 JSON → {uid: dict(an, mean of ES per seed, M_min, n_seed)}, retain only 4 primary anatomy."""
    acc = {}
    for p in paths:
        js = load_l2(p)
        for u, r in js["per_case"].items():
            if r.get("an") in MAIN_AN and fin(r.get("ES")):
                x = acc.setdefault(u, dict(an=r["an"], ES=[], M=[])); x["ES"].append(float(r["ES"])); x["M"].append(int(r.get("M", 0)))
    return {u: dict(an=x["an"], ES=float(np.mean(x["ES"])), M_min=min(x["M"]), n_seed=len(x["ES"])) for u, x in acc.items()}


def l2_key(path):
    """A seed's L2 primary key: simple average (weight by case count) of all four primary anatomy in case ES."""
    cs = l2_cases([path]); E_ = [v["ES"] for v in cs.values()]
    n_by = {an: sum(1 for v in cs.values() if v["an"] == an) for an in MAIN_AN}
    return dict(key=float(np.mean(E_)) if E_ else float("nan"), n=len(E_), n_by_anat=n_by, n_M_lt_prereg=int(sum(v["M_min"] < M_PREREG for v in cs.values())))


def l2_metric(js, an, name):
    B = js["by_anat"].get(an)
    if B is None:
        return float("nan")
    acc = lambda v: v.get("acc", v.get("acc_mean"))
    try:
        if name == "ES":
            return float(B["ES"]["mean"])
        if name == "nna_centred":
            return abs(float(acc(B["L2_1NNA"]["centred"])) - 50.0)
        if name == "nna_rigid":
            return abs(float(acc(B["L2_1NNA"]["rigid"])) - 50.0)
        if name == "cross_W1":
            return float(B["crossing"]["W1"])
        if name == "sibling_absdiff":
            return float(B["sibling"]["abs_diff"])
        if name == "split_geo_vol_W1":
            return float(B["main_split"]["geo_vol"]["W1"])
        if name == "branch_W1_mean4":
            return float(B["branch_W1"]["mean4"])
    except (KeyError, TypeError, ValueError):
        return float("nan")
    raise KeyError(name)


def chain_reading(d, set_name):
    """gen-sel output directory → {anatomy: dict(P1a, dev = |P1a − 50|, S6)}."""
    out = {}
    for an in MAIN_AN + SMALL_AN:
        f = (ROOT / d if not Path(d).is_absolute() else Path(d)) / f"{an}.json"
        if not f.exists():
            continue
        js = jload(f)
        if set_name not in js:
            continue
        x = js[set_name]; p = float(x["P1a"]["acc"])
        out[an] = dict(P1a=p, dev=abs(p - 50.0), S6=float(x["S6"]["+V6"]) if "S6" in x else float("nan"), n_gen=x["P1a"].get("n_gen"),
                       n_gen_valid=x["P1a"].get("n_gen_valid"), synthetic=bool(js.get("_synthetic", False)))
    return out


def chain_key(rd):
    if not all(an in rd for an in MAIN_AN):
        return float("nan")
    return float(np.mean([rd[an]["dev"] for an in MAIN_AN]))


# =================================================================================================
# P3: Select within frame
# =================================================================================================
def n_nonsimple(knobs):
    k = 0
    if knobs.get("lambda_abs", 0) != SIMPLE["lambda_abs"]:
        k += 1
    if "eta" in knobs and knobs["eta"] != SIMPLE["eta"]:
        k += 1
    if "l_temp" in knobs and float(knobs["l_temp"]) != SIMPLE["l_temp"]:
        k += 1
    return k


def select_one_se(cands, cfgs, viol, tag):
    """cands: list of configuration names (same frame, same global arm) → 1-SE selection."""
    rows = {}
    for nm in cands:
        sel = cfgs[nm].get("select", {})
        ks = {s: l2_key(v["l2"]) for s, v in sorted(sel.items(), key=lambda t: int(t[0]))}
        vals = np.array([v["key"] for v in ks.values()], float)
        if len(vals) < PROTOCOL["thresholds"]["min_seeds_select"]:
            viol.append(f"{tag}/{nm}: selection seed {len(vals)} individual < 2")
        bad = [s for s in ks if int(s) not in SEEDS_SELECT]
        if bad:
            viol.append(f"{tag}/{nm}: selection seed {bad} not in {{0..6}}")
        n_lt = sum(v["n_M_lt_prereg"] for v in ks.values())
        if n_lt:
            viol.append(f"{tag}/{nm}: {n_lt} M < (case × seed) {M_PREREG}")
        se = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) >= 2 else float("nan")
        rows[nm] = dict(knobs=cfgs[nm].get("knobs", {}), n_nonsimple=n_nonsimple(cfgs[nm].get("knobs", {})), seeds=list(ks), per_seed=[v["key"] for v in ks.values()],
                        mean=float(vals.mean()) if len(vals) else float("nan"), se=se, n_cases=[v["n"] for v in ks.values()])
    seedsets = {tuple(r["seeds"]) for r in rows.values()}
    if len(seedsets) > 1:
        viol.append(f"{tag}: The selected seeds differ across configurations {sorted(seedsets)}")
    ok = {k: v for k, v in rows.items() if fin(v["mean"])}
    if not ok:
        return dict(rows=rows, chosen=None, note="No available configuration")
    best = min(ok, key=lambda k: ok[k]["mean"]); se_b = ok[best]["se"]; thr = ok[best]["mean"] + (se_b if fin(se_b) else 0.0)
    within = [k for k, v in ok.items() if v["mean"] <= thr + 1e-12]
    chosen = min(within, key=lambda k: (ok[k]["n_nonsimple"], ok[k]["mean"]))
    return dict(rows=rows, best=best, threshold=thr, within_1se=within, chosen=chosen,
                note="1-SE: candidate = mean ≤ optimal mean + optimal seed SE; among candidates, the tier with fewest non-simple tiers; tie-breaker: smaller mean" + ("" if fin(se_b) else "(Optimal has only 1 seed, SE cannot be estimated, set to 0 — protocol deviation)"))


def global_retention(fw, chosen_by_arm, cfgs, viol):
    """§1.5 Retention Rule: A1 / A2 (each selecting 1-SE configuration) paired with A0 by seed matching."""
    if "A0" not in chosen_by_arm:
        return dict(applicable=False, note="No A0 configuration", final_arm=None)
    a0 = chosen_by_arm["A0"]; res = {}
    for arm in ("A1", "A2"):
        if arm not in chosen_by_arm:
            continue
        x = chosen_by_arm[arm]; sx, s0 = cfgs[x].get("select", {}), cfgs[a0].get("select", {}); common = sorted(set(sx) & set(s0), key=int)
        r = dict(config=x, vs=a0, seeds=common)
        if len(common) < PROTOCOL["thresholds"]["min_seeds_global"]:
            r.update(retained=False, status="INCOMPLETE", note=f"shared seed {len(common)} if count < 7: retain = False")
            viol.append(f"{fw}/{arm}: Global arm preservation rule’s common seed {len(common)} < 7"); res[arm] = r; continue
        by_an = {}
        for an in MAIN_AN:
            mets = {}
            for m in GLOBAL_L2 + ("branch_W1_mean4",):
                d = np.array([l2_metric(load_l2(sx[s]["l2"]), an, m) - l2_metric(load_l2(s0[s]["l2"]), an, m) for s in common])
                w = wilcoxon_paired(d); better = bool(w["p"] < ALPHA and w["median_diff"] is not None and w["median_diff"] < 0)
                worse = bool(w["p"] < ALPHA and w["median_diff"] is not None and w["median_diff"] > 0)
                mets[m] = dict(**w, better=better, worse=worse)
            nb = sum(mets[m]["better"] for m in GLOBAL_L2)
            by_an[an] = dict(metrics=mets, n_better=nb, pass_=nb >= 2, branch_W1_worse=mets["branch_W1_mean4"]["worse"])
        c1 = sum(v["pass_"] for v in by_an.values()) >= 3; c2 = not any(v["branch_W1_worse"] for v in by_an.values())
        r.update(by_anat=by_an, cond_ge3_anat=c1, cond_no_branchW1_worse=c2, L1="Not applicable (topological layer sharing)", copy_rate="Not applicable (selection stage is condT; checked by P4 J4)",
                 retained=bool(c1 and c2), status="decision")
        res[arm] = r
    kept = [arm for arm in ("A1", "A2") if res.get(arm, {}).get("retained")]
    if not kept:
        final = "A0"; why = "A1 / A2 neither meet retention criteria: global vector is reported only as interpolation capability"
    elif len(kept) == 1:
        final = kept[0]; why = f"{kept[0]} retained"
    else:
        m = {arm: np.mean([l2_key(v["l2"])["key"] for v in cfgs[chosen_by_arm[arm]]["select"].values()]) for arm in kept}
        se = {arm: np.std([l2_key(v["l2"])["key"] for v in cfgs[chosen_by_arm[arm]]["select"].values()], ddof=1) / np.sqrt(len(cfgs[chosen_by_arm[arm]]["select"])) for arm in kept}
        b = min(kept, key=lambda k: m[k]); final = "A1" if m["A1"] <= m[b] + se[b] else b; why = "A1, A2 are retained: 1-SE takes (A1 is simpler)"
    return dict(applicable=True, by_arm=res, final_arm=final, final_config=chosen_by_arm.get(final), note=why)


# =================================================================================================
# P4: Validation Check
# =================================================================================================
def gates(nm, cfg, ref, viol):
    fw, arm = cfg.get("framework"), cfg.get("global_arm", "A0"); fs = cfg.get("final", {}); thr = PROTOCOL["thresholds"]
    out = dict(config=nm, framework=fw, global_arm=arm, by_anat={}, small_anat={})
    chains = {s: chain_reading(v["chain"], v.get("chain_set", "g4_sample")) for s, v in fs.items() if v.get("chain")}
    s9s = {s: jload(ROOT / v["s9"] if not Path(v["s9"]).is_absolute() else v["s9"]) for s, v in fs.items() if v.get("s9")}
    for an in MAIN_AN + SMALL_AN:
        g = {}
        # S6
        s6 = [c[an]["S6"] for c in chains.values() if an in c]
        if s6 and an in ref:
            r1 = ref[an]["S6_R1p"]["+V6"]; v = float(np.mean(s6)); g["S6"] = dict(value=v, per_seed=s6, R1p=r1, threshold=thr["S6_ratio"] * r1, ok=bool(v >= thr["S6_ratio"] * r1))
        else:
            g["S6"] = dict(ok=None, status="MISSING (no complete chain read)")
        # J4 and data replication
        rows = [x["by_anat"][an] for x in s9s.values() if an in x["by_anat"]]
        if rows and an in ref:
            sr = ref[an]["sel_ref"]; cr = float(np.mean([x["copy_rate"] for x in rows])); dg = np.concatenate([np.asarray(x["d_g1"], float) for x in rows])
            med = float(np.nanmedian(dg)) if np.isfinite(dg).any() else float("nan"); ratio = med / sr["nn_g1train_median"] if sr["nn_g1train_median"] else float("nan")
            g["J4"] = dict(copy_rate=cr, copy_ok=bool(cr <= thr["copy_rate_max"]), nn_g1train_median=med, nn_g1train_median_sel_ref=sr["nn_g1train_median"],
                           ratio=ratio, ratio_ok=bool(fin(ratio) and ratio >= thr["nn_ratio_min"]), tau_copy=ref[an]["tau_copy"])
            g["J4"]["ok"] = bool(g["J4"]["copy_ok"] and g["J4"]["ratio_ok"])
            tests = [mw_less(x["d_g1"], sr["d_g1"]) for x in rows]; ps = [t["p"] for t in tests if t["p"] is not None]
            pm = float(np.median(ps)) if ps else None
            g["data_copy"] = dict(per_seed=tests, p_median=pm, ok=None if pm is None else bool(pm >= ALPHA),
                                  rule="One-sided Mann-Whitney test (alternative: smaller nearest-neighbor CD from generated samples to G1 training cases). Fail if median p across seeds < 0.05")
        else:
            g["J4"] = dict(ok=None, status="MISSING (no s9 input)"); g["data_copy"] = dict(ok=None, status="MISSING (no s9 input)")
        (out["by_anat"] if an in MAIN_AN else out["small_anat"])[an] = g
    # Anatomy Summary (R5)
    agg = {}
    for k in ("S6", "J4", "data_copy"):
        v = [out["by_anat"][an][k]["ok"] for an in MAIN_AN]
        agg[k] = dict(ok=None if any(x is None for x in v) else bool(all(v)), status=("MISSING" if any(x is None for x in v) else ("PASS" if all(v) else "FAIL")),
                      failed_anat=[an for an in MAIN_AN if out["by_anat"][an][k]["ok"] is False])
    ex = cfg.get("extra", {}) or {}
    # g ratio in space (A2)
    if arm == "A2":
        x = ex.get("g_nn_ratio"); agg["g_space"] = dict(ok=None, status="MISSING") if x is None else dict(value=x, ok=bool(x >= thr["g_nn_ratio_min"]), status="PASS" if x >= thr["g_nn_ratio_min"] else "FAIL")
    else:
        agg["g_space"] = dict(ok=True, status="Not applicable (non-A2)")
    # Maturity
    if fw == "V":
        el, au = ex.get("elbo_nofb"), ex.get("active_units_frac")
        if el is None or au is None:
            agg["maturity"] = dict(ok=None, status="MISSING")
        else:
            el = np.asarray(el, float); e_ok = bool(len(el) >= 2 and np.isfinite(el).all() and el[-1] < el[0]); a_ok = bool(au >= thr["active_units_min"])
            agg["maturity"] = dict(elbo_finite_decreasing=e_ok, active_units_frac=au, active_ok=a_ok, ok=bool(e_ok and a_ok), status="PASS" if (e_ok and a_ok) else "FAIL")
        if arm == "A2":
            gp = ex.get("g_probe_ok"); agg["g_probe"] = dict(ok=None, status="MISSING") if gp is None else dict(ok=bool(gp), status="PASS" if gp else "FAIL")
    else:
        agg["maturity"] = dict(ok=True, status="Not applicable (non-V)")
    if fw == "D" and arm == "A2":
        gi = ex.get("g_intervention_ok"); agg["g_intervention"] = dict(ok=None, status="MISSING") if gi is None else dict(ok=bool(gi), status="PASS" if gi else "FAIL")
    elif fw not in ("D", "V"):
        agg["g_intervention"] = dict(ok=True, status="Not applicable (stand-in / current)")
    else:
        agg["g_intervention"] = dict(ok=True, status="Not applicable (non-D-A2)")
    immature_keys = ("maturity", "g_probe", "g_intervention")
    fails = [k for k, v in agg.items() if v.get("ok") is False]; missing = [k for k, v in agg.items() if v.get("ok") is None]
    if not fails and not missing:
        st = "ELIGIBLE"
    elif any(k in immature_keys for k in fails + missing) or missing:
        st = "INCOMPLETE"
    else:
        st = "INELIGIBLE"
    out.update(summary=agg, failed=fails, missing=missing, status=st,
               note="INCOMPLETE = ineligible due to immaturity or missing input; not counted as opponent win; INELIGIBLE = gate validation failed elsewhere")
    return out


# =================================================================================================
# P5 / P5b: comparison
# =================================================================================================
def final_chain(cfg):
    fs = cfg.get("final", {}); seeds = sorted(fs, key=int); rd = {s: chain_reading(fs[s]["chain"], fs[s].get("chain_set", "g4_sample")) for s in seeds if fs[s].get("chain")}
    return rd


def l2_pair(cfg_a, cfg_b):
    pa = [v["l2"] for v in cfg_a.get("final", {}).values() if v.get("l2")]; pb = [v["l2"] for v in cfg_b.get("final", {}).values() if v.get("l2")]
    if not pa or not pb:
        return dict(status="MISSING", note="Determine seed has no L2 input", p=None)
    A, B = l2_cases(pa), l2_cases(pb); u = sorted(set(A) & set(B))
    d = np.array([A[k]["ES"] - B[k]["ES"] for k in u]); w = wilcoxon_paired(d)
    ea, eb = float(np.mean([A[k]["ES"] for k in u])), float(np.mean([B[k]["ES"] for k in u]))
    return dict(status="OK", n_common=len(u), dropped_a=len(A) - len(u), dropped_b=len(B) - len(u), ES_a=ea, ES_b=eb, skill_a_vs_b=1 - ea / eb,
                n_l2_seeds_a=len(pa), n_l2_seeds_b=len(pb), M_min_a=min(A[k]["M_min"] for k in u) if u else None, M_min_b=min(B[k]["M_min"] for k in u) if u else None, **w,
                a_sig_better=bool(w["p"] < ALPHA and w["mean_diff"] is not None and w["mean_diff"] < 0),
                a_sig_worse=bool(w["p"] < ALPHA and w["mean_diff"] is not None and w["mean_diff"] > 0))


def check_streams(cfg_names, cfgs, viol, tag):
    """The stratum (and donor, if any) of arms under the same seed must be consistent."""
    seeds = set.intersection(*[set(cfgs[n].get("final", {})) for n in cfg_names]) if cfg_names else set()
    rep = {}
    for s in sorted(seeds, key=int):
        sig = {}
        for n in cfg_names:
            gd = cfgs[n]["final"][s].get("gen_dir")
            if not gd:
                continue
            rows = {}
            for f in sorted((ROOT / gd).glob("samples_s*.jsonl")):
                for line in open(f, encoding="utf-8"):
                    if line.strip():
                        r = json.loads(line); rows[r["sid"].split("_t")[0] + "_" + r["sid"].rsplit("_", 1)[-1]] = (r.get("stratum"), r.get("donor"))
            sig[n] = rows
        if len(sig) >= 2:
            names = list(sig); a0 = sig[names[0]]; bad = 0
            for n in names[1:]:
                for k, (st, dn) in sig[n].items():
                    if k not in a0 or a0[k][0] != st or (a0[k][1] is not None and dn is not None and a0[k][1] != dn):
                        bad += 1
            rep[s] = dict(compared=names, n_mismatch=bad)
            if bad:
                viol.append(f"{tag} seed {s}: {bad} Layered flow / donor inconsistency in a sample")
    return rep


def compare_chain(rd_a, rd_b):
    ka = [chain_key(rd_a[s]) for s in sorted(rd_a, key=int)]; kb = [chain_key(rd_b[s]) for s in sorted(rd_b, key=int)]
    na, nb = sum(not fin(x) for x in ka), sum(not fin(x) for x in kb)
    ka, kb = np.array([x for x in ka if fin(x)]), np.array([x for x in kb if fin(x)])
    if len(ka) < 1 or len(kb) < 1:
        return dict(status="MISSING")
    out = dict(status="OK", n_nan_a=na, n_nan_b=nb, key_a=ka.tolist(), key_b=kb.tolist(), mean_a=float(ka.mean()), mean_b=float(kb.mean()), cliff_delta_a_vs_b=cliff_delta(ka, kb),
               mean_diff_ci=boot_mean_diff(ka, kb))
    out["mw"] = mw_two_sided(ka, kb) if (len(ka) >= 2 and len(kb) >= 2) else dict(sig=False, note="Less than 2 seeds, cannot be tested")
    return out


def small_guards(rd_c, rd_i):
    out = {}
    for an in SMALL_AN:
        c = np.array([rd_c[s][an]["dev"] for s in rd_c if an in rd_c[s]]); i = np.array([rd_i[s][an]["dev"] for s in rd_i if an in rd_i[s]])
        if not len(c) or not len(i):
            out[an] = dict(ok=None, status="MISSING"); continue
        sd = pooled_sd(c, i); lim = PROTOCOL["thresholds"]["small_guard_k_pooled_sd"] * sd if fin(sd) else float("nan")
        diff = float(c.mean() - i.mean())
        out[an] = dict(mean_cand=float(c.mean()), mean_inc=float(i.mean()), diff=diff, pooled_sd=sd, limit=lim,
                       ok=None if not fin(lim) else bool(diff <= lim), status=("MISSING (merged SD cannot be estimated: seed < 2)" if not fin(lim) else ("PASS" if diff <= lim else "FAIL")))
    return out


def cmd_decide(a):
    man = jload(a.manifest); cfgs = man["configs"]; viol = []; t0 = time.time()
    ref = jload(REF_PREP)["by_anat"]; synthetic = bool(man.get("synthetic", False)); inc = man.get("incumbent")
    res = dict(section="G5 determination (§82.42.70 P3–P5b)", label=man.get("label"), synthetic=synthetic, dry_run=bool(a.dry_run),
               manifest=str(a.manifest), manifest_sha256=sha(a.manifest), script_sha256=sha(__file__), ref_prep_sha256=sha(REF_PREP), scipy=scipy_ver(),
               resolutions=RESOLUTIONS, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    if synthetic:
        res["WARNING"] = "Synthetic data (bootstrap resampling and artificial translations) for checking the statistics code only. Do not cite these values"
    val = a.stage == "val"; seeds_exp = SEEDS_VAL if val else SEEDS_FINAL
    res["stage"] = a.stage
    if val:
        res["VAL_NOTE"] = ("Val read once: D, V, current in use 7 seeds (s ∈ {200..206}), same script; evidence level 5; Val has been adaptively reused (9th generation read); "
                           "Val does not change the selection (frozen configuration taken from list frozen), reverses as reported. L2 suite is only implemented on Train sel_ref; L2 is not applicable during Val phase (R15)")
    # -- Posture / Layout tier: select by negative log-likelihood of sel_ref (at most 2 tiers per model family) --
    pl = {}
    for layer, cands in (man.get("pose_layout_nll") or {}).items():
        if len(cands) > 2:
            viol.append(f"Posture / Layout Layer {layer}: model family {len(cands)} tier > 2")
        best = min(cands, key=lambda k: cands[k]) if cands else None
        pl[layer] = dict(nll=cands, chosen=best, rule="sel_ref negative log-likelihood minimization")
    res["pose_layout"] = pl or dict(status="Not applicable (the list has no pose_layout_nll input)")
    # -- Select within P3 framework --
    p3 = {}; frozen = {}
    for fw in ("D", "V", "standin") if not val else ():
        names = [n for n, c in cfgs.items() if c.get("framework") == fw]
        if not names:
            continue
        by_arm = {}
        for arm in ("A0", "A1", "A2"):
            cand = [n for n in names if cfgs[n].get("global_arm", "A0") == arm and cfgs[n].get("select")]
            if cand:
                by_arm[arm] = select_one_se(cand, cfgs, viol, f"{fw}/{arm}")
        chosen = {arm: r["chosen"] for arm, r in by_arm.items() if r.get("chosen")}
        gr = global_retention(fw, chosen, cfgs, viol) if len(chosen) > 1 else dict(applicable=False, final_arm=next(iter(chosen), None),
                                                                                   final_config=next(iter(chosen.values()), None), note="Only one global arm")
        p3[fw] = dict(knob_selection=by_arm, global_arm=gr)
        fc = gr.get("final_config")
        if fc is None and not chosen:                                     # Configuration without a selection phase (e.g., only given judgment seed): unique configuration directly freezes
            only = [n for n in names if cfgs[n].get("final")]
            fc = only[0] if len(only) == 1 else None
        frozen[fw] = fc
    if val:
        frozen = dict(man.get("frozen") or {}); p3 = dict(status="Val stage not selected: freeze configuration taken from list frozen")
        if not frozen:
            raise SystemExit("Val stage must be listed with frozen (from Train stage decision.json’s frozen)")
    res["P3"] = p3; res["frozen"] = frozen
    # ---- P4 Qualification Validation ----
    p4 = {}
    if val:                                                               # Val does not alter selection: gate conclusion carries over from train phase (train_gate_status)
        st = man.get("train_gate_status") or {}
        for fw, nm in frozen.items():
            p4[fw] = dict(config=nm, status=st.get(fw, "MISSING"), summary={}, by_anat={}, small_anat={}, note="Reuse the validation conclusion from the Train stage")
    else:
        for fw, nm in frozen.items():
            if nm:
                p4[fw] = gates(nm, cfgs[nm], ref, viol)
        if inc:
            p4["incumbent (descriptive only)"] = gates(inc, cfgs[inc], ref, viol)
    res["P4"] = p4
    # ---- seed rule verification ----
    arms_final = [n for n in list(frozen.values()) + ([inc] if inc else []) if n]
    for n in arms_final:
        ss = sorted(cfgs[n].get("final", {}), key=int)
        if tuple(int(s) for s in ss) != seeds_exp:
            viol.append(f"{n}: decision seed {ss} ≠ {{{seeds_exp[0]}..{seeds_exp[-1]}}}")
    res["streams"] = check_streams(arms_final, cfgs, viol, "stratified stream")
    # ---- P5 D vs V ----
    p5 = dict(status="Not applicable (missing D or V)")
    if frozen.get("D") and frozen.get("V"):
        d, v = frozen["D"], frozen["V"]; sd, sv = p4["D"]["status"], p4["V"]["status"]
        cc = compare_chain(final_chain(cfgs[d]), final_chain(cfgs[v])); lp = l2_pair(cfgs[d], cfgs[v]) if not val else dict(status="Not applicable (Val)", p=None)
        p5 = dict(D=d, V=v, gate_status=dict(D=sd, V=sv), chain=cc, L2=lp)
        if "INCOMPLETE" in (sd, sv):
            p5.update(outcome="INCOMPLETE", main_framework=None, note="One party fails due to immaturity or invalid input: do not declare the other party win")
        elif sd == "INELIGIBLE" and sv == "INELIGIBLE":
            p5.update(outcome="Neither side is qualified", main_framework=None)
        elif sd == "INELIGIBLE" or sv == "INELIGIBLE":
            mf = "V" if sd == "INELIGIBLE" else "D"; p5.update(outcome=f"{mf} Due to qualification becoming the main framework (the other side’s validation fails; not a significant victory)", main_framework=mf)
        else:
            sig = cc.get("mw", {}).get("sig", False)
            l2_pt = None if lp["status"] != "OK" else ("D" if lp["ES_a"] < lp["ES_b"] else "V")
            if "U" not in cc.get("mw", {}):
                p5.update(outcome="Chain not verifiable (insufficient seeds or missing readings); main frame taken by L2 point estimation (NOT VERIFIED)", main_framework=l2_pt, verified=False)
            elif val:
                w = "D" if cc["mean_a"] < cc["mean_b"] else "V"
                p5.update(outcome=(f"Val reading: {w} The whole chain performs significantly better" if sig else "Val reading: no significant difference across the entire chain") + "(L2 is not applicable in Val; only reported, no selection change)",
                          main_framework=None, val_direction=w if sig else None)
            elif sig:
                w = "D" if cc["mean_a"] < cc["mean_b"] else "V"
                worse = None if lp["status"] != "OK" else (lp["a_sig_worse"] if w == "D" else lp["a_sig_better"])
                if worse is None:
                    p5.update(outcome=f"Clearly connected ({w} Better), L2 gate input missing → winner NOT VERIFIED", main_framework=w, verified=False)
                elif worse:
                    p5.update(outcome="Conflict: Significant across the chain but winner is significantly worse on L2 → no winner; main frame takes L2 point estimate (NOT VERIFIED)", main_framework=l2_pt, verified=False)
                else:
                    p5.update(outcome=f"{w} significantly better (full chain U ≤ 8, L2 gate passed)", main_framework=w, verified=True)
            else:
                p5.update(outcome="No significant difference; main frame is taken as point estimate of L2 primary key (NOT VERIFIED)", main_framework=l2_pt, verified=False)
    res["P5"] = p5
    # ---- P5b for current ----
    p5b = dict(status="Not applicable (no current or master frame)")
    cand_fw = p5.get("main_framework") if frozen.get("D") and frozen.get("V") else next((fw for fw in ("D", "V", "standin") if frozen.get(fw)), None)
    if val:
        cand_fw = man.get("main_framework")                                  # Val: Main framework takes the judgment from the Train stage (as listed), and is not altered by Val
    if inc and cand_fw and frozen.get(cand_fw):
        cn = frozen[cand_fw]; rc, ri = final_chain(cfgs[cn]), final_chain(cfgs[inc])
        cc = compare_chain(rc, ri); lp = l2_pair(cfgs[cn], cfgs[inc]) if not val else dict(status="Not applicable (Val)", p=None); sg = small_guards(rc, ri)
        testable = cc.get("status") == "OK" and "U" in cc.get("mw", {})
        chain_ok = None if not testable else bool(cc["mw"]["sig"] and cc["mean_a"] < cc["mean_b"])
        l2_ok = (True if val else None) if lp["status"] != "OK" else bool(lp["a_sig_better"])          # Val: L2 not applicable, no conclusion entered in Val report
        g_ok = None if any(v["ok"] is None for v in sg.values()) else all(v["ok"] for v in sg.values())
        elig = p4.get(cand_fw, {}).get("status"); e_ok = None if elig == "INCOMPLETE" else (elig == "ELIGIBLE")
        parts = dict(chain=chain_ok, L2=l2_ok, small_guards=g_ok, eligibility=e_ok)
        if val:
            oc = "Val reading: " + ("Candidate pipeline significantly outperforms the incumbent" if chain_ok else ("No significant improvement over the incumbent" if chain_ok is False else "The entire chain cannot be verified")) + "(Report only, do not alter conclusions; L2 not applicable)"
        elif all(v is True for v in parts.values()):
            oc = "G5 significantly outperforms the current model"
        elif any(v is False for v in parts.values()):
            oc = "G5 not significantly better than current → record negative result, generate retain G4 (swap v3 topology)"
        else:
            oc = "Unable to determine (input missing or immature): " + ", ".join(k for k, v in parts.items() if v is None) + ")"
        p5b = dict(candidate=cn, incumbent=inc, chain=cc, L2=lp, small_guards=sg, chain_sig_better=chain_ok, L2_sig_better=l2_ok, guards_ok=g_ok, candidate_gate_status=elig,
                   parts=parts, outcome=oc, failed=[k for k, v in parts.items() if v is False], missing=[k for k, v in parts.items() if v is None])
    res["P5b"] = p5b
    for tag, blk in (("P5", p5), ("P5b", p5b)):
        c_ = blk.get("chain") or {}
        if c_.get("n_nan_a") or c_.get("n_nan_b"):
            viol.append(f"{tag}: The main key of the entire chain has missing seed readings ({c_.get('n_nan_a')} / {c_.get('n_nan_b')}), excluded")
    res["protocol_violations"] = viol
    res["verdict_valid"] = bool(not viol and not synthetic and not a.dry_run)
    res["wall_s"] = round(time.time() - t0, 1)
    out = Path(a.out); jdump(out / "decision.json", res); (out / "decision.md").write_text(md(res), encoding="utf-8")
    print("→", out / "decision.json"); print(json.dumps(dict(frozen=frozen, P4={k: v["status"] for k, v in p4.items()}, P5=p5.get("outcome"), P5b=p5b.get("outcome"),
                                                       n_violations=len(viol)), ensure_ascii=False))


# =================================================================================================
# markdown
# =================================================================================================
def f_(x, d=2):
    return "—" if not fin(x) else f"{float(x):.{d}f}"


def md(r):
    L = [f"# G5 Determination: {r.get('label')}", ""]
    if r.get("synthetic"):
        L += [f"> **{r['WARNING']}**", ""]
    if r.get("dry_run"):
        L += ["Dry run (P0): Input is a stand-in for G4 existing products; evaluation is meaningless; only verify code paths.", ""]
    L += [f"- script sha256 {r['script_sha256'][:12]}...; list {r['manifest']} ({r['manifest_sha256'][:12]}…); scipy {r['scipy']}; {r['time']}",
          f"- Validate effective: {'yes' if r['verdict_valid'] else 'no'}; protocol deviation {len(r['protocol_violations'])} records", ""]
    if r.get("VAL_NOTE"):
        L += [f"> {r['VAL_NOTE']}", ""]
    L += ["## Attitude / Layout Layer", "", json.dumps(r.get("pose_layout"), ensure_ascii=False), "", "## Select within P3 framework", ""]
    for fw, x in (r["P3"].items() if "status" not in r["P3"] else []):
        for arm, s in x["knob_selection"].items():
            L += [f"### {fw} / {arm}", "", "| configuration | settings | nontrivial setting | Various seeds L2 primary key | mean | SE |", "|---|---|---|---|---|---|"]
            for nm, row in s["rows"].items():
                L.append(f"| {nm}{' ★' if nm == s.get('chosen') else ''} | {json.dumps(row['knobs'], ensure_ascii=False)} | {row['n_nonsimple']} | "
                         f"{', '.join(f_(v, 3) for v in row['per_seed'])} | {f_(row['mean'], 3)} | {f_(row['se'], 3)} |")
            L += ["", f"best {s.get('best')}, threshold {f_(s.get('threshold'), 3)}, 1-SE internal {s.get('within_1se')}, Select **{s.get('chosen')}**", ""]
        g = x["global_arm"]
        L += [f"global arm: {g.get('final_arm')} ({g.get('note')})", ""]
        for arm, rr in (g.get("by_arm") or {}).items():
            L.append(f"- {arm} For A0: {rr.get('status')}; retained {rr.get('retained')}; " + ("; ".join(f"{an} better {v['n_better']} items" for an, v in rr.get("by_anat", {}).items()) or rr.get("note", "")))
        L.append("")
    L += ["## P4 Qualification Validation (4 main anatomies checked one by one; minor anatomies described only)", "", "| arm | status | S6 | J4 | data copying | g space | maturity | g intervention / probe |", "|---|---|---|---|---|---|---|---|"]
    for k, g in r["P4"].items():
        s = g["summary"]; st = lambda q: s.get(q, {}).get("status", "—")
        if not s:
            L.append(f"| {k} ({g['config']}) | {g['status']} ({g.get('note', '')}) | | | | | | |"); continue
        L.append(f"| {k} ({g['config']}) | {g['status']} | {st('S6')} | {st('J4')} | {st('data_copy')} | {st('g_space')} | {st('maturity')} | {st('g_intervention')} {st('g_probe') if 'g_probe' in s else ''} |")
    L += ["", "| arm | anatomy | S6 / threshold | Copy rate % | nearest-neighbor ratio | Data replication p (median of seeds) |", "|---|---|---|---|---|---|"]
    for k, g in r["P4"].items():
        for an, x in {**g["by_anat"], **g["small_anat"]}.items():
            s6, j4, dc = x["S6"], x["J4"], x["data_copy"]
            L.append(f"| {k} | {an}{'' if an in MAIN_AN else '(Description)'} | {f_(s6.get('value'), 1)} / {f_(s6.get('threshold'), 1)} | {f_(j4.get('copy_rate'), 2)} | "
                     f"{f_(j4.get('ratio'), 3)} | {f_(dc.get('p_median'), 4)} |")
    L += ["", "## P5 D vs V", ""]
    p5 = r["P5"]
    if "chain" in p5:
        c = p5["chain"]; mw = c.get("mw", {})
        L += [f"- Main key for entire chain (for various seeds) D {[round(x, 2) for x in c.get('key_a', [])]}, V {[round(x, 2) for x in c.get('key_b', [])]}",
              f"- U = {f_(mw.get('U'), 1)} ({mw.get('rule')}), p = {f_(mw.get('p'), 4)}, significant {mw.get('sig')}; Cliff δ(D, V) = {f_(c.get('cliff_delta_a_vs_b'), 3)}; "
              f"Mean difference D − V = {f_(c.get('mean_diff_ci', {}).get('diff'), 2)}, Seed bootstrap 95% interval {[round(x, 2) for x in c.get('mean_diff_ci', {}).get('ci95', [])]}",
              f"- L2 gate: {p5['L2'].get('status')}, ES D {f_(p5['L2'].get('ES_a'), 2)} / V {f_(p5['L2'].get('ES_b'), 2)}, p = {f_(p5['L2'].get('p'), 4)}"]
    L += [f"- Conclusion: **{p5.get('outcome', p5.get('status'))}; main frame {p5.get('main_framework')}", "", "## P5b for current", ""]
    b = r["P5b"]
    if "chain" in b:
        c = b["chain"]; mw = c.get("mw", {})
        L += [f"- candidate {b['candidate']} vs. incumbent {b['incumbent']}: mean of primary keys of entire chain {f_(c.get('mean_a'), 2)} vs. {f_(c.get('mean_b'), 2)}; U = {f_(mw.get('U'), 1)}, p = {f_(mw.get('p'), 4)}, "
              f"significantly better {b['chain_sig_better']}; Cliff δ = {f_(c.get('cliff_delta_a_vs_b'), 3)}; mean difference interval {[round(x, 2) for x in c.get('mean_diff_ci', {}).get('ci95', [])]}",
              f"- L2: {b['L2'].get('status')}, ES {f_(b['L2'].get('ES_a'), 2)} vs. {f_(b['L2'].get('ES_b'), 2)}, skill score {f_(b['L2'].get('skill_a_vs_b'), 4)}, p = {f_(b['L2'].get('p'), 4)}, significantly better {b['L2_sig_better']}",
              "- Small anatomy validation check: " + "; ".join(f"{an} difference {f_(v.get('diff'), 2)} / limit {f_(v.get('limit'), 2)} {v.get('status')}" for an, v in b["small_guards"].items())]
    L += [f"- Conclusion: **{b.get('outcome', b.get('status'))}**", "", "Protocol deviation", ""] + ([f"- {x}" for x in r["protocol_violations"]] or ["- none"])
    L += ["", "Method for unspecified locations (RESOLUTIONS)", ""] + [f"- {x}" for x in r["resolutions"]]
    return "\n".join(L) + "\n"


# =================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__ + "\n" + MANIFEST_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ref-prep"); s.add_argument("--workers", type=int, default=32); s.add_argument("--anat", default="airway,cerebral,pulmonary,coronary,liver,aorta,mesenteric")
    s = sub.add_parser("s9"); s.add_argument("--gen-dir", required=True); s.add_argument("--mode", default="sample"); s.add_argument("--name", required=True)
    s.add_argument("--out", required=True); s.add_argument("--workers", type=int, default=32); s.add_argument("--anat", default="airway,cerebral,pulmonary,coronary,liver,aorta,mesenteric")
    s = sub.add_parser("decide"); s.add_argument("--manifest", required=True); s.add_argument("--out", required=True); s.add_argument("--dry-run", action="store_true")
    s.add_argument("--stage", default="train", choices=["train", "val"])
    a = ap.parse_args()
    dict(**{"ref-prep": cmd_ref_prep, "s9": cmd_s9, "decide": cmd_decide})[a.cmd](a)


if __name__ == "__main__":
    main()
