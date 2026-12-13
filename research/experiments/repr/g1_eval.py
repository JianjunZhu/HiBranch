#!/usr/bin/env python3
"""Reference cohorts, morphology measurements and inter-set distance matrices."""
import argparse, hashlib, json, math, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import g0_common as G                                                               # noqa: E402
import gen_eval as E                                                                # noqa: E402

OUT1 = ROOT / "outputs/repr/g1"
ARMS = {"main": OUT1 / "main_full", "abl": OUT1 / "abl_anc"}
ARM_ZH = {"main": "G1 main arm (global context)", "abl": "G1 ablation arm (only consider ancestor chain)"}
MAIN_AN = ("airway", "pulmonary", "coronary", "liver")                              # Main anatomy (Val ≥ 50 cases); others described only
RENDERERS = ("cap", "net0")
CODE = ("g1_common.py", "g1_model.py", "g1_sample.py", "g1_eval.py", "g1_symbols.py", "g1_train.py", "gen_eval.py", "gen_g0.py", "g0_common.py")
SCRIPTS = ("run_g1_stage.sh", "run_g1_val.sh", "run_g1_measure_multi.sh", "run_g1_measure_loop.sh", "run_g1_tau_chain.sh")
BOOT_SEED = 4


def jload(p):
    return json.loads(Path(p).read_text())


def kind_of(name, var):
    return f"gen@{name}/{var}"


class Store1(E.Store):
    """(class, id) → Measurement record. G1's class (gen@...) reads from the registered directory; the rest (real, r1, gen/pv1...) reads from G0's measurement directory. Computation protection same as E.Store."""

    def __init__(self):
        super().__init__(); self.roots = {}

    def add(self, name, var, meas_root):
        k = kind_of(name, var); self.roots[k] = Path(meas_root) / "gen" / var
        return k

    def get(self, kind, key):
        k = (kind, key)
        if k not in self.c:
            p = (self.roots[kind] / f"{key}.npz") if kind in self.roots else E.meas_path(kind, key)
            assert kind in self.roots or not kind.startswith("gen@"), f"Unregistered class {kind}"
            r = dict(np.load(p, allow_pickle=False)) if p.exists() else None
            if r is not None and "n_vox" in r and int(r["n_vox"]) > E.vox_limit(E.anat_of_key(kind, key)):
                r["ok"] = np.asarray(False); r["reason"] = np.array("Voxel count exceeds computation protection (2 × Train max foreground voxel count)")
            self.c[k] = r
        return self.c[k]


class Ctx:
    """Common state for once-off indicator calculation: measurement index, generation records by category, V3 upper limit, IQR."""

    def __init__(self):
        self.store = Store1(); self.rec = {}; self.lim = E.train_max_ext(); self.iqr = jload(G.OUT / "train_iqr.json")

    def add(self, name, var, meas_root, gen_dirs):
        k = self.store.add(name, var, meas_root); r = {}
        for d in gen_dirs:
            for sid, x in E.gen_records(d).items():
                x = dict(x)
                if isinstance(x.get("mask_ext_mm_by"), dict):          # The mask_ext_mm in the record is originally from the main renderer; here it is replaced with its own variant
                    x["mask_ext_mm"] = x["mask_ext_mm_by"].get(var)
                r[sid] = x
        self.rec[k] = r
        return k

    def add_g0(self, gen_dirs):
        r = {}
        for d in gen_dirs:
            r.update(E.gen_records(d))
        self.rec["gen/pv1"] = r

    def pre_ok(self, kind, key):
        if not kind.startswith("gen"):
            return True
        r = self.rec.get(kind, {})
        return key in r and bool(E.validity_pre(r[key], self.lim, kind.split("/")[1])["V2"])

    def get(self, k):
        return self.store.get(*k) if self.pre_ok(*k) else None

    def assert_complete(self, sets, tag=""):
        """Each G1 generation/render entry must have a record (success or error row); all entries past V1–V3–V2 have already been tested.
        Otherwise, unmeasured samples will be silently counted as invalid samples in the metrics."""
        for n, items in sets.items():
            g = [(kd, k) for kd, k in items if kd.startswith("gen@")]
            miss = [k for kd, k in g if k not in self.rec[kd]]
            assert not miss, f"{tag} {n}: missing {len(miss)} Record generation (such as {miss[:2]})"
            todo = [k for kd, k in g if self.pre_ok(kd, k) and not (self.store.roots[kd] / f"{k}.npz").exists()]
            assert not todo, f"{tag} {n}: {len(todo)} No sample has been measured (such as {todo[:2]})"


class BlockDists(E.Dists):
    """Same as E.Dists((class, id) pairwise CD, mm and shape protocols; invalid entry rows as inf), but only for blocks used in compare_sets and judgment:
    Reference × Reference, within each set, each set × Reference. Leave other blocks as inf (not used). Each block calls E.dist_matrix, formula same as E.Dists.
    Correction (2026-10-08, changes after freeze, see outputs/repr/g1/CORRECTION_2026-10-08_R1p.md): E.dist_matrix computes only when rows == cols
    "Cells where column index > row index, then mirror by position; input indices must be sorted. Originally no sorting: collections sharing entries but with different orders
    (In stage two, only the R1′ layered version produces NaN, which overwrites the earlier set (R1′) correctly computed blocks, and one_nna again marks rows containing NaN as "correctly classified".
    Now sort the indices of each set in ascending order; after construction, assert iteratively that no NaN is present in the obtained blocks and all valid entries are accounted for."""

    def __init__(self, store, sets, ref_name, pre_ok, workers):
        self.items = list(dict.fromkeys(k for v in sets.values() for k in v)); self.ix = {k: i for i, k in enumerate(self.items)}
        recs = [store.get(*k) if (pre_ok is None or pre_ok(*k)) else None for k in self.items]
        self.valid = np.array([r is not None and bool(r["ok"]) for r in recs]); self.D = {}; N = len(self.items)
        vi = lambda keys: sorted(i for i in dict.fromkeys(self.ix[k] for k in keys) if self.valid[i])     # ascending (see above)
        R = vi(sets[ref_name]); Rs = set(R); self.n_cd = 0
        for mode, key in (("mm", "pc"), ("shape", "pcn")):
            cl = [E.ok_cloud(r, key) if v else np.zeros((1, 3)) for r, v in zip(recs, self.valid)]
            D = np.full((N, N), np.inf)
            if R:
                D[np.ix_(R, R)] = E.dist_matrix(cl, R, R, workers); self.n_cd += len(R) * (len(R) - 1) // 2
            for n, keys in sets.items():
                Gi = vi(keys)
                if n == ref_name or not Gi:
                    continue
                D[np.ix_(Gi, Gi)] = E.dist_matrix(cl, Gi, Gi, workers); self.n_cd += len(Gi) * (len(Gi) - 1) // 2
                Gx = [i for i in Gi if i not in Rs]
                if Gx and R:
                    X = E.dist_matrix(cl, Gx, R, workers); D[np.ix_(Gx, R)] = X; D[np.ix_(R, Gx)] = X.T; self.n_cd += len(Gx) * len(R)
            for n, keys in sets.items():                                     # Before use: No NaN allowed in any block of each set ∪ reference; all valid entries must be finite
                I = sorted(set(vi(keys)) | Rs); blk = D[np.ix_(I, I)]
                assert not np.isnan(blk).any() and np.isfinite(blk).all(), f"distance block {mode} / {n} Contains NaN or uncalculated cells"
            assert not np.isnan(D).any(), f"distance matrix {mode} NaN is present"
            self.D[mode] = D


def tau_cc_of(store, bl, an):
    """V5 threshold (same as val stage in gen_eval.cmd_metrics): p5 of the maximum component proportion in anatomy R1 block (R1 = G0 Train reconstruction, read-only)."""
    fr = [float(store.get("r1", r["uid"])["largest_frac"]) for r in bl["r1"][an]
          if store.get("r1", r["uid"]) is not None and "largest_frac" in store.get("r1", r["uid"])]
    return float(np.percentile(fr, 5)) if fr else 0.0


# =================================================================================================
# Select renderer (read-only Train)
# =================================================================================================


# =================================================================================================
# Select τ (read-only Train)
# =================================================================================================


# =================================================================================================
# Evaluation: Bootstrap pairing, distance to training set
# =================================================================================================


def dist_to_train(c, set_keys, train_uids, workers):
    """sample to given Train case (true measurement) CD (mm protocol, decentered, same as gen_eval.s9_copy) → (ns, nt) matrix; invalid samples entire row NaN, invalid Train column inf;
    The sample itself records inf when the Train case is the case, excluding itself."""
    recs = [c.get(k) for k in set_keys]; trecs = [c.store.get("real", u) for u in train_uids]
    cl = [E.ok_cloud(r, "pc") for r in recs] + [E.ok_cloud(r, "pc") for r in trecs]
    valid = np.array([x is not None for x in cl]); clouds = [x if x is not None else np.zeros((1, 3)) for x in cl]
    ns = len(recs); rows = [i for i in range(ns) if valid[i]]; cols = [ns + j for j in range(len(trecs)) if valid[ns + j]]
    D = np.full((ns, len(trecs)), np.nan)
    if rows and cols:
        Dv = E.dist_matrix(clouds, rows, cols, workers); cj = [x - ns for x in cols]
        for a_, i in enumerate(rows):
            D[i, :] = np.inf; D[i, cj] = Dv[a_]
            if set_keys[i][0] == "real" and set_keys[i][1] in train_uids:
                D[i, train_uids.index(set_keys[i][1])] = np.inf
    return D


# =================================================================================================
# Val phase (after freeze)
# =================================================================================================


# =================================================================================================
# Summary and Diagram
# =================================================================================================
f1 = E.fmt
