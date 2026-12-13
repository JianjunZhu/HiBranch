#!/usr/bin/env python3
"""Adapt branch-conditioned inference requests to the trained diffusion model."""
import hashlib, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import torch                                                                         # noqa: E402
import g4_common as G4                                                               # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BANK_TR = ROOT / "outputs/gen4/bank_R12s_B3/Train"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rec(rows):
    p = os.environ.get("G5_ADAPT_REC")
    if not p or not rows:
        return
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _topo(it, ds_names, D):
    t, par, order = G4.topo_tree(it["nchild"], it["an"], it["ds"], ds_names, D, uid=it["sid"])
    assert np.array_equal(par, it["par"]) and np.array_equal(order, it["order"]), it["sid"]
    t["sid"] = it["sid"]
    return t


class DAdapt:
    uses_pose = True

    def __init__(self, ckpt, dev):
        import g5_diff as GD
        self.GD = GD; ckpt = Path(ckpt); pr = ckpt.parent / "gprior" / "best.pt"
        self.prior_path = pr if pr.exists() else None                               # A0 has no gprior/; A1 / A2 have (arm mismatch assertion g5_diff)
        self.g = GD.load_generator(ckpt, dev, str(self.prior_path) if self.prior_path else None)
        self.arm = self.g.gc["arm"]; assert self.arm == "A0" or self.prior_path is not None, f"{self.arm} missing prior {pr}"
        self.codec = self.g.codec; self.ckpt = str(ckpt); self.ckpt_sha = _sha(ckpt); self.kind = f"g5D_{self.arm}"; self.steps = 50; self._cap = {}
        if self.g.prior is not None:                                                  # Capture prior sample (instruction's global vector), record by sid
            orig = self.g.prior.sample

            def wrapped(trees, seeds, *a, **k):
                out = orig(trees, seeds, *a, **k)
                for t, v in zip(trees, out):
                    self._cap[t["sid"]] = np.asarray(v, np.float64)
                return out
            self.g.prior.sample = wrapped

    def info(self):
        return dict(kind=self.kind, framework="D", ckpt=self.ckpt, ckpt_sha256=self.ckpt_sha, step=self.g.step, arm=self.arm, gcfg=self.g.gc,
                    prior=None if self.prior_path is None else str(self.prior_path), prior_sha256=None if self.prior_path is None else _sha(self.prior_path),
                    adapter_sha256=_sha(__file__), uses_pose=True)

    def sample(self, items, seed=None, knobs=None):
        k = dict(eta=0.0, steps=50); k.update({kk: v for kk, v in (knobs or {}).items() if kk in ("eta", "steps", "tokens")}); self.steps = int(k["steps"])
        D = self.codec.D; trees = []
        for it in items:
            t = _topo(it, self.g.ds_names, D); t["Fr"] = np.asarray(it["pose"]["Fr"], np.float64); t["o"] = np.asarray(it["pose"]["o"], np.float64)
            if it.get("known") is not None:
                t["known"] = np.asarray(it["known"]["tok"], np.float64); t["kmask"] = np.asarray(it["known"]["mask"], bool)
            trees.append(t)
        self._cap = {}
        out = self.g.sample(trees, [int(it["seed"]) for it in items], k)
        if self.arm in ("A1", "A2"):
            _rec([dict(sid=it["sid"], m=it.get("m"), seed=it["seed"], arm=self.arm, what="g_geo_raw" if self.arm == "A1" else "g",
                       g=self._cap[it["sid"]].tolist()) for it in items])
        return [np.asarray(x, np.float64) for x in out]

    def bits(self, items, toks):
        return None


def load_generator(ckpt, dev, **kw):
    return DAdapt(ckpt, dev)
