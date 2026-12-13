#!/usr/bin/env python3
"""G7 §82.42.96 AG arm: autoguidance — use the "bad" D trained with same recipe for only 2,000 steps to guide freeze D (without modifying any frozen files).
v̂ = v̂_bad + w_ag·(v̂_good − v̂_bad) (v parameterization equivalent to linear combination with x̂₀ / ε); all other steps identical to g5_guide's guidance version of DDIM
(x̂₀ truncation, known element replacement, exclusive penalty guidance, self-conditioned features computed from guided x̂₀ and fed to both models, with η noise). When w_ag = 1, element-wise operation is equivalent to g5_guide.
knobs: ag_ckpt = <bad model checkpoint>, ag_w = w_ag; remaining (eta, guide_w, steps) passed unchanged to g5_guide. Interpreter nnunet_v4. Read-only Train.
"""
import hashlib, sys
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import torch                                                                         # noqa: E402
import g5_guide as G5G                                                               # noqa: E402
import g5_gen_adapt as GA                                                            # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_ddim_ag(GD, w, bad, wag):
    DF, ZD, amp, sc_feats = GD.DF, GD.ZD, GD.amp, GD.sc_feats

    def ddim(model, dec, sc, b, xT, steps, eta=0.0, zs=None, cv=None, known=None, kmask=None, keps=None, geo_exact=False):
        assert not geo_exact, "AG arm is used only for L2 / L3 (no geo_exact)"
        dev = xT.device; m = b["em"].double(); x = xT.double() * m; B = x.shape[0]; ts = DF.ddim_steps(steps, sc.T); cl = model.clip
        with amp(dev):
            model.set_topo(b); bad.set_topo(b)
        D = x.shape[-1]
        if known is not None:
            known = known.double() * m; kmask = kmask & b["em"]; keps = (keps if keps is not None else torch.zeros_like(known)).double()
        feats = torch.zeros(B, x.shape[1], D + 14, device=dev) if model.sc_in is not None else None
        for i, t in enumerate(ts):
            tp = ts[i + 1] if i + 1 < len(ts) else 0; tt = torch.full((B,), t, dtype=torch.long, device=dev)
            if known is not None:
                x = torch.where(kmask, sc.sa[t] * known + sc.sn[t] * keps, x)
            with amp(dev):
                vg = model(b, x.float(), tt, sc=feats, cv=cv, geo_known=None, topo_ready=True)
                vb = bad(b, x.float(), tt, sc=feats, cv=cv, geo_known=None, topo_ready=True)
            vh = vb.double() + wag * (vg.double() - vb.double())                       # ★ Self-guidance
            a, s = sc.sa[t], sc.sn[t]; x0 = torch.minimum(torch.maximum(a * x - s * vh, -cl), cl)
            if known is not None:
                x0 = torch.where(kmask, known, x0)
            if w > 0:                                                                  # Exclusive penalty guidance (= g5_guide)
                x0, _, _ = G5G.guide_step(dec, b, x0 * m, s, w, m)
                x0 = torch.minimum(torch.maximum(x0, -cl), cl) * m
                if known is not None:
                    x0 = torch.where(kmask, known, x0)
            if model.sc_in is not None:
                feats = sc_feats(dec, b, x0 * m)
            eps = (x - a * x0) / s; abp = sc.ab[tp]; abt = sc.ab[t]
            if eta > 0 and tp > 0:
                sig = eta * torch.sqrt((1 - abp) / (1 - abt)) * torch.sqrt(1 - abt / abp)
                x = (torch.sqrt(abp) * x0 + torch.sqrt((1 - abp - sig ** 2).clamp_min(0)) * eps + sig * zs[i].double()) * m
            else:
                x = (sc.sa[tp] * x0 + sc.sn[tp] * eps) * m
        if known is not None:
            x = torch.where(kmask, known, x)
        return x
    return ddim


class AGAdapt:
    uses_pose = True

    def __init__(self, ckpt, dev):
        self.base = G5G.GuideAdapt(ckpt, dev); self.codec = self.base.codec; self.kind = self.base.kind + "_ag"; self.steps = 50; self.dev = dev
        self._bad = {}; self.last = {}

    def info(self):
        inf = dict(self.base.info()); inf.update(kind=self.kind, ag=dict(module="experiments/repr/g7_ag.py", sha256=_sha(__file__), last=self.last))
        return inf

    def _load_bad(self, p):
        if p not in self._bad:
            g = GA.load_generator(ROOT / p, self.dev); self._bad[p] = g.g.model                # DAdapt.g = g5_diff.Generator; .model = EMA weights
            self._bad[p].eval()
        return self._bad[p]

    def sample(self, items, seed=None, knobs=None):
        k = dict(knobs or {}); p = k.pop("ag_ckpt"); wag = float(k.pop("ag_w", 1.0)); w = float(k.get("guide_w", 0.0))
        bad = self._load_bad(p); self.last = dict(ag_ckpt=p, ag_ckpt_sha256=_sha(ROOT / p), ag_w=wag)
        orig = G5G.make_ddim
        G5G.make_ddim = lambda GD, w_: make_ddim_ag(GD, w_, bad, wag)
        try:
            out = self.base.sample(items, seed, k); self.steps = self.base.steps
        finally:
            G5G.make_ddim = orig
        return out

    def bits(self, items, toks):
        return None


def load_generator(ckpt, dev, **kw):
    return AGAdapt(ckpt, dev)
