#!/usr/bin/env python3
"""G12 (EXPERIMENT_LOG §82.42.183 pre-registration): Add coronary artery layout guidance outside g7_gen.G7Adapt (no retraining; no modification to frozen files).
knobs additional keys (default equivalent to g7_gen for sequential operations):
  lay_w (default 0): weight λ of layout penalty relative to exclusion penalty; lay_anat (default ["coronary"]): apply layout penalty only to these anatomy types (must be the same anatomy within a batch).
Penalty: P = P_frozen (the original exclusive penalty used in this anatomy, coronary = g5_guide.penalty) + λ · P_layout (gen12_layout.penalty_one, threshold outputs/gen12/layout_stats.json).
Guidance step identical to freeze version: ĥ₀ ← ĥ₀ − w·∇P / ‖∇P‖·σ_t (w = guide_w); tree unchanged when P = 0. Gradient backpropagated through Pl (R12Decoder root coordinate system control points) to z and log s_b.
Usage: g10_chain.py / gen12_chain_ext.py ... --gen gen12_gen --knobs '{..., "lay_w": 1.0}'. Interpreter nnunet_v4. ReadOnly Train.
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import torch                                                                         # noqa: E402
import g5_guide as G5G                                                               # noqa: E402
import g7_gen as G7                                                                  # noqa: E402
import gen12_layout as LY                                                            # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAY = dict(w=0.0, thr=None)
REC = []


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_penalty(base):
    def penalty(dec, b, x0, *args, **kw):
        P0, npair = base(dec, b, x0, *args, **kw)
        g = dec(x0, b, mode="jump"); Pl = g["Pl"]; br = g["br"]; gp = b["gpar"]; out = []
        for i in range(x0.shape[0]):
            n = int(br[i].sum())
            if n < 2:
                out.append(x0.new_zeros(())); continue
            par = gp[i, 1:n + 1].detach().cpu().numpy().astype(np.int64) - 1          # Generate parent pointer order → branch index (root = -1)
            rid = torch.as_tensor(LY.rootid_of_par(par), device=x0.device)
            out.append(LY.penalty_one(Pl[i, 1:n + 1].to(torch.float64), rid, LAY["thr"]))
        PL = torch.stack(out)
        REC.append(dict(P_frozen=P0.detach().cpu().numpy().tolist(), P_layout=PL.detach().cpu().numpy().tolist()))
        return P0 + LAY["w"] * PL.to(P0.dtype), npair
    return penalty


class G12Adapt:
    uses_pose = True

    def __init__(self, ckpt, dev):
        self.base = G7.G7Adapt(ckpt, dev); self.codec = self.base.codec; self.kind = self.base.kind + "_g12"; self.steps = 50; self.last = {}

    def info(self):
        inf = dict(self.base.info()); inf.update(kind=self.kind, g12=dict(module="experiments/repr/gen12_gen.py", sha256=_sha(__file__),
                                                                          layout_module_sha256=_sha(ROOT / "experiments/repr/gen12_layout.py"),
                                                                          stats_sha256=_sha(LY.STATS) if LY.STATS.exists() else None, last=self.last))
        return inf

    def sample(self, items, seed=None, knobs=None):
        k = dict(knobs or {}); w = float(k.pop("lay_w", 0.0)); la = k.pop("lay_anat", ["coronary"])
        ans = {it["an"] for it in items}; assert len(ans) == 1, f"G12 requires intra-batch same anatomy: {ans}"; an = ans.pop()
        on = w > 0 and an in la; self.last = dict(lay_w=w, lay_anat=la, on=on)
        if not on:
            out = self.base.sample(items, seed, k); self.steps = self.base.steps; return out
        if LAY["thr"] is None or LAY.get("an") != an:
            if not LY.STATS.is_file():
                raise FileNotFoundError(f"Missing {LY.STATS}. Run rf_layout.py stats --anat {an} for corrected banks or gen12_layout.py stats --anat {an} for original banks.")
            LAY["thr"] = json.loads(LY.STATS.read_text())[an]; LAY["an"] = an
        LAY["w"] = w; orig = G5G.penalty; G5G.penalty = make_penalty(orig); REC.clear()
        try:
            out = self.base.sample(items, seed, k); self.steps = self.base.steps
        finally:
            G5G.penalty = orig
        if REC:
            self.last.update(P_layout_first=REC[0]["P_layout"], P_layout_last=REC[-1]["P_layout"])
        return out

    def bits(self, items, toks):
        return None


def load_generator(ckpt, dev, **kw):
    return G12Adapt(ckpt, dev)
