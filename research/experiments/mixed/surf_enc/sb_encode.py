#!/usr/bin/env python3
"""§82.42.49 Evaluate endpoint coding and reconstruction (unquantized version; single-pass output of all rows): execute encode_shape.py verbatim (--q 0: no quantization, no code length field, no entropy coding; geometry = nq_geo unquantized geometry),
Preparation for each case (geometry, support voxels, full voxel supervision set) is done only once, then sequentially obtained:
  R ③-NQ: Remove quantization-aware continuation segment from existing per-case fitting workflow (main fitting 1,500 steps + back-dig 2 rounds × 1,000 steps; original ES.fit_split, load network = shape_150000.pt)
  S ⑤-NQ: Only decode geometry layer (cylindrical tube rendering, same as recon_from_syms's skel branch: decode_graph + decoded_graph_edges + rasterise_capsules, radius takes R / K)
  <arm>_b  encode end forward → bottleneck amount → expand network → continuous code → readout network after arm fine-tuning
  <arm>_c  with (b)'s bottleneck value as initial, only optimize bottleneck value for 550 steps (2 rounds × 275 steps, before each round reconstruct and back-dig misjudged voxels; Adam learning rate 3e-3 cosine decay to 0; shared network fixed;
          Loss = per_case_fitting_main_stage_loss_Tree.loss_fused, supervision_set_same_as_③: thin_shell + full_domain_off_surface_200k + surface_voxels_400k + back_dig_set). T0_has_no_bottleneck_amount, (c) = (b), no_additional_output.
Each row's mask is stored as <--arm-root>/sbneck_<row>_nq/masks/<uid>.npz (no connected component processing after decoding), per-case representation stored in rep/<uid>.npz (bottleneck value / continuous code, fp32), run logs in val_s??.jsonl.
No scoring inside process (official metrics calculated by eval_masks.py --no-inner-kc).
--sb-ckpts <directory> (containing <arm>/final.pt and <arm>/shape_joint.pt) --sb-arms T0,T64,... --arm-root <directory> [--sb-skip-R]
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch

torch.backends.mha.set_fastpath_enabled(False)
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts")); sys.path.insert(0, str(ROOT / "experiments/mixed/surf_enc"))


def _pop(flag, default=None, is_flag=False):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if is_flag:
            del sys.argv[i]; return True
        v = sys.argv[i + 1]; del sys.argv[i:i + 2]
        return v
    return default


CKPTS, ARMS, ARM_ROOT = Path(_pop("--sb-ckpts")), [x for x in _pop("--sb-arms", "").split(",") if x], Path(_pop("--arm-root"))
NEST_KS = [int(k) for k in _pop("--sb-nest-ks", "1,2,3,8,16").split(",") if k]     # §82.42.65: k when nested arm inference occurs
SKIP_R = _pop("--sb-skip-R", False, True); SKIP_S = _pop("--sb-skip-S", False, True); MEM = float(_pop("--sb-mem-gb", "0")); C_LR, C_ROUNDS, C_STEPS = 3e-3, 2, 275
if MEM:
    torch.cuda.set_per_process_memory_fraction(MEM * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory, 0)
import nq_geo  # noqa: E402
nq_geo.install()
import encode_shape as ES  # noqa: E402
import graph_rep as GR  # noqa: E402
import se_common as SC  # noqa: E402
import se_model as SM  # noqa: E402
import sb_model as SB  # noqa: E402
from common import BANK  # noqa: E402

STASH, MODELS, CUR = {}, {}, {}
_codec_tree, _dgm, _fit_split, _eval_item = ES.codec_tree, GR.decode_graph_meta, ES.fit_split, ES.evaluate_item


def codec_tree(uid, *x, **k):
    seen = {}

    def wrap(rep, *xx, **kk):
        out = _dgm(rep, *xx, **kk); seen["t"] = out[3]; seen["rr"] = rep
        return out
    GR.decode_graph_meta = wrap
    try:
        raw, C, R, gb = _codec_tree(uid, *x, **k)
    finally:
        GR.decode_graph_meta = _dgm
    STASH[uid] = dict(raw=raw, C=C, R=R, t=seen["t"], rr=seen["rr"], y=nq_geo.LAST_Y.pop(uid))
    return raw, C, R, gb


def save_mask(row, u, P):
    d = ARM_ROOT / f"sbneck_{row}_nq" / "masks"; d.mkdir(parents=True, exist_ok=True); tmp = d / f"{u}.npz.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape))
    tmp.replace(d / f"{u}.npz")


def save_rep(row, u, **arrs):
    d = ARM_ROOT / f"sbneck_{row}_nq" / "rep"; d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{u}.npz", **{k: v for k, v in arrs.items() if v is not None})


def score_full(P, ref):                                    # Replace the scoring function in evaluate_item with "save mask to disk"
    save_mask(CUR["row"], CUR["uid"], P)
    return {"n_fg": int(P.sum())}


ES.score_full = score_full


def models(a, dev):
    if not MODELS:
        MODELS["K"] = float(torch.load(a.shape, map_location="cpu", weights_only=False)["K"])
        for arm in ARMS:
            s = torch.load(CKPTS / arm / "final.pt", map_location=dev, weights_only=False)
            net = SB.BNeck(arm, s["hidden"], s["layers"]).to(dev); net.load_state_dict(s["net"]); net.eval()
            g, d, _ = ES.load_shape(CKPTS / arm / "shape_joint.pt", dev)
            for p in net.parameters():
                p.requires_grad_(False)
            MODELS[arm] = (net, g, d, int(s["step"]))
    return MODELS


def optimise(it, net, gen, dec, x, b0, a, A, PTS, FPTS, lam, sw, sm, dev):
    """(c): Optimize only the bottleneck quantity. Return (bottleneck quantity, list of mis-dig error counts). Nested arm (§82.42.65): optimize only the first k_use dimensions (the rest remain 0)."""
    tree = it["tree"]; tree.sign_sets = list(it["sets0"]); b = b0.detach().clone().requires_grad_(True); errs = []
    if getattr(net, "nest", None) and net.k_use is not None:
        m = (torch.arange(b.shape[-1], device=b.device) < net.k_use).to(b.dtype)
        r = _optimise(it, net, gen, dec, x, b, a, A, PTS, FPTS, lam, sw, sm, dev, errs, lambda v: v * m)
        return (r * m).detach(), errs
    return _optimise(it, net, gen, dec, x, b, a, A, PTS, FPTS, lam, sw, sm, dev, errs, lambda v: v).detach(), errs


def _optimise(it, net, gen, dec, x, b, a, A, PTS, FPTS, lam, sw, sm, dev, errs, eff):
    tree = it["tree"]
    for rnd in range(C_ROUNDS):
        with torch.no_grad():
            Zs, Zj = net.expand(x, eff(b))
        ie, we, oe, re_, sg, n_err = it["Sup"].errors(it["Sup"].rasterise(tree, gen, dec, Zs, Zj, dev), it["L"]); errs.append(n_err)
        if n_err:
            tree.add_sign_set(ie, we, oe, re_, sg, a.mine_pts, dev)
        tree.build_pool(); opt = torch.optim.Adam([b], lr=C_LR); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, C_STEPS)
        g = torch.Generator(device=dev).manual_seed(11 + rnd)
        for _ in range(C_STEPS):
            Zs, Zj = net.expand(x, eff(b))
            L = tree.loss_fused(tree.latent(gen, Zs, Zj), dec, PTS, FPTS, A["center_w"], g, sw, sm, a.dense_w) + lam * (Zs.pow(2).mean() + Zj.pow(2).mean())
            opt.zero_grad(set_to_none=True); L.backward(); opt.step(); sch.step()
    tree.sign_sets = list(it["sets0"])
    return b


def fit_split(items, a, gen, dec, A, PTS, FPTS, lam, sw, sm, dw, dev):
    from scipy import ndimage as ndi
    M = models(a, dev); K = M["K"]
    for it in items:
        it["sets0"] = list(it["tree"].sign_sets); it["sb"] = {}; it["sbt"] = {}
    if SKIP_R:
        codes = [it["tree"].new_codes(a.D, dev) for it in items]
        for it in items:
            it["timing"] = dict(group=len(items))
    else:
        codes = _fit_split(items, a, gen, dec, A, PTS, FPTS, lam, sw, sm, dw, dev)       # (R): Original per-case fitting (--qref not provided → no quantified perception continuation segment)
    for it, c in zip(items, codes):
        if isinstance(c, BaseException):
            continue
        st = STASH[it["u"]]; L = it["L"]; sp = np.load(BANK / f"{it['u']}.npz")["spacing"].astype(np.float64)
        t0 = time.monotonic(); sdf = ndi.distance_transform_edt(~L, sampling=sp) - ndi.distance_transform_edt(L, sampling=sp)
        t1 = time.monotonic(); x = SM.to_dev(SC.enc_inputs(st["raw"], st["C"], st["R"], sdf, sp, st["t"], K), K, dev); t2 = time.monotonic()
        it["sbt"].update(t_enc_sdf=round(t1 - t0, 3), t_enc_obs=round(t2 - t1, 3))
        for arm, kk in [(r, k) for r in ARMS for k in (NEST_KS if SB.NEST.get(r) else (None,))]:
            net, g_, d_, _ = M[arm]; net.k_use = kk; tb = time.monotonic()
            row0 = arm if kk is None else f"{arm}_k{kk}"
            with torch.no_grad():
                Zs, Zj, b = net(x)
            torch.cuda.synchronize(); it["sbt"][f"t_fwd_{row0}"] = round(time.monotonic() - tb, 3)
            assert Zs.shape == (it["tree"].n_branch, it["tree"].B.shape[1], a.D) and Zj.shape == (max(it["tree"].n_junc, 1), a.D)
            it["sb"][f"{row0}_b"] = (Zs, Zj, b, arm, kk)
            if b is not None:
                tc = time.monotonic(); b2, errs = optimise(it, net, g_, d_, x, b, a, A, PTS, FPTS, lam, sw, sm, dev)
                with torch.no_grad():
                    Zs2, Zj2 = net.expand(x, b2)
                torch.cuda.synchronize(); it["sbt"][f"t_opt_{row0}"] = round(time.monotonic() - tc, 2); it["sbt"][f"err_{row0}"] = errs
                it["sb"][f"{row0}_c"] = (Zs2, Zj2, b2, arm, kk)
        del x
    return codes


def evaluate_item(it, Zs, Zj, a, qs, gen, dec, dev, DEGC, chunk=250_000, film=None):
    import probe_datasets as PD
    u = it["u"]; st = STASH[u]; tree = it["tree"]; M = models(a, dev); out = {}; nb, nj = tree.n_branch, tree.n_junc
    db = np.asarray(st["raw"]["deg_b"], np.int64); nl = int(st["raw"]["geo_info"]["n_links"])
    base = dict(n_head=18, n_topo=nb + 2 * nl, n_geo=25 * nb, n_geo_latent=24 * nb)
    CUR.update(uid=u)
    if not SKIP_R:
        CUR["row"] = "R"; r = _eval_item(it, Zs, Zj, a, qs, gen, dec, dev, DEGC, chunk=chunk)
        ns = nb + int((db + 1).clip(min=0).sum()) * a.D + nj * a.D
        out["R"] = dict(n_fg=r["res"]["0.0"]["n_fg"], band_err=r["band_err"], n_surf=ns, n_total=18 + base["n_topo"] + base["n_geo"] + ns) | {k: r.get(k) for k in ("t_fit_group", "t_mine_group", "group", "mine_err", "oom_split")}
        save_rep("R", u, Zs=Zs.cpu().numpy().astype(np.float32), Zj=Zj[:nj].cpu().numpy().astype(np.float32), deg_b=db.astype(np.int8), geo_y=st["y"])
    # (S) Only resolve geometry layer without quantification (§82.42.51: --sb-skip-S not output, avoid covering existing S lines)
    if SKIP_S:
        C2 = None
    else:
      C2, R2, own2 = GR.decode_graph(st["rr"], alpha=1.0, K=M["K"], synth_junc=True)
      assert np.array_equal(C2, st["C"]) and np.array_equal(R2, st["R"]), "The anchors of decode_graph and decode_graph_meta are inconsistent"
      Pc = PD.rasterise_capsules(C2, R2 / M["K"], GR.decoded_graph_edges(st["rr"], own2), it["L"].shape, np.load(BANK / f"{u}.npz")["spacing"].astype(np.float64))
      save_mask("S", u, Pc); out["S"] = dict(n_fg=int(Pc.sum()), n_surf=0, n_total=18 + base["n_topo"] + base["n_geo"])
    for row, (Zs_, Zj_, b, arm, kk) in it["sb"].items():
        net, g_, d_, _ = M[arm]; net.k_use = kk; CUR["row"] = row
        r = _eval_item(it, Zs_, Zj_, a, qs, g_, d_, dev, DEGC, chunk=chunk); ns = net.n_bottleneck(nb)
        out[row] = dict(n_fg=r["res"]["0.0"]["n_fg"], band_err=r["band_err"], n_surf=ns, n_total=18 + base["n_topo"] + base["n_geo"] + ns)
        save_rep(row, u, b=None if b is None else b.cpu().numpy().astype(np.float32))
    STASH.pop(u, None)
    return dict(rows=out, n_branch=nb, n_junc=nj, n_links=nl, n_anchor=int(len(st["C"])), geo_info=it.get("geo_info"), t_prep=it["info"].get("t_prep")) | base | it["sbt"]


ES.codec_tree = codec_tree; ES.fit_split = fit_split; ES.evaluate_item = evaluate_item

if __name__ == "__main__":
    print(f"[sb_encode] fastpath_enabled={torch.backends.mha.get_fastpath_enabled()} nq={nq_geo.INSTALLED} arm ={ARMS} skip_R={SKIP_R} skip_S={SKIP_S}", flush=True)
    ES.main()
