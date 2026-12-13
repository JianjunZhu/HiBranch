#!/usr/bin/env python3
"""Sampling and decoding of Stage 2 of G4 (EXPERIMENT_LOG §82.42.66): topology → (DDIM)[z, log s_b, u] → control points of r12n_common.decode → surface unfolding network + reading network → mask.

Topological source (--topo)
  g12files G1.2 arm (τ = 0.5) saved to disk (same as g13_sample: step number stage = g12/arm_noro/gen_tau/t0.5/symbols/tau_<anatomy>_t0.5_<i>.npz;
            Val stage = g12/arm_noro/gen_val/symbols/val_<anatomy>_t0.5_<i>.npz → topology aligned sample-wise with G1.2 / G1.3; job table reconstructed from g0_common.strata.
  g12model use G1.2 frozen topo segment (outputs/repr/g1/g12/topo_n_es/best.pt, with N early stopping version at step 2800, τ = 0.5) current draw (g12_topo.sample_trees; same job table).
  real      topology of real case (code bank bank_<arm>/<split>/<uid>.npz); --real-set val (Val) / sel_ref (Train holdout) / ladder (G0 ladder cases, Train).
geometry (--geo): sample = diffusion generated; true = real geometry (available only when --topo real).
surface code (--u-modes, comma-separated, one mask per geometry):
  sample diffusion generation. geometry also generated = joint sampling; geometry as true value = conditional sampling (replacement method: at each DDIM step, replace the geometry dimension with q(x_t) | sample of real geometry, see g4_diff.ddim).
  zero    u = 0 (shared network's "average surface").
  true    real (c) code (available only when --topo real and --geo true; reference/upper bound).
  --geo true and --u-modes contains only zero/true when diffusion model is not used (reconstruction reference, no need for --diff).
Decoding (aligned with reconstruction): r12n_common.decode(r12ns) → rr (g4_common.build_rr: real case = this case quantized root pose + bitstream-matched junc; generated = donor's root pose / spacing /
  deg / rdeg / basis (same as G0 / G1.x: same dataset random case Train, sample by seed) + junction without border completion) → decode_graph_meta anchor (K take shape_150000.pt) →
  expand network sb_model.BNeck(arm).expand(x, u) (observation tensor filled with 0; only used in encoding end) → (Zs, Zj) → arm's readout network shape_joint.pt:
  For each voxel center inside (anchor sphere union) support, compute Φ (query_patches + train_b1.blend, same as encode_shape.Support.rasterise) → if Φ < 0, it is foreground.
  Grid = support bounding box expanded by 8 voxels (same as G1.x grid_info); V3 pre-check and computation protection same as G1.x (tube_ext > 1.5 × Train max / grid > 2 × Train max clip box → no rasterization).
  Evaluate mask for keep_components (same as G0 network rendering); record Dice of original mask in bank before keep_components for real cases (in-process diagnostic metric, formal reconstruction metric via eval_masks.py).
product (layout same as g1_sample.write_sample, directly feed to gen_eval.py measure gen:<out>:u_<mode>):
  <out>/u_<mode>/masks/<sid>.npz (bits / shape / spacing / donor / grid_lo); <out>/samples_s<split>.jsonl (one sid per line: required fields including validity_pre + Dice etc.);
  <out>/diag/<sid>.npz (par, anchor C/R/owner/t, s_b, grid_lo, spacing, bitstream indices per mode, for g4_eval surface plausibility metric); <out>/sampler.json.
  sid: generate topology = <stage>_<anatomy>_t0.5_<i> (same sign as G1.2 / G1.3); real topology + generated geometry = condT_<anatomy>_<i>; real topology + real geometry = condG_<anatomy>_<i>.
Discipline: During Val stage using diffusion model (--stage val, or --real-set val with diffusion required), outputs/gen4/FREEZE_G4.json must be saved to disk and checkpoint SHA256/DDIM step count must match;
  --allow-mini (per anatomy ≤ 5 cases) applies only to small tests. Ignore Test.

Usage:
  # Generate (Val phase, after freeze): G1.2 main arm topology + joint diffusion, u sampling and u = 0 with two mask copies
  python experiments/repr/g4_sample.py --gpu 0 --diff outputs/gen4/diff_R12s_B3/best.pt --arm R12s_B3 --topo g12files --stage val \\
      --u-modes sample,zero --steps 100 --out outputs/gen4/gen_R12s_B3/val
  Surface layer comparison (Val, true topology + true geometry; u = conditional sampling / 0 / true code)
  python experiments/repr/g4_sample.py --gpu 0 --diff outputs/gen4/diff_R12s_B3/best.pt --arm R12s_B3 --topo real --real-set val --geo true \\
      --u-modes sample,zero,true --steps 100 --out outputs/gen4/gen_R12s_B3/condG_val
  Smoke (CPU, 1 case, 2 DDIM steps)
  python experiments/repr/g4_sample.py --gpu cpu --diff <scratch>/diff/final.pt --arm R12s_B3 --topo real --real-set val --bank <scratch>/bank/bank_R12s_B3 \\
      --geo true --u-modes sample,zero,true --steps 2 --uids DATASET__EXAMPLE --allow-mini --out <scratch>/sample
Interpreter nnunet_v4.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g4_diff as DG                                                                 # noqa: E402 (bind device first, then import torch; --gpu cpu hide GPU)
import torch                                                                         # noqa: E402
import g1_common as C1                                                               # noqa: E402
import g4_common as G4                                                               # noqa: E402
import g0_common as G                                                                # noqa: E402

TAG_X, TAG_K, TAG_D = 0x6734, 0x6735, 0x6736                                          # x_T, conditional sampling fixed noise, donor
FREEZE = G4.OUT / "FREEZE_G4.json"
MAX_MINI = 5


# ------------------------------------------------------------------------------------------------
# Decoding network
# ------------------------------------------------------------------------------------------------
class Surf:
    """An arm's expansion network + reading network (frozen, FREEZE_B at the same checkpoint)."""

    def __init__(self, arm, dev, ckpts=G4.SB_CKPTS, shape0=G4.SHAPE0):
        import sb_model as SB
        from generalize_b1 import Gen
        from learned_local import Decoder
        self.K = float(torch.load(shape0, map_location="cpu", weights_only=False)["K"])
        s = torch.load(Path(ckpts) / arm / "final.pt", map_location="cpu", weights_only=False)
        self.net = SB.BNeck(arm, s["hidden"], s["layers"]).to(dev); self.net.load_state_dict(s["net"]); self.net.eval()
        ck = torch.load(Path(ckpts) / arm / "shape_joint.pt", map_location="cpu", weights_only=False); assert float(ck.get("K", self.K)) == self.K
        self.gen = Gen(0, 7, ck["latent_dim"]).to(dev); self.dec = Decoder(ck["latent_dim"], ck["dec_hidden"], ck["dec_layers"]).to(dev)
        self.gen.load_state_dict(ck["gen"]); self.dec.load_state_dict(ck["dec"]); self.gen.eval(); self.dec.eval()
        for p in list(self.net.parameters()) + list(self.gen.parameters()) + list(self.dec.parameters()):
            p.requires_grad_(False)
        self.arm = arm; self.k = self.net.d; self.dev = dev; self.step = int(s["step"])
        self.sha = {n: hashlib.sha256((Path(ckpts) / arm / n).read_bytes()).hexdigest() for n in ("final.pt", "shape_joint.pt")}

    @torch.no_grad()
    def codes(self, inp, u):
        import se_model as SM
        x = SM.to_dev(inp, self.K, self.dev); Zs, Zj = self.net.expand(x, torch.as_tensor(np.asarray(u, np.float32), device=self.dev))
        return Zs, Zj

    @torch.no_grad()
    def rasterise(self, inp, Zs, Zj, Cg, R, shape, sp, chunk=250_000, workers=8):
        """= encode_shape.Support.rasterise / rasterise (center voxels within support to compute Φ, Φ < 0 is foreground). Cg: mm coordinates of own mesh."""
        from common import support_mask
        from tree_graph import query_patches
        from train_b1 import blend
        dev = self.dev; T = lambda v, t=torch.float32: torch.as_tensor(v, dtype=t, device=dev)
        own = np.asarray(inp["owner"]); on_br = T(own >= 0, torch.bool); oc = T(np.maximum(own, 0), torch.int64); jid = T(np.maximum(inp["jid"], 0), torch.int64)
        res_br = torch.einsum("nk,nkd->nd", T(inp["B"]), Zs[oc]); z = self.gen(None, T(inp["F"])) + torch.where(on_br[:, None], res_br, Zj[jid])
        cand = np.argwhere(support_mask(Cg, R, shape, sp)); out = np.zeros(shape, bool)
        for i in range(0, len(cand), chunk):
            v = cand[i:i + chunk]; idx, wgt, off, rad = query_patches(v * sp, Cg, R, warn=False, workers=workers); cov = (idx >= 0).any(1)
            if cov.any():
                phi = blend(z, self.dec, T(idx[cov], torch.int64), T(wgt[cov]), T(off[cov]), T(rad[cov])).cpu().numpy()
                w = v[cov][phi < 0]; out[w[:, 0], w[:, 1], w[:, 2]] = True
        return out


# ------------------------------------------------------------------------------------------------
# Case: geometry + each mode u → mask
# ------------------------------------------------------------------------------------------------
class Guards:
    def __init__(self):
        from train_limits import load
        self.lim = load("ext")
        self.crop_max = {a: v["max"] for a, v in load("crop").items()}


def decode_case(S, GD, sid, an, par, toks, base_rep, real, sp, uid, donor, out, workers, keep=True, clean=False):
    """toks: {mode: bitstream_id token (n, D)} (same geometry mode). → one line in jsonl (and write mask and diag).
    clean(§82.42.78 A, default off): perform g5_clean.clean6 (remove foreground voxels with less than 6 neighbors) after keep_components; record clean6 = {mode: {passes, removed}}."""
    from tree_reconstruct import keep_components
    t0 = time.monotonic(); m0 = next(iter(toks)); z, sb, _ = G4.split_tok(toks[m0], par)
    for m, tk in toks.items():                                               # Geometry dimensions must be identical bit by bit (only u varies per mode)
        assert np.array_equal(G4.split_tok(tk, par)[0], z) and np.array_equal(G4.split_tok(tk, par)[1], sb), m
    row = dict(sid=sid, an=an, uid=uid, donor=donor, nb=int(len(par)), n_root=int((np.asarray(par) < 0).sum()), spacing=[float(x) for x in sp], real_geometry=bool(real))
    finite = bool(np.isfinite(z).all() and np.isfinite(sb).all() and all(np.isfinite(t).all() for t in toks.values())); row["finite"] = finite
    if not finite:
        row["error"] = "non-finite token"; return row
    rr = G4.build_rr(par, z, sb, an, base_rep, real); C, R, own, t = G4.anchors(rr, S.K); row["n_anchor"] = int(len(C))
    if len(C) == 0 or not np.isfinite(C).all() or not np.isfinite(R).all():
        row["empty_reason"] = "No anchor or anchor is not finite"; return row
    r = R / S.K; row["tube_ext_mm"] = ((C + r[:, None]).max(0) - (C - r[:, None]).min(0)).tolist()
    lo, shape = G4.grid_box(C, R, sp); row["grid_lo"] = lo.tolist(); row["grid_shape"] = list(shape)
    if np.any(np.asarray(row["tube_ext_mm"]) > 1.5 * np.asarray(GD.lim[an])):
        row["skip_recon"] = "tube_ext>1.5×Train_max"
    elif float(np.prod(shape)) > 2.0 * GD.crop_max[an]:
        row["skip_recon"] = "grid_guard"
    depth = np.zeros(len(par), np.int64)
    for i in range(len(par)):
        depth[i] = depth[par[i]] + 1 if par[i] >= 0 else 0
    row["depth"] = int(depth.max()) + 1
    diag = dict(par=np.asarray(par, np.int32), C=C.astype(np.float32), R=R.astype(np.float32), owner=own.astype(np.int32), t=np.asarray(t, np.float32), sb=sb.astype(np.float32),
                grid_lo=lo, spacing=np.asarray(sp), K=np.array(S.K), **{f"tok_{m}": np.asarray(tk, np.float32) for m, tk in toks.items()})
    (out / "diag").mkdir(parents=True, exist_ok=True); np.savez_compressed(out / "diag" / f"{sid}.npz", **diag)
    if "skip_recon" in row:
        return row
    Cg = C - lo * sp; inp = G4.expand_inputs(rr, Cg, R, own, t, sp, S.K)
    row["mask_vox"] = {}; row["mask_ext_mm_by"] = {}; row["dice_raw"] = {}; row["t_decode"] = {}
    for m, tk in toks.items():
        t1 = time.monotonic(); _, _, u = G4.split_tok(tk, par); Zs, Zj = S.codes(inp, u)
        P = S.rasterise(inp, Zs, Zj, Cg, R, shape, sp, workers=workers)
        if uid is not None and real:
            row["dice_raw"][f"u_{m}"] = G4.dice_vs_bank(P, lo, uid)
        Pk = keep_components(P) if (keep and P.any()) else P; v = f"u_{m}"
        if clean:
            import g5_clean as CL
            Pk, st = CL.clean6(Pk); row.setdefault("clean6", {})[v] = st
        G.save_mask(out / v / "masks" / f"{sid}.npz", Pk, spacing=np.asarray(sp), donor=np.asarray(donor or ""), grid_lo=lo)
        row["mask_vox"][v] = int(Pk.sum())
        if Pk.any():
            idx = np.argwhere(Pk); row["mask_ext_mm_by"][v] = ((idx.max(0) - idx.min(0) + 1) * sp).tolist()
        row["t_decode"][v] = round(time.monotonic() - t1, 2)
    row["mask_ext_mm"] = row["mask_ext_mm_by"].get(f"u_{m0}"); row["t_total"] = round(time.monotonic() - t0, 2)
    return row


# ------------------------------------------------------------------------------------------------
# jobs
# ------------------------------------------------------------------------------------------------
def gen_jobs(a, an):
    """Topology generation job table (same as g13_sample.cmd_symbols): [(i, seed, ds)]."""
    st = G.strata(an, "sel_ref" if a.stage == "tau" else "val")
    return [(i, G.SEED_BASE[a.stage] + i, ds) for i, ds in enumerate([d for d, c in st for _ in range(c)])]


def topo_g12files(a, an, jobs):
    assert a.stage == "tau" or a.topo_tau == G4.TOPO_TAU, "G1.2 Val topology only falls for frozen τ = 0.5; other τ use --topo g12model"
    src = G4.G12_SYM / ("gen_tau" if a.stage == "tau" else "gen_val"); src = (src / f"t{a.topo_tau:g}" if a.stage == "tau" else src) / "symbols"
    out = []
    for i, seed, ds in jobs:
        z = np.load(src / f"{a.stage}_{an}_t{a.topo_tau:g}_{i:04d}.npz")
        out.append(dict(error=str(z["error"])) if "error" in z.files else dict(nchild=z["nchild"].astype(np.int64), n_reject=int(z["n_reject"]), N=int(z["N"]),
                                                                              logp_N=float(z["logp_N"]), logp_topo=float(z["logp_topo"])))
    return out


def topo_g12model(a, an, jobs, dev):
    import g12_common as C2
    import g12_topo as TP
    model, ck = TP.load_model(G4.TOPO_CKPT, dev); tr, _, ds_names, _ = C2.load_data(0); lpN, _ = C2.n_prior(tr, ds_names)
    assert ds_names == model.cfg.datasets
    caps = {k: v["cap"] for k, v in json.loads((G.OUT / "cap.json").read_text())["by_anat"].items()}; ai = C1.AN_ORDER.index(an)
    res = TP.sample_trees(model, [(ai, ds_names.index(ds) + 1) for _, _, ds in jobs], caps, lpN, dev, a.topo_tau, seed=a.topo_seed)
    return [dict(error="Topological continuous super-upper limit") if r["nchild"] is None else dict(nchild=r["nchild"].astype(np.int64), n_reject=r["n_reject"], N=r["N"], logp_topo=r["logp"]) for r in res]


def real_uids(a, an):
    if a.uids:
        return [u for u in a.uids.split(",") if G4.GB.load_tree(Path(a.bank) / a.bank_split_of(u) / f"{u}.npz")["anatomy"] == an]
    if a.real_set == "val":
        us = G.by_anat("Val")[an]
    elif a.real_set == "sel_ref":
        us = list(C1.load_split()["sel_ref"][an])
    else:
        us = [r["uid"] for r in json.loads((G.OUT / "ladder.json").read_text())["by_anat"][an]]
    return us[:a.limit] if a.limit else us


def need_freeze(a, uses_val):
    if not uses_val or a.diff is None:
        return None
    if not FREEZE.exists():
        if a.allow_mini and a.limit and a.limit <= MAX_MINI or (a.allow_mini and a.uids and len(a.uids.split(",")) <= MAX_MINI):
            print(f"smoke: FREEZE_G4.json does not exist, --allow-mini allowed (≤ {MAX_MINI} Example / Anatomy)", flush=True); return "mini"
        raise SystemExit("FREEZE_G4.json does not exist: Sampling with diffusion model on Val must be done after freezing (smoke tests with --allow-mini and --limit / --uids ≤ 5)")
    fz = json.loads(FREEZE.read_text())
    assert hashlib.sha256(Path(a.diff).read_bytes()).hexdigest() == fz["diff"]["sha256"] and a.steps == fz["ddim_steps"], "Checkpoint or sampling step count inconsistent with frozen record"
    return "frozen"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True, help="Card number, or CPU (smoke)"); ap.add_argument("--diff", type=Path, default=None, help="checkpoint (EMA) of g4_diff")
    ap.add_argument("--arm", required=True, help="Surface arm (consistent with diffusion model’s k)"); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--topo", default="g12files", choices=["g12files", "g12model", "real"]); ap.add_argument("--stage", default="tau", choices=["tau", "val", "smoke"])
    ap.add_argument("--real-set", default="sel_ref", choices=["val", "sel_ref", "ladder"]); ap.add_argument("--uids", default="", help="comma-separated (--topo real smoke)")
    ap.add_argument("--bank", type=Path, default=None, help="Code bank directory (default: outputs/gen4/bank_<arm>)")
    ap.add_argument("--geo", default="sample", choices=["sample", "true"]); ap.add_argument("--u-modes", default="sample,zero")
    ap.add_argument("--steps", type=int, default=100); ap.add_argument("--anat", default=",".join(C1.AN_ORDER)); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--topo-tau", type=float, default=G4.TOPO_TAU, help="§82.42.69: Topological segment’s τ (default inherits 0.5 from G1.2 frozen)"); ap.add_argument("--topo-seed", type=int, default=20261020); ap.add_argument("--batch-tokens", type=int, default=48_000); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1); ap.add_argument("--allow-mini", action="store_true")
    ap.add_argument("--no-keep", action="store_true", help="skip keep_components"); ap.add_argument("--mem-gb", type=float, default=30.0)
    ap.add_argument("--clean6", action="store_true", help="§82.42.78 A: perform g5_clean.clean6 after keep_components (default off)")
    a = ap.parse_args(); modes = [m for m in a.u_modes.split(",") if m]
    assert set(modes) <= {"sample", "zero", "true"} and modes, modes
    if a.geo == "true" or "true" in modes:
        assert a.topo == "real", "Real geometry / Real code is available only when --topo real"
    if "true" in modes:
        assert a.geo == "true", "u = true available only in true geometry (reference)"
    need_model = a.geo == "sample" or "sample" in modes
    assert not need_model or a.diff is not None, "--diff is required"
    dev = torch.device("cpu" if DG.GPU == "cpu" else "cuda:0"); torch.set_num_threads(4)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    a.bank = a.bank or (G4.OUT / f"bank_{a.arm}")
    a.bank_split_of = lambda u: "Val" if (Path(a.bank) / "Val" / f"{u}.npz").exists() else "Train"
    uses_val = (a.topo != "real" and a.stage == "val") or (a.topo == "real" and (a.real_set == "val" or bool(a.uids)))
    fz = need_freeze(a, uses_val and need_model)
    model = codec = sc = None
    if need_model:
        model, codec, ck = DG.load_model(a.diff, dev); sc = DG.DF.Sched(dev); ds_names = model.cfg.datasets
    S = Surf(a.arm, dev); GD = Guards()
    if codec is not None:
        assert codec.k == S.k, f"diffusion model k = {codec.k} and arm {a.arm} k = {S.k} mismatch"
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "sampler.json").write_text(json.dumps(dict(section="EXPERIMENT_LOG §82.42.66 Phase 2 (G4 sampling)", diff=str(a.diff), diff_step=int(ck["step"]) if need_model else None,
                                                        arm=a.arm, arm_sha256=S.sha, K=S.K, freeze=fz, args={k: str(v) for k, v in vars(a).items() if k != "bank_split_of"},
                                                        gpu=DG.GPU, time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False), encoding="utf-8")
    donors_by_ds = G.train_by_ds(); fh = open(a.out / f"samples_s{a.shard:02d}.jsonl", "a", encoding="utf-8")
    for an in a.anat.split(","):
        ai = C1.AN_ORDER.index(an); t0 = time.monotonic(); items = []
        if a.topo == "real":
            for i, u in enumerate(real_uids(a, an)):
                bt = G4.GB.load_tree(Path(a.bank) / a.bank_split_of(u) / f"{u}.npz")
                sid = f"{'condG' if a.geo == 'true' else 'condT'}_{an}_{i:04d}"
                items.append(dict(i=i, sid=sid, seed=G.SEED_BASE["val"] + i, ds=bt["ds"], uid=u, bank=bt, nchild=bt["nchild"].astype(np.int64)))
        else:
            jobs = gen_jobs(a, an); jobs = jobs[:a.limit] if a.limit else jobs
            topo = topo_g12files(a, an, jobs) if a.topo == "g12files" else topo_g12model(a, an, jobs, dev)
            for (i, seed, ds), tp in zip(jobs, topo):
                items.append(dict(i=i, sid=f"{a.stage}_{an}_t{a.topo_tau:g}_{i:04d}", seed=seed, ds=ds, uid=None, **tp))
        items = [it for j, it in enumerate(items) if j % a.shards == a.shard and not any((a.out / f"u_{m}" / "masks" / f"{it['sid']}.npz").exists() for m in modes)]
        if not items:
            continue
        ok = [it for it in items if "error" not in it]
        for it in items:
            if "error" in it:
                fh.write(json.dumps(dict(sid=it["sid"], an=an, error=it["error"]), ensure_ascii=False) + "\n"); fh.flush()
        # 1. Diffusion (per anatomy batch)
        if need_model and ok:
            trees, noises, keps = [], [], []
            for it in ok:
                if a.topo == "real":
                    t = G4.prep_tree(it["bank"], ds_names); par = it["bank"]["par"].astype(np.int64); order = it["bank"]["order"].astype(np.int64)
                else:
                    t, par, order = G4.topo_tree(it["nchild"], an, it["ds"], ds_names, codec.D, uid=it["sid"])
                it["par"], it["order"] = par, order; trees.append(t)
                noises.append(np.random.default_rng(np.random.SeedSequence([int(it["seed"]), ai, TAG_X])).standard_normal((t["n"] + 1, codec.D)).astype(np.float32))
                keps.append(np.random.default_rng(np.random.SeedSequence([int(it["seed"]), ai, TAG_K])).standard_normal((t["n"] + 1, codec.D)).astype(np.float32))
            kmask = None
            if a.geo == "true":
                kmask = np.zeros(codec.D, bool); kmask[codec.geo_dims] = True
            res = DG.sample_trees(model, sc, codec, trees, noises, a.steps, dev, a.batch_tokens, known="tok" if kmask is not None else None, kmask=kmask,
                                  keps=keps if kmask is not None else None)
            for it, x in zip(ok, res):
                it["tok_s"] = G4.gen_to_stream_tok(x, it["order"])
        # Tokens of each mode → decoding
        for it in ok:
            if a.topo == "real":
                bt = it["bank"]; par = bt["par"].astype(np.int64); base = G4.load_rep(it["uid"], "os2s2"); _, sp = G4.grid_of(it["uid"]); real = True; donor = None
                tru = np.concatenate([bt["z"], bt["logsb"][:, None], bt["u"]], 1).astype(np.float64)
            else:
                par = it["par"]; rng = np.random.default_rng(np.random.SeedSequence([int(it["seed"]), ai, TAG_D])); dl = donors_by_ds[it["ds"]]
                donor = dl[int(rng.integers(len(dl)))]; base = G4.load_rep(donor, "os2s2"); _, sp = G4.grid_of(donor); real = False; tru = None
            geo = tru if a.geo == "true" else it["tok_s"]; toks = {}
            for m in modes:
                tk = np.array(geo, np.float64, copy=True)
                if m == "sample":
                    tk[:, G4.ZD + 1:] = it["tok_s"][:, G4.ZD + 1:]
                elif m == "zero":
                    tk[:, G4.ZD + 1:] = 0.0
                else:
                    tk[:, G4.ZD + 1:] = tru[:, G4.ZD + 1:]
                toks[m] = tk
            try:
                row = decode_case(S, GD, it["sid"], an, par, toks, base, real, sp, it["uid"], donor, a.out, a.workers, keep=not a.no_keep, clean=a.clean6)
            except Exception as e:                                           # noqa: BLE001 (per case error logging, no interruption)
                row = dict(sid=it["sid"], an=an, uid=it["uid"], error=f"{type(e).__name__}: {e}")
            row.update(stratum=it["ds"], n_reject=it.get("n_reject", 0), N=it.get("N"), logp_topo=it.get("logp_topo"), geo=a.geo, u_modes=modes, steps=a.steps if need_model else None)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
            print(f"  {row['sid']}: nb {row.get('nb')}, anchors {row.get('n_anchor')}, voxels {row.get('mask_vox')}, Dice (unmerged blocks){row.get('dice_raw')}"
                  f"{', ' + row['error'] if 'error' in row else ''}{', ' + row['skip_recon'] if 'skip_recon' in row else ''}", flush=True)
        print(f"[g4_sample] {an}: {len(items)} cases, {time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
