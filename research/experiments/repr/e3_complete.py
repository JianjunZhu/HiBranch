#!/usr/bin/env python3
"""E3 subtree completion: This method (freezing the G9-1a generation chain) versus control arm. New file, do not modify any frozen files (only import).

Input (e3_cut.py → e3_encode.py → this file bank): incomplete case cid's
  code bank tree outputs/e3/bank/<split>/<cid>.npz (g4_bank.build_one, arm R12s_B4, = reconstructs "normal encoding"), stub (incomplete tree bitstream ID, e3_cut's cases/<cid>.npz),
  Characterize (private bank data/e3_bank's os2s2: pose, padding, spacing, crop box).
arm (--arm):
  ours topology = g5_topo_subtree.complete(v3 posterior + sample_subtree, 3 passes); geometry/surface = G9-1a generator (TA03 + vmf independent: pose = this case's quantized pose),
          Same as condT), observe branch tokens as known elements, freeze the entire row (replacement method), denoise only new branches; squeeze guidance / penalty based on frozen knobs (configs/generation/sampling.json),
          η 1, DDIM 50; render R12s_B4 + keep_components + clean6 (same as G9-1a chain). Each input K = 4 (k = 0..3).
  Oracle topology = observed tree + ground truth subtree (the descendant structure of branches cut from the original tree, ordered by original sibling sequence); the rest same as ours.
  nopin topology same as ours, k-th; no pin observation code (all elements denoised; pose remains from this case). ablation.
  nn      nearest neighbor template (integer tree token provided by e3_nn.py; this file only renders).
seed = BASE[split] + 1000000 * tier + 10000 * k + case_index (case_index = plan.json.idx, < 10000); BASE = sel_ref 30000000 / val 40000000.
  Topological random key = [20261029, tier, case_index, k]; geometric noise stream is derived by generator from seed and anatomy index (same as g5_sample).
Observation code verification: after inverse transformation of generator output, the maximum difference between observation row and input token (should be within floating-point rounding level, g5_sample.to_stream asserts ≤ half of Δ cell); observation row used for rendering thereafter
  Record the exact value of the input token (definition of "pinning"), and log both values in the row.
Rendering: = steps of g4_sample.decode_case (build_rr → anchors → Surf.codes → rasterise → keep_components → clean6), note
  · Proportion of new branch anchors falling within keep_components after voxel removal, and new voxel branch fragments (26-connected, excluding connected components containing observed branch anchors);
  mask moved to original case crop (g4_common.to_crop) store packbits. padding: map seam group of observation tree to whole tree index, new branch "child_head ~ parent_tail" merged into parent_tail's group.
subcommand: bank (CPU), topo (CPU, multi-process), geo (GPU; --arm ours)|oracle|nopin|nn). Interpreter nnunet_v4.
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank')
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
if "--gpu" not in sys.argv:
    sys.argv[1:1] = ["--gpu", "cpu"]
import numpy as np                                                                   # noqa: E402
if "cpu" in sys.argv[sys.argv.index("--gpu") + 1]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _g = sys.argv.index("--gpu"); del sys.argv[_g:_g + 2]                             # g5_topo_prior: hide_all_gpu_when_no_gpu
import g5_topo_subtree as TS                                                         # noqa: E402 (before torch: binding)
if "--gpu" not in sys.argv:
    sys.argv[1:1] = ["--gpu", "cpu"]
import g5_sample as S5                                                               # noqa: E402
import torch                                                                         # noqa: E402

G4, C1, G = S5.G4, S5.C1, S5.G
OUT = ROOT / "outputs/e3"
BASE = {"sel_ref": 30_000_000, "val": 40_000_000}
TOPO_SEED = 20261029
TIER_ID = {"t10": 0, "t25": 1, "t50": 2}
BANK_B4 = {"sel_ref": ROOT / "outputs/gen4/bank_R12s_B4/Train", "val": ROOT / "outputs/gen4/bank_R12s_B4/Val"}
GEN_CKPT = "outputs/gen7/train/TA03/best.pt"
KNOBS = ROOT / "configs/generation/sampling.json"
DEF_KNOBS = {"eta": 1, "guide_w": 12}
ARM_SURF = "R12s_B4"


def jl(p):
    return json.loads(Path(p).read_text())


def cases(split, only=""):
    plan = jl(OUT / "cut" / split / "plan.json"); idx = {r["cid"]: r for r in plan["rows"]}; out = []
    for f in sorted((OUT / "cut" / split / "cases").glob("*.npz")):
        cid = f.name[:-4]
        if cid.endswith(".tmp"):
            continue
        r = idx[cid]
        if only and cid not in only.split(",") and r["uid"] not in only.split(","):
            continue
        out.append(dict(cid=cid, uid=r["uid"], an=r["an"], tier=r["tier"], idx=r["idx"]))
    return out


# ------------------------------------------------------------------------------------------------
# bank: code bank tree of incomplete cases
# ------------------------------------------------------------------------------------------------
def cmd_bank(a):
    import g4_bank as GB
    from multiprocessing import Pool
    enc = OUT / "enc" / a.split; dst = OUT / "bank" / a.split; dst.mkdir(parents=True, exist_ok=True)
    cs = [c for c in cases(a.split, a.only) if (enc / f"sbneck_{ARM_SURF}_c_nq" / "rep" / f"{c['cid']}.npz").exists() and not (dst / f"{c['cid']}.npz").exists()]
    jobs = [(c["cid"], ARM_SURF, str(enc), str(dst), False, str(enc / "sbneck_R12geo_rep_r12ns")) for c in cs]
    with Pool(a.workers) as p:
        res = p.map(GB.build_one, jobs)
    bad = [r for r in res if "error" in r]
    print(f"bank: {len(res) - len(bad)} Example write, failed {len(bad)}", bad[:5], flush=True)


def obs_tree(split, cid):
    b = np.load(OUT / "bank" / split / f"{cid}.npz"); z = np.load(OUT / "cut" / split / "cases" / f"{cid}.npz")
    order = b["order"].astype(np.int64); n = len(order); pos = np.empty(n, np.int64); pos[order] = np.arange(1, n + 1)
    stubs = [int(pos[s]) for s in z["stubs"] if s >= 0]
    return b, z, pos, stubs


# ------------------------------------------------------------------------------------------------
# topo: topology completion (K) + oracle topology
# ------------------------------------------------------------------------------------------------
def true_subtrees(split, c, z, pos_obs, stubs_ok_mask):
    """Each (successfully identified) branch stub's descendant structure in the original tree → {stub observation generation position: local nchild}."""
    ob = np.load(BANK_B4[split] / f"{c['uid']}.npz"); nco = ob["nchild"].astype(np.int64); ordo = ob["order"].astype(np.int64)
    po = np.empty(len(ordo), np.int64); po[ordo] = np.arange(1, len(ordo) + 1); subs = {}
    for cut, st in zip(z["cuts"], z["stubs"]):
        if st < 0:
            continue
        loc, _ = TS.subtree_local(nco, int(po[cut])); subs[int(pos_obs[st])] = loc
    return subs


def topo_job(args):
    split, c, K, verify, variant = args
    try:
        P = TS.PRIOR
        b, z, pos, stubs = obs_tree(split, c["cid"]); nco = b["nchild"].astype(np.int64); ds = str(b["ds"]); t0 = time.monotonic()
        logw = None
        if variant == "tf":                                                          # Topological correction arm: stub feature (incomplete tree code bank tree) → likelihood ratio
            import e3_topo_fix as TF
            X, _, _, _ = TF.tree_feats(b["par"], b["sb"].astype(np.float64), b["z"], c["an"]); ordo = b["order"].astype(np.int64)
            logw = {}
            for s_ in stubs:
                xs = X[int(ordo[s_ - 1])]; logw[s_] = (lambda ms, xs=xs: TS.TFM.logw_m(c["an"], xs, ms))
        res = dict(cid=c["cid"], n_obs=int(len(pos)), n_stub=len(stubs), n_stub_fail=int((z["stubs"] < 0).sum()))
        arr = {}
        for k in range(K):
            key = [TOPO_SEED, TIER_ID[c["tier"]], int(c["idx"]), k]
            r = TS.complete(P, nco, stubs, c["an"], ds, key, sweeps=3, verify=verify and k == 0, logw=logw)
            arr[f"nchild_{k}"] = r["nchild"]; arr[f"obspos_{k}"] = r["obs_pos"]
            res[f"k{k}"] = dict(n_full=int(len(r["nchild"]) - 1), m=[int(v["m"]) for v in r["stub_info"].values()],
                                n_new=int(len(r["nchild"]) - len(nco)), errs=[t for t in r["trace"] if "error" in t or "why" in t],
                                post_m_mean=[v["post_m_mean"] for v in r["stub_info"].values()])
            if verify and k == 0:
                res["verify_sample_vs_teacher"] = r["verify_maxdiff_sample_vs_teacher"]; res["verify_posterior"] = r["verify_maxdiff_posterior"]
        subs = true_subtrees(split, c, z, pos, None)
        full, op, _ = TS.merge(nco, subs); arr["nchild_oracle"] = full; arr["obspos_oracle"] = op
        res["oracle"] = dict(n_full=int(len(full) - 1), m=[int(TS.struct(s)["leaf"][0]) if len(s) > 1 else 1 for s in subs.values()])
        o = OUT / topo_dirname(variant) / split; o.mkdir(parents=True, exist_ok=True); tmp = o / f"{c['cid']}.tmp.npz"
        np.savez_compressed(tmp, info=np.array(json.dumps(res)), **arr); os.replace(tmp, o / f"{c['cid']}.npz")
        res["sec"] = round(time.monotonic() - t0, 1)
        return res
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return dict(cid=c["cid"], error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1200:])


def topo_dirname(variant):
    return "topo" if variant in (None, "", "v3") else f"topo_{variant}"


def _init_topo():
    torch.set_num_threads(1); TS.PRIOR = TS.Prior("cpu")
    import e3_topo_fix as TF
    TS.TFM = TF.load() if (TF.OUT / "model.pkl").exists() else None


def cmd_topo(a):
    from multiprocessing import Pool
    o = OUT / topo_dirname(a.topo_variant) / a.split
    cs = [c for c in cases(a.split, a.only) if (OUT / "bank" / a.split / f"{c['cid']}.npz").exists() and not (o / f"{c['cid']}.npz").exists()]
    cs = [c for i, c in enumerate(cs) if i % a.shards == a.shard]
    print(f"topo {len(cs)} cases", flush=True); o.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers, initializer=_init_topo) as p, open(o / f"topo_s{a.shard:02d}.jsonl", "a") as fh:
        for r in p.imap_unordered(topo_job, [(a.split, c, a.K, a.verify, a.topo_variant) for c in cs], chunksize=1):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
            print(r["cid"], r.get("error") or f"stubs {r['n_stub']} full {r['k0']['n_full']} oracle {r['oracle']['n_full']} {r['sec']}s "
                  + (f"verify {r.get('verify_sample_vs_teacher')} / {r.get('verify_posterior')}" if a.verify else ""), flush=True)


# ------------------------------------------------------------------------------------------------
# geo: geometry / surface + rendering
# ------------------------------------------------------------------------------------------------
def remap_junc(rep, nb_full, obs_stream_to_full, par_full):
    """Seam group characterization (endpoint 2b + e, observed bitstream ID) → full tree bitstream ID; new branch subhead merged into parent tail group → new characterization dict."""
    from common import junc_of
    groups = [[(int(obs_stream_to_full[b]), int(e)) for b, e in g] for g in junc_of(rep)]
    where = {(b, e): gi for gi, g in enumerate(groups) for b, e in g}
    is_obs = np.zeros(nb_full, bool); is_obs[obs_stream_to_full] = True
    for c in range(nb_full):
        p = int(par_full[c])
        if is_obs[c] or p < 0:
            continue
        gi = where.get((p, 1))
        if gi is None:
            groups.append([(p, 1)]); gi = len(groups) - 1; where[(p, 1)] = gi
        groups[gi].append((c, 0)); where[(c, 0)] = gi
    flat = [np.asarray(g, np.int64).reshape(-1, 2) for g in groups]
    r = dict(rep); r["junc_flat"] = np.concatenate(flat) if flat else np.zeros((0, 2), np.int64)
    r["junc_off"] = np.cumsum([0] + [len(f) for f in flat]).astype(np.int64)
    return r


def render(Sf, sid, an, par, tok, base_rep, sp, crop_shape, new_stream, out_dir):
    from tree_reconstruct import keep_components
    from scipy import ndimage as ndi
    import g5_clean as CL
    z, sb, u = G4.split_tok(tok, par); row = dict(sid=sid, nb=int(len(par)))
    if not (np.isfinite(z).all() and np.isfinite(sb).all() and np.isfinite(u).all()):
        row["error"] = "non-finite token"; return row, None
    rr = G4.build_rr(par, z, sb, an, base_rep, True); C, R, own, t = G4.anchors(rr, Sf.K)
    lo, shape = G4.grid_box(C, R, sp); Cg = C - lo * sp; inp = G4.expand_inputs(rr, Cg, R, own, t, sp, Sf.K)
    if float(np.prod(shape)) > 4.0e9:
        row["error"] = "grid too large"; return row, None
    Zs, Zj = Sf.codes(inp, u); P = Sf.rasterise(inp, Zs, Zj, Cg, R, shape, sp, workers=8)
    Pk = keep_components(P) if P.any() else P; Pc, st = CL.clean6(Pk); row["clean6"] = st
    isnew = np.zeros(len(par), bool); isnew[new_stream] = True
    vi = np.clip(np.round(Cg / sp).astype(np.int64), 0, np.asarray(shape) - 1); inP = P[tuple(vi.T)]; inK = Pk[tuple(vi.T)]
    an_new = (own >= 0) & isnew[np.maximum(own, 0)]; an_obs = (own >= 0) & ~isnew[np.maximum(own, 0)]
    row["new_anchor"] = int(an_new.sum()); row["new_anchor_in_raw"] = int((an_new & inP).sum()); row["new_anchor_removed_by_kc"] = int((an_new & inP & ~inK).sum())
    # Number of new branch anchors in blocks within the final mask 26 that are neighbor-connected and contain no observed branch anchor points
    lab, nl = ndi.label(Pc, structure=np.ones((3, 3, 3), bool)); lv = lab[tuple(vi.T)]
    obs_lab = set(np.unique(lv[an_obs & (lv > 0)]).tolist())
    disc = an_new & (lv > 0) & ~np.isin(lv, list(obs_lab)) if obs_lab else an_new & (lv > 0)
    row["new_anchor_disconnected"] = int(disc.sum()); row["n_cc_final"] = int(nl)
    branches_disc = np.unique(own[disc]); row["new_branch_disconnected"] = int(len(branches_disc))
    row["new_branch_removed"] = int(len(np.unique(own[an_new & inP & ~inK]))) if (an_new & inP & ~inK).any() else 0
    import g5_eval_l2 as L2                                                          # Next reading: crossing (g5_eval_l2.crossing, proportion involved in branch)
    cr = L2.crossing(par, C, own, t, R / Sf.K); row["crossing"] = float(cr[0]); row["crossing_npair"] = int(cr[2])
    M = G4.to_crop(Pc, lo, crop_shape); row["vox"] = int(M.sum()); row["vox_outside_crop"] = int(Pc.sum() - M.sum())
    if out_dir is not None:
        G.save_mask(Path(out_dir) / f"{sid}.npz", M)
        dd = Path(out_dir).parent / "diag"; dd.mkdir(parents=True, exist_ok=True)               # New branch anchor (clip box mm): branch recall use
        np.savez_compressed(dd / f"{sid}.npz", C_new=C[an_new].astype(np.float32), r_new=(R[an_new] / Sf.K).astype(np.float32), own_new=own[an_new].astype(np.int32),
                            par=np.asarray(par, np.int32), new_stream=np.asarray(new_stream, np.int32))
    return row, M


class GeoRunner:
    def __init__(self, a):
        import g4_sample as GS
        import g5_pose_model  # noqa: F401
        self.dev = torch.device("cuda:0"); torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
        self.gen = S5.load_generator("g7_gen", S5.ROOT / GEN_CKPT, self.dev); self.Sf = GS.Surf(ARM_SURF, self.dev)
        assert self.gen.codec.k == self.Sf.k; self.km = jl(KNOBS)

    def knobs(self, an):
        return dict(self.km.get(an, DEF_KNOBS))


def make_item(runner, split, c, k, nchild_full, obspos, b, rep_obs, pin, seed_k=None):
    gen = runner.gen; D = gen.codec.D; tp = S5.topo_arrays(nchild_full); n = tp["n"]
    seed = BASE[split] + 1_000_000 * TIER_ID[c["tier"]] + 10_000 * (k if seed_k is None else seed_k) + int(c["idx"])
    pose = S5.pose_of_rep(rep_obs, "own")
    it = S5.make_item(f"{c['cid']}_k{k}", c["an"], str(b["ds"]), seed, 0, 0, tp, pose); it.update(uid=None, known_D=D)
    em = G4.elem_mask(n, tp["droot"], D); tok_obs = b["tok"].astype(np.float64)                  # Observation tree generation order (n_obs + 1, D)
    assert tok_obs.shape[1] == D
    known = np.zeros((n + 1, D)); mask = np.zeros((n + 1, D), bool); op = np.asarray(obspos)
    known[op[1:]] = tok_obs[1:]; mask[op[1:]] = em[op[1:]]
    assert np.array_equal(np.asarray(b["droot"], bool)[1:], tp["droot"][op[1:]]), "An observed root is no longer a root in the full tree"
    if pin:
        it["known"] = dict(tok=known, mask=mask)
    it["_known_tok"] = known; it["_known_mask"] = mask; it["_obspos"] = op
    return it


def finish_item(runner, it, x, b, rep_obs, split, c, pin):
    gen = runner.gen; D = gen.codec.D; em = G4.elem_mask(it["n"], it["droot"], D); raw = gen.codec.inv(np.asarray(x, np.float64)) * em
    km = it["_known_mask"]; dev_obs = float(np.abs(raw - it["_known_tok"])[km].max()) if km.any() else 0.0
    if pin:
        raw = np.where(km, it["_known_tok"], raw)                                     # Fix: the observed element takes the exact value of the input token
    tok = G4.gen_to_stream_tok(raw, it["order"]); par = it["par"]
    # bitstream index → full tree bitstream index
    ordo = b["order"].astype(np.int64); op = it["_obspos"]; full_order = it["order"]
    obs_to_full = np.empty(len(ordo), np.int64); obs_to_full[ordo] = full_order[op[1:] - 1]
    isnew = np.ones(len(par), bool); isnew[obs_to_full] = False
    if pin:
        bt = np.asarray(b["tok"], np.float64); obs_stream_tok = G4.gen_to_stream_tok(bt, ordo)
        emo = G4.elem_mask(len(ordo), np.asarray(b["droot"], bool), D); emo_s = G4.gen_to_stream_tok(emo.astype(np.float64), ordo) > 0
        assert np.array_equal(tok[obs_to_full][emo_s], obs_stream_tok[emo_s]), "Observed codes changed at the bit level"
    base = remap_junc(rep_obs, len(par), obs_to_full, par)
    return tok, par, base, np.nonzero(isnew)[0], dev_obs


def cmd_geo(a):
    from common import load_rep
    runner = GeoRunner(a); arm = a.arm; pin = arm in ("ours", "oracle", "nn")
    o = OUT / "runs" / a.split / (arm + (f"_{a.topo_variant}" if (arm == "ours" and a.topo_variant not in (None, "", "v3")) else "") + (f"_{a.tag}" if a.tag else "")); (o / "masks").mkdir(parents=True, exist_ok=True)
    if a.knobs_override:
        ov = json.loads(a.knobs_override); runner.km = {an_: {**runner.knobs(an_), **ov} for an_ in C1.AN_ORDER}
    tdir = OUT / topo_dirname(a.topo_variant) / a.split
    cs = [c for c in cases(a.split, a.only) if (tdir / f"{c['cid']}.npz").exists()]
    cs = [c for i, c in enumerate(cs) if i % a.shards == a.shard]
    Ks = [0] if arm == "nn" else list(range(a.K))
    fh = open(o / f"rows_s{a.shard:02d}.jsonl", "a", encoding="utf-8"); t_all = time.monotonic()
    for an in (list(reversed(C1.AN_ORDER)) if a.reverse else C1.AN_ORDER):
        ca = [c for c in cs if c["an"] == an]
        if a.reverse:
            ca = ca[::-1]
        for s0 in range(0, len(ca), a.chunk):
            chunk = ca[s0:s0 + a.chunk]; items, ctx = [], []
            for c in chunk:
                b, z, pos, stubs = obs_tree(a.split, c["cid"]); rep_obs = load_rep(c["cid"], "os2s2"); tz = np.load(tdir / f"{c['cid']}.npz")
                for k in Ks:
                    sid = f"{c['cid']}_k{k}"
                    if (o / "masks" / f"{sid}.npz").exists():
                        continue
                    if arm == "oracle":
                        nch, op = tz["nchild_oracle"], tz["obspos_oracle"]
                    elif arm == "nn":
                        nz = np.load(OUT / "nn" / a.split / f"{c['cid']}.npz"); nch, op = nz["nchild"], nz["obspos"]
                    else:
                        nch, op = tz[f"nchild_{k}"], tz[f"obspos_{k}"]
                    it = make_item(runner, a.split, c, k, nch, op, b, rep_obs, pin and arm != "nn")
                    if arm == "nn":
                        it["_nn_tok"] = nz["tok_gen"]
                    items.append(it); ctx.append((c, k, b, rep_obs))
            if not items:
                continue
            gi = [i for i, it in enumerate(items) if "_nn_tok" not in it]; X = [None] * len(items)
            if gi:
                t0 = time.monotonic(); out = runner.gen.sample([items[i] for i in gi], 0, runner.knobs(an))
                for i, x in zip(gi, out):
                    X[i] = x
                t_samp = (time.monotonic() - t0) / len(gi)
            for it, x, (c, k, b, rep_obs) in zip(items, X, ctx):
                t1 = time.monotonic()
                if (o / "masks" / f"{it['sid']}.npz").exists():                       # Another process (--reverse complementation) has rendered
                    continue
                try:
                    if "_nn_tok" in it:                                               # nn: e3_nn given integer tree original value token (generation order); observation row = input
                        x = runner.gen.codec.fwd(np.asarray(it["_nn_tok"], np.float64)) * G4.elem_mask(it["n"], it["droot"], runner.gen.codec.D)
                    tok, par, base, new_stream, dev_obs = finish_item(runner, it, x, b, rep_obs, a.split, c, pin)
                    crop_shape = tuple(int(v) for v in np.load(Path(os.environ["ARBOR_BANK"]) / f"{c['cid']}.npz")["crop_shape"])
                    sp = np.asarray(rep_obs_spacing(c["cid"]), np.float64)
                    row, _ = render(runner.Sf, it["sid"], an, par, tok, base, sp, crop_shape, new_stream, o / "masks")
                    row.update(cid=c["cid"], k=k, arm=arm, an=an, tier=c["tier"], seed=it["seed"], n_obs=int(len(b["order"])), n_new=int(len(new_stream)),
                               obs_code_maxdev_before_pin=dev_obs, t_render=round(time.monotonic() - t1, 2), t_sample=round(t_samp, 2) if gi else None)
                except Exception as e:                                                # noqa: BLE001
                    import traceback
                    row = dict(sid=it["sid"], cid=c["cid"], k=k, arm=arm, an=an, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
                fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
            print(f"[geo {arm}] {an} {s0 + len(chunk)}/{len(ca)} cases, {time.monotonic() - t_all:.0f}s", flush=True)
    meta = dict(arm=arm, split=a.split, generator=runner.gen.info(), surf=ARM_SURF, surf_sha=runner.Sf.sha, knobs=runner.km, default_knobs=DEF_KNOBS,
                script_sha256=S5.sha(__file__), topo_sha256=S5.sha(ROOT / "experiments/repr/g5_topo_subtree.py"), time=time.strftime("%F %T"))
    (o / f"meta_s{a.shard:02d}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))


def rep_obs_spacing(cid):
    """Rendering and evaluation spacing: private bank float32 spacing (same protocol as reconstruction chain grid_of)."""
    return np.load(Path(os.environ["ARBOR_BANK"]) / f"{cid}.npz")["spacing"].astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["bank", "topo", "geo"]); ap.add_argument("--gpu", default="cpu"); ap.add_argument("--split", default="sel_ref", choices=["sel_ref", "val"])
    ap.add_argument("--arm", default="ours", choices=["ours", "oracle", "nopin", "nn"]); ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--only", default=""); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=16); ap.add_argument("--mem-gb", type=float, default=12.0); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--tag", default="", help="Diagnosis development: output to runs/<split>/<arm>_<tag>")
    ap.add_argument("--topo-variant", default="v3", choices=["v3", "tf"], help="Topology: v3 (original) or tf (topology-corrected arm, §82.42.140); when tf, topo directory topo_tf, geo output runs/<split>/<arm>_tf")
    ap.add_argument("--reverse", action="store_true", help="Refine slices: reverse anatomy and case processing (parallel to forward slicing, skip already rendered)")
    ap.add_argument("--knobs-override", default="", help='Diagnostic development: coverage sampling settings (JSON, e.g., {’guide_w’: 0})')
    a = ap.parse_args()
    dict(bank=cmd_bank, topo=cmd_topo, geo=cmd_geo)[a.cmd](a)


if __name__ == "__main__":
    main()
