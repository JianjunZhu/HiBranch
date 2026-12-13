#!/usr/bin/env python3
"""§82.42.87 / §82.82.88 VesselGPT Official Sampling + Donor Agreed Mask (Read-Only Train).

Sampling (official test-stage2.ipynb protocol, same as vg_sample.py): start = [EOS] + first 16 tokens of reference tree (root node); generate(max_length = n_positions,
temperature 1.0, do_sample, num_beams 1, eos 256, pad 257); decoding = tokens_to_data → |x| < 1e-2 set 0 → deserialize_pre_order_k.
Token count not multiple of 16 / contains EOS·PAD (official decoding will throw error) or deserialization results in null → decoding fails, counted as missing (§82.42.88, Clause 5), no sampling compensation.
seed: generate torch seed = sha1(vg-gen, anatomy, s, i); reference tree = one sampled from sorted tokens (runs/<anatomy>/tok/*.tok) of anatomy training tokens, by sha1(vg-ref, anatomy, s, i).

Number of samples and naming (§82.42.88, Paragraph 3):
  - Aorta: sel_ref aorta case count (40), sample name tau_aorta_t1_<i:04d>.
  - Coronary: Generate samples by single connected tree [Scheme A data adaptation] — sample count = sum of connected tree numbers across each case of coronary (connected tree definition same as training: minimum spanning forest in anchor graph)
    ≥ 2 anchors per component); expand tree index k in order of sel_ref case j, within case by descending anchor count, sample name tau_coronary_t1_<i:04d>, record (j, k).

Donor (§82.42.88, Paragraph 1):
  - Aorta: one case sampled from the "split.json train" anatomy section via sha1(vg-donor, anatomy, s, i).
  - Coronary: for each sel_ref case slot j, sample 1 donor case via sha1(vg-donor, coronary, s, j) (all trees in the same case slot share one donor case);
    donor_tree = the k-th largest connected tree by anchor count in the donor case ("same index": 0 = maximum, typically left coronary); if fewer than k + 1 trees, take the smallest one (recorded as donor_tree_fallback).
  -donor_tree_corresponding_mask_component = the top 26-connected component (same as vg_prep) where the tree anchor points are most concentrated (voxel bounding box in mm, voxel center i·spacing) and spacing.
Return voxel: center of capsule bounding box (node ± radius) of sample (normalized units) → center of donor component bounding box; scale = longest half-edge of donor bounding box / longest half-edge of sample bounding box
(Isotropic scaling, no rotation); rasterize capsule cone in donor voxel coordinate system using donor spacing (anisotropic) (probe_datasets.rasterise_capsules),
Node radius = average distance from B-spline 50 points of cross-section to node center, i.e., equivalent circular cross-section; degenerate cross-section inherits parent node). Saved mesh = foreground bounding box expanded by 8 voxels,
grid_lo is the donor voxel coordinate in the donor voxel coordinate system; if the number of grid voxels > 2 × Train max cropping box (gen_eval computation protection), then skip rasterization, mark skip_recon.
Record fields same as OccNet (§82.42.86 Execution Record 2): n_anchor = number of nodes, finite, tube_ext_mm = capsule bounding box (mm), mask_* etc.
Output <out>/samples_s<shard>.jsonl, <out>/u_sample/masks/<sid>.npz, <out>/tok/<sid>.tok, <out>/npy/<sid>.npy (decoding array).
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vg_common as G                                         # noqa: E402

import numpy as np

BANK = Path(os.environ.get("ARBOR_BANK", Path(__file__).resolve().parents[3] / "data/mixed_bank_v1"))
MARGIN = 8
GRID_FACTOR = 2.0


def seed_of(*parts):
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def load_mask(d):
    shape = tuple(int(x) for x in d["crop_shape"])
    return np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)


def trees_of(uid):
    """→ (mask, spacing, [(anchor_count, mask_component_id)] sorted by anchor_count descending); connected_tree = component in the minimum spanning forest of anchor graph with ≥ 2 anchors (same as vg_prep)."""
    from scipy import ndimage as ndi
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
    d = np.load(BANK / f"{uid}.npz"); M = load_mask(d); sp = d["spacing"].astype(np.float64)
    C = d["C"].astype(np.float64); E = d["E_all"].astype(np.int64); E = E[E[:, 0] != E[:, 1]]; E = np.unique(np.sort(E, 1), axis=0); n = len(C)
    w = np.linalg.norm(C[E[:, 0]] - C[E[:, 1]], axis=1) + 1e-9
    T = minimum_spanning_tree(coo_matrix((w, (E[:, 0], E[:, 1])), shape=(n, n))).tocoo()
    nc, comp = connected_components(coo_matrix((np.ones(len(T.row)), (T.row, T.col)), shape=(n, n)), directed=False)
    lab, _ = ndi.label(M, structure=np.ones((3, 3, 3)))
    alab = lab[tuple(np.clip(np.rint(C / sp).astype(np.int64), 0, np.array(M.shape) - 1).T)]
    out = []
    for c in range(nc):
        idx = np.flatnonzero(comp == c)
        if len(idx) < 2:
            continue
        L = alab[idx]; L = L[L > 0]
        out.append((len(idx), int(np.bincount(L).argmax()) if len(L) else -1))
    out.sort(key=lambda x: -x[0])
    return lab, sp, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--anat", required=True, choices=["aorta", "coronary"])
    ap.add_argument("--run", required=True, help="runs/<anatomy> (containing stage1/, gpt2/, tok/)")
    ap.add_argument("--e1", type=int, required=True)
    ap.add_argument("--e2", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s", type=int, default=100)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--stage", default="tau", choices=["tau", "val", "test"] if os.environ.get("HIBRANCH_FROZEN_GENERATION") == "vesselgpt" else ["tau", "val"], help="+ val = Val once, sample name val_<anatomy>_t1_<i>, example slot follows --ref-list’s Val list (same as Train using sel_ref); default tau behavior unchanged")
    ap.add_argument("--ref-list", default="", help="Val roster JSON for --stage val, {anatomy: [uid, ...]} in g0_common.by_anat(’Val’) order")
    a = ap.parse_args()
    sys.path.insert(0, str(G.ROOT / "experiments/repr"))
    from train_limits import load
    crop_max = load("crop")[a.anat]["max"]
    G.pin_gpu()
    import torch
    from transformers import GPT2LMHeadModel
    from Stage1.modelsMultitalk.stage1_vocaset import VQAutoEncoder
    from tree_functions import tokens_to_data, deserialize_pre_order_k
    sys.path.insert(0, str(G.ROOT / "experiments/data_prep"))
    import probe_datasets as PD
    import vg_tomask as TM
    an = a.anat; run = Path(a.run); out = Path(a.out)
    (out / "u_sample" / "masks").mkdir(parents=True, exist_ok=True); (out / "tok").mkdir(exist_ok=True); (out / "npy").mkdir(exist_ok=True)
    sp_json = json.loads((G.ROOT / "outputs/repr/g1/split.json").read_text())
    if a.stage in ("val", "test"):
        sel = list(json.loads(Path(a.ref_list).read_text())[an])
    else:
        sel = list(json.loads((G.ROOT / "outputs/repr/g0/subsets.json").read_text())["sel_ref"][an])
        assert sel == list(sp_json["sel_ref"][an]), "sel_ref sequence inconsistency"
    train = list(sp_json["train"][an])
    if an == "aorta":
        slots = [dict(j=i, k=0) for i in range(len(sel))]
    else:
        slots = []
        for j, u in enumerate(sel):
            _, _, tr = trees_of(u)
            slots += [dict(j=j, k=k, sel_uid=u) for k in range(len(tr))]
    (out / f"slots_{an}.json").write_text(json.dumps(slots))
    device = torch.device("cuda")
    gpt_dir = run / "gpt2" / f"ep{a.e2}"
    model = GPT2LMHeadModel.from_pretrained(gpt_dir).to(device).eval(); max_size = model.config.n_positions
    ae = VQAutoEncoder(G.Args()).to(device)
    ae.load_state_dict(torch.load(run / "stage1" / f"ep{a.e1}.pth", map_location=device, weights_only=False)["model_state_dict"]); ae.eval()
    refs = sorted((run / "tok").glob("*.tok"))
    logf = out / f"samples_s{a.shard:02d}.jsonl"
    done = {json.loads(l)["sid"] for l in open(logf)} if logf.exists() else set()
    donor_cache = {}
    for i, sl in enumerate(slots):
        sid = f"{a.stage}_{an}_t1_{i:04d}"
        if sid in done:
            continue
        t0 = time.monotonic()
        sg = seed_of("vg-gen", an, a.s, i); ref = refs[int(np.random.default_rng(seed_of("vg-ref", an, a.s, i)).integers(len(refs)))]
        dkey = i if an == "aorta" else sl["j"]
        donor = train[int(np.random.default_rng(seed_of("vg-donor", an, a.s, dkey)).integers(len(train)))]
        rec = dict(sid=sid, an=an, uid=None, donor=donor, s=a.s, i=i, stage=a.stage, slot=sl, seed_gen=sg, ref_tok=ref.name, generator="vesselgpt_official",
                   ckpt_gpt=str(gpt_dir), ckpt_vq=str(run / "stage1" / f"ep{a.e1}.pth"), n_positions=max_size, single_tree=(an == "coronary"))
        torch.manual_seed(sg)
        prefix = torch.load(ref, weights_only=False)[:16].unsqueeze(0).to(device)
        start = torch.cat((torch.tensor([[G.EOS]]).to(device), prefix), dim=1)
        with torch.no_grad():
            tokens = model.generate(start, max_length=max_size, temperature=1.0, do_sample=True, eos_token_id=G.EOS, pad_token_id=G.PAD, num_beams=1).flatten()
        torch.save(tokens.cpu(), out / "tok" / f"{sid}.tok")
        body = tokens[1:]
        if body.numel() and body[-1] == G.EOS:
            body = body[:-1]
        rec.update(n_tok=int(tokens.numel()), ended_eos=bool(tokens[-1].item() == G.EOS), n_body_tok_mod16=int(body.numel() % 16), n_special_inside=int((body >= 256).sum()))
        ok = False
        try:
            if rec["n_body_tok_mod16"] or rec["n_special_inside"] or body.numel() == 0:
                raise ValueError("Official decoding will fail")
            data = tokens_to_data(tokens, device, ae).numpy()[0]; data[abs(data) < 1e-2] = 0
            np.save(out / "npy" / f"{sid}.npy", data)
            tree, rest = deserialize_pre_order_k(list(data.flatten()), k=39)
            if tree is None:
                raise ValueError("empty tree")
            C, R, E = TM.tree_to_graph(tree)
            ok = bool(np.isfinite(C).all() and np.isfinite(R).all())
            rec.update(slots=int(len(data)), leftover_slots=int(len(rest) // 39), n_anchor=int(len(C)), finite=ok)
        except Exception as e:                                                   # noqa: BLE001
            rec.update(error=repr(e)[:200], finite=False, n_anchor=0)
        if ok:
            if donor not in donor_cache:
                donor_cache[donor] = trees_of(donor)
            lab, sp, tr = donor_cache[donor]
            k = sl["k"]; kk = min(k, len(tr) - 1); rec["donor_tree"] = kk; rec["donor_tree_fallback"] = kk != k
            idx = np.argwhere(lab == tr[kk][1]) if tr[kk][1] > 0 else np.argwhere(lab > 0)
            dlo = idx.min(0) * sp; dhi = idx.max(0) * sp; dc = (dlo + dhi) / 2; dhalf = float(((dhi - dlo) / 2).max())
            R = np.abs(R); ulo = (C - R[:, None]).min(0); uhi = (C + R[:, None]).max(0); uc = (ulo + uhi) / 2; uhalf = float(((uhi - ulo) / 2).max())
            scale = dhalf / max(uhalf, 1e-12)
            Cm = (C - uc) * scale + dc; Rm = R * scale
            tlo = (Cm - Rm[:, None]).min(0); thi = (Cm + Rm[:, None]).max(0)
            ilo = np.floor(tlo / sp).astype(np.int64) - MARGIN; ihi = np.ceil(thi / sp).astype(np.int64) + MARGIN
            shp = tuple(int(x) for x in (ihi - ilo + 1))
            rec.update(spacing=sp.tolist(), scale_mm_per_unit=scale, donor_bbox_lo_mm=dlo.round(3).tolist(), donor_bbox_hi_mm=dhi.round(3).tolist(),
                       tube_ext_mm=(thi - tlo).tolist(), tube_lo_mm=tlo.tolist(), tube_hi_mm=thi.tolist(), radius_mm_median=float(np.median(Rm)))
            if float(np.prod(shp)) > GRID_FACTOR * crop_max:
                rec.update(skip_recon=True, grid_shape=list(shp), grid_lo=ilo.tolist(), mask_vox={"u_sample": 0}, mask_ext_mm=None, mask_ext_mm_by={"u_sample": None})
            else:
                P = PD.rasterise_capsules(Cm - ilo * sp, Rm, E, shp, sp); nz = np.argwhere(P)
                if len(nz):
                    a0 = np.maximum(nz.min(0) - MARGIN, 0); a1 = np.minimum(nz.max(0) + 1 + MARGIN, shp)
                    Q = P[tuple(slice(int(a0[t]), int(a1[t])) for t in range(3))]
                    ext = ((nz.max(0) - nz.min(0) + 1) * sp).tolist(); glo = (ilo + a0).tolist()
                    TM_save = out / "u_sample" / "masks" / f"{sid}.npz"; tmp = TM_save.with_suffix(".tmp.npz")
                    np.savez(tmp, bits=np.packbits(Q.ravel()), shape=np.array(Q.shape), spacing=sp, donor=donor, grid_lo=np.asarray(glo, np.int64)); tmp.replace(TM_save)
                    rec.update(grid_lo=glo, grid_shape=list(Q.shape), mask_vox={"u_sample": int(P.sum())}, mask_ext_mm=ext, mask_ext_mm_by={"u_sample": ext})
                else:
                    rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=[0.0, 0.0, 0.0], mask_ext_mm_by={"u_sample": [0.0, 0.0, 0.0]}, empty=True)
        else:
            rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=None, mask_ext_mm_by={"u_sample": None}, tube_ext_mm=None)
        rec["t_total"] = round(time.monotonic() - t0, 2)
        with open(logf, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(sid, donor, rec.get("n_anchor"), rec["mask_vox"]["u_sample"], rec["t_total"], flush=True)
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
