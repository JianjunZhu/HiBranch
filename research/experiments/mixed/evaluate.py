#!/usr/bin/env python3
"""End-to-end evaluation of mixed training (EXPERIMENT_LOG §81), three arms per case, aggregated by dataset.

  anchor original anchor C, R -> readout -> {Phi < 0}: upper bound of readout itself
  rep → uncompressed representation → decode_graph (zero-bit suturing) → anchor → readout: upper bound of the representation itself
  codec representation -> hybrid codec (quantization) -> decode -> decode_graph -> anchor -> readout: this method; also report per-tree bytes
  cap / cap_codec: directly draw a frustum capsule using anchors from the above two; zero-learning baseline; cap and §78 probe share the same protocol (D{stage}); per-case reconciliation
Scoring: clDice (primary), TD (per-component connectivity requirement), Dice; reference = preprocessed mask and Lee skeleton from the bank (same protocol as §78 probe).
Evaluate only on voxels covered by the anchor-supported sphere (radius R = K·r); mark voxels not covered as external.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/mixed"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/data_prep"))
from common import BANK, uids, load_rep, junc_of, anchor_features_canon, support_mask, load_mask  # noqa: E402


@torch.no_grad()
def rasterise_readout(C, R, shape, sp, gen, dec, dev, chunk=250_000):
    from tree_graph import query_patches
    from train_b1 import blend
    C = np.asarray(C, np.float64); R = np.asarray(R, np.float64)
    cand = np.argwhere(support_mask(C, R, shape, sp))
    out = np.zeros(shape, bool)
    if len(cand) == 0:
        return out
    z = gen(None, torch.as_tensor(anchor_features_canon(C, R), device=dev))
    T = lambda v, t=torch.float32: torch.as_tensor(v, dtype=t, device=dev)
    for i in range(0, len(cand), chunk):
        vox = cand[i:i + chunk]
        idx, wgt, off, rad = query_patches(vox * sp, C, R, warn=False, workers=QUERY_WORKERS)
        cov = (idx >= 0).any(1)
        if not cov.any():
            continue
        phi = blend(z, dec, T(idx[cov], torch.int64), T(wgt[cov]), T(off[cov]), T(rad[cov])).cpu().numpy()
        v = vox[cov][phi < 0]
        out[v[:, 0], v[:, 1], v[:, 2]] = True
    return out


QUERY_WORKERS = 2                         # thread count for cKDTree; do not let each shard fully occupy all cores when using multiple shards


def ref_skeleton(uid, mk):
    """Reference skeleton (Lee): cache case in bank directory; same mask for all candidates, no need to recompute at selection stage."""
    p = BANK / f"{uid}.refskel.npz"
    if p.is_file():
        return np.unpackbits(np.load(p)["bits"])[: mk.size].reshape(mk.shape).astype(bool)
    from skimage.morphology import skeletonize
    sk = skeletonize(mk, method="lee").astype(bool)
    tmp = BANK / f"{uid}.refskel.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, bits=np.packbits(sk.ravel())); tmp.replace(p)
    return sk


def load_readout(path, dev):
    from generalize_b1 import Gen
    from learned_local import Decoder
    ck = torch.load(path, map_location=dev, weights_only=False)
    assert ck.get("feature") == "anchor_features_canon", "The feature of anchors with fixed symbols must be trained"
    gen = Gen(0, ck["feat_dim"], ck["latent_dim"]).to(dev); dec = Decoder(ck["latent_dim"], 64, 3).to(dev)
    gen.load_state_dict(ck["gen"]); dec.load_state_dict(ck["dec"]); gen.eval(); dec.eval()
    return gen, dec


def load_codec(path, dev):
    from mixed_codec import MixedCodec
    ck = torch.load(path, map_location=dev, weights_only=False); m = ck["meta"]
    stats = {k: {kk: (np.asarray(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()} for k, v in m["stats"].items()}
    A = m["args"]
    model = MixedCodec({k: v["feat"] for k, v in stats.items()}, A["d_model"], A["layers"], G=A["groups"], grp=A["group_dim"]).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    model.rep_version = A.get("rep", "v1")                    # v1 checkpoint lacks this field, i.e. v1
    return model, stats


def decode_rep(rep_like, curve, rprof):
    """Characterize -> anchor (C, R=K·r) and capsule edge; suture read junc group, zero bit."""
    from graph_rep import decode_graph, decoded_graph_edges
    r = dict(curve=curve, rprof=rprof, deg=rep_like["deg"], rdeg=rep_like["rdeg"], basis=rep_like["basis"],
             root_pos=rep_like["root_pos"], root_frame=rep_like["root_frame"], parent_idx=rep_like["parent_idx"],
             n_branch=rep_like["n_branch"], junc=junc_of(rep_like))
    C, R, own = decode_graph(r, alpha=1.0, K=2.0, synth_junc=True)
    return C, R, decoded_graph_edges(r, own)


def one(uid, gen, dec, codec, stats, dev, arms, rep="v1"):
    import probe_datasets as PD
    from mixed_codec import prepare
    from metrics_full import reference_full, score_full
    t0 = time.monotonic()
    d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); mk = load_mask(d); shape = mk.shape
    ref = reference_full(uid, mk, ref_skeleton(uid, mk), BANK)          # §81.17: Dice/clDice/TD/BD/precision/recall
    out = dict(uid=uid, ds=str(d["ds"]), anatomy=str(d["anatomy"]), split=str(d["split"]))
    if "anchor" in arms:
        out["anchor"] = score_full(rasterise_readout(d["C"], d["R"], shape, sp, gen, dec, dev), ref)
    r = load_rep(uid, rep)
    if arms & {"rep", "cap"}:
        C, R, E = decode_rep(r, r["curve"], r["rprof"])
        if "rep" in arms:
            out["rep"] = score_full(rasterise_readout(C, R, shape, sp, gen, dec, dev), ref)
        if "cap" in arms:
            out["cap"] = score_full(PD.rasterise_capsules(C, R / 2.0, E, shape, sp), ref)
    if arms & {"codec", "cap_codec"} and codec is not None:
        prepare([r], stats)
        with torch.no_grad():
            o = codec([r], dev)
        s = stats[r["anatomy"]]; n = r["n_branch"]
        v = o["out"][0, :n].cpu().numpy().astype(np.float64) * s["sd"] + s["mu"]; cd = 3 * (r["deg"] + 1)
        C, R, E = decode_rep(r, v[:, :cd], v[:, cd:])
        by = dict(bytes_payload=float(o["bits"]) / 8.0, bytes_extra_edges=float(r["extra_bits"]) / 8.0)
        if "codec" in arms:
            out["codec"] = score_full(rasterise_readout(C, R, shape, sp, gen, dec, dev), ref) | by
        if "cap_codec" in arms:
            out["cap_codec"] = score_full(PD.rasterise_capsules(C, R / 2.0, E, shape, sp), ref) | by
    out["sec"] = round(time.monotonic() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readout", type=Path, default=None); ap.add_argument("--codec", type=Path, default=None)
    ap.add_argument("--split", default="Val", choices=["Val", "Test"])
    ap.add_argument("--arms", default="anchor,rep,codec,cap,cap_codec"); ap.add_argument("--datasets", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rep", default=None, choices=["v1", "os2", "os2s", "os2s2"],
                    help="Version characterization; when --codec is provided, default version is taken from checkpoint meta; error if inconsistent")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--threads", type=int, default=4,
                    help="PyTorch CPU threads; default full-core causes idle spinning and slows down each step on shared machines (measured 334 ms/step)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.split == "Test":
        assert (a.out.parent / "FREEZE.json").is_file(), "Before reading Test, FREEZE.json must be written (frozen checkpoint and protocol)"
    dev = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = True
    gen, dec = load_readout(a.readout, dev) if a.readout else (None, None)
    codec, stats = load_codec(a.codec, dev) if a.codec else (None, None)
    rep = a.rep or (codec.rep_version if codec is not None else "v1")
    if codec is not None:
        assert rep == codec.rep_version, f"--rep {rep} Representations used for codec training {codec.rep_version} mismatch"
    ids = uids(a.split, set(a.datasets.split(",")) if a.datasets else None)
    if a.limit:
        ids = [x for ds in sorted({d for d, _ in ids}) for x in [y for y in ids if y[0] == ds][:a.limit]]
    ids = [u for i, (_, u) in enumerate(ids) if i % a.shards == a.shard]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["uid"] for l in open(a.out)} if a.out.exists() else set()
    arms = set(a.arms.split(","))
    with open(a.out, "a") as fh:
        for u in ids:
            if u in done:
                continue
            try:
                res = one(u, gen, dec, codec, stats, dev, arms, rep)
            except Exception as e:
                res = dict(uid=u, error=repr(e)[:300])
            res["rep_version"] = rep
            fh.write(json.dumps(res) + "\n"); fh.flush()


if __name__ == "__main__":
    main()
