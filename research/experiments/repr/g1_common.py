#!/usr/bin/env python3
"""T2a Generate Stage 1 (G1, EXPERIMENT_LOG §82.42.30) shared: path, GPU binding, symbol bank read/write, generation order ↔ bitstream index.

Depends only on numpy (without importing torch), thus can be imported before GPU binding. Reads only Train (as split by g0_common/common), does not read Val/Test.

Generation order (token order in the outer Transformer)
  Position 0: Virtual super-root: its "number of child branches" = the number of roots of this (forest). In 1169 out of 4505 cases, there are multiple roots (all coronary branches ≥ 2),
              bitstream uses the head's nb to let topo_decode know to open another tree; during generation, there is no nb, so the root count is treated as the sub-branch count of the super-root.
  Position 1..nb: all branches, level by level by depth; within each level, ordered by parent branch order, then by sibling order (= bitstream index ascending). That is, breadth-first order starting from the root.
Bitstream index (rule of geo_bitstream.topo_decode / pop_order): when stack is empty, create a new root and assign the next index; when branch b is popped, its child branches take consecutive indices,
  Push in ascending order by index. gen_to_stream restores generation order to bitstream index according to this rule; on real data, stream_to_gen → gen_to_stream is identity (per-case assertion at build time).
"""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/repr/g1"
SYM = OUT / "symbols"
SPLIT = OUT / "split.json"
PIDS = OUT / "pids"

P = 24                                   # Geometry code dimension (= geo_ctx.P)
NF = P + 2                               # Number of fields per branch: k, yq×24, number of subbranches (number of subbranches at the end)
AR_N = 64                                # number of child branches support 0..63 (= geo_bitstream.AR_N)
YQ_S = 4095                              # Geometry support ±4095 (= geo_bitstream.YQ_S)
AN_ORDER = ["airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric"]   # = g0_common.AN_ORDER


def pin_gpu(default=None):
    """First set CUDA_VISIBLE_DEVICES before importing torch (this project has previously encountered an incident of incorrect GPU 0 initialization due to premature CUDA setup).
    Take command-line --gpu N (otherwise use environment variable; if neither, error out, never default to GPU 0). After binding, scripts shall uniformly use cuda:0."""
    assert "torch" not in sys.modules, "pin_gpu must be called before import torch"
    gpu = default
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            gpu = sys.argv[i + 1]
        elif a.startswith("--gpu="):
            gpu = a.split("=", 1)[1]
    if gpu is None:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu is None or gpu == "":
        raise SystemExit("A GPU must be specified using --gpu N or the CUDA_VISIBLE_DEVICES environment variable")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return str(gpu)


# ------------------------------------------------------------------------------------------------
# Generation order ↔ bitstream number
# ------------------------------------------------------------------------------------------------
def bfs_order(par):
    """array of bitstream indices ordered by generation order (root sorted by ascending index; level by level; within level, by parent branch order, then by sibling order)."""
    par = np.asarray(par, np.int64); nb = len(par); kids = [[] for _ in range(nb)]; order = []
    for c in range(nb):
        (kids[par[c]] if par[c] >= 0 else order).append(c)
    i = 0
    while i < len(order):
        order += kids[order[i]]; i += 1
    assert len(order) == nb, "Cycle or dangling reference in parent indices"
    return np.asarray(order, np.int64)


def stream_to_gen(par, k=None, yq=None):
    """bitstream index (par, k, yq) → ordered array (length nb + 1, position 0 = root).
    gpar: generation position of the parent branch (parent of root = 0); nchild: number of child branches (position 0 = root count); depth: 0 for supra-root, 1 for root, ...; sib: sibling order (root = which root);
    rootid: the index of the parent root; order: the bitstream index corresponding to generation position i ≥ 1, order[i − 1]."""
    par = np.asarray(par, np.int64); nb = len(par); order = bfs_order(par)
    pos = np.empty(nb, np.int64); pos[order] = np.arange(1, nb + 1)          # bitstream index → generation location
    ar = np.bincount(par[par >= 0], minlength=nb)
    gpar = np.zeros(nb + 1, np.int64); gpar[1:] = np.where(par[order] >= 0, pos[np.maximum(par[order], 0)], 0)
    nchild = np.zeros(nb + 1, np.int64); nchild[0] = int((par < 0).sum()); nchild[1:] = ar[order]
    start = 1 + np.concatenate([[0], np.cumsum(nchild)[:-1]])                # generation position of the first child branch at location p
    sib = np.zeros(nb + 1, np.int64); sib[1:] = np.arange(1, nb + 1) - start[gpar[1:]]
    depth = np.zeros(nb + 1, np.int64); rootid = np.zeros(nb + 1, np.int64)
    for i in range(1, nb + 1):                                               # Parent position is always in front
        depth[i] = depth[gpar[i]] + 1; rootid[i] = sib[i] if gpar[i] == 0 else rootid[gpar[i]]
    out = dict(gpar=gpar, nchild=nchild, depth=depth, sib=sib, rootid=rootid, order=order)
    if k is not None:
        kk = np.zeros(nb + 1, np.int64); kk[1:] = np.asarray(k, np.int64)[order]; out["k"] = kk
    if yq is not None:
        yy = np.zeros((nb + 1, P), np.int64); yy[1:] = np.asarray(yq, np.int64)[order]; out["yq"] = yy
    return out


def gen_to_stream(nchild):
    """Number of child branches in generation order (position 0 = root) → (bitstream index par, sidx); sidx[i] = bitstream index at generation position i ≥ 1 (sidx[0] = -1).
    Branch numbering rule identical to geo_bitstream.topo_decode: when stack is empty, create a new root; when popping b, its child branches take consecutive numbers and are pushed onto stack in ascending order."""
    nchild = np.asarray(nchild, np.int64); nb = len(nchild) - 1
    assert int(nchild.sum()) == nb, "The sum of child branch counts must equal the total branch count (the breadth-first queue is exactly emptied)"
    start = 1 + np.concatenate([[0], np.cumsum(nchild)[:-1]])
    sidx = np.full(nb + 1, -1, np.int64); par = np.full(nb, -1, np.int64); nxt = 0
    for r in range(int(start[0]), int(start[0] + nchild[0])):
        sidx[r] = nxt; nxt += 1; st = [r]
        while st:
            b = st.pop(); ch = list(range(int(start[b]), int(start[b] + nchild[b])))
            for c in ch:
                sidx[c] = nxt; par[nxt] = sidx[b]; nxt += 1
            st.extend(ch)
    assert nxt == nb and (sidx[1:] >= 0).all()
    return par, sidx


# ------------------------------------------------------------------------------------------------
# Symbol bank: one anatomy per npz (uid, ds, off, par, k, yq)
# ------------------------------------------------------------------------------------------------
def save_library(an, rows, path=None):
    """rows: [dict(uid, ds, par, k, yq)] (bitstream id). atomic write."""
    path = Path(path or SYM / f"{an}.npz"); path.parent.mkdir(parents=True, exist_ok=True)
    nb = np.array([len(r["par"]) for r in rows], np.int64); off = np.concatenate([[0], np.cumsum(nb)])
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, uid=np.array([r["uid"] for r in rows]), ds=np.array([r["ds"] for r in rows]), anatomy=np.array(an),
                        off=off, par=np.concatenate([r["par"] for r in rows]).astype(np.int32),
                        k=np.concatenate([r["k"] for r in rows]).astype(np.int16),
                        yq=np.concatenate([r["yq"] for r in rows]).astype(np.int16).reshape(-1, P))
    tmp.replace(path)


def load_library(anats=AN_ORDER):
    """→ {uid: dict(uid, ds, an, par, k, yq)} (bitstream_id, int64)."""
    out = {}
    for an in anats:
        z = np.load(SYM / f"{an}.npz"); off = z["off"]; par, k, yq = z["par"], z["k"], z["yq"]
        for i, (u, ds) in enumerate(zip(z["uid"], z["ds"])):
            s = slice(int(off[i]), int(off[i + 1]))
            out[str(u)] = dict(uid=str(u), ds=str(ds), an=an, par=par[s].astype(np.int64), k=k[s].astype(np.int64), yq=yq[s].astype(np.int64))
    return out


def load_split():
    return json.loads(SPLIT.read_text())


def note_pid(name, pid):
    PIDS.parent.mkdir(parents=True, exist_ok=True)
    with open(PIDS, "a") as fh:
        fh.write(f"{name} {pid}\n")


# ------------------------------------------------------------------------------------------------
# Model input: generation order array of a tree; a batch of trees padding
# ------------------------------------------------------------------------------------------------
def prep_tree(sym, an_idx, ds_idx):
    """A row in the symbol bank (bitstream index) → generate ordered array (position 0 = superroot). ds_idx: dataset index (1-based; 0 reserved for "no dataset")."""
    g = stream_to_gen(sym["par"], sym["k"], sym["yq"])
    return dict(uid=sym["uid"], an=sym["an"], ds=sym["ds"], an_idx=int(an_idx), ds_idx=int(ds_idx), n=len(sym["par"]),
                k=g["k"].astype(np.int16), yq=g["yq"].astype(np.int16), nchild=g["nchild"].astype(np.int16), gpar=g["gpar"].astype(np.int32),
                depth=g["depth"].astype(np.int16), sib=g["sib"].astype(np.int16), rootid=g["rootid"].astype(np.int16))


def collate(trees, need_anc=False, ds_drop=None):
    """→ dict of numpy arrays padded to (B, T) where T = max branch count within batch + 1. ds_drop: (B,) boolean, set dataset indices with True to 0.
    need_anc: provide ancestor matrix anc (B, T, T) (anc[b, j, a] = a is an ancestor of j, the root is an ancestor of all branches); padded rows are only examined at position 0 to avoid full row suppression."""
    B = len(trees); T = max(t["n"] for t in trees) + 1
    out = dict(k=np.zeros((B, T), np.int64), yq=np.zeros((B, T, P), np.int64), nchild=np.zeros((B, T), np.int64), gpar=np.zeros((B, T), np.int64),
               depth=np.zeros((B, T), np.int64), sib=np.zeros((B, T), np.int64), rootid=np.zeros((B, T), np.int64), valid=np.zeros((B, T), bool),
               an=np.array([t["an_idx"] for t in trees], np.int64), ds=np.array([t["ds_idx"] for t in trees], np.int64))
    if ds_drop is not None:
        out["ds"] = np.where(ds_drop, 0, out["ds"])
    if need_anc:
        out["anc"] = np.zeros((B, T, T), bool)
    for b, t in enumerate(trees):
        n = t["n"] + 1
        for key in ("k", "yq", "nchild", "gpar", "depth", "sib", "rootid"):
            out[key][b, :n] = t[key]
        out["valid"][b, :n] = True
        if need_anc:
            A = out["anc"][b]; gp = t["gpar"]
            for i in range(1, n):
                A[i] = A[gp[i]]; A[i, gp[i]] = True
            A[n:, 0] = True
    return out


def make_batches(lens, max_tokens, rng=None, max_sq=None, chunk=256):
    """Pad batches by token count (batched tree count × max tree position); rng: shuffle first, then sort each chunk by length, finally shuffle batch order
    (Training); no input: sort all by length (evaluation, fixed order). max_sq: additionally limit tree count × position count² (explicit attention mask under ancestors pattern according to its memory usage)."""
    lens = np.asarray(lens); n = len(lens)
    if rng is None:
        idx = np.argsort(lens, kind="stable")
    else:
        p = rng.permutation(n); idx = np.concatenate([p[i:i + chunk][np.argsort(lens[p[i:i + chunk]], kind="stable")] for i in range(0, n, chunk)])
    out, cur, mx = [], [], 0
    for i in idx:
        L = int(lens[i]) + 1; m2 = max(mx, L)
        if cur and ((len(cur) + 1) * m2 > max_tokens or (max_sq and (len(cur) + 1) * m2 * m2 > max_sq)):
            out.append(cur); cur, m2 = [], L
        cur.append(int(i)); mx = m2
    if cur:
        out.append(cur)
    if rng is not None:
        out = [out[i] for i in rng.permutation(len(out))]
    return out
