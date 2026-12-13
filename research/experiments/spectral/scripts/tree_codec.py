#!/usr/bin/env python3
"""Branch-level tree representation: the intermediate object a compact code has to decode into.

Why this exists.  The user's problem is that a global code + INR fails on multi-instance trees
(EVIDENCE §18.2: with enough TTO budget an unseen tree's latent leaves the training distribution
and decodes to a blob).  This project's other half established that GIVEN the tree, geometry needs
no per-instance learned parameter at all (§19, §21).  So the representation problem reduces to
*encoding the tree*, and the tree's raw form -- ~3000 anchors x 4 numbers -- is far too big to be
a code.

This module defines the compression target in between:

    tree  ==  ordered tree of BRANCHES
    branch == (arity, curve, radius profile) in the PARENT's terminal frame

  * curve: the branch polyline, arc-length parametrised on [0,1], fitted by a degree-`deg`
    polynomial per coordinate -> 3*(deg+1) numbers.  Measured justification: smoothing real
    centrelines to degree 2 moves anchors by 0.32 voxel (median) yet costs only +0.020 voxel of
    reconstructed-SDF error, because the raw skeleton is a voxel staircase -- the high-frequency
    content is quantisation noise, not anatomy (EXPERIMENT_LOG 22.1).  The round-trip cost of the
    full representation is +0.042 voxel on a common point set; note this is the plateau of THIS
    polynomial family, not a bound on branch-level representations -- an exact polyline through the
    same pipeline costs only +0.0045 (EXPERIMENT_LOG 22.6, correction 4).
  * radius profile: log r along the same parameter, degree `rdeg` -> (rdeg+1) numbers.
  * arity: number of child branches, a discrete symbol -- the topology lives here.

`encode_tree` turns a treebank entry + graph sidecar into this form; `decode_tree` turns it back
into anchors (C, R) at the SAME arc-length spacing rule the pipeline uses (every alpha*r_local).
The round trip is lossy ONLY through the polynomial fits, so `--selfcheck` measures the ceiling
any learned codec built on this representation can reach.

Frames.  A branch's curve is expressed in its parent's terminal frame (tangent at the parent's
distal end + two perpendiculars carried along), i.e. the anatomically natural (branching angle,
length, taper) parametrisation.  The root branch uses the world frame; its absolute position and
radius are stored separately (4 numbers per tree).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from curve_basis import MONO, design as _cb_design, fit as _cb_fit, elevate as _cb_elev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tree_graph import query_patches, capsule_sdf   # noqa: E402

K_SUPPORT = 2.0
MAX_ARITY_CLIP = 6      # 8 branches out of 27917 exceed this; clipped for symbol coding


# ---------------------------------------------------------------------------------------------
# branch tree extraction
# ---------------------------------------------------------------------------------------------
def branch_tree(C, R, G):
    """Group anchors into branches and link the branches into an ordered tree.

    Anchors carry a `branch` id (-1 for junction anchors).  A junction anchor is a connector, not
    a piece of centreline, so it is absorbed: each branch's endpoints keep their own anchors and
    the parent/child relation between branches is read off the anchor-level parent pointers.
    """
    br = G["branch"].astype(np.int64)
    par = G["parent"].astype(np.int64)
    oi = G["order_in_branch"].astype(np.int64)
    root_anchor = int(G["root"])

    # anchors of each branch, ordered head->tail by order_in_branch
    members = defaultdict(list)
    for v in range(len(C)):
        if br[v] >= 0:
            members[int(br[v])].append(v)
    for b in members:
        members[b] = sorted(members[b], key=lambda v: oi[v])

    # which branch does an anchor belong to, walking up through junction anchors
    def owner(v):
        seen = 0
        while v >= 0 and br[v] < 0 and seen < 64:
            v = par[v]; seen += 1
        return int(br[v]) if v >= 0 and br[v] >= 0 else -1

    # orient each branch so that index 0 is the end nearer the root, and find its parent branch
    parent_of, children = {}, defaultdict(list)
    for b, vs in members.items():
        head, tail = vs[0], vs[-1]
        pb_head, pb_tail = owner(par[head]) if par[head] >= 0 else -1, owner(par[tail]) if par[tail] >= 0 else -1
        if pb_head != b and pb_head >= 0:
            parent_of[b] = pb_head
        elif pb_tail != b and pb_tail >= 0:
            parent_of[b] = pb_tail; members[b] = vs[::-1]
        else:
            parent_of[b] = -1                       # root branch (or detached)
    for b, p in parent_of.items():
        if p >= 0:
            children[p].append(b)

    # The branch-level parent links form a FOREST, not always a single tree, and the anchor-level
    # root can sit in a stub: measured on CA1K_H0846, the forest had 3 roots whose subtrees held
    # 194, 2 and 1 branches, while `owner(root_anchor)` and the thickest-anchor fallback both
    # selected the 2-branch stub -- the DFS then returned 2 of 197 branches and every arm built on
    # that representation scored ~0 while the raw-anchor ceiling scored TD 91.2.  Choosing the root
    # whose subtree is LARGEST is unambiguous and repairs those cases; on the 68 trees where the
    # anchor root already resolves correctly it selects the same branch, so it is a no-op there.
    def _subtree_size(r):
        st, seen = [r], set()
        while st:
            x = st.pop()
            if x in seen or x not in members:
                continue
            seen.add(x); st.extend(children.get(x, []))
        return len(seen)

    forest_roots = [b for b in members if parent_of.get(b, -1) < 0]
    root_b = owner(root_anchor)
    if root_b < 0 or parent_of.get(root_b, -1) >= 0 or not forest_roots:
        root_b = -1
    if forest_roots:
        best = max(forest_roots, key=_subtree_size)
        if root_b < 0 or _subtree_size(best) > _subtree_size(root_b):
            root_b = best
    if root_b < 0:                                   # no branch-level root at all: last resort
        root_b = int(br[np.argmax(np.where(br >= 0, R, -np.inf))])
    # DFS order, children sorted by descending radius (deterministic, anatomy-like)
    order, stack = [], [root_b]
    seen = set()
    while stack:
        b = stack.pop()
        if b in seen or b not in members:
            continue
        seen.add(b); order.append(b)
        kids = sorted(children.get(b, []), key=lambda k: -R[members[k][0]])
        stack.extend(reversed(kids))
    return members, parent_of, children, order, root_b


def _frame0(t):
    """Frame for the ROOT branch only; the rest are carried down by minimal rotation."""
    t = t / max(np.linalg.norm(t), 1e-9)
    a = np.array([0.0, 0.0, 1.0])
    if abs(t @ a) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    u = np.cross(t, a); u /= max(np.linalg.norm(u), 1e-9)
    return np.stack([t, u, np.cross(t, u)])


def _carry(F, t):
    """Rotate frame `F` (rows = axes, F[0] = old tangent) minimally onto the new tangent `t`.

    Continuous in `t` (no axis-selection branch), so encoder and decoder cannot disagree about
    the frame because of a threshold flip -- the failure that made a naive round trip diverge.
    """
    t = t / max(np.linalg.norm(t), 1e-9)
    a = F[0]; v = np.cross(a, t); c = float(a @ t)
    if c < -0.999999:
        return np.stack([t, -F[1], F[2]])
    Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    Rm = np.eye(3) + Vx + Vx @ Vx / (1.0 + c)
    return (Rm @ F.T).T


def _fit(P, deg, basis=MONO, oversample=None):
    """Arc-length parametrised per-coordinate polynomial fit; returns (coef, arclen).

    The body lives in `curve_basis.fit` so the monomial and Bernstein paths cannot drift apart.
    The monomial path is bit-identical to the version this replaced (max |diff| 0.00e+00 over the
    CrossAir bank); `basis` travels in the rep, never in a module-level switch -- EVIDENCE 56 lists
    eight places where module state silently reverted to its default across an import boundary.
    """
    return _cb_fit(P, deg, basis, oversample)


N_DENSE = 200
TAIL = 20          # terminal tangent = last 10% of the dense curve, same rule in encode and decode


def _eval_branch(coef, rcoef, deg, rdeg, Fp, op, basis=MONO):
    """Dense reconstruction of one branch from its coefficients, in world coordinates."""
    t = np.linspace(0.0, 1.0, N_DENSE)
    P = (_cb_design(t, deg, basis) @ coef) @ Fp + op
    r = np.exp((_cb_design(t, rdeg, basis) @ rcoef).ravel())
    tg = P[-1] - P[-TAIL]
    if np.linalg.norm(tg) < 1e-9:
        tg = P[-1] - P[0]
    if np.linalg.norm(tg) < 1e-9:
        tg = Fp[0]
    return P, r, tg


def _resample(P, r, alpha):
    """Pick anchors every alpha*r_local of arc length -- the same spacing rule the pipeline uses."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    L = float(s[-1]); picks, nxt = [], 0.0
    for k in range(len(P)):
        if s[k] >= nxt - 1e-9:
            picks.append(k); nxt = s[k] + max(alpha * r[k], 1e-3)
        if nxt > L:
            break
    return picks or [0]


def encode_tree(tb, G, deg=2, rdeg=1, quant=None, basis=MONO):
    """treebank entry -> branch-level representation.

    CLOSED LOOP: each branch is fitted in the frame of its parent's *reconstructed* terminal, and
    its own reconstruction is what its children see.  A parent's fit error therefore shifts the
    frame the child is measured in, and the child's own fit absorbs it -- error does not compound
    down the tree, which an open-loop encode (fit against raw anchors) cannot avoid.

    Per branch, in DFS order:
      arity  (int)                  number of child branches
      curve  (3*(deg+1),)           polynomial coefficients in the parent's terminal frame (mm)
      rprof  (rdeg+1,)              log-radius polynomial along the same parameter (log mm)
    plus the root's absolute head position (3) and the tree's branch topology (parent_idx).

    `quant(curve_coef, rprof_coef, i, parent_i) -> (curve_q, rprof_q)` makes the loop quantised:
    `i` is the branch's DFS index and `parent_i` its parent's (-1 at the root), so a predictive
    coder can condition on what it has already reconstructed for the parent.  A branch's
    children are framed by the reconstruction built from its QUANTISED coefficients, so the
    encoder measures each child against what the decoder will actually have.  Without this the
    parent-frame form is unfairly fragile under coarse quantisation -- the encoder would fit
    against a parent the decoder never sees.
    """
    C = tb["C"].astype(np.float64); R = tb["R"].astype(np.float64) / K_SUPPORT
    members, parent_of, children, order, root_b = branch_tree(C, R, G)
    idx_of = {b: i for i, b in enumerate(order)}
    curves, rprofs, arity, nanc, parent_idx = [], [], [], [], []
    frames, ends = {}, {}
    root_pos = C[members[root_b][0]].copy()
    for b in order:
        vs = members[b]; P = C[vs]; lr = np.log(np.maximum(R[vs], 1e-6))
        pb = parent_of.get(b, -1)
        if pb in frames:
            Fp, op = frames[pb], ends[pb]
        else:
            tg = P[-1] - P[0]
            Fp = _frame0(tg if np.linalg.norm(tg) > 1e-9 else np.array([1.0, 0.0, 0.0]))
            op = root_pos
        coef, _ = _fit((P - op) @ Fp.T, deg, basis)
        rcoef, _ = _fit(lr[:, None], rdeg, basis)
        if quant is not None:
            cq, rq = quant(coef.ravel(), rcoef.ravel(), len(curves), idx_of.get(pb, -1))
            coef, rcoef = cq.reshape(coef.shape), rq.reshape(rcoef.shape)
        Pr, rr, tg = _eval_branch(coef, rcoef, deg, rdeg, Fp, op, basis)  # what the DECODER will see
        frames[b], ends[b] = _carry(Fp, tg), Pr[-1]
        curves.append(coef.ravel()); rprofs.append(rcoef.ravel())
        arity.append(len(children.get(b, []))); nanc.append(len(vs))
        parent_idx.append(idx_of.get(pb, -1))
    return {"curve": np.asarray(curves, np.float64), "rprof": np.asarray(rprofs, np.float64),
            "arity": np.asarray(arity, np.int64), "n_anchor": np.asarray(nanc, np.int64),
            "parent_idx": np.asarray(parent_idx, np.int64), "root_pos": root_pos,
            "root_frame": _frame0(C[members[root_b][-1]] - C[members[root_b][0]]
                                  if np.linalg.norm(C[members[root_b][-1]] - C[members[root_b][0]]) > 1e-9
                                  else np.array([1.0, 0.0, 0.0])),
            "deg": deg, "rdeg": rdeg, "n_branch": len(order), "basis": basis}


def decode_tree(rep, alpha=1.0, K=K_SUPPORT):
    """branch-level representation -> anchors (C, R), mirroring encode_tree's reconstruction exactly."""
    deg, rdeg = rep["deg"], rep["rdeg"]
    curve = rep["curve"].reshape(-1, deg + 1, 3); rprof = rep["rprof"].reshape(-1, rdeg + 1)
    par = rep["parent_idx"]
    C_all, R_all, owner = [], [], []
    frames, ends = {}, {}
    for i in range(len(curve)):
        p = int(par[i])
        if p in frames:
            Fp, op = frames[p], ends[p]
        else:
            Fp, op = rep["root_frame"], rep["root_pos"]   # 9+3 numbers, stored once per tree
        P, r, tg = _eval_branch(curve[i], rprof[i], deg, rdeg, Fp, op, rep.get("basis", MONO))
        frames[i], ends[i] = _carry(Fp, tg), P[-1]
        picks = _resample(P, r, alpha)
        C_all.append(P[picks]); R_all.append(r[picks] * K); owner.append(np.full(len(picks), i))
        if X_all is not None:
            X_all.append(np.repeat(rep["xsec"][i][None], len(picks), 0))
    return np.concatenate(C_all), np.concatenate(R_all), np.concatenate(owner)


# ---------------------------------------------------------------------------------------------
# root-frame variant: every branch placed independently of its parent
# ---------------------------------------------------------------------------------------------
def encode_root(tb, G, deg=2, rdeg=1, xsec=False, basis=MONO, ladder=None):
    """Same branch decomposition, but each curve is written in the ROOT's frame, not the parent's.

    The parent-frame form (`encode_tree`) is the anatomically natural one and round-trips slightly
    better, but it makes a branch's position depend on its parent's reconstruction.  A generator
    must then predict offsets against a parent it has itself mis-placed, and the error integrates
    along tree depth -- measured at 33-46 voxels of Chamfer once decoding runs free.  Writing every
    branch in the root frame makes each one's error local and O(1) in depth, at the cost of a
    less structured target distribution.  The tree still connects through the arity stream.
    """
    C = tb["C"].astype(np.float64); R = tb["R"].astype(np.float64) / K_SUPPORT
    members, parent_of, children, order, root_b = branch_tree(C, R, G)
    idx_of = {b: i for i, b in enumerate(order)}
    root_pos = C[members[root_b][0]].copy()
    chord = C[members[root_b][-1]] - C[members[root_b][0]]
    Fr = _frame0(chord if np.linalg.norm(chord) > 1e-9 else np.array([1.0, 0.0, 0.0]))
    curves, rprofs, arity, parent_idx, nanc, lad = [], [], [], [], [], []
    # LAYER 3 in the code stream: one constant cross-section per branch.  The coefficients are
    # scale-free (divided by the mean radius) so they describe shape only, and they are averaged
    # over the branch's VALID anchors -- sections whose rays failed fall back to the circle rather
    # than contributing noise.  EVIDENCE 43: M=2 carries 71% of the Dice gain and 100% of the TD
    # gain, so two harmonics (four reals) is the whole budget.
    xs = []
    have_x = xsec and ("xsec_c" in G and "xsec_ok" in G)
    for b in order:
        vs = members[b]; P = C[vs]
        Ql = (P - root_pos) @ Fr.T
        coef, _ = _fit(Ql, deg, basis)
        rc, _ = _fit(np.log(np.maximum(R[vs], 1e-6))[:, None], rdeg, basis)
        if ladder is not None:
            # Level k = promote to deg after this stage fitting, semantics see graph_rep.encode_graph's `ladder`
            lad.append(np.stack([_cb_elev(_fit(Ql, min(d, deg), basis)[0], deg, basis).ravel()
                                 for d in ladder]))
        curves.append(coef.ravel()); rprofs.append(rc.ravel())
        arity.append(len(children.get(b, []))); nanc.append(len(vs))
        parent_idx.append(idx_of.get(parent_of.get(b, -1), -1))
        if have_x:
            ok = G["xsec_ok"][vs].astype(bool)
            xs.append(G["xsec_c"][vs][ok].mean(0) if ok.any() else np.zeros(4, np.float64))
    out = {"curve": np.asarray(curves, np.float64), "rprof": np.asarray(rprofs, np.float64),
           "arity": np.asarray(arity, np.int64), "n_anchor": np.asarray(nanc, np.int64),
           "parent_idx": np.asarray(parent_idx, np.int64), "root_pos": root_pos, "root_frame": Fr,
           "deg": deg, "rdeg": rdeg, "n_branch": len(order), "basis": basis,
           **({"curve_ladder": np.asarray(lad, np.float64), "ladder": tuple(ladder)}
              if ladder is not None else {})}
    if xsec:
        out["xsec"] = (np.asarray(xs, np.float64) if have_x
                       else np.zeros((len(order), 4), np.float64))
    return out


def decode_root(rep, alpha=1.0, K=K_SUPPORT, synth_junc=False, return_xsec=False):
    """Inverse of `encode_root`: each branch is evaluated and resampled independently.

    `synth_junc` closes the gap this decomposition leaves at every bifurcation.  `branch_tree`
    treats junction anchors as connectors belonging to no branch, so they are never encoded and
    never decoded -- and TD/BD are measured on the LARGEST CONNECTED COMPONENT, so one gap can
    sever a whole distal subtree.  The fix needs NO bits: `parent_idx` is already given for free,
    so wherever a branch has children the decoder knows a junction exists, and can place it at the
    mean of the branch ends that meet there.  Measured against ground-truth branch ends this costs
    a median 0.48 mm -- under one voxel, the same order as the code's own coefficient error
    (EXPERIMENT_LOG 28.2).
    """
    deg, rdeg = rep["deg"], rep["rdeg"]
    basis = rep.get("basis", MONO)
    curve = rep["curve"].reshape(-1, deg + 1, 3); rprof = rep["rprof"].reshape(-1, rdeg + 1)
    Fr, o = rep["root_frame"], rep["root_pos"]
    t = np.linspace(0.0, 1.0, N_DENSE)
    Ac = _cb_design(t, deg, basis); Ar = _cb_design(t, rdeg, basis)
    C_all, R_all, owner = [], [], []
    X_all = [] if ("xsec" in rep and return_xsec) else None
    for i in range(len(curve)):
        P = (Ac @ curve[i]) @ Fr + o
        # clip the LOG radius before exponentiating: a degenerate code must yield a bad tree, not a
        # dropped branch -- silently discarding branches would turn a failed arm into a missing number
        r = np.exp(np.clip((Ar @ rprof[i]).ravel(), -6.0, 6.0))
        if not np.isfinite(P).all():
            continue
        picks = _resample(P, r, alpha)
        C_all.append(P[picks]); R_all.append(r[picks] * K); owner.append(np.full(len(picks), i))
        if X_all is not None:
            X_all.append(np.repeat(rep["xsec"][i][None], len(picks), 0))
    if not C_all:
        if X_all is not None:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64), np.zeros((0, 4))
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64)
    if synth_junc:
        par = np.asarray(rep["parent_idx"], np.int64)
        kids = [[] for _ in range(len(curve))]
        for i, q in enumerate(par):
            if q >= 0:
                kids[q].append(i)
        head = {}; tail = {}
        for i, (Cb, Rb) in enumerate(zip(C_all, R_all)):
            if len(Cb):
                head[i] = (Cb[0], Rb[0]); tail[i] = (Cb[-1], Rb[-1])
        Cj, Rj = [], []
        for b, ch in enumerate(kids):
            if not ch or b not in tail:
                continue
            pts = [tail[b][0]] + [head[c][0] for c in ch if c in head]
            rs = [tail[b][1]] + [head[c][1] for c in ch if c in head]
            if len(pts) < 2:
                continue
            Cj.append(np.mean(pts, 0)); Rj.append(float(np.mean(rs)))
        if Cj:
            C_all.append(np.asarray(Cj)); R_all.append(np.asarray(Rj))
            owner.append(np.full(len(Cj), -1, np.int64))   # junctions own no branch
            if X_all is not None:
                X_all.append(np.zeros((len(Cj), 4)))       # synthesised junctions: circular
    if X_all is not None:
        return (np.concatenate(C_all), np.concatenate(R_all), np.concatenate(owner),
                np.concatenate(X_all))
    return np.concatenate(C_all), np.concatenate(R_all), np.concatenate(owner)


# ---------------------------------------------------------------------------------------------
