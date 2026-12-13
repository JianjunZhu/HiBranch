#!/usr/bin/env python3
"""Anchor-level tree graph for the centreline-anchored representation.

The treebank (prep_treebank.py) caches anchors C, R and a per-anchor descriptor F, but no
connectivity.  Gates G1/G2 (FRAMEWORK_BRIDGE.md §7.1) need the graph: the analytic capsule
base Phi_0 is a min over EDGES, "omission" is measured along the tree axis, "spurious fusion"
is measured between anchors that are far on the tree but close in space, and stratification
by generation / distance-to-junction needs parent pointers.

Anchor placement is IDENTICAL to tree_reconstruct._anchors(offset=0) so that C, R of an
existing treebank entry are reproduced bit-for-bit (asserted by prep_treebank_graph.py);
this file only adds structure on top.

Graph construction
  * regular skeleton voxels (26-degree == 2) -> branches; anchors are placed along each branch
    path exactly as before and chained by consecutive edges;
  * everything else on the skeleton (junction clusters, tips, and branches too short to get an
    anchor) is grouped into "hub" components; each hub connects the END anchors of the branches
    touching it in a star centred on the thickest of those end anchors;
  * root = anchor with the largest radius (trachea); BFS from the root orients edges parent->child
    and gives per-anchor depth;
  * generation g(v) = number of bifurcation hubs (hubs touching >= 3 anchored branches) on the
    path root -> v, with the trachea at g = 0;
  * s_junc(v) / s_term(v) = arc length (mm, along the anchor chain) from v to the nearest
    bifurcation hub / tip within its own branch (inf if the branch has none).

All coordinates are in millimetres (zyx order, as everywhere else in experiments/spectral).
"""
from __future__ import annotations

import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tree_reconstruct import _ordered, NEIGHBORHOOD_26, STRUCTURE_26  # noqa: E402


def build_anchor_graph(skel, edt, spacing, alpha, K):
    """Return a dict with anchors + graph.  Anchors reproduce tree_reconstruct._anchors bit-for-bit:
    branch anchors first (in branch-label order), then one anchor per junction cluster
    (skeleton voxels with 26-degree >= 3, 26-connected components) at its rounded centre of mass."""
    deg = ndi.convolve(skel.astype(np.uint8), NEIGHBORHOOD_26, mode="constant")
    regular = skel & (deg == 2)
    lab_r, n_r = ndi.label(regular, structure=STRUCTURE_26)
    objs = ndi.find_objects(lab_r)

    C, R, branch_of, order_in = [], [], [], []
    b_anchors = {}                       # branch id -> anchor indices in path order
    b_path = {}                          # branch id -> ordered voxel path (zyx)
    for cid in range(1, n_r + 1):
        sl = objs[cid - 1]
        if sl is None:
            continue
        co = np.argwhere(lab_r[sl] == cid) + np.array([s.start for s in sl])
        if len(co) < 2:
            continue                     # identical to _anchors: dropped, becomes hub material
        path = _ordered(co)
        pmm = path * spacing[None, :]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pmm, axis=0), axis=1))])
        nxt = 0.0
        idxs = []
        for i in range(len(path)):
            if arc[i] < nxt:
                continue
            r = float(edt[tuple(path[i])])
            if r > 1e-6:
                idxs.append(len(C))
                C.append(pmm[i]); R.append(K * r); branch_of.append(cid); order_in.append(len(idxs) - 1)
                nxt = arc[i] + alpha * r
            else:
                nxt = arc[i] + float(np.min(spacing))
        if idxs:
            b_anchors[cid] = idxs
            b_path[cid] = path
    # junction anchors (same rule as _anchors)
    junc_mask = skel & (deg >= 3)
    labj, nj = ndi.label(junc_mask, structure=STRUCTURE_26)
    junc_anchor = {}                     # junction cluster id -> anchor index
    if nj:
        for jid, c in enumerate(ndi.center_of_mass(junc_mask, labj, range(1, nj + 1)), start=1):
            v = np.array([int(round(t)) for t in c])
            if np.all(v >= 0) and np.all(v < np.array(skel.shape)):
                r = float(edt[tuple(v)])
                if r > 1e-6:
                    junc_anchor[jid] = len(C)
                    C.append(v * spacing); R.append(K * r); branch_of.append(-1); order_in.append(-1)
    C = np.asarray(C, np.float64); R = np.asarray(R, np.float64)
    branch_of = np.asarray(branch_of, np.int32); order_in = np.asarray(order_in, np.int32)
    N = len(C)
    if N == 0:
        raise RuntimeError("no anchors")
    is_junc = branch_of < 0

    # chain edges inside branches
    edges = []
    for cid, idxs in b_anchors.items():
        edges += [(idxs[k], idxs[k + 1]) for k in range(len(idxs) - 1)]

    # hubs: skeleton minus anchored branches (junction clusters, tips, dropped short branches)
    anchored = np.isin(lab_r, list(b_anchors.keys())) if b_anchors else np.zeros_like(skel)
    hub_mask = skel & ~anchored
    lab_h, n_h = ndi.label(hub_mask, structure=STRUCTURE_26)
    hub_junc = defaultdict(list)         # hub id -> junction anchor indices inside it
    if nj:
        for jid, sl in enumerate(ndi.find_objects(labj), start=1):
            if sl is None or jid not in junc_anchor:
                continue
            vox = np.argwhere(labj[sl] == jid)[0] + np.array([s.start for s in sl])
            h = int(lab_h[tuple(vox)])
            if h > 0:
                hub_junc[h].append(junc_anchor[jid])
    hub_ends = defaultdict(set)          # hub id -> end anchors of the branches touching it
    if n_h:
        dil = ndi.grey_dilation(lab_h, footprint=STRUCTURE_26)
        contact = anchored & (dil > 0)
        shp = np.array(skel.shape)
        for z, y, x in np.argwhere(contact):
            lo = np.maximum([z - 1, y - 1, x - 1], 0); hi = np.minimum([z + 2, y + 2, x + 2], shp)
            hubs_here = set(np.unique(lab_h[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).tolist()) - {0}
            cid = int(lab_r[z, y, x]); path = b_path[cid]
            v = np.array([z, y, x])
            d_head = np.abs(path[0] - v).max(); d_tail = np.abs(path[-1] - v).max()
            end_anchor = b_anchors[cid][0] if d_head <= d_tail else b_anchors[cid][-1]
            for h in hubs_here:
                hub_ends[h].add(end_anchor)
    hub_kind = {}
    bif_centre = set()                   # anchors from which leaving into a branch increments the generation
    for h in set(hub_ends) | set(hub_junc):
        ends = sorted(hub_ends.get(h, set()))
        juncs = hub_junc.get(h, [])
        kind = "bif" if len(ends) >= 3 else ("pass" if len(ends) == 2 else "tip")
        hub_kind[h] = kind
        if juncs:
            centre = max(juncs, key=lambda i: R[i])
            for j in juncs:
                if j != centre:
                    edges.append((centre, j))
        elif len(ends) >= 2:
            centre = max(ends, key=lambda i: R[i])
        else:
            continue
        for e in ends:
            if e != centre:
                edges.append((centre, e))
        if kind == "bif":
            bif_centre.add(centre)
    anchor_hub = defaultdict(set)        # end anchor -> kinds of hubs it touches
    for h, s in hub_ends.items():
        for e in s:
            anchor_hub[e].add(hub_kind[h])

    # BFS from the root (largest radius); orient edges parent -> child
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b); adj[b].append(a)
    root = int(np.argmax(R))
    parent = np.full(N, -1, np.int32); depth = np.full(N, -1, np.int32); gen = np.full(N, -1, np.int16)
    depth[root] = 0; gen[root] = 0
    q = deque([root])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if depth[v] >= 0:
                continue
            parent[v] = u; depth[v] = depth[u] + 1
            gen[v] = gen[u] + (1 if (u in bif_centre and not is_junc[v]) else 0)
            q.append(v)
    reached = depth >= 0
    E = np.array([(parent[v], v) for v in range(N) if parent[v] >= 0], np.int32).reshape(-1, 2)
    n_child = np.bincount(E[:, 0], minlength=N).astype(np.int16) if len(E) else np.zeros(N, np.int16)

    # arc length to nearest bifurcation hub / tip along own branch (junction anchors: 0 / inf)
    s_junc = np.full(N, np.inf, np.float32); s_term = np.full(N, np.inf, np.float32)
    s_junc[is_junc] = 0.0
    for cid, idxs in b_anchors.items():
        pts = C[idxs]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        L = arc[-1]
        for end, s_from_head in ((idxs[0], 0.0), (idxs[-1], L)):
            kinds = anchor_hub.get(end, set())
            d = np.abs(arc - s_from_head)
            if "bif" in kinds:
                s_junc[idxs] = np.minimum(s_junc[idxs], d)
            if "tip" in kinds or not kinds:
                s_term[idxs] = np.minimum(s_term[idxs], d)

    return {
        "C": C.astype(np.float32), "R": R.astype(np.float32),
        "E": E, "parent": parent, "depth": depth, "gen": gen, "n_child": n_child,
        "branch": branch_of, "order_in_branch": order_in, "is_junction": is_junc,
        "s_junc": s_junc, "s_term": s_term, "root": np.int32(root),
        # E_all: the full undirected adjacency (branch chains + hub stars) BEFORE the BFS keeps only
        # parent edges.  `E` drops every edge that closes a cycle and every anchor BFS cannot reach
        # (other connected components); graph_rep.branch_graph needs E_all to see forests and loops.
        "E_all": np.asarray(edges, np.int64).reshape(-1, 2),
        "reached": reached, "n_hubs": np.int32(n_h), "n_junction_anchors": np.int32(int(is_junc.sum())),
        "n_bif_hubs": np.int32(sum(1 for k in hub_kind.values() if k == "bif")),
    }


# ---------------------------------------------------------------------------------------------
# geometry helpers used by the gates
# ---------------------------------------------------------------------------------------------
def capsule_sdf(P, C, r, E, k=16, return_rbar=False):
    """Phi_0(x) = min over edges of [ dist(x, segment) - radius interpolated along the segment ].

    Exact outside the union of linearly tapered capsules; a lower bound inside.  Candidate
    edges for each point are those incident to its k nearest anchors (edges are <= alpha*r long,
    so the minimising edge always has an endpoint among the nearest few anchors).
    """
    P = np.asarray(P, np.float64); C = np.asarray(C, np.float64); r = np.asarray(r, np.float64)
    inc = defaultdict(list)
    for ei, (a, b) in enumerate(E):
        inc[int(a)].append(ei); inc[int(b)].append(ei)
    tree = cKDTree(C)
    _, nn = tree.query(P, k=min(k, len(C)))
    nn = np.atleast_2d(nn)
    out = np.full(len(P), np.inf); rbar = np.full(len(P), np.nan)
    A, B = C[E[:, 0]], C[E[:, 1]]; ra, rb = r[E[:, 0]], r[E[:, 1]]
    AB = B - A; L2 = (AB ** 2).sum(1)
    for i in range(len(P)):
        cand = set()
        for j in nn[i]:
            cand.update(inc[int(j)])
        if not cand:
            # isolated anchor (no edges): sphere
            j = int(nn[i][0]); out[i] = np.linalg.norm(P[i] - C[j]) - r[j]; rbar[i] = r[j]; continue
        ce = np.fromiter(cand, np.int64)
        ap = P[i] - A[ce]
        t = np.clip((ap * AB[ce]).sum(1) / np.maximum(L2[ce], 1e-12), 0.0, 1.0)
        foot = A[ce] + t[:, None] * AB[ce]
        rr = ra[ce] + t * (rb[ce] - ra[ce])
        d = np.linalg.norm(P[i] - foot, axis=1) - rr
        j = int(np.argmin(d)); out[i] = d[j]; rbar[i] = rr[j]
    return (out, rbar) if return_rbar else out


def query_patches_ref(P, C, R, max_patch=8):
    """Reference (O(n) Python loop) implementation, kept for verification of query_patches."""
    P = np.asarray(P, np.float64)
    tree = cKDTree(C)
    idx = np.full((len(P), max_patch), -1, np.int32)
    wgt = np.zeros((len(P), max_patch), np.float32)
    off = np.zeros((len(P), max_patch, 3), np.float32)
    rad = np.zeros((len(P), max_patch), np.float32)
    for i, cand in enumerate(tree.query_ball_point(P, float(R.max()))):
        rows = []
        for j in cand:
            d = P[i] - C[j]
            rr = float(np.linalg.norm(d))
            if rr >= R[j]:
                continue
            t = rr / R[j]
            w = (1.0 - t * t) ** 2
            if w > 1e-12:
                rows.append((w, j, d / R[j], R[j]))
        rows.sort(key=lambda r_: -r_[0])
        for k, (w, j, dn, rj) in enumerate(rows[:max_patch]):
            idx[i, k] = j; wgt[i, k] = w; off[i, k] = dn; rad[i, k] = rj
    return idx, wgt, off, rad


def query_patches(P, C, R, max_patch=8, k=48, warn=True, workers=-1):
    """Covering patches / PU weights / normalised offsets for arbitrary query points (vectorised).

    Same rule as prep_treebank.build: w = (1 - t^2)^2, t = |x - p_i| / R_i, keep the max_patch
    highest-weight patches.  Only the k nearest anchors are considered; this is exact whenever the
    covering patches are among them, which `warn` checks (a point whose k-th nearest anchor still
    covers it would be truncated).  Verified against query_patches_ref: identical weights/radii,
    index order differs only on exact ties, and the PU-blended field agrees to 4e-8 voxel.
    """
    P = np.asarray(P, np.float64)
    if len(P) == 0:
        return (np.full((0, max_patch), -1, np.int32), np.zeros((0, max_patch), np.float32),
                np.zeros((0, max_patch, 3), np.float32), np.zeros((0, max_patch), np.float32))
    kk = min(k, len(C))
    d, j = cKDTree(C).query(P, k=kk, workers=workers)          # Default full core; multiple users sharing machine with flow control by caller
    d = np.atleast_2d(d); j = np.atleast_2d(j)
    t = d / np.maximum(R[j], 1e-12)
    w = np.where(t < 1.0, (1.0 - t * t) ** 2, 0.0)
    w = np.where(w > 1e-12, w, 0.0)
    if warn and kk < len(C) and np.any(w[:, -1] > 0):
        n_trunc = int((w[:, -1] > 0).sum())
        print(f"    query_patches: {n_trunc} of {len(P)} points have all {kk} nearest anchors covering "
              f"-- raise k (results may drop low-weight patches)", flush=True)
    order = np.argsort(-w, axis=1)[:, :max_patch]
    rows = np.arange(len(P))[:, None]
    wsel = w[rows, order]; jsel = j[rows, order]
    keep = wsel > 0
    idx = np.where(keep, jsel, -1).astype(np.int32)
    wgt = np.where(keep, wsel, 0.0).astype(np.float32)
    rad = np.where(keep, R[jsel], 0.0).astype(np.float32)
    off = np.where(keep[..., None],
                   (P[:, None, :] - C[jsel]) / np.maximum(R[jsel], 1e-12)[..., None], 0.0).astype(np.float32)
    return idx, wgt, off, rad


def tree_hops(E, N):
    """Unweighted shortest-path hop count between all anchor pairs is too big (N ~ 3000 is fine:
    9M entries int16).  Returns (N, N) int16 hop matrix via BFS from every node."""
    adj = defaultdict(list)
    for a, b in E:
        adj[int(a)].append(int(b)); adj[int(b)].append(int(a))
    H = np.full((N, N), -1, np.int16)
    for s in range(N):
        H[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if H[s, v] < 0:
                    H[s, v] = H[s, u] + 1; q.append(v)
    return H
