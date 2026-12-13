#!/usr/bin/env python3
"""Branch decomposition for a GENERAL centreline graph, not just a tree.

Why this exists.  `tree_codec.branch_tree` reads a branch decomposition off anchor-level parent
pointers, which only exist because our own skeletonisation already produced a tree: the graph
sidecar of a CrossAir case has exactly n-1 edges for n anchors.  Every centreline graph in the
VesselTok release has MORE edges than that -- ATM by 9-21 (0.3-0.6%), COSTA by 63-91 and split
across 5-7 components, because the circle of Willis is genuinely cyclic.  A tree representation
cannot express those edges at all, so comparing on their data required either dropping them
silently (which would be scored against a ground truth that contains them) or making the
representation a graph representation.

A tree is a graph, and almost nothing in this codec actually needed the tree:

  * branch decomposition -- maximal degree-2 paths between junction/leaf nodes -- is a graph
    operation already;
  * writing every branch in the ROOT frame (`encode_root`) needs a root, not a tree;
  * zero-bit junction stitching places a junction wherever branch ends meet, which is read off the
    adjacency; the tree version happened to read it off `parent_idx`.

Only three things are tree-specific, and all three are about the CODING ORDER rather than about
what can be represented:

  1. the address features (depth, sibling index, subtree size),
  2. the tree-context entropy model p(y_i | y_parent, addr_i) and its causal DFS order,
  3. the layer-1 autoregressive topology generator (arity sequence + cycle lemma).

So the design here is the standard one for graph coding: **a spanning tree fixes the coding order,
and the remaining adjacencies are coded explicitly as extra edges**.  The extra edges cost
2*ceil(log2(n_branch)) + 2 bits each -- for an ATM graph that is tens of bytes against a ~1.5 kB
payload.  (1) and (2) then work unchanged on the spanning tree, while the representation as a whole
is a graph.  (3) stays tree-only: generation can still only produce tree topologies, which is a
limitation of the generator, not of the representation.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np


def _adjacency(n, E):
    """Undirected adjacency lists with duplicate and self edges removed."""
    adj = [[] for _ in range(n)]
    seen = set()
    for a, b in np.asarray(E, np.int64):
        a, b = int(a), int(b)
        if a == b:
            continue
        k = (a, b) if a < b else (b, a)
        if k in seen:
            continue
        seen.add(k)
        adj[a].append(b); adj[b].append(a)
    return adj, seen


def _entry_roots(members, adj, deg, r):
    """One start branch per connected component: the thickest branch with a leaf end.

    Mutates `members` so each chosen root runs head = leaf end -> tail = first junction.  Returns
    the root branch ids ordered by component size (node count), largest first.  A component with
    no leaf at all (a pure cycle) falls back to its thickest branch.
    """
    n = len(adj); comp = np.full(n, -1, np.int64); c = 0
    for s in range(n):
        if comp[s] >= 0 or not adj[s]:
            continue
        comp[s] = c; st = [s]
        while st:
            x = st.pop()
            for y in adj[x]:
                if comp[y] < 0:
                    comp[y] = c; st.append(y)
        c += 1
    by_comp = defaultdict(list)
    for b, p in enumerate(members):
        by_comp[int(comp[p[0]])].append(b)
    size = {k: sum(len(members[b]) for b in bs) for k, bs in by_comp.items()}
    roots = []
    for k in sorted(by_comp, key=lambda k: -size[k]):
        bs = by_comp[k]
        leafy = [b for b in bs if deg[members[b][0]] == 1 or deg[members[b][-1]] == 1] or bs
        rb = max(leafy, key=lambda b: float(np.median(r[members[b]])))
        if deg[members[rb][0]] != 1 and deg[members[rb][-1]] == 1:
            members[rb] = members[rb][::-1]
        roots.append(rb)
    return roots


def branch_graph(n, E, root=None, node_radius=None, split_nodes=None):
    """Decompose a general centreline graph into branches and give them a coding order.

    Args:
        n:    number of nodes
        E:    (m, 2) edge list, undirected
        root: preferred root NODE id; if it does not resolve, the largest component's
              longest branch is used, which is unambiguous and deterministic.
        node_radius: optional (n,) lumen radius per node.  When given, `root` is ignored and
              EVERY connected component is rooted at its entry: the thickest branch that has a
              leaf end (trachea, pulmonary trunk, coronary ostium...), with that branch oriented
              so its head is the leaf.  Components are coded largest first.  This is the U1 fix
              (GENERATION_PLAN_v1 §2.1): no component and no branch is ever dropped.  Without
              `node_radius` the behaviour is byte-identical to before, so earlier results replay.
        split_nodes: optional node ids of degree 2 to force as branch ends, cutting a long branch
              into consecutive segments (EXPERIMENT_LOG 79: one polynomial per branch cannot follow a
              long tortuous cerebral artery at any degree).  Each cut becomes a two-member junction,
              so zero-bit stitching joins the segments exactly like a real bifurcation.

    Returns a dict with:
        members   list[list[int]]  node ids per branch, ordered head -> tail
        ends      (nb, 2) int64    head / tail node id of each branch
        parent    (nb,) int64      spanning-tree parent branch (-1 for a component root)
        order     (nb,) int64      branch ids in DFS pre-order (parents precede children)
        junc      list[list[(branch, end)]]  branch ends meeting at each junction node
        extra     (k, 4) int64     adjacencies NOT used by the spanning tree: (bi, ei, bj, ej)
        n_branch  int
    """
    adj, _ = _adjacency(n, E)
    deg = np.array([len(a) for a in adj], np.int64)

    # Nodes that terminate a branch: leaves and junctions.  A component that is a pure cycle has
    # none, so it is cut at its lowest-index node -- deterministic, and the cut shows up as an
    # extra edge rather than as lost geometry.
    anchor_node = (deg != 2) & (deg > 0)
    if split_nodes is not None:
        for v in split_nodes:
            if 0 <= int(v) < n and deg[int(v)] == 2:
                anchor_node[int(v)] = True
    if deg.size:
        unvisited = set(int(v) for v in np.flatnonzero(deg == 2))
        seen_cycle = set()
        while unvisited:
            s = min(unvisited)
            comp, st = set(), [s]
            while st:                                   # walk the degree-2 component
                x = st.pop()
                if x in comp:
                    continue
                comp.add(x)
                for y in adj[x]:
                    if deg[y] == 2 and y not in comp:
                        st.append(y)
            if not any(anchor_node[y] for x in comp for y in adj[x]):
                anchor_node[min(comp)] = True           # pure cycle: cut it open
                seen_cycle.add(min(comp))
            unvisited -= comp

    # --- branches: maximal walks whose interior nodes all have degree 2 ----------------------
    members, used = [], set()
    for s in np.flatnonzero(anchor_node):
        s = int(s)
        for first in adj[s]:
            if (s, first) in used:
                continue
            path = [s, first]
            used.add((s, first)); used.add((first, s))
            prev, cur = s, first
            while not anchor_node[cur]:
                nxt = [y for y in adj[cur] if y != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                used.add((path[-1], cur)); used.add((cur, path[-1]))
                path.append(cur)
            members.append(path)
    # a pure cycle cut at one node yields one branch that starts and ends there; that is fine.
    if not members:
        return {"members": [], "ends": np.zeros((0, 2), np.int64), "parent": np.zeros(0, np.int64),
                "order": np.zeros(0, np.int64), "junc": [], "extra": np.zeros((0, 4), np.int64),
                "n_branch": 0}

    nb = len(members)
    entry_starts = None
    if node_radius is not None:
        entry_starts = _entry_roots(members, adj, deg, np.asarray(node_radius, np.float64))
    ends = np.array([[p[0], p[-1]] for p in members], np.int64)

    # --- branch adjacency: which branch ends meet at which node ------------------------------
    at_node = defaultdict(list)
    for b, (h, t) in enumerate(ends):
        at_node[int(h)].append((b, 0))
        if int(t) != int(h):
            at_node[int(t)].append((b, 1))
        else:
            at_node[int(h)].append((b, 1))              # self-closing branch (cut cycle)
    junc = [v for v in at_node.values() if len(v) >= 2]

    nbr = defaultdict(list)                              # branch -> [(other, end_self, end_other)]
    for v in at_node.values():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                (bi, ei), (bj, ej) = v[i], v[j]
                if bi == bj:
                    continue
                nbr[bi].append((bj, ei, ej)); nbr[bj].append((bi, ej, ei))

    # --- spanning tree over branches fixes the coding order ----------------------------------
    def branch_of_node(v):
        cand = at_node.get(int(v), [])
        return cand[0][0] if cand else -1

    if entry_starts is not None:
        starts = entry_starts + sorted(range(nb), key=lambda b: -len(members[b]))
    else:
        root_b = branch_of_node(root) if root is not None else -1
        if root_b < 0:
            root_b = int(np.argmax([len(p) for p in members]))
        starts = [root_b] + sorted(range(nb), key=lambda b: -len(members[b]))

    parent = np.full(nb, -1, np.int64)
    used_pair, order, visited = set(), [], np.zeros(nb, bool)
    for s in starts:
        if visited[s]:
            continue
        visited[s] = True; stack = [s]; order.append(s)
        while stack:                                     # DFS so parents precede children
            b = stack.pop()
            for (o, ei, ej) in nbr.get(b, []):
                if visited[o]:
                    continue
                visited[o] = True; parent[o] = b; order.append(o); stack.append(o)
                used_pair.add((min(b, o), max(b, o)))

    # A node where k branch ends meet contributes k-1 INDEPENDENT links, not k(k-1)/2: the
    # remaining pairs are implied by the shared node.  Counting pairs made a plain tree report 176
    # "extra" edges.  Union-find over branches, walking each node group as a star, marks a link as
    # extra exactly when it joins two branches that are already connected -- i.e. closes a cycle.
    uf = list(range(nb))

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]; x = uf[x]
        return x

    extra = []
    for v in at_node.values():
        if len(v) < 2:
            continue
        (b0, e0) = v[0]
        for (bj, ej) in v[1:]:
            ra, rb = find(b0), find(bj)
            if ra == rb:
                extra.append((b0, e0, bj, ej))      # closes a cycle -> must be coded explicitly
            else:
                uf[ra] = rb
    return {"members": members, "ends": ends, "parent": parent,
            "order": np.asarray(order, np.int64), "junc": junc,
            "extra": np.asarray(extra, np.int64).reshape(-1, 4), "n_branch": nb}


def orient(dec):
    """Flip each branch so index 0 is the end nearer its spanning-tree parent.

    The curve fit writes t=0 at the head, and the endpoint loss and the junction stitch both read
    head/tail, so the orientation has to agree with the coding order or a branch's "start" is its
    distal end.  Mutates `members` / `ends` / `extra` in place and returns `dec`.
    """
    members, ends, parent = dec["members"], dec["ends"], dec["parent"]
    flip = np.zeros(len(members), bool)
    for b in dec["order"]:
        p = int(parent[b])
        if p < 0:
            continue
        shared = set(ends[p]) & set(ends[b])
        if shared and int(ends[b][0]) not in shared:
            flip[b] = True
    for b in np.flatnonzero(flip):
        members[b] = members[b][::-1]
        ends[b] = ends[b][::-1]
    if len(dec["extra"]):
        for r in dec["extra"]:
            if flip[r[0]]:
                r[1] = 1 - r[1]
            if flip[r[2]]:
                r[3] = 1 - r[3]
    # junc holds (branch, end) pairs that must follow the same flip
    dec["junc"] = [[(b, (1 - e) if flip[b] else e) for (b, e) in grp] for grp in dec["junc"]]
    return dec


def extra_edge_bits(n_branch, n_extra):
    """Explicit cost of the adjacencies the spanning tree does not carry.

    Each extra edge is two branch ids plus which end of each: 2*ceil(log2(nb)) + 2 bits.  A count
    prefix is charged too, so the decoder knows how many to read.  This is a plain upper bound, not
    an entropy-coded figure -- quoting it as free would repeat the mistake EXPERIMENT_LOG 31
    recorded for the gain.
    """
    if n_branch <= 1:
        return 0.0
    per = 2.0 * float(np.ceil(np.log2(n_branch))) + 2.0
    return float(np.ceil(np.log2(max(n_branch, 2)))) + per * n_extra


def stitch_graph(C_all, R_all, junc):
    """Junctions from the FULL adjacency, not just parent pointers.

    Same zero-bit idea as `tree_codec.decode_root(synth_junc=True)` -- the adjacency is given for
    free, so wherever branch ends meet the decoder can place a junction at their mean -- but read
    off `junc`, so a node where three branches meet through a non-tree edge is stitched too.
    """
    pts, rs = [], []
    for grp in junc:
        p = [C_all[b][0 if e == 0 else -1] for (b, e) in grp if len(C_all[b])]
        r = [R_all[b][0 if e == 0 else -1] for (b, e) in grp if len(R_all[b])]
        if len(p) < 2:
            continue
        pts.append(np.mean(p, 0)); rs.append(float(np.mean(r)))
    return np.asarray(pts).reshape(-1, 3), np.asarray(rs, float).reshape(-1)


# =============================================================================================
# Converting a general graph into the `rep` dict the codec consumes, and back.
# Mirrors `tree_codec.encode_root` / `decode_root` so the same Codec2 checkpoints, `pack`,
# addresses and entropy model apply -- only the decomposition and the stitch are generalised.
# =============================================================================================
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
from tree_codec import _fit, _frame0, _resample, K_SUPPORT, N_DENSE      # noqa: E402
from curve_basis import (MONO, design as _cb_design, fit as _cb_fit,       # noqa: E402
                         elevate as _elev)


def encode_graph(P, R, dec, deg=2, rdeg=1, basis=MONO, ladder=None, oversample=None):
    """Per-branch curve + log-radius in the ROOT frame, relabelled into DFS coding order.

    `pack` / `addresses` / the tree-context prior all assume branch i's parent has a SMALLER index,
    so the branches are renumbered by `dec["order"]` here rather than left in discovery order.

    `ladder` is a tuple of degrees, e.g. (0, 1, 2, 3, 5, 8).  When given, the rep also carries
    `curve_ladder` (n_branch, len(ladder), 3 * (deg + 1)): each level is the fit AT THAT DEGREE,
    written in the max-degree coefficient space by exact degree elevation.  The order-adaptive
    codec supervises code group k against level k, so "order o" means a genuine degree-d(o)
    polynomial and not merely "fewer bits" -- without per-level targets the gate would only
    throttle information, and calling that a model order would be a claim the code does not make.
    """
    order = list(dec["order"])
    new_of = {int(b): i for i, b in enumerate(order)}
    members = [dec["members"][b] for b in order]
    root_pos = P[members[0][0]].copy()
    chord = P[members[0][-1]] - P[members[0][0]]
    Fr = _frame0(chord if np.linalg.norm(chord) > 1e-9 else np.array([1.0, 0.0, 0.0]))

    curves, rprofs, nanc, parent_idx, lad = [], [], [], [], []
    for vs in members:
        Q = P[vs]
        Ql = (Q - root_pos) @ Fr.T
        coef, _ = _fit(Ql, deg, basis, oversample)
        rc, _ = _fit(np.log(np.maximum(R[vs], 1e-6))[:, None], rdeg, basis, oversample)
        curves.append(coef.ravel()); rprofs.append(rc.ravel()); nanc.append(len(vs))
        if ladder is not None:
            lad.append(np.stack([_elev(_cb_fit(Ql, min(d, deg), basis, oversample)[0], deg, basis).ravel()
                                 for d in ladder]))
    for b in order:
        p = int(dec["parent"][b])
        parent_idx.append(new_of[p] if p >= 0 else -1)
    parent_idx = np.asarray(parent_idx, np.int64)
    arity = np.zeros(len(order), np.int64)
    for p in parent_idx:
        if p >= 0:
            arity[p] += 1

    junc = [[(new_of[int(b)], int(e)) for (b, e) in grp if int(b) in new_of] for grp in dec["junc"]]
    ex = dec["extra"]
    extra = (np.stack([[new_of[int(r[0])], int(r[1]), new_of[int(r[2])], int(r[3])] for r in ex])
             if len(ex) else np.zeros((0, 4), np.int64))
    return {"curve": np.asarray(curves, np.float64), "rprof": np.asarray(rprofs, np.float64),
            "arity": arity, "n_anchor": np.asarray(nanc, np.int64), "parent_idx": parent_idx,
            "root_pos": root_pos, "root_frame": Fr, "deg": deg, "rdeg": rdeg,
            "n_branch": len(order), "junc": junc, "extra": extra, "basis": basis,
            **({"curve_ladder": np.asarray(lad, np.float64), "ladder": tuple(ladder)}
               if ladder is not None else {})}


def decode_graph(rep, alpha=1.0, K=K_SUPPORT, synth_junc=False):
    """Inverse of `encode_graph`; the stitch reads the FULL adjacency, not just parent pointers."""
    deg, rdeg = rep["deg"], rep["rdeg"]
    curve = np.asarray(rep["curve"]).reshape(-1, deg + 1, 3)
    rprof = np.asarray(rep["rprof"]).reshape(-1, rdeg + 1)
    Fr, o = rep["root_frame"], rep["root_pos"]
    t = np.linspace(0.0, 1.0, N_DENSE)
    basis = rep.get("basis", MONO)
    Ac, Ar = _cb_design(t, deg, basis), _cb_design(t, rdeg, basis)
    C_all, R_all, owner = [], [], []
    for i in range(len(curve)):
        Q = (Ac @ curve[i]) @ Fr + o
        r = np.exp(np.clip((Ar @ rprof[i]).ravel(), -6.0, 6.0))
        if not np.isfinite(Q).all():
            C_all.append(np.zeros((0, 3))); R_all.append(np.zeros(0)); continue
        picks = _resample(Q, r, alpha)
        C_all.append(Q[picks]); R_all.append(r[picks] * K)
    parts_C = [c for c in C_all if len(c)]
    parts_R = [r for r in R_all if len(r)]
    if not parts_C:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64)
    own = [np.full(len(c), i) for i, c in enumerate(C_all) if len(c)]
    if synth_junc:
        Cj, Rj = stitch_graph(C_all, R_all, rep.get("junc", []))
        if len(Cj):
            parts_C.append(Cj); parts_R.append(Rj); own.append(np.full(len(Cj), -1, np.int64))
    return np.concatenate(parts_C), np.concatenate(parts_R), np.concatenate(own)


def decode_graph_meta(rep, alpha=1.0, K=K_SUPPORT, synth_junc=True):
    """Return (C, R, owner) identical to `decode_graph` bit by bit, and for each anchor, return the parameter t on its associated branch (set to NaN for seam anchors).

    Shape code reading (EXPERIMENT_LOG §82) requires computing the piecewise latent code curve z(t) at the decoding anchor points, need t; the original function remains unchanged.
    """
    deg, rdeg = rep["deg"], rep["rdeg"]
    curve = np.asarray(rep["curve"]).reshape(-1, deg + 1, 3)
    rprof = np.asarray(rep["rprof"]).reshape(-1, rdeg + 1)
    Fr, o = rep["root_frame"], rep["root_pos"]
    t = np.linspace(0.0, 1.0, N_DENSE)
    basis = rep.get("basis", MONO)
    Ac, Ar = _cb_design(t, deg, basis), _cb_design(t, rdeg, basis)
    C_all, R_all, T_all = [], [], []
    for i in range(len(curve)):
        Q = (Ac @ curve[i]) @ Fr + o
        r = np.exp(np.clip((Ar @ rprof[i]).ravel(), -6.0, 6.0))
        if not np.isfinite(Q).all():
            C_all.append(np.zeros((0, 3))); R_all.append(np.zeros(0)); T_all.append(np.zeros(0)); continue
        picks = _resample(Q, r, alpha)
        C_all.append(Q[picks]); R_all.append(r[picks] * K); T_all.append(t[picks])
    keep = [i for i, c in enumerate(C_all) if len(c)]
    if not keep:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64), np.zeros(0)
    parts_C = [C_all[i] for i in keep]; parts_R = [R_all[i] for i in keep]; parts_T = [T_all[i] for i in keep]
    own = [np.full(len(C_all[i]), i) for i in keep]
    if synth_junc:
        Cj, Rj = stitch_graph(C_all, R_all, rep.get("junc", []))
        if len(Cj):
            parts_C.append(Cj); parts_R.append(Rj); own.append(np.full(len(Cj), -1, np.int64)); parts_T.append(np.full(len(Cj), np.nan))
    return np.concatenate(parts_C), np.concatenate(parts_R), np.concatenate(own), np.concatenate(parts_T)


def split_points(members, C, r, kappa):
    """Degree-2 nodes at which to cut every branch longer than kappa * (its median lumen radius)
    into ceil(L / (kappa * r)) segments of equal arc length (nearest interior node)."""
    out = []
    for p in members:
        if len(p) < 3:
            continue
        P = C[p]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        cap = kappa * float(np.median(r[p]))
        if cap <= 0 or arc[-1] <= cap:
            continue
        m = int(np.ceil(arc[-1] / cap))
        for k in range(1, m):
            i = int(np.argmin(np.abs(arc - k * arc[-1] / m)))
            if 0 < i < len(p) - 1:
                out.append(int(p[i]))
    return sorted(set(out))


def encode_anchor_graph(C, r, E_all, deg=4, rdeg=1, basis=MONO, split_len_r=None, oversample=None):
    """Anchor graph (tree_graph.build_anchor_graph, key `E_all`) -> graph_rep representation.

    The U1 path: every connected component is kept and rooted at its entry, cycles become extra
    edges, and no anchor that lies on an edge can be lost -- asserted, not assumed, because the
    branch_tree path lost 20-55% of the anchors on 22/691 CrossAir train trees without a word
    (EXPERIMENT_LOG 76.2).  `r` is the LUMEN radius (R / K).  Returns (rep, dec); `dec` is the
    oriented decomposition, reusable to encode the same tree at other degrees.
    """
    n = len(C)
    dec = orient(branch_graph(n, E_all, node_radius=r))
    cuts = []
    if split_len_r is not None:                    # EXPERIMENT_LOG 79: arc-length segmentation
        cuts = split_points(dec["members"], C, r, split_len_r)
        if cuts:
            dec = orient(branch_graph(n, E_all, node_radius=r, split_nodes=cuts))
    adj, _ = _adjacency(n, E_all)
    on_edge = {v for v in range(n) if adj[v]}
    covered = {int(v) for p in dec["members"] for v in p}
    missing = on_edge - covered
    assert not missing, f"U1: {len(missing)} anchors on edges are in no branch"
    rep = encode_graph(C, r, dec, deg=deg, rdeg=rdeg, basis=basis, oversample=oversample)
    rep["n_isolated"] = n - len(on_edge)
    rep["n_components"] = int((rep["parent_idx"] < 0).sum())
    rep["n_cuts"] = len(cuts)
    return rep, dec


def decoded_graph_edges(rep, owner):
    """Anchor-level edges for what `decode_graph(..., synth_junc=True)` returns: consecutive anchors
    inside each branch, and every synthesised junction joined to the branch ends of its group.
    Junctions are matched to `junc` groups in the exact order `stitch_graph` emits them."""
    owner = np.asarray(owner); nb = int(rep["n_branch"])
    head, tail, E = {}, {}, []
    for i in range(nb):
        ix = np.flatnonzero(owner == i)
        if len(ix):
            head[i], tail[i] = int(ix[0]), int(ix[-1])
            E += [(int(ix[k]), int(ix[k + 1])) for k in range(len(ix) - 1)]
    J = np.flatnonzero(owner == -1); j = 0
    for grp in rep.get("junc", []):
        mem = [head[b] if e == 0 else tail[b] for (b, e) in grp if b in head]
        if len(mem) < 2:
            continue
        E += [(int(J[j]), v) for v in mem]; j += 1
    assert j == len(J), "junction ordering mismatch"
    return np.asarray(E, np.int64).reshape(-1, 2)


def load_vtp_graph(path, const_radius=None):
    """Their centreline .vtp -> (P normalised to [-1,1], R, E), matching `load_scaled_vtp`.

    `const_radius` reproduces their Stage-1 target (a uniform tube, EVIDENCE 52); passing None
    instead spreads the file's per-edge `avg_radius` onto nodes, which is the real lumen.
    """
    import pyvista as pv
    m = pv.read(str(path))
    P = np.asarray(m.points, np.float64)
    lo, hi = P.min(0), P.max(0)
    c = (hi + lo) / 2.0
    scale = float(((hi - lo) / 2.0).max())
    P = (P - c) / max(scale, 1e-9)
    E = m.lines.reshape(-1, 3)[:, 1:].astype(np.int64) if m.n_lines else np.zeros((0, 2), np.int64)
    if const_radius is not None:
        R = np.full(len(P), float(const_radius))
    else:
        er = np.asarray(m.cell_data["avg_radius"], np.float64) / max(scale, 1e-9)
        acc = np.zeros(len(P)); cnt = np.zeros(len(P))
        for (a, b), r in zip(E, er[: len(E)]):
            acc[a] += r; acc[b] += r; cnt[a] += 1; cnt[b] += 1
        R = np.where(cnt > 0, acc / np.maximum(cnt, 1), float(np.median(er)))
    return P, R, E, scale, c
