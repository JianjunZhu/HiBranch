"""Curve fitting, branch decomposition and geometry-derived supports."""
from collections import defaultdict, deque
from math import comb
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

MONO, BERN = "mono", "bern"
BASES = (MONO, BERN)
N_DENSE = 200
K_SUPPORT = 2.0
STRUCTURE_26 = np.ones((3, 3, 3), dtype=np.uint8)
NEIGHBORHOOD_26 = STRUCTURE_26.copy()
NEIGHBORHOOD_26[1, 1, 1] = 0
V_MIN_ABS, V_MIN_REL = 100, 0.01


def design(t, deg, basis=MONO):
    """(n, deg+1) design matrix. Column order consistent with `np.vander` (higher degrees first) to preserve monomial path alignment bit by bit."""
    t = np.asarray(t, np.float64)
    if basis == MONO:
        return np.vander(t, deg + 1)
    if basis == BERN:
        # Put higher orders first: the j-th column corresponds to k = deg - j
        return np.stack([comb(deg, deg - j) * t ** (deg - j) * (1.0 - t) ** j
                         for j in range(deg + 1)], 1)
    raise ValueError(f"unknown base {basis!r}, optional {BASES}")


def elevate(coef, deg_to, basis=MONO):
    """Rewrite the deg_from degree coefficients exactly as deg_to degree (deg_to >= deg_from) coefficients of the same curve.

    Monomial: higher-order terms padded with zeros (np.vander has higher orders first, thus pad rows at the front).
    Bernstein: standard degree recursion b'_k = (k/d') b_{k-1} + (1 - k/d') b_k (here, sequence index is converted as k = deg - j).
    """
    coef = np.atleast_2d(np.asarray(coef, np.float64))
    d = coef.shape[0] - 1
    if deg_to == d:
        return coef
    assert deg_to > d, f"Degree reduction is unsupported {d} -> {deg_to}"
    if basis == MONO:
        return np.vstack([np.zeros((deg_to - d, coef.shape[1])), coef])
    for dd in range(d, deg_to):                   # Go up one level each time
        b = coef[::-1]                            # change to k-th order: b[k]
        nb = np.empty((dd + 2, coef.shape[1]))
        for k in range(dd + 2):
            lo = b[k - 1] if k >= 1 else 0.0
            hi = b[k] if k <= dd else 0.0
            a = k / (dd + 1.0)
            nb[k] = a * lo + (1.0 - a) * hi
        coef = nb[::-1]
    return coef


def fit(P, deg, basis=MONO, oversample=None):
    """Fit points by arc-length least squares; elevate underdetermined fits to the requested degree."""
    P = np.asarray(P, np.float64)
    n = len(P)
    if n == 1:
        # Constant function: a monomial has only a non-zero constant term; Bernstein: all control points equal this constant (unit decomposition).
        c = np.zeros((1, P.shape[1])); c[0] = P[0]
        return elevate(c, deg, basis), 0.0
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    L = float(s[-1]); t = s / max(L, 1e-9)
    # The order is determined by the number of different t values, not the number of anchors: overlapping anchors (arc length degeneration, L ~ 0) cause the design matrix to be rank-deficient,
    # `lstsq` will fall back to the minimum-norm solution, which varies with the basis. Empirical data from 245 branches show that 7 have radius profiles thus branching.
    n_t = len(np.unique(np.round(t, 12)))
    deg_eff = min(deg, n_t - 1)
    if oversample is not None:
        deg_eff = min(deg_eff, max(1, n_t // int(oversample) - 1))
    coef, *_ = np.linalg.lstsq(design(t, deg_eff, basis), P, rcond=None)
    return elevate(coef, deg, basis), L


_cb_design, _cb_fit, _elev = design, fit, elevate


def _frame0(t):
    """Frame for the ROOT branch only; the rest are carried down by minimal rotation."""
    t = t / max(np.linalg.norm(t), 1e-9)
    a = np.array([0.0, 0.0, 1.0])
    if abs(t @ a) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    u = np.cross(t, a); u /= max(np.linalg.norm(u), 1e-9)
    return np.stack([t, u, np.cross(t, u)])


def _fit(P, deg, basis=MONO, oversample=None):
    """Fit polynomial coefficients in the requested basis and return arc length."""
    return _cb_fit(P, deg, basis, oversample)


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


def keep_components(mask, v_min_abs=V_MIN_ABS, v_min_rel=V_MIN_REL):
    """Keep connected components exceeding both the absolute and relative size cutoffs."""
    lab, n = ndi.label(mask, structure=STRUCTURE_26)
    if n <= 1:
        return mask.copy()
    s = np.bincount(lab.ravel())
    s[0] = 0
    keep = np.flatnonzero(s >= max(v_min_abs, v_min_rel * s.max()))
    return np.isin(lab, keep)


def _ordered(coords):
    n = len(coords)
    if n <= 2:
        return coords
    d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
    start = int(np.unravel_index(d2.argmax(), d2.shape)[0])
    order, rest = [start], set(range(n)) - {start}
    while rest:
        nxt = min(rest, key=lambda j: d2[order[-1], j])
        order.append(nxt)
        rest.discard(nxt)
    return coords[order]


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
    d = np.asarray(d).reshape(len(P), kk); j = np.asarray(j).reshape(len(P), kk)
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
    """Decompose an undirected centreline graph into branches. Optionally split at designated nodes and root each component by radius."""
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


def decode_graph_meta(rep, alpha=1.0, K=K_SUPPORT, synth_junc=True):
    """Return support centers, radii, branch owners and within-branch parameters. Junctions have owner -1 and parameter NaN."""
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
    """Decompose the anchor adjacency, fit branch curves and assert coverage of all non-isolated anchors."""
    n = len(C)
    dec = orient(branch_graph(n, E_all, node_radius=r))
    cuts = []
    if split_len_r is not None:                    # arc-length segmentation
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


def anchor_features_canon(C, R, k=5):
    """Return normalized positions, log radii and sign-canonical local PCA tangents."""
    from scipy.spatial import cKDTree
    C = np.asarray(C, np.float64); R = np.asarray(R, np.float64)
    centroid = C.mean(0)
    scale = float(np.percentile(np.linalg.norm(C - centroid, axis=1), 95)) + 1e-6
    pos = (C - centroid) / scale
    kk = min(k, len(C))
    _, nn = cKDTree(C).query(C, k=kk)
    nn = np.asarray(nn).reshape(len(C), kk)
    nb = C[nn] - C[:, None, :]
    nb = nb - nb.mean(1, keepdims=True)
    tang = np.zeros_like(C)
    if kk > 1:
        _, _, vt = np.linalg.svd(nb, full_matrices=False)
        t = vt[:, 0, :]
        s = np.sign(t[np.arange(len(t)), np.abs(t).argmax(1)]); s[s == 0] = 1.0
        tang = t * s[:, None]
    return np.concatenate([pos, np.log(R[:, None] + 1e-6), tang], 1).astype(np.float32)


def _t_dense():
    return np.linspace(0.0, 1.0, N_DENSE)


def s_b_of(rep):
    """Ground truth (representation) median radius along branches, one per branch (mm). t-grid identical to decode_graph_meta."""
    t = _t_dense(); Ar = design(t, int(rep["rdeg"]), rep.get("basis", MONO))
    rp = np.asarray(rep["rprof"], np.float64).reshape(-1, int(rep["rdeg"]) + 1)
    return np.median(np.exp(np.clip(rp @ Ar.T, -6.0, 6.0)), axis=1)


def const_rprof(s_b, rdeg, basis):
    """log s_b coefficients in (rdeg, basis); assert reconstruction as constant."""
    t = _t_dense(); Ar = design(t, int(rdeg), basis)
    coef, *_ = np.linalg.lstsq(Ar, np.ones(len(t)), rcond=None)
    rp = np.log(np.asarray(s_b, np.float64))[:, None] * coef[None, :]
    err = np.abs(rp @ Ar.T - np.log(np.asarray(s_b, np.float64))[:, None]).max() if len(s_b) else 0.0
    assert err < 1e-9, f"constant rprof residual {err}"
    return rp


def encode(curve, par, sb, anatomy, variant, stats):
    """Closed-loop encoding. Return (z(n, 12) float32; non-root branches in r12ns set 9–11 columns to 0, excluded), decode curve (n, 12) float64, n_geo)."""
    assert variant in ("r12n", "r12ns")
    n = len(par); C = np.asarray(curve, np.float64).reshape(n, 4, 3); S = stats[anatomy]
    assert np.all(par < np.arange(n)), "Parent branch index must be less than child branch"
    D = np.zeros((n, 4, 3)); z = np.zeros((n, 12), np.float32); n_geo = 0
    for i in range(n):
        p = int(par[i]); s = float(sb[i]); st = S["root" if p < 0 else "child"]
        mu = np.asarray(st["mu"]).reshape(4, 3); sd = np.asarray(st["sd"]).reshape(4, 3)
        Q = D[p, 0] if p >= 0 else np.zeros(3)
        zi = np.zeros((4, 3), np.float32)
        if variant == "r12ns" and p >= 0:
            D[i, 3] = Q
        else:
            zi[3] = ((C[i, 3] - Q) / s - mu[3]) / sd[3]; D[i, 3] = Q + s * (zi[3].astype(np.float64) * sd[3] + mu[3]); n_geo += 3
        for k in (2, 1, 0):                         # P2, P1, P0: relative next decoded points
            zi[k] = ((C[i, k] - D[i, k + 1]) / s - mu[k]) / sd[k]
            D[i, k] = D[i, k + 1] + s * (zi[k].astype(np.float64) * sd[k] + mu[k]); n_geo += 3
        z[i] = zi.reshape(12)
    return z, D.reshape(n, 12), n_geo


def decode(z, par, sb, anatomy, variant, stats):
    """Reconstruct curve (float64) from z (float32); for non-root branches under r12ns, ignore z columns 9–11."""
    n = len(par); S = stats[anatomy]; D = np.zeros((n, 4, 3)); z = np.asarray(z, np.float32).reshape(n, 4, 3)
    for i in range(n):
        p = int(par[i]); s = float(sb[i]); st = S["root" if p < 0 else "child"]
        mu = np.asarray(st["mu"]).reshape(4, 3); sd = np.asarray(st["sd"]).reshape(4, 3)
        Q = D[p, 0] if p >= 0 else np.zeros(3)
        D[i, 3] = Q if (variant == "r12ns" and p >= 0) else Q + s * (z[i, 3].astype(np.float64) * sd[3] + mu[3])
        for k in (2, 1, 0):
            D[i, k] = D[i, k + 1] + s * (z[i, k].astype(np.float64) * sd[k] + mu[k])
    return D.reshape(n, 12)
