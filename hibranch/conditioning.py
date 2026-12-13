"""Topology reindexing and local subtree attachment operations."""
import numpy as np
P = 24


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


def merge(nchild_obs, subs):
    """nchild_obs: generation order (position 0 = virtual root); subs: {stub generation position s: subtree local generation order nchild (position 0 = stub itself)}.
    → (whole_tree nchild, obs_pos (n_obs + 1,) → whole_tree_position, {s: local_position → whole_tree_position}). sibling_order: observed part unchanged; new child nodes ordered by local order."""
    nco = np.asarray(nchild_obs, np.int64); n = len(nco) - 1; gpo = np.zeros(n + 1, np.int64); gpo[1:] = np.repeat(np.arange(n + 1), nco)
    par = list(gpo[1:] - 1); ids = {}
    for s, sub in subs.items():
        sub = np.asarray(sub, np.int64); ns = len(sub) - 1
        if ns == 0:
            continue
        gpl = np.repeat(np.arange(ns + 1), sub); loc = np.empty(ns + 1, np.int64); loc[0] = s - 1
        for lp in range(1, ns + 1):
            loc[lp] = len(par); par.append(int(loc[gpl[lp - 1]]))
        ids[s] = loc
    par = np.asarray(par, np.int64); g = stream_to_gen(par); pos = np.empty(len(par), np.int64); pos[g["order"]] = np.arange(1, len(par) + 1)
    obs_pos = np.zeros(n + 1, np.int64); obs_pos[1:] = pos[:n]
    sub_pos = {s: np.r_[obs_pos[s], pos[loc[1:]]] for s, loc in ids.items()}
    for s, sub in subs.items():
        if len(sub) == 1:
            sub_pos[s] = np.array([obs_pos[s]])
    return g["nchild"].astype(np.int64), obs_pos, sub_pos


def junc_of(r):
    jf, jo = r["junc_flat"], r["junc_off"]
    return [[(int(b), int(e)) for b, e in jf[jo[i]:jo[i + 1]]] for i in range(len(jo) - 1)]


def remap_junc(rep, nb_full, obs_stream_to_full, par_full):
    """Seam group characterization (endpoint 2b + e, observed bitstream ID) → full tree bitstream ID; new branch subhead merged into parent tail group → new characterization dict."""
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


def interface_features(parents, scales, control_points):
    """Six fitted stub-likelihood features in stream order, from decoded cubic curves."""
    par = np.asarray(parents, dtype=np.int64)
    scale = np.asarray(scales, dtype=float)
    curves = np.asarray(control_points, dtype=float)
    n = len(par)
    if par.shape != (n,) or n == 0 or scale.shape != (n,) or curves.shape != (n, 4, 3):
        raise ValueError("Expected aligned parents, scales and cubic control points")
    if (par < -1).any() or (par >= np.arange(n)).any() or (scale <= 0).any():
        raise ValueError("Require positive scales and parents preceding their children")
    depth = np.zeros(n, dtype=int)
    chord = np.linalg.norm(curves[:, 0] - curves[:, 3], axis=1)
    arc = np.zeros(n)
    for branch, parent in enumerate(par):
        if parent >= 0:
            depth[branch] = depth[parent] + 1
            arc[branch] = arc[parent]
        arc[branch] += chord[branch]
    child_count = np.bincount(par[par >= 0], minlength=n)
    positive_index = np.maximum(par, 0)
    parent_scale = np.where(par >= 0, scale[positive_index], scale)
    parent_degree = np.where(par >= 0, child_count[positive_index], 1)
    return np.stack([np.log(scale), np.log(scale/parent_scale), np.log(scale/scale.max()),
                     depth, parent_degree, np.log1p(arc - chord)], axis=1)


def stub_log_likelihood(leaf_counts, predicted_bins, class_ids, prior_bins):
    """Log-likelihood ratio for proposed leaf counts, given a fitted stub classifier."""
    edges = np.array([1, 2, 3, 5, 9, 17, 33, 65])
    leaf_counts = np.asarray(leaf_counts)
    predicted = np.asarray(predicted_bins, dtype=float)
    classes = np.asarray(class_ids, dtype=int)
    prior = np.asarray(prior_bins, dtype=float)
    if (leaf_counts < 1).any() or predicted.shape != classes.shape or prior.shape != edges.shape:
        raise ValueError("Invalid leaf count or probability array dimensions")
    if (classes < 0).any() or (classes >= len(edges)).any() or (prior <= 0).any():
        raise ValueError("Unknown likelihood bin or nonpositive prior mass")
    probabilities = np.full(len(edges), 1e-12)
    probabilities[classes] = predicted
    log_ratio = np.log(np.maximum(probabilities, 1e-12)) - np.log(prior)
    return log_ratio[np.searchsorted(edges, leaf_counts, side="right") - 1]
