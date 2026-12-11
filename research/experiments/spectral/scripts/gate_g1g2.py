"""Mesh-distance targets for training the local surface decoder."""
import numpy as np
from scipy.spatial import cKDTree

def _pt_tri_dist(p, tri):
    """Exact distance from point p (3,) to triangles tri (M,3,3) -- Ericson, RTCD ch.5, vectorised."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b; d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c; d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    q = np.empty_like(a); done = np.zeros(len(a), bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (d1 <= 0) & (d2 <= 0); q[m] = a[m]; done |= m
        m = ~done & (d3 >= 0) & (d4 <= d3); q[m] = b[m]; done |= m
        m = ~done & (d6 >= 0) & (d5 <= d6); q[m] = c[m]; done |= m
        m = ~done & (vc <= 0) & (d1 >= 0) & (d3 <= 0); v = np.nan_to_num(d1 / (d1 - d3))[:, None]; q[m] = (a + v * ab)[m]; done |= m
        m = ~done & (vb <= 0) & (d2 >= 0) & (d6 <= 0); w = np.nan_to_num(d2 / (d2 - d6))[:, None]; q[m] = (a + w * ac)[m]; done |= m
        m = ~done & (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        w = np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None]; q[m] = (b + w * (c - b))[m]; done |= m
        m = ~done; den = np.nan_to_num(1.0 / (va + vb + vc)); v = (vb * den)[:, None]; w = (vc * den)[:, None]; q[m] = (a + ab * v + ac * w)[m]
    return np.linalg.norm(q - p, axis=1)

def mesh_distance(verts, faces, P, k=12):
    """Point-to-mesh distance: kd-tree over vertices, exact distance to the triangles incident to
    the k nearest vertices (exact whenever the closest triangle shares a vertex with them -- true
    for marching-cubes meshes whose triangles are ~one voxel).  No rtree dependency."""
    tree = cKDTree(verts)
    _, nn = tree.query(P, k=k)
    inc = [[] for _ in range(len(verts))]
    for fi, f in enumerate(faces):
        inc[f[0]].append(fi); inc[f[1]].append(fi); inc[f[2]].append(fi)
    inc = [np.asarray(x, np.int64) for x in inc]
    out = np.empty(len(P))
    for i in range(len(P)):
        cand = np.unique(np.concatenate([inc[v] for v in nn[i]]))
        out[i] = _pt_tri_dist(P[i], verts[faces[cand]]).min()
    return out
