"""Mask readers, foreground rules and branch rendering used in the study."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

CFG = ROOT / "configs/experiments/data_probe_2026-09-24"

TS8 = ["aorta", "brachiocephalic_trunk", "subclavian_artery_left", "subclavian_artery_right",
       "common_carotid_artery_left", "common_carotid_artery_right", "iliac_artery_left", "iliac_artery_right"]

_HIPAS_SP = None

def _hipas_spacing(case):
    """HiPaS metadata.xlsx per case [x, y, z] spacing; already converted to JSON by base python (no openpyxl in this environment)."""
    global _HIPAS_SP
    if _HIPAS_SP is None:
        _HIPAS_SP = json.load(open(CFG / "hipas_spacing_xyz.json"))
    return _HIPAS_SP[case]

def _nib(path):
    """Nibabel reading: does not enforce direction cosines orthogonality (TotalSegmentator partial files SimpleITK rejects). Returns zyx array with zyx spacing."""
    import nibabel as nib
    img = nib.load(str(path))
    a = np.asanyarray(img.dataobj)
    return np.ascontiguousarray(a.transpose(2, 1, 0)), np.asarray(img.header.get_zooms()[:3][::-1], float)

def load(it):
    """Return (label_array_zyx, spacing_zyx, raw_info). label_array is the original label (foreground not extracted)."""
    import SimpleITK as sitk
    r = it["reader"]
    if r == "sitk":
        try:
            img = sitk.ReadImage(it["path"])
        except RuntimeError:
            if not it["path"].endswith((".nii", ".nii.gz")):
                raise
            a, sp = _nib(it["path"])
            return a, sp, dict(reader_fallback="nibabel")
        a = sitk.GetArrayFromImage(img)
        if a.ndim == 4:                                   # Layer .seg.nrrd: union of all layers (values > 0 i.e. foreground)
            a = a.max(axis=-1)
        sp = np.asarray(img.GetSpacing()[::-1], float)
        info = dict(direction=[round(float(x), 3) for x in img.GetDirection()],
                    ncomp_pixel=int(img.GetNumberOfComponentsPerPixel()))
        return a, sp, info
    if r == "hipas":
        a = np.load(it["path"])["data"]                   # (512, 512, Z): anterior to face, posterior to layer
        v = _hipas_spacing(it["case"])
        return np.ascontiguousarray(a.transpose(2, 1, 0)), np.asarray([v[2], v[1], v[0]], float), {}
    if r == "ts8":
        u = None; sp = None
        for c in TS8:
            a, sp = _nib(Path(it["path"]) / "segmentations" / f"{c}.nii.gz")
            u = (a > 0) if u is None else (u | (a > 0))
        return u.astype(np.uint8), sp, dict(reader="nibabel")
    raise ValueError(r)

def foreground(a, rule):
    if rule == "bin":
        return a > 0.5
    if rule.startswith("eq:"):
        return a == int(rule[3:])
    if rule.startswith("range:"):
        lo, hi = map(int, rule[6:].split("-"))
        return (a >= lo) & (a <= hi)
    raise ValueError(rule)

def _crop(m, pad=3):
    idx = np.argwhere(m)
    lo = np.maximum(idx.min(0) - pad, 0); hi = np.minimum(idx.max(0) + 1 + pad, m.shape)
    return m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], lo

def rasterise_capsules(C, r, E, shape, sp):
    """Voxel inside <=> there exists an edge e such that |x - foot_e(x)| <= r_e(t).
    Equivalent to tree_graph.capsule_sdf(...) <= 0, but vectorized per edge within local small boxes without neighborhood truncation."""
    out = np.zeros(shape, bool)
    C = np.asarray(C, float); r = np.asarray(r, float)
    E = np.asarray(E, np.int64).reshape(-1, 2)
    if len(E) == 0:                                        # Isolated anchor: draw sphere
        E = np.stack([np.arange(len(C)), np.arange(len(C))], 1)
    used = np.zeros(len(C), bool); used[E.ravel()] = True
    E = np.concatenate([E, np.stack([np.flatnonzero(~used)] * 2, 1)])
    for a, b in E:
        A, B, ra, rb = C[a], C[b], r[a], r[b]
        rmax = max(ra, rb)
        lo = np.floor((np.minimum(A, B) - rmax) / sp).astype(int) - 1
        hi = np.ceil((np.maximum(A, B) + rmax) / sp).astype(int) + 2
        lo = np.maximum(lo, 0); hi = np.minimum(hi, shape)
        if (hi <= lo).any():
            continue
        zz, yy, xx = np.meshgrid(*[np.arange(lo[k], hi[k]) * sp[k] for k in range(3)], indexing="ij")
        X = np.stack([zz, yy, xx], -1)
        AB = B - A; L2 = float(AB @ AB)
        t = np.zeros(X.shape[:3]) if L2 < 1e-12 else np.clip(((X - A) @ AB) / L2, 0.0, 1.0)
        d = np.linalg.norm(X - (A + t[..., None] * AB), axis=-1) - (ra + t * (rb - ra))
        out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= d <= 0
    return out

def decoded_edges(rep, owner):
    """decode_root(synth_junc=True) outputs anchor-level edges: anchors within a branch are connected sequentially; fused fork connects parent tail to each child head.
    The ordering of branch junctions is identical to that of tree_codec.decode_root (sorted by parent branch index in ascending order)."""
    owner = np.asarray(owner); nb = len(rep["parent_idx"])
    E, head, tail = [], {}, {}
    for i in range(nb):
        ix = np.flatnonzero(owner == i)
        if len(ix):
            head[i], tail[i] = int(ix[0]), int(ix[-1])
            E += [(int(ix[k]), int(ix[k + 1])) for k in range(len(ix) - 1)]
    kids = [[] for _ in range(nb)]
    for i, q in enumerate(np.asarray(rep["parent_idx"], np.int64)):
        if q >= 0:
            kids[q].append(i)
    jx = list(np.flatnonzero(owner == -1)); j = 0
    for b, ch in enumerate(kids):
        if not ch or b not in tail:
            continue
        mem = [tail[b]] + [head[c] for c in ch if c in head]
        if len(mem) < 2:
            continue
        J = int(jx[j]); j += 1
        E += [(J, v) for v in mem]
    assert j == len(jx), "junction ordering mismatch"
    return np.asarray(E, np.int64).reshape(-1, 2)

def _fast_skeleton_parsing(skel):
    """equivalent implementation of atm_metrics.skeleton_parsing: replace voxel counting per component with bincount (original O(component_count × voxel_count))."""
    from scipy import ndimage
    import atm_metrics as am
    nb = ndimage.generate_binary_structure(3, 3)
    s = np.asarray(skel > 0).astype(np.uint8)
    filt = ndimage.convolve(s, nb.astype(np.uint8)) * s
    parse = s.copy(); parse[filt > 3] = 0
    cd, num = ndimage.label(parse, structure=nb)
    sz = np.bincount(cd.ravel())
    small = np.flatnonzero(sz < am.MIN_BRANCH_VOXELS); small = small[small > 0]
    if len(small):
        parse[np.isin(cd, small)] = 0
    cd, num = ndimage.label(parse, structure=nb)
    return parse, cd, num

def e_aware(rep, C, R, own):
    """At the branch anchors in decode_root(synth_junc=False), split into fork points based on actual attachment endpoints:
    If the starting point of a child branch is close to the head of its parent branch, assign it to (parent, head); otherwise, assign it to (parent, tail). Place a fork point at the mean endpoint position for each group."""
    from collections import defaultdict
    own = np.asarray(own); nb = len(rep["parent_idx"]); par = np.asarray(rep["parent_idx"], np.int64)
    head, tail, E = {}, {}, []
    for i in range(nb):
        ix = np.flatnonzero(own == i)
        if len(ix):
            head[i], tail[i] = int(ix[0]), int(ix[-1])
            E += [(int(ix[k]), int(ix[k + 1])) for k in range(len(ix) - 1)]
    groups = defaultdict(list); n_head = n_child = 0
    for ch in range(nb):
        p = int(par[ch])
        if p < 0 or ch not in head or p not in head:
            continue
        hc = C[head[ch]]
        end = "head" if np.linalg.norm(hc - C[head[p]]) < np.linalg.norm(hc - C[tail[p]]) else "tail"
        n_child += 1; n_head += end == "head"
        groups[(p, end)].append(ch)
    Cj, Rj = [], []
    for (p, end), chs in groups.items():
        mem = [head[p] if end == "head" else tail[p]] + [head[q] for q in chs]
        J = len(C) + len(Cj)
        Cj.append(C[mem].mean(0)); Rj.append(float(R[mem].mean()))
        E += [(J, v) for v in mem]
    Cn = np.concatenate([C, np.asarray(Cj).reshape(-1, 3)]); Rn = np.concatenate([R, np.asarray(Rj)])
    return Cn, Rn, np.asarray(E, np.int64).reshape(-1, 2), (n_head / n_child if n_child else 0.0)
