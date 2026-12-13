#!/usr/bin/env python3
"""Unified anatomy orientation for structural rendering (PROJECT §7 §5, user 2026-10-29: head up, feet down, body front facing away from screen).

Coordinate chain (EXPERIMENT_LOG direction details available in the section on direction)
  bank / sample coordinates = voxel index of "read array" × spacing (mm), axis order zyx:
    experiments/data_prep/probe_datasets.load use SimpleITK.GetArrayFromImage (or nibabel array .transpose(2, 1, 0)),
    So array axes 0/1/2 = image index k/j/i; build_bank crops only (crop_lo) without resampling or reorientation.
  Image orientation: ITK direction matrix D (LPS, column = unit direction for index axes i, j, k). World LPS = origin + D · diag(sp_xyz) · (i, j, k).
    Thus bank coordinates (zyx mm) direction matrix M = D[:, ::-1] (columns = array axes 0/1/2 directions in LPS), LPS vector = M @ v_zyx.
  Generate sample without own image: root pose / voxel spacing / grid take from 'donor' field in samples_*.jsonl; when real case, use uid field,
    direction inherits from this case: pose_uid(rec) = rec["uid"] or rec["donor"].
  Source direction: from ImageFileReader.ReadImageInformation in sitk; sitk rejects (non-orthogonal directions in TotalSegmentator parts)
    ts8 reading uses nibabel affine (RAS → LPS: negate first two rows); HiPaS has only npz array, no directional information → direction unknown (UNVERIFIED_DS).
  Take the orthogonal part of the polar decomposition of the non-orthogonal direction matrix (for rendering only, do not modify data).

Rendering convention (fixed camera, not adjust view according to anatomy)
  Plot coordinates X = L (patient left), Y = P (patient posterior), Z = S (cephalic); view_init(elev=0, azim=-90, roll=0): camera at patient's anterior (-Y) looking from front to posterior,
  Right screen = +X = patient left (i.e., patient right is on screen left); superior screen = head side; orthogonal projection.

Cache: outputs/orient/case_dir_v1.json (uid → LPS direction 9 numbers + source). Read only head information of Train/Val, do not read Test.
Usage: python scripts/fig_orient.py build  # Pre-fill cache for all cases in Train/Val and print dataset orientation summary
"""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/orient/case_dir_v1.json"
UNVERIFIED_DS = {"HiPaS-A", "HiPaS-V"}          # Undirected head information; see PENDING_NOTE
PENDING_NOTE = ("HiPaS raw data contains only npz arrays (no affine/direction): render assuming npz = DICOM pixel array [row, col, slice], standard orientation (row → posterior, col → left, slice → head); "
                "Morphology at lung apex verified superior-inferior; anterior-posterior and left-right sign not verified")
# Assumed direction for directionless head information dataset (LPS, column = index axis i, j, k; index axes defined opposite to probe_datasets.load array order zyx).
# HiPaS: probe_datasets.load transposes npz (512, 512, Z) via transpose(2, 1, 0), i.e., i = npz axis 0, j = npz axis 1. If npz is a DICOM pixel_array's
# [Row, Column] stacked by layer, then i = row → posterior (P), j = column → left (L), k = layer → superior (S, assuming layer index increases from foot to head). Cross-check diagram (D = I) shows left and right lung positions in:
# Along the anteroposterior direction, i/j swap is confirmed; apical orientation upward supports k → S; signs of i and j cannot be verified.
ASSUMED_D = {"HiPaS-A": [[0, 1, 0], [1, 0, 0], [0, 0, 1]], "HiPaS-V": [[0, 1, 0], [1, 0, 0], [0, 0, 1]]}
FRONT = dict(elev=0.0, azim=-90.0, roll=0.0)   # Uniform anterior view
CAPTION = "View: Unified anterior view (rotate image direction to LPS; head up, feet down, body facing outward from screen, patient’s right side on the left of screen; generated sample follows donor/source case direction)"

_cache = None
_manifest = None


def _load_cache():
    global _cache
    if _cache is None:
        _cache = json.load(open(CACHE)) if CACHE.exists() else {}
    return _cache


def _save_cache():
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cur = json.load(open(CACHE)) if CACHE.exists() else {}
    cur.update(_cache)
    tmp = CACHE.with_suffix(f".{os.getpid()}.tmp")
    json.dump(cur, open(tmp, "w"), indent=0); tmp.replace(CACHE)


def _item(uid):
    global _manifest
    if _manifest is None:
        man = json.load(open(os.environ.get("HIBRANCH_MANIFEST", ROOT / "configs/experiments/data_probe_2026-09-24/manifest.json")))
        _manifest = {f"{it['ds']}__{it['case'].replace('/', '~')}": it for it in man}
    return _manifest[uid]


def _nib_lps(path):
    import nibabel as nib
    A = np.asarray(nib.load(str(path)).affine, float)[:3, :3]
    D = A / np.linalg.norm(A, axis=0, keepdims=True)
    return np.diag([-1.0, -1.0, 1.0]) @ D


def _read_dir(uid):
    it = _item(uid); r = it["reader"]
    if r == "sitk":
        import SimpleITK as sitk
        try:
            rd = sitk.ImageFileReader(); rd.SetFileName(it["path"]); rd.ReadImageInformation()
            D = np.asarray(rd.GetDirection(), float)
            D = D.reshape(3, 3) if D.size == 9 else D.reshape(4, 4)[:3, :3]
            return D, "sitk"
        except RuntimeError:
            return _nib_lps(it["path"]), "nibabel(fallback)"
    if r == "ts8":
        sys.path.insert(0, str(ROOT / "experiments/data_prep"))
        import probe_datasets as PD
        return _nib_lps(Path(it["path"]) / "segmentations" / f"{PD.TS8[0]}.nii.gz"), "nibabel(ts8)"
    if r == "hipas":
        return None, "none(hipas npz)"
    raise ValueError(r)


def _orth(D):
    U, _, Vt = np.linalg.svd(D); return U @ Vt


def lps_dir(uid):
    """LPS direction matrix D (columns = index axes i, j, k) from source. Returns (None, source) when direction is unknown."""
    c = _load_cache()
    if uid not in c:
        D, src = _read_dir(uid)
        c[uid] = dict(D=None if D is None else [float(x) for x in D.ravel()], src=src); _save_cache()
    e = c[uid]
    return (None if e["D"] is None else np.asarray(e["D"], float).reshape(3, 3)), e["src"]


def zyx_to_lps(uid):
    """Bank coordinates (array axes 0 / 1 / 2 = k / j / i, mm) → LPS 3×3 rotation matrix M (LPS = M @ v). Use ASSUMED_D when direction is unknown (see PENDING_NOTE); otherwise D = I."""
    D, _ = lps_dir(uid)
    if D is None:
        D = np.asarray(ASSUMED_D.get(uid.split("__")[0], np.eye(3)), float)
    return _orth(D)[:, ::-1]


def to_lps(V, uid):
    """(N, 3) zyx mm → (N, 3) LPS mm (only rotation, no translation)."""
    return np.asarray(V, float) @ zyx_to_lps(uid).T


def mesh_lps(m, uid):
    """(verts zyx, faces) → (verts LPS, faces); None transparent."""
    return None if m is None else (to_lps(m[0], uid), m[1])


def pose_uid(rec):
    """Generate sample record → determine direction: if true case, use uid, otherwise use donor."""
    u = rec.get("uid") or rec.get("donor")
    assert u, rec.get("sid")
    return u


def pose_map(gen_dir):
    """Generate directory (including samples_s*.jsonl) → {sid: case uid determining direction}."""
    import glob
    out = {}
    for f in sorted(glob.glob(f"{gen_dir}/samples_s*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("uid") or r.get("donor"):
                    out[r["sid"]] = pose_uid(r)
    return out


def is_verified(uid):
    return uid.split("__")[0] not in UNVERIFIED_DS


def front(ax, ortho=True):
    """Standard anterior view: camera is in front of patient, screen = superior, screen right = patient left. Drawing coordinates must be LPS."""
    ax.view_init(**FRONT)
    if ortho:
        ax.set_proj_type("ortho")


def frame(ax, V, half, zoom=1.0):
    """Centered at the bounding box center of V, set three-axis range with half width (mm), isotropic, front view."""
    c = (V.max(0) + V.min(0)) / 2
    ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] - half, c[1] + half); ax.set_zlim(c[2] - half, c[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=zoom); front(ax); ax.set_axis_off()


def build():
    sys.path.insert(0, str(ROOT / "experiments/mixed"))
    from common import uids
    from collections import Counter, defaultdict
    us = uids("Train") + uids("Val")                    # Do not read Test
    for n, (_, u) in enumerate(us):
        if u not in _load_cache():
            D, src = _read_dir(u); _cache[u] = dict(D=None if D is None else [float(x) for x in D.ravel()], src=src)
        if n % 500 == 0:
            _save_cache(); print(n, len(us), flush=True)
    _save_cache()
    agg = defaultdict(Counter)
    for ds, u in us:
        e = _cache[u]
        key = "none" if e["D"] is None else ",".join(f"{x:+.0f}" for x in np.round(_orth(np.asarray(e["D"]).reshape(3, 3)).ravel()))
        agg[ds][(key, e["src"])] += 1
    for ds in dict.fromkeys(d for d, _ in us):
        print(ds, dict(agg[ds]))


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
