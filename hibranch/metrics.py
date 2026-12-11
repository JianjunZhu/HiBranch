"""Single-case metrics on the preprocessed reference grid used for reconstruction."""
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def _mask(array, name):
    array = np.asarray(array)
    if array.ndim != 3 or 0 in array.shape or not np.all((array == 0) | (array == 1)):
        raise ValueError(f'{name} must be a nonzero-size 3D binary array.')
    return np.ascontiguousarray(array, dtype=bool)


def parse_reference_skeleton(skeleton):
    """Return a branch ID for each reference skeleton voxel in C-order."""
    skeleton = _mask(skeleton, 'skeleton')
    neighborhood = np.ones((3, 3, 3), dtype=np.uint8)
    # The frozen parser counts the center itself and uses reflected padding.
    occupancy = ndimage.correlate(skeleton.astype(np.uint8), neighborhood, mode='reflect')
    chains = skeleton & (occupancy <= 3)
    labels, count = ndimage.label(chains, structure=neighborhood)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    survives = sizes >= 5
    survives[0] = False
    segments, count = ndimage.label(survives[labels], structure=neighborhood)
    if count == 0:
        return np.zeros(np.count_nonzero(skeleton), dtype=np.uint16)
    nearest = ndimage.distance_transform_edt(segments == 0, return_distances=False,
                                             return_indices=True)
    # The reference parser stores branch labels as uint16 before looking them up.
    return segments[tuple(nearest[:, skeleton])].astype(np.uint16)


def score_pair(prediction, reference, *, reference_skeleton=None, branch_ids=None):
    """Score same-grid binary masks. The optional sidecars reproduce a frozen reference."""
    prediction = _mask(prediction, 'prediction')
    reference = _mask(reference, 'reference')
    if prediction.shape != reference.shape:
        raise ValueError('Reference and prediction must already be on the same grid.')
    if branch_ids is not None and reference_skeleton is None:
        raise ValueError('A cached branch-ID vector requires its matching reference skeleton.')
    ref_skel = (skeletonize(reference, method='lee').astype(bool) if reference_skeleton is None
                else _mask(reference_skeleton, 'reference skeleton'))
    if ref_skel.shape != reference.shape or np.any(ref_skel & ~reference):
        raise ValueError('Reference skeleton must be aligned and contained within the reference.')
    if branch_ids is None:
        ids = parse_reference_skeleton(ref_skel)
    else:
        ids = np.asarray(branch_ids)
        if ids.ndim != 1 or ids.size != ref_skel.sum() or ids.dtype.kind not in 'ui':
            raise ValueError('Expected one integer branch ID per skeleton voxel in C-order.')
        if ids.size and (ids.min() < 0 or ids.max() > 65535):
            raise ValueError('The frozen parser uses branch IDs in the uint16 range.')
    ids = ids.astype(np.int64, copy=False)
    counts = np.bincount(ids, minlength=1)
    hit = prediction[ref_skel]
    hits = np.bincount(ids[hit], minlength=len(counts))
    populated = counts[1:] > 0
    detected = int(np.count_nonzero(hits[1:][populated] / counts[1:][populated] >= 0.8))
    n_branches = int(populated.sum())
    pred_skel = skeletonize(prediction, method='lee').astype(bool)
    precision = float(np.count_nonzero(pred_skel & reference) / max(1, pred_skel.sum()))
    sensitivity = float(hit.sum() / max(1, hit.size))
    cldice = round(2 * precision * sensitivity / max(1e-12, precision + sensitivity), 4)
    return {
        'DSC': round(200 * float(np.count_nonzero(prediction & reference)) /
                     max(1, float(prediction.sum() + reference.sum())), 2),
        'clDice': cldice,
        'TD': round(100. * hit.sum() / max(1, hit.size), 2),
        'BD': round(100. * detected / max(1, n_branches), 2),
        'n_branch_ref': n_branches,
        'n_branch_detected': detected,
    }
