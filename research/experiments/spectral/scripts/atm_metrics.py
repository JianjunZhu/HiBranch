"""Compatibility functions for the branch-based metrics of the ATM'22 protocol.

The branch labels are computed by the same vectorized operations as hibranch.metrics.
"""
import numpy as np
from scipy import ndimage

BD_THRESH = 0.8
MIN_BRANCH_VOXELS = 5


def skeleton_parsing(skeleton):
    neighborhood = np.ones((3, 3, 3), dtype=np.uint8)
    skeleton = np.asarray(skeleton, dtype=bool)
    occupancy = ndimage.correlate(skeleton.astype(np.uint8), neighborhood, mode="reflect")
    chains = skeleton & (occupancy <= 3)
    labels, count = ndimage.label(chains, structure=neighborhood)
    keep = np.bincount(labels.ravel(), minlength=count + 1) >= MIN_BRANCH_VOXELS
    keep[0] = False
    chains = keep[labels]
    segments, count = ndimage.label(chains, structure=neighborhood)
    return chains.astype(np.uint8), segments, count


def tree_parsing(chains, label, segments):
    if not np.any(chains):
        return np.zeros_like(label, dtype=np.uint16)
    nearest = ndimage.distance_transform_edt(segments == 0, return_distances=False, return_indices=True)
    return np.where(label, segments[tuple(nearest)], 0).astype(np.uint16)


def largest_cc(mask, fill_holes=False):
    components, count = ndimage.label(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    largest = np.argmax(np.bincount(components.ravel())[1:]) + 1
    selected = components == largest
    if fill_holes:
        selected = ndimage.binary_fill_holes(selected)
    return selected.astype(np.uint8)
