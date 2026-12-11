"""CPU surface-code inference on a binary mask in array-axis order."""
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
import torch

from . import geometry as geo
from . import observations as obs
from .surface import BNeck, Decoder, Gen, blend_sel, latent


def prepare(mask, spacing):
    mask = np.asarray(mask)
    spacing = np.asarray(spacing, dtype=np.float64)
    if mask.ndim != 3 or spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Supply a 3D binary mask and three positive, finite voxel spacings.")
    if not np.all((mask == 0) | (mask == 1)) or not mask.any() or mask.all():
        raise ValueError("The mask must contain foreground and background and use only 0 and 1.")
    mask = ndimage.binary_fill_holes(geo.keep_components(mask.astype(bool)))
    inside = ndimage.distance_transform_edt(mask, sampling=spacing)
    sdf = ndimage.distance_transform_edt(~mask, sampling=spacing) - inside
    skeleton = skeletonize(mask, method="lee").astype(bool)
    graph = geo.build_anchor_graph(skeleton, inside, spacing, 1.0, 2.0)
    if len(graph['E_all']) == 0:
        raise ValueError("The mask has no connected centerline segment.")
    state, _ = geo.encode_anchor_graph(graph['C'].astype(float), graph['R'].astype(float) / 2,
                                      graph['E_all'], deg=3, rdeg=1, basis='bern', oversample=2)
    # The demo uses unit normalization. The attached cubic control points are
    # recovered in physical units; training statistics are needed for generative tokens.
    scale = geo.s_b_of(state).astype(np.float32)
    stats = {'demo': {role: {'mu': np.zeros(12), 'sd': np.ones(12)} for role in ('root', 'child')}}
    offsets, _, _ = geo.encode(state['curve'], state['parent_idx'], scale, 'demo', 'r12ns', stats)
    state['curve'] = geo.decode(offsets, state['parent_idx'], scale, 'demo', 'r12ns', stats)
    state['rprof'] = geo.const_rprof(scale, 1, 'bern')
    centers, radii, owners, t = geo.decode_graph_meta(state, K=3.0)
    junctions = owners < 0
    jid = np.full(len(owners), -1, dtype=int)
    jid[junctions] = np.arange(junctions.sum())
    basis, degree = obs.cap_basis(t, owners, state['n_branch'], 3)
    raw = dict(F=geo.anchor_features_canon(centers, radii), owner=owners, jid=jid, B=basis,
               deg_b=degree, vox=spacing.mean(), n_branch=state['n_branch'], n_junc=junctions.sum())
    features = obs.enc_inputs(raw, centers, radii, sdf, spacing, t, 3.0)
    return obs.to_dev(features, 3.0, 'cpu'), state, offsets, scale


def run(mask, spacing, weights=None):
    x, state, offsets, scale = prepare(mask, spacing)
    arm = 'R12s_B4' if weights is None else weights['arm']
    surface = BNeck(arm).eval()
    prior = Gen(0, 7, 8).eval()
    decoder = Decoder(8, 128, 3).eval()
    if weights is not None:
        for module, key in ((surface, 'net'), (prior, 'gen'), (decoder, 'dec')):
            module.load_state_dict(weights[key], strict=True)
    with torch.inference_mode():
        branch, junction, codes = surface(x)
        z = latent(prior, x, branch, junction)
        result = np.zeros(mask.size, dtype=bool)
        for start in range(0, result.size, 8192):
            indices = np.arange(start, min(start + 8192, result.size))
            points = np.column_stack(np.unravel_index(indices, mask.shape)) * spacing
            patches = geo.query_patches(points, x['C'].numpy(), x['R'].numpy(), workers=1)
            idx, weight, off, radius = (torch.from_numpy(arr) for arr in patches)
            dist = blend_sel(z, decoder, idx.long(), weight, off, radius)
            result[indices] = ((dist < 0) & (weight.sum(-1) > 0)).numpy()
    return dict(prediction=result.reshape(mask.shape), codes=codes.numpy(), geometry_offsets=offsets,
                branch_scale=scale, parent=state['parent_idx'], root_frame=state['root_frame'],
                root_position=state['root_pos'])
