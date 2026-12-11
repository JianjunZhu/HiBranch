"""Fit an illustrative model on a single procedurally generated Y-shaped tube."""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F

from hibranch.geometry import query_patches
from hibranch.reconstruct import prepare
from hibranch.surface import BNeck, Decoder, Gen, blend_sel, latent
from reconstruct import synthetic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=500)
    args = parser.parse_args()
    if args.steps < 1 or args.out.exists():
        parser.error('Use a positive step count and a new output filename.')
    torch.set_num_threads(2)
    torch.manual_seed(7)
    mask = synthetic()
    obs, _, _, _ = prepare(mask, (1., 1., 1.))
    sdf = ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)
    points = np.argwhere(np.abs(sdf) <= 3.)
    target = torch.tensor(sdf[tuple(points.T)], dtype=torch.float32)
    patch = [torch.from_numpy(a) for a in query_patches(points, obs['C'].numpy(), obs['R'].numpy(), workers=1)]
    patch[0] = patch[0].long()
    valid = patch[1].sum(-1) > 0
    pos, neg = [torch.nonzero(v, as_tuple=True)[0] for v in (valid & (target >= 0), valid & (target < 0))]
    arm = 'R12s_B4'
    surface, prior, decoder = BNeck(arm), Gen(0, 7, 8), Decoder(8, 128, 3)
    optimizer = torch.optim.Adam([*surface.parameters(), *prior.parameters(), *decoder.parameters()], lr=0.0005)
    for _ in range(args.steps):
        ids = torch.cat([group[torch.randint(len(group), (128,))] for group in (pos, neg)])
        branch, junction, _ = surface(obs)
        z = latent(prior, obs, branch, junction)
        predicted = blend_sel(z, decoder, *(tensor[ids] for tensor in patch))
        loss = F.smooth_l1_loss(predicted, target[ids])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('xb') as f:
        torch.save({'arm': arm, 'net': surface.state_dict(), 'gen': prior.state_dict(),
                    'dec': decoder.state_dict()}, f)
    print(f'Fitted on one synthetic tube for {args.steps} steps. Only in-sample demonstration is supported.')


if __name__ == '__main__':
    main()
