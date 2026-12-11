"""Generate a Y-shaped synthetic tube, or supply a binary .npy mask."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from hibranch.reconstruct import run


def synthetic():
    shape = (48, 40, 40)
    points = np.moveaxis(np.indices(shape, dtype=float), 0, -1)
    mask = np.zeros(shape, dtype=bool)
    junction = np.array([24., 20., 20.])
    for end, radius in [([4, 20, 20], 3.4), ([42, 31, 22], 2.6), ([41, 9, 17], 2.4)]:
        direction = np.asarray(end) - junction
        t = np.clip(np.sum((points - junction) * direction, axis=-1) / np.dot(direction, direction), 0, 1)
        mask |= np.linalg.norm(points - junction - t[..., None] * direction, axis=-1) < radius
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mask', type=Path)
    parser.add_argument('--spacing', type=float, nargs=3, default=[1., 1., 1.], metavar=('Z', 'Y', 'X'))
    parser.add_argument('--weights', type=Path, help='Inference-only tensor bundle, as described in README.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    mask = synthetic() if args.mask is None else np.load(args.mask, allow_pickle=False)
    weights = torch.load(args.weights, map_location='cpu', weights_only=True) if args.weights else None
    result = run(mask, args.spacing, weights)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/'result.npz', reference=mask, spacing=args.spacing, **result)
    predicted = result['prediction']
    report = dict(weights='trained' if weights else 'random_initialization', branches=len(result['codes']),
                  code_width=result['codes'].shape[1], grid=list(mask.shape))
    if weights:
        report['mask_dice'] = float(2*np.count_nonzero(predicted & mask.astype(bool))/(predicted.sum()+mask.sum()))
    (args.out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
