"""Export an inference-only bundle from trusted HiBranch training checkpoints."""
import argparse
import os
from pathlib import Path
import tempfile

import torch
from hibranch.surface import ARMS, BNeck, Decoder, Gen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trusted-training-dir', required=True, type=Path,
                        help='Local training directory containing final.pt and shape_joint.pt; '
                             'these two original pickle files must come from a trusted source.')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output filename.')
    raw = torch.load(args.trusted_training_dir / 'final.pt', map_location='cpu', weights_only=False)
    readout = torch.load(args.trusted_training_dir / 'shape_joint.pt', map_location='cpu', weights_only=False)
    arm = raw['arm']
    if arm not in ARMS or (readout['K'], readout['latent_dim'], readout['dec_hidden'],
                           readout['dec_layers']) != (3, 8, 128, 3):
        raise ValueError('Unsupported encoder or readout configuration.')
    if raw['step'] != readout['step'] or any(
        not torch.equal(value, raw[key][name])
        for key in ('gen', 'dec') for name, value in readout[key].items()
    ):
        raise ValueError('Training checkpoint and readout weights do not match.')
    bundle = {'arm': arm}
    for key, module, state in [('net', BNeck(arm), raw['net']), ('gen', Gen(0, 7, 8), readout['gen']),
                               ('dec', Decoder(8, 128, 3), readout['dec'])]:
        module.load_state_dict(state, strict=True)
        bundle[key] = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, suffix='.pt') as temp:
        torch.save(bundle, temp)
        temp.flush()
        torch.load(temp.name, map_location='cpu', weights_only=True)
        os.link(temp.name, args.out)
    print(f'{arm} saved to {args.out.name}')


if __name__ == '__main__':
    main()
