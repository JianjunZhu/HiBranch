"""Score a reconstruction NPZ or a pair of aligned binary NumPy masks."""
import argparse
import json

import numpy as np

from hibranch.metrics import score_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--result', help='NPZ containing reference and prediction arrays.')
    group.add_argument('--prediction', help='Binary .npy array; also pass --reference.')
    parser.add_argument('--reference', help='Binary reference .npy array.')
    parser.add_argument('--reference-skeleton', help='Optional frozen binary Lee skeleton (.npy).')
    parser.add_argument('--branch-ids', help='Optional aligned C-order skeleton ID vector (.npy).')
    args = parser.parse_args()
    if bool(args.prediction) != bool(args.reference):
        parser.error('Use --prediction and --reference together.')
    if args.result:
        with np.load(args.result, allow_pickle=False) as data:
            prediction, reference = data['prediction'], data['reference']
    else:
        prediction = np.load(args.prediction, allow_pickle=False)
        reference = np.load(args.reference, allow_pickle=False)
    skeleton = np.load(args.reference_skeleton, allow_pickle=False) if args.reference_skeleton else None
    ids = np.load(args.branch_ids, allow_pickle=False) if args.branch_ids else None
    print(json.dumps(score_pair(prediction, reference, reference_skeleton=skeleton, branch_ids=ids)))


if __name__ == '__main__':
    main()
