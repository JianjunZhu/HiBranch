#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score DGCI reconstruction meshes with the CALIBRATED scoring path (evaluate.py).

This is the join between the two halves of the task.  The training run scored its decodes
with its own quick trilinear resampling of the SDF field (scripts/decode_eval.py); this
script instead pushes the SAME reconstruction meshes through experiments/dgci/evaluate.py,
which was calibrated by pushing ATM's own ground-truth meshes back through it.  That gives
two things decode_eval.py cannot:

  * arm "solid"   -- exact parity voxelisation of the mesh (correct occupancy).
  * arm "authors" -- DGCI's own released rasterisation convention (subdivide_loop(2) ->
                     round -> splat vertices only -> binary_fill_holes), which on ATM GT
                     meshes is worth +10.75 TD / +17.18 BD over "solid" on the original
                     label grid.  The paper's TD/BD are only in the right neighbourhood
                     under this arm, so both must be reported.

Both arms share one crop and one reference(label), so their branch sets are identical and
TD/BD are comparable across arms (evaluate.score_many).

The meshes are DGCI's generate.py output form: vertices in the normalised [-1,1] cube
(sdf_meshing.create_mesh uses voxel_origin=[-1,-1,-1], voxel_size=2/(N-1)).  They are
de-normalised with this project's per-case transforms<split>/<case>.json, the same
constants prep_atm_dgci.py used to build the training targets.
"""
import argparse, json, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP = os.path.dirname(_HERE)
sys.path.insert(0, _EXP)
import evaluate as EV                                     # noqa: E402

ATM = './Projects/Multi_Siren_Airway/data/ATM'
LABDIR = {'Tr': 'lablesTr', 'Val': 'labelsVal'}           # the 'lablesTr' typo is the real dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plydir', required=True)
    ap.add_argument('--cases', nargs='+', required=True)
    ap.add_argument('--split', default='Tr', choices=['Tr', 'Val'])
    ap.add_argument('--suffix', default='_recon.ply')
    ap.add_argument('--out', required=True)
    ap.add_argument('--arm', default='both', choices=['both', 'solid', 'authors'])
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    res = {}
    for case in a.cases:
        ply = os.path.join(a.plydir, case + a.suffix)
        if not os.path.exists(ply):
            print(f'!! missing {ply}'); continue
        lab = f'{ATM}/{LABDIR[a.split]}/{case}_0000.nii.gz'
        tf = f'{ATM}/transforms{a.split}/{case}.json'
        print(f'\n===== {case} ({a.tag}) =====', flush=True)
        t0 = time.time()
        r = EV.evaluate(lab, mesh=ply, transform=tf, arm=a.arm, normalized=True)
        for k, v in r.items():
            print(EV._fmt(k, v), flush=True)
        print(f'  ({time.time()-t0:.1f}s)')
        res[case] = {k: {kk: (float(vv) if not isinstance(vv, (int, np.integer)) else int(vv))
                         for kk, vv in v.items()} for k, v in r.items()}

    arms = [x for x in ('solid', 'authors') if any(x in v for v in res.values())]
    M = ['DSC', 'TD', 'BD', 'precision']
    print(f'\n===== SUMMARY  {a.tag}  ({a.plydir}) =====')
    print(f"{'case':<10}" + ''.join(f'{arm:>34s}' for arm in arms))
    print(f"{'':<10}" + ''.join(f"{'DSC     TD     BD      P':>34s}" for _ in arms))
    for c in sorted(res):
        row = f'{c:<10}'
        for arm in arms:
            row += '  ' + ''.join(f'{res[c][arm][m]:7.2f}' for m in M) + '    '
        print(row)
    print('-' * (10 + 34 * len(arms)))
    for lab_, fn in [('mean', np.mean), ('MEDIAN', np.median), ('std', np.std)]:
        row = f'{lab_:<10}'
        for arm in arms:
            row += '  ' + ''.join(f'{fn([res[c][arm][m] for c in res]):7.2f}' for m in M) + '    '
        print(row)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
