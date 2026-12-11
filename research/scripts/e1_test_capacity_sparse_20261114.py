#!/usr/bin/env python3
"""Acquire the seven frozen sparse-capacity Test configurations."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import e1_test_sparse_20261112 as base

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs/e1_test_resume_20261112'
VAESSEL = {
    'vaessel_r16c1_s49075_raw': ('outputs/baselines/vaessel_work/train_r16c1/step_49075_final.pt', 1, 49075),
    'vaessel_r16c2_s56000_raw': ('outputs/baselines/vaessel_work/train_r16c2/step_56000.pt', 2, 56000),
    'vaessel_r16c4_s56000_raw': ('outputs/baselines/vaessel_work/train_r16c4/step_56000.pt', 4, 56000),
}
VESSELTOK = {f'vesseltok_paper_l{width}_pseudor': width for width in [1, 2, 8, 16]}


def records(path):
    if not path.exists():
        return []
    with path.open() as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        rows = []
        for line in stream:
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
            except ValueError:
                continue
    return rows


def recover_stage(path):
    """Keep interrupted original rows before repairing the private retry log."""
    if not path.exists():
        return
    raw = path.read_bytes()
    rows = []
    damaged = False
    for line in raw.splitlines():
        try:
            row = json.loads(line)
            assert isinstance(row, dict)
            rows.append(row)
        except (ValueError, AssertionError):
            damaged = True
    if not damaged and (not raw or raw.endswith(b'\n')):
        return
    history = path.parent / 'recovery_history'
    history.mkdir(exist_ok=True)
    with (history / f'recon_{time.time_ns()}.jsonl').open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary = path.with_name(f'.recon.{os.getpid()}.tmp')
    temporary.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=list(VAESSEL) + list(VESSELTOK), required=True)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--uids-file', type=Path)
    parser.add_argument('--output-root', type=Path, default=OUTPUT)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--chunk', type=int, default=1 << 19)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    if args.describe:
        description = dict(arm=args.arm, split='Test', no_inner_kc=True, output=str(OUTPUT))
        if args.arm in VAESSEL:
            checkpoint, channels, steps = VAESSEL[args.arm]
            description.update(checkpoint=checkpoint, channels=channels, checkpoint_step=steps,
                               rs=16, data='iso05', environment='pcgc')
        else:
            width = VESSELTOK[args.arm]
            description.update(model_type=f'kl_d256_m512_l{width}', model_run=f'paper_l{width}',
                               latent='sample', environment='vesseltok')
        print(json.dumps(description))
        return
    assert args.freeze and args.uids_file
    assert args.output_root.resolve() == OUTPUT
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in {str(gpu) for gpu in range(8)}
    os.chdir(ROOT)
    frozen = json.loads(args.freeze.read_text())
    assert frozen['split'] == 'Test' and frozen['arm'] == args.arm
    for name, digest in frozen['sha256'].items():
        assert base.digest(ROOT / name) == digest, f'frozen dependency changed: {name}'
    assert str(Path(__file__).resolve().relative_to(ROOT)) in frozen['sha256']
    splits = json.loads((ROOT / 'configs/experiments/splits_v2.json').read_text())['datasets']
    cohort = {f"{dataset}__{uid.replace('/', '~')}" for dataset, values in splits.items() for uid in values['Test']}
    ids = [line.strip() for line in args.uids_file.read_text().splitlines() if line.strip()]
    assert cohort and ids and len(ids) == len(set(ids)) and set(ids) <= cohort
    if args.arm in VESSELTOK:
        sys.argv = [str(base.__file__), '--freeze', str(args.freeze), '--method', 'vesseltok',
                    '--tier', f'l{VESSELTOK[args.arm]}', '--uids-file', str(args.uids_file),
                    '--output-root', str(OUTPUT), '--threads', str(args.threads), '--chunk', str(args.chunk)]
        base.main()
        return

    import numpy as np
    checkpoint, channels, steps = VAESSEL[args.arm]
    assert checkpoint in frozen['sha256']

    def guard(requested):
        requested = list(requested)
        assert set(requested) <= cohort
        return requested

    common = base.module('vs_common', 'experiments/baselines/vaessel/vs_common.py')
    common.assert_not_test = guard
    common.WORK = OUTPUT / 'work/vaessel'
    common.split_uids = lambda split, datasets=None: guard(ids) if split == 'Test' else []
    iso = base.module('capacity_vs_iso', 'experiments/baselines/vaessel/vs_iso05.py')
    iso.PTS.mkdir(parents=True, exist_ok=True)
    lock_directory = common.WORK / 'iso05/locks'
    lock_directory.mkdir(exist_ok=True)
    for uid in ids:
        with (lock_directory / uid).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            record = iso.one(uid)
            if record is not None:
                base.append(common.WORK / 'iso05/stats.jsonl', record)
    tag = hashlib.sha256(args.uids_file.read_bytes()).hexdigest()[:16]
    stage = OUTPUT / 'work/vaessel_capacity_batches' / args.arm / tag
    stage.mkdir(parents=True, exist_ok=True)
    with (stage / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recover_stage(stage / 'recon.jsonl')
        implementation = base.module('capacity_vs_recon', 'experiments/baselines/vaessel/vs_recon.py')
        sys.argv = [str(implementation.__file__), '--ckpt', str(ROOT / checkpoint), '--arm-dir', str(stage),
                    '--data', 'iso05', '--split', 'Test', '--uids-file', str(args.uids_file),
                    '--threads', str(args.threads)]
        implementation.main()
        arm = OUTPUT / 'arms' / args.arm
        for folder in ['masks', 'codes']:
            (arm / folder).mkdir(parents=True, exist_ok=True)
        done = {row['uid'] for row in records(arm / 'bytes.jsonl') if row.get('ok')}
        staged = records(stage / 'recon.jsonl')
        assert set(ids) <= {row['uid'] for row in staged}
        for row in staged:
            uid = row['uid']
            assert uid in ids and row['c'] == channels and row['rs'] == 16 and row['ckpt_step'] == steps
            if uid in done and (arm / 'masks' / (uid + '.npz')).is_file():
                continue
            source = stage / 'raw' / (uid + '.npz')
            with np.load(source) as mask:
                assert len(mask['shape']) == 3 and mask['bits'].size * 8 >= int(np.prod(mask['shape']))
            for folder, source in [('masks', source), ('codes', stage / 'codes' / (uid + '.npz'))]:
                destination = arm / folder / (uid + '.npz')
                if not destination.exists():
                    destination.symlink_to(source)
            row.update(ok=True, kc=False, inner_kc=False, precision='fp32', split='Test',
                       side_scalars=3 * row['n_coords'], freeze=str(args.freeze),
                       freeze_sha256=base.digest(args.freeze), capacity_adapter='20261114')
            base.append(arm / 'bytes.jsonl', row)
        print('E1_SPARSE_CAPACITY_DONE', args.arm, len(ids), flush=True)


if __name__ == '__main__':
    main()
