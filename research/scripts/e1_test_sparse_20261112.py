#!/usr/bin/env python3
"""Test-only acquisition adapters; numerical models stay in their frozen modules."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def module(name, relative):
    path = ROOT / relative
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--freeze', type=Path, required=True)
    ap.add_argument('--method', choices=['vaessel', 'vesseltok'], required=True)
    ap.add_argument('--tier', default='paper')
    ap.add_argument('--uids-file', type=Path, required=True)
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--chunk', type=int, default=1 << 19)
    a = ap.parse_args()
    os.chdir(ROOT)
    frozen = json.loads(a.freeze.read_text())
    assert frozen['split'] == 'Test'
    assert str(Path(__file__).resolve().relative_to(ROOT)) in frozen['sha256']
    for name, sha in frozen['sha256'].items():
        assert digest(ROOT / name) == sha, f'frozen dependency changed: {name}'
    splits = json.loads((ROOT / 'configs/experiments/splits_v2.json').read_text())['datasets']
    test = {f"{ds}__{u.replace('/', '~')}" for ds, v in splits.items() for u in v['Test']}
    ids = [u.strip() for u in a.uids_file.read_text().splitlines() if u.strip()]
    assert test and ids and len(ids) == len(set(ids)) and set(ids) <= test

    def guard(uids):
        uids = list(uids)
        assert set(uids) <= test, 'non-Test UID in authorized Test-only adapter'
        return uids

    out = a.output_root.resolve()
    # Stable cohort IDs and private caches never overwrite the original Val data.
    if a.method == 'vaessel':
        import numpy as np
        common = module('vs_common', 'experiments/baselines/vaessel/vs_common.py')
        common.assert_not_test = guard
        common.WORK = out / 'work/vaessel'
        common.split_uids = lambda split, datasets=None: guard(ids) if split == 'Test' else (_ for _ in ()).throw(ValueError(split))
        iso = module('e1_vs_iso', 'experiments/baselines/vaessel/vs_iso05.py')
        iso.PTS.mkdir(parents=True, exist_ok=True)
        for uid in ids:
            rec = iso.one(uid)
            if rec is not None:
                append(common.WORK / 'iso05/stats.jsonl', rec)
        ckpt = ROOT / 'outputs/baselines/vaessel_work/train_faithful_c2/last.pt'
        assert str(ckpt.relative_to(ROOT)) in frozen['sha256']
        tag = hashlib.sha256(a.uids_file.read_bytes()).hexdigest()[:16]
        stage = out / 'work/vaessel_batches' / tag
        impl = module('e1_vs_recon', 'experiments/baselines/vaessel/vs_recon.py')
        sys.argv = [str(impl.__file__), '--ckpt', str(ckpt), '--arm-dir', str(stage), '--data', 'iso05',
                    '--split', 'Test', '--uids-file', str(a.uids_file), '--threads', str(a.threads)]
        impl.main()
        arm = out / 'arms/vaessel_faithful_raw'
        (arm / 'masks').mkdir(parents=True, exist_ok=True)
        (arm / 'codes').mkdir(exist_ok=True)
        done = set()
        if (arm / 'bytes.jsonl').exists():
            done = {r['uid'] for r in map(json.loads, (arm / 'bytes.jsonl').read_text().splitlines()) if r.get('ok')}
        for rec in map(json.loads, (stage / 'recon.jsonl').read_text().splitlines()):
            uid = rec['uid']
            if uid in done and (arm / 'masks' / (uid + '.npz')).exists():
                continue
            src = stage / 'raw' / (uid + '.npz')
            with np.load(src) as z:
                shape = tuple(int(x) for x in z['shape'])
                assert len(z['bits']) * 8 >= int(np.prod(shape))
            for folder, source in [('masks', src), ('codes', stage / 'codes' / (uid + '.npz'))]:
                dst = arm / folder / (uid + '.npz')
                if not dst.exists():
                    dst.symlink_to(source)
            rec.update(ok=True, kc=False, inner_kc=False, precision='fp32',
                       side_scalars=3 * rec['n_coords'], freeze=str(a.freeze), split='Test')
            append(arm / 'bytes.jsonl', rec)
        print('E1_SPARSE_BATCH_DONE', len(ids), flush=True)
    else:
        private = out / 'work/vesseltok_data'
        (private / 'lists').mkdir(parents=True, exist_ok=True)
        if not (private / 'runs').exists():
            (private / 'runs').symlink_to(Path(os.environ.get('HIBRANCH_VESSELTOK_RUNS', ROOT / 'outputs/vesseltok/runs')).resolve(), target_is_directory=True)
        prep = module('e1_vt_prep', 'experiments/baselines/vesseltok/vt_prep.py')
        stems = {u: prep.stem_of(u) for u in sorted(test)}
        assert len(set(stems.values())) == len(test)
        stemfile = private / 'lists/stems.json'
        if not stemfile.exists():
            # Exclusive file lock prevents two first workers from observing partial JSON.
            with (private / 'lists/.stems.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not stemfile.exists():
                    tmp = stemfile.with_suffix(f'.{os.getpid()}.tmp')
                    tmp.write_text(json.dumps(stems))
                    tmp.replace(stemfile)
        prep.OUT = private
        prep.load_lists = lambda: ([], [], ids, stems)
        prep.cmd_vtp(SimpleNamespace(num_shards=1, shard_index=0, redo_sparse=False))
        tier = int(a.tier.removeprefix('l')) if a.tier != 'paper' else 4
        assert tier in (1, 2, 4, 8, 16)
        modelrun = 'main_paper' if tier == 4 else f'paper_l{tier}'
        os.environ['VT_DATA'] = str(private)
        sys.argv = ['vt_recon.py', '--arm', modelrun, '--tier', 'paper' if tier == 4 else f'paper_l{tier}',
                    '--paper', '--model-type', f'kl_d256_m512_l{tier}', '--uids-file', str(a.uids_file),
                    '--out-root', str(out / 'arms'), '--chunk', str(a.chunk)]
        impl = module('e1_vt_recon', 'experiments/baselines/vesseltok/vt_recon.py')
        original_append = impl.append
        impl.append = lambda path, rec: append(Path(path), dict(rec, split='Test', freeze=str(a.freeze)))
        impl.main()
        print('E1_SPARSE_BATCH_DONE', len(ids), flush=True)


if __name__ == '__main__':
    main()
