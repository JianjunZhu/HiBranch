#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test-time latent optimisation for DGCI ("auto-decoding") -- NOT PART OF THE PAPER.

    *** THIS PROCEDURE APPEARS NOWHERE IN THE DGCI PAPER, ITS SUPPLEMENT, OR ITS
    *** RELEASED CODE.  It is our addition, and it is the only way to ask DGCI a
    *** held-out question at all.
    ***
    *** The released model cannot decode anything it was not trained on:
    *** dcinet.py:114-116 `get_latent_code` is a bare nn.Embedding lookup over the
    *** num_instances training subjects, and there is no encoder, no test-time
    *** optimisation loop, and no inference script that takes an unseen case.  Every
    *** number the released code can produce is therefore a training-set
    *** reconstruction number.  To get a generalisation reading we do the standard
    *** DeepSDF/DIF-Net auto-decoder thing: FREEZE every trained weight, allocate ONE
    *** fresh 128-d latent, and optimise ONLY that latent against the SAME loss the
    *** model was trained with.  DIF-Net (DGCI's direct parent) does exactly this at
    *** test time; DGCI simply did not ship it.  Any number this script produces is
    *** ours, not the authors', and must be reported as such.

HOW THE RELEASED PATH IS PRESERVED (so the comparison is fair):
  * the objective is `loss.DCI_implicit_loss` called through `DCI.forward()` -- the
    released forward, released loss, released hard-coded weights.  Nothing re-derived.
  * the data pipeline is `dataset.PointCloudMultitrain` VERBATIM: it accepts a list of
    .mat paths (dataset.py:88-89), so a single held-out case is fed exactly the way a
    training case was, with the released collate_fn, batch_size 16, on_surface_points
    4000, max_points 300000, expand -1.
  * the held-out case's .mat files are built by scripts/prep_atm_dgci.py --split Val,
    which is byte-compatible with how the 5 training cases were built.
  * the fresh latent is initialised with DGCI's own initialiser for the embedding table,
    nn.init.normal_(mean=0, std=0.01) (dcinet.py:26).
  * we swap `model.latent_codes` for a 1-row nn.Embedding holding that fresh latent, so
    forward(), get_latent_code() and inference() all run unmodified.

WEIGHTS ARE VERIFIED FROZEN INSIDE THE RUN, not asserted: every non-latent parameter is
snapshotted before optimisation and re-compared after, and the max |delta| is printed.
It must be exactly 0.0.

GUESSES (the paper and code specify none of this, because the procedure is not theirs):
  H1  optimiser Adam, lr = 1e-4 -- the released training lr (train.py / configs), reused
      rather than tuned.  No schedule, matching the released loop.
  H2  step budget: fixed a priori by --steps and NOT selected by looking at the score.
      The full loss curve and intermediate decodes are dumped so the reader can see
      whether the budget was the binding constraint.
  H3  the latent-prior term `embeddings_constraint` (1e6 * mean(z^2)) is KEPT.  It is
      part of the released objective and is the standard DeepSDF latent prior; dropping
      it would be a different (easier) problem.
  H4  the same procedure is run on a TRAINING case with a FRESH latent as a control arm.
      That is not in the paper either; it separates "the auto-decoding procedure costs
      accuracy" from "the model does not generalise".
  H5  latent INITIALISATION, --init:
        randn  DGCI's own embedding-table initialiser, N(0, 0.01^2)  -> |z| ~ 0.117
        zeros  z = 0, i.e. start at the template/mean-shape code (DeepSDF's usual choice)
        meanz  z = mean of the trained latent codes
      This matters far more here than in DeepSDF: DGCI's 1e6 latent-L2 penalty crushes the
      TRAINED latents to |z| ~ 0.003, so the released initialiser starts a test latent ~40x
      OUTSIDE the entire trained latent distribution.  `randn` is the released default and
      is reported first; the other two are ours.  WHICH ONE IS USED FOR THE HELD-OUT ARM IS
      DECIDED ON TRAINING CASES ONLY (can the procedure re-find a latent the model already
      has?), never on a held-out case.
"""
import argparse, contextlib, json, os, sys, time
import numpy as np
import torch
from torch import nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP = os.path.dirname(_HERE)
_REPO = os.path.dirname(os.path.dirname(_EXP))
for _p in reversed([os.path.join(_EXP, 'patched'),
                    os.path.join(_REPO, 'third_party', 'dgci'),
                    os.path.join(_EXP, 'vendor')]):
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import dataset                       # released, verbatim
import sdf_meshing                   # patched only for the skimage rename
from dcinet import DCI               # patched only for PATCH #2 / #3
from torch.utils.data import DataLoader


def sample_field(model, embedding, N, max_batch=64 ** 3):
    """Byte-for-byte the grid construction of sdf_meshing.create_mesh, field kept.
    (Same helper as scripts/decode_eval.py; duplicated so this file stands alone.)"""
    voxel_origin = [-1, -1, -1]
    voxel_size = 2.0 / (N - 1)
    overall_index = torch.arange(0, N ** 3, 1, out=torch.LongTensor())
    samples = torch.zeros(N ** 3, 4)
    samples[:, 2] = overall_index % N
    samples[:, 1] = (overall_index.long() / N) % N
    samples[:, 0] = ((overall_index.long() / N) / N) % N
    samples[:, 0] = (samples[:, 0] * voxel_size) + voxel_origin[2]
    samples[:, 1] = (samples[:, 1] * voxel_size) + voxel_origin[1]
    samples[:, 2] = (samples[:, 2] * voxel_size) + voxel_origin[0]
    head = 0
    while head < N ** 3:
        sub = samples[head:min(head + max_batch, N ** 3), 0:3].cuda()[None, ...]
        samples[head:min(head + max_batch, N ** 3), 3] = \
            model.inference(sub, embedding).squeeze().detach().cpu()
        head += max_batch
    return samples[:, 3].reshape(N, N, N).numpy(), voxel_size


def decode_to_ply(model, z, N, level, path):
    emb = z.detach()
    field, vs = sample_field(model, emb, N)
    info = {'field_min': float(field.min()), 'field_max': float(field.max()),
            'frac_below_level': float((field < level).mean())}
    if not (field.min() < level < field.max()):
        info['n_verts'] = 0
        return info
    v, f = sdf_meshing.convert_sdf_samples_to_ply(
        torch.from_numpy(field), [-1, -1, -1], vs, path, None, None, level)
    info.update(n_verts=int(len(v)), n_faces=int(len(f)),
                bbox_lo=np.round(v.min(0), 4).tolist(), bbox_hi=np.round(v.max(0), 4).tolist())
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--case', required=True)
    ap.add_argument('--data', required=True, help='root holding surface_pts_n_normal/ + free_space_pts/')
    ap.add_argument('--out', required=True)
    ap.add_argument('--num_instances', type=int, required=True,
                    help='instance count of the TRAINED embedding table (for load_state_dict)')
    ap.add_argument('--steps', type=int, default=10000)           # GUESS H2
    ap.add_argument('--lr', type=float, default=1e-4)             # GUESS H1
    ap.add_argument('--batch_size', type=int, default=16)         # released; H6 uses 32 (see below)
    ap.add_argument('--num_workers', type=int, default=0)         # released = 0; volume H6 uses 4
    ap.add_argument('--on_surface_points', type=int, default=4000)
    ap.add_argument('--max_points', type=int, default=300000)
    ap.add_argument('--latent_dim', type=int, default=128)
    ap.add_argument('--hidden_num', type=int, default=128)
    ap.add_argument('--hyper_hidden_layers', type=int, default=3)
    ap.add_argument('--N', type=int, default=512)
    ap.add_argument('--level', type=float, default=0.0)
    ap.add_argument('--eval_at', type=int, nargs='*', default=[],
                    help='also dump a decode at these step counts (diagnostic only)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--init', default='randn', choices=['randn', 'zeros', 'meanz'])  # GUESS H5
    ap.add_argument('--amp', default='none', choices=['none', 'tf32', 'bf16'],
                    help='none=fp32 (protocol default); tf32=allow TF32 GEMM; bf16=autocast+GradScaler (H9 A/B)')
    ap.add_argument('--no-final-decode', action='store_true',
                    help='skip final recon ply (pure inspection artifact; to_masks re-decodes from z). §82.42.24.9')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    # ---- precision knobs (H9 A/B: none=tf32 off / fp32) ---------------------------------
    if a.amp == 'tf32':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif a.amp == 'bf16':
        pass  # autocast context + GradScaler wired into the loop below
    print('amp = %s' % a.amp, flush=True)

    # ---- load the trained model, then FREEZE everything --------------------------------
    model = DCI(num_instances=a.num_instances, latent_dim=a.latent_dim,
                hidden_num=a.hidden_num, hyper_hidden_layers=a.hyper_hidden_layers,
                model_type='sine')
    sd = torch.load(a.ckpt, map_location='cpu', weights_only=True)
    sd = {k: v for k, v in sd.items() if k.find('detach') == -1}
    model.load_state_dict(sd, strict=True)
    trained_Z = model.latent_codes.weight.detach().clone()
    print('loaded %s' % a.ckpt)
    print('trained latent norms %s   template norm %.6f'
          % (np.round(trained_Z.norm(dim=1).numpy(), 5).tolist(),
             float(model.template_code.detach().norm())))

    # swap in a single fresh latent (GUESS H5 for the initialiser)
    fresh = nn.Embedding(1, a.latent_dim)
    if a.init == 'randn':
        nn.init.normal_(fresh.weight, mean=0, std=0.01)           # dcinet.py:26, verbatim
    elif a.init == 'zeros':
        nn.init.zeros_(fresh.weight)
    elif a.init == 'meanz':
        with torch.no_grad():
            fresh.weight.copy_(trained_Z.mean(0, keepdim=True))
    print('latent init = %s   |z_init| = %.6f' % (a.init, float(fresh.weight.detach().norm())))
    model.latent_codes = fresh
    model.cuda()

    for name, p in model.named_parameters():
        p.requires_grad_(name == 'latent_codes.weight')
    frozen = {n: p.detach().clone() for n, p in model.named_parameters()
              if n != 'latent_codes.weight'}
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_froz = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print('trainable params %d (the latent only)   frozen params %d' % (n_train, n_froz))
    assert n_train == a.latent_dim, n_train

    optim = torch.optim.Adam(lr=a.lr, params=[model.latent_codes.weight])   # GUESS H1

    # ---- released data pipeline, single instance ---------------------------------------
    mat = os.path.join(a.data, 'surface_pts_n_normal', a.case + '.mat')
    ds = dataset.PointCloudMultitrain(root_dir=[mat], on_surface_points=a.on_surface_points,
                                      max_num_instances=1, expand=-1, max_points=a.max_points)
    dl = DataLoader(ds, shuffle=True, collate_fn=ds.collate_fn, batch_size=a.batch_size,
                    num_workers=a.num_workers, drop_last=True,
                    worker_init_fn=(lambda wid: np.random.seed(a.seed * 1000 + wid)) if a.num_workers else None)
    print('dataset: %d draws/epoch -> %d steps/epoch' % (len(ds), len(dl)))

    # ---- optimise the latent only ------------------------------------------------------
    amp_ctx = (torch.autocast('cuda', dtype=torch.bfloat16) if a.amp == 'bf16'
               else contextlib.nullcontext())
    scaler = torch.cuda.amp.GradScaler(enabled=(a.amp == 'bf16'))
    hist, step, t0 = [], 0, time.time()
    evals = sorted(set([s for s in a.eval_at if 0 < s < a.steps]))
    while step < a.steps:
        for model_input, gt in dl:
            if step >= a.steps:
                break
            model_input = {k: v.cuda() for k, v in model_input.items()}
            gt = {k: v.cuda() for k, v in gt.items()}
            with amp_ctx:
                losses = model(model_input, gt)
            total = sum(v.mean() for v in losses.values())
            assert torch.isfinite(total), 'NON-FINITE at step %d: %s' % (step, losses)
            optim.zero_grad()
            if a.amp == 'bf16':
                scaler.scale(total).backward()
                scaler.step(optim)
                scaler.update()
            else:
                total.backward()
                optim.step()
            if step % 100 == 0:
                rec = {'step': step, 'total': float(total),
                       'z_norm': float(model.latent_codes.weight.detach().norm())}
                rec.update({k: float(v.mean()) for k, v in losses.items()})
                hist.append(rec)
            if step % 1000 == 0:
                print('step %6d  total %10.4f  |z| %.6f  ' % (step, float(total),
                      float(model.latent_codes.weight.detach().norm()))
                      + ' '.join('%s %.3f' % (k, float(v.mean())) for k, v in losses.items()),
                      flush=True)
            step += 1
            if step in evals:
                model.eval()
                inf = decode_to_ply(model, model.latent_codes.weight, a.N, a.level,
                                    os.path.join(a.out, '%s_step%06d_recon.ply' % (a.case, step)))
                print('  [decode @ %d] %s' % (step, json.dumps(inf)), flush=True)
                model.train()

    dt = time.time() - t0
    print('optimised %d steps in %.1fs (%.2f it/s)' % (a.steps, dt, a.steps / dt))

    # ---- verify the frozen weights really did not move ---------------------------------
    worst, worst_name = 0.0, ''
    for n, p in model.named_parameters():
        if n == 'latent_codes.weight':
            continue
        d = float((p.detach().cpu() - frozen[n].cpu()).abs().max())
        if d > worst:
            worst, worst_name = d, n
    print('FROZEN-WEIGHT CHECK: max |delta| over %d frozen tensors = %.3e  (worst: %s)'
          % (len(frozen), worst, worst_name))
    assert worst == 0.0, 'weights moved -- the model was not frozen'

    z = model.latent_codes.weight.detach()
    d_trained = torch.cdist(z.cpu(), trained_Z).squeeze(0)
    print('fresh latent: |z| = %.6f   trained |z| = %s' %
          (float(z.norm()), np.round(trained_Z.norm(dim=1).numpy(), 5).tolist()))
    print('L2 distance from fresh latent to each trained latent: %s'
          % np.round(d_trained.numpy(), 6).tolist())

    # ---- final decode ------------------------------------------------------------------
    # §82.42.24.9 (2026-10-06, user approved): final ply is a pure check product (to_masks is read-only z, re-decode itself),
    # --no-final-decode skip grid sampling and marching cubes; saves ~2–5 min per case. the final_decode field in json is omitted accordingly.
    if a.no_final_decode:
        print('final decode: SKIPPED (--no-final-decode, §82.42.24.9)')
        rec = {'case': a.case, 'ckpt': a.ckpt, 'steps': a.steps, 'lr': a.lr,
               'seed': a.seed, 'init': a.init, 'N': a.N, 'level': a.level,
               'z': z.cpu().numpy().tolist(), 'z_norm': float(z.norm()),
               'dist_to_trained_latents': d_trained.numpy().tolist(),
               'frozen_max_delta': worst, 'final_decode_skipped': True,
               'wall_clock_s': dt, 'history': hist}
    else:
        model.eval()
        ply = os.path.join(a.out, '%s_recon.ply' % a.case)
        info = decode_to_ply(model, z, a.N, a.level, ply)
        print('final decode: %s' % json.dumps(info))
        rec = {'case': a.case, 'ckpt': a.ckpt, 'steps': a.steps, 'lr': a.lr,
               'seed': a.seed, 'init': a.init, 'N': a.N, 'level': a.level,
               'z': z.cpu().numpy().tolist(), 'z_norm': float(z.norm()),
               'dist_to_trained_latents': d_trained.numpy().tolist(),
               'frozen_max_delta': worst, 'final_decode': info,
               'wall_clock_s': dt, 'history': hist}
    json.dump(rec, open(os.path.join(a.out, '%s_latent.json' % a.case), 'w'), indent=1)
    print('wrote', os.path.join(a.out, '%s_latent.json' % a.case))


if __name__ == '__main__':
    main()
