#!/usr/bin/env python3
"""Decode each TRAINING instance of a trained DGCI back to geometry and score it.

This is the actual research question: the released code can only decode training instances
(dcinet.py:114-116 get_latent_code is an nn.Embedding lookup), so if the paper's headline
Dice is a training-set reconstruction number, THIS is the number that should reproduce it.

Method, deliberately kept on the released path:
  * the SDF grid is sampled with the exact index arithmetic of sdf_meshing.create_mesh
    (copied below so the field can be reused instead of thrown away), N and level from CLI,
    defaults N=512 / level=0.0 = the defaults of the released generate.py.
  * the mesh comes from sdf_meshing.convert_sdf_samples_to_ply, i.e. the released function
    (patched only for the scikit-image rename).
  * the voxel prediction is `sdf < level` resampled onto the ORIGINAL label grid of that
    case by an axis-aligned affine map, then scored with the verbatim ATM'22 metric port in
    experiments/spectral/scripts/atm_metrics.py.  Occupancy = interior of the level set is
    the definition the SDF itself asserts; no morphological post-processing is applied.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP = os.path.dirname(_HERE)
_REPO = os.path.dirname(os.path.dirname(_EXP))
for _p in reversed([os.path.join(_EXP, 'patched'),
                    os.path.join(_REPO, 'third_party', 'dgci'),
                    os.path.join(_EXP, 'vendor'),
                    os.path.join(_REPO, 'experiments', 'spectral', 'scripts')]):
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

ATM = './Projects/Multi_Siren_Airway/data/ATM'
NORM = 0.95


def sample_field(model, embedding, N, max_batch=64 ** 3):
    """Byte-for-byte the grid construction of sdf_meshing.create_mesh, field kept."""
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
    t0 = time.time()
    while head < N ** 3:
        sub = samples[head:min(head + max_batch, N ** 3), 0:3].cuda()[None, ...]
        samples[head:min(head + max_batch, N ** 3), 3] = \
            model.inference(sub, embedding).squeeze().detach().cpu()
        head += max_batch
    print('  field sampled in %.1fs' % (time.time() - t0), flush=True)
    return samples[:, 3].reshape(N, N, N).numpy(), voxel_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--cases', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--N', type=int, default=512)
    ap.add_argument('--num_instances', type=int, default=-1,
                    help='must match the trained embedding table; default len(cases)')
    ap.add_argument('--level', type=float, default=0.0,
                    help='primary iso-level; the mesh is extracted here (released default 0.0)')
    ap.add_argument('--levels', type=float, nargs='*', default=None,
                    help='extra iso-levels to also score from the SAME cached field. '
                         'Diagnostic only: the headline number is --level.')
    ap.add_argument('--latent_dim', type=int, default=128)
    ap.add_argument('--hidden_num', type=int, default=128)
    ap.add_argument('--hyper_hidden_layers', type=int, default=3)
    a = ap.parse_args()

    import SimpleITK as sitk
    from scipy import ndimage
    from dcinet import DCI
    import sdf_meshing
    import trimesh
    import atm_metrics

    os.makedirs(a.out, exist_ok=True)
    n_inst = a.num_instances if a.num_instances > 0 else len(a.cases)
    model = DCI(num_instances=n_inst, latent_dim=a.latent_dim,
                hidden_num=a.hidden_num, hyper_hidden_layers=a.hyper_hidden_layers,
                model_type='sine')
    sd = torch.load(a.ckpt, map_location='cpu', weights_only=True)
    sd = {k: v for k, v in sd.items() if k.find('detach') == -1}
    missing, unexpected = model.load_state_dict(sd, strict=True), None
    model.cuda().eval()
    print('loaded', a.ckpt)
    Z = model.latent_codes.weight.detach().cpu().numpy()
    print('latent codes: norm per instance', np.round(np.linalg.norm(Z, axis=1), 5).tolist())
    print('latent codes: pairwise L2 distance matrix')
    print(np.round(np.linalg.norm(Z[:, None] - Z[None], axis=-1), 5))
    print('template_code norm %.6f' % float(model.template_code.detach().norm()))

    rows = []
    for idx, case in enumerate(a.cases):
        print('\n===== instance %d = %s =====' % (idx, case), flush=True)
        emb = model.get_latent_code(torch.tensor([idx]).cuda())
        field, vs = sample_field(model, emb, a.N)
        print('  sdf field: min %.5f max %.5f mean %.5f  frac<level %.6f'
              % (field.min(), field.max(), field.mean(), float((field < a.level).mean())))
        r = {'case': case, 'idx': idx, 'field_min': float(field.min()),
             'field_max': float(field.max()),
             'frac_below_level': float((field < a.level).mean())}

        # ---------- mesh (released meshing function) ----------
        if not (field.min() < a.level < field.max()):
            print('  NO ZERO CROSSING -> decodes to nothing')
            r.update(n_verts=0, n_faces=0)
        else:
            v, f = sdf_meshing.convert_sdf_samples_to_ply(
                torch.from_numpy(field), [-1, -1, -1], vs,
                os.path.join(a.out, '%s_recon.ply' % case), None, None, a.level)
            m = trimesh.Trimesh(vertices=v, faces=f, process=False)
            comps = trimesh.graph.connected_components(m.face_adjacency, min_len=1,
                                                       nodes=np.arange(len(f)))
            sizes = sorted((len(c) for c in comps), reverse=True)
            gt = trimesh.load(f'{ATM}/meshTr/{case}.obj', process=False)
            tj = json.load(open(f'{ATM}/transformsTr/{case}.json'))
            gtv = (np.asarray(gt.vertices) - np.asarray(tj['center_mm'])) / tj['scale'] * NORM
            print('  recon mesh: %d verts, %d faces, %d surface components '
                  '(largest %d faces = %.4f)'
                  % (len(v), len(f), len(sizes), sizes[0], sizes[0] / len(f)))
            print('  recon bbox lo %s hi %s' % (np.round(v.min(0), 4).tolist(),
                                                np.round(v.max(0), 4).tolist()))
            print('  gt    bbox lo %s hi %s' % (np.round(gtv.min(0), 4).tolist(),
                                                np.round(gtv.max(0), 4).tolist()))
            print('  gt mesh: %d verts, %d faces' % (len(gt.vertices), len(gt.faces)))
            r.update(n_verts=int(len(v)), n_faces=int(len(f)),
                     n_surface_components=int(len(sizes)),
                     largest_component_face_frac=float(sizes[0] / len(f)),
                     recon_bbox=[np.round(v.min(0), 4).tolist(), np.round(v.max(0), 4).tolist()],
                     gt_bbox=[np.round(gtv.min(0), 4).tolist(), np.round(gtv.max(0), 4).tolist()],
                     gt_verts=int(len(gt.vertices)), gt_faces=int(len(gt.faces)))

        # ---------- voxel prediction on the original label grid ----------
        im = sitk.ReadImage(f'{ATM}/lablesTr/{case}_0000.nii.gz')
        lab = (sitk.GetArrayFromImage(im) > 0)                 # [z,y,x]
        org = np.asarray(im.GetOrigin()); spc = np.asarray(im.GetSpacing())
        tj = json.load(open(f'{ATM}/transformsTr/{case}.json'))
        c = np.asarray(tj['center_mm']); s = float(tj['scale'])
        # grid_index_axis = (( (o + sp*i) - c )/s*NORM + 1)/vs
        A = spc * NORM / s / vs                                # per-axis scale (x,y,z)
        B = (((org - c) / s * NORM) + 1.0) / vs                # per-axis offset
        M = np.zeros((3, 3)); M[0, 2] = A[0]; M[1, 1] = A[1]; M[2, 0] = A[2]
        big = float(field.max()) + 1.0                         # outside the unit cube = background
        pred_sdf = ndimage.affine_transform(field.astype(np.float32), M,
                                            offset=np.array([B[0], B[1], B[2]]),
                                            output_shape=lab.shape, order=1,
                                            mode='constant', cval=big)
        # reference() runs skeletonize_3d on a 178M-voxel grid; cache it so repeat
        # evaluations of different checkpoints do not redo several minutes of work.
        _cd = os.path.join(_EXP, 'data', 'refcache'); os.makedirs(_cd, exist_ok=True)
        _cf = os.path.join(_cd, case + '.npz')
        if os.path.exists(_cf):
            _z = np.load(_cf)
            ref = {k: _z[k] for k in _z.files}
            ref['n_branch'] = int(ref['n_branch'])
        else:
            _t = time.time()
            ref = atm_metrics.reference(lab.astype(np.uint8))
            print('  reference() built in %.1fs' % (time.time() - _t), flush=True)
            np.savez_compressed(_cf, **ref)
        lv_list = [a.level] + [l for l in (a.levels or []) if l != a.level]
        r['levels'] = {}
        for li, lv in enumerate(lv_list):
            pred = (pred_sdf < lv).astype(np.uint8)
            mm = atm_metrics.atm_metrics(pred, ref)
            print('  level %+.4f -> DSC %.2f  TD %.2f  BD %.2f  precision %.2f  '
                  '(pred_vox %d, gt_vox %d, largest_cc_frac %.4f, %d/%d branches)'
                  % (lv, mm['DSC'], mm['TD'], mm['BD'], mm['precision'], mm['pred_vox'],
                     int(lab.sum()), mm['large_cc_frac'], mm['n_detected'], mm['n_branch']),
                  flush=True)
            mmc = {k: (float(v_) if isinstance(v_, float) else int(v_)) for k, v_ in mm.items()}
            r['levels']['%+.4f' % lv] = mmc
            if li == 0:
                r.update(mmc)
        del pred_sdf
        r['gt_vox'] = int(lab.sum())
        rows.append(r)

    json.dump(rows, open(os.path.join(a.out, 'decode_eval.json'), 'w'), indent=1)
    print('\n===== SUMMARY (%s, N=%d, level=%.3f) =====' % (a.ckpt, a.N, a.level))
    hdr = ('case', 'DSC', 'TD', 'BD', 'precision', 'pred_vox', 'gt_vox', 'n_verts', 'n_faces')
    print('%-9s %7s %7s %7s %9s %10s %10s %9s %9s' % hdr)
    for r in rows:
        print('%-9s %7.2f %7.2f %7.2f %9.2f %10d %10d %9d %9d'
              % (r['case'], r['DSC'], r['TD'], r['BD'], r['precision'],
                 r['pred_vox'], r['gt_vox'], r.get('n_verts', 0), r.get('n_faces', 0)))
    print('%-9s %7.2f %7.2f %7.2f %9.2f' % ('MEAN',
          np.mean([r['DSC'] for r in rows]), np.mean([r['TD'] for r in rows]),
          np.mean([r['BD'] for r in rows]), np.mean([r['precision'] for r in rows])))


if __name__ == '__main__':
    main()
