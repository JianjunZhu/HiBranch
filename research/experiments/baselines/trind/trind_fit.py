#!/usr/bin/env python3
"""§82.42.2 B3b: TrIND tree-by-tree fitting (official Stage 1, third_party/trind @ 25651a3, MIT) on adapter bank.

One case independently fits a ResnetFC occupancy field (officially imported from src/models.py unchanged), with no shared network; representation = full fp32 parameters of the network.
Tier 3 (Section 4.2 of the Inventory Report): L1D32 (n_blocks=1, d_hidden=32, 2,273 parameters), L1D64 (8,641), L5D128 (official default, 165,761).

Difference from official stage1.py / src/utils.select_sampling_method_online (only these, all others copied line by line with annotations):
  1. Input: preprocessed mask from bank (common.load_mask), pad with 1 ring of 0 → 0.5 isosurface via marching cubes (skimage, spacing = voxel spacing, mm)
     → Triangular mesh, used only in memory, not saved to disk. Official input is a watertight mesh file (author's meshing script not released).
  2. Inner and outer labels: main protocol --labels mesh = official mesh.contains(ray parity, above that mesh), unchanged.
     Pre-registration allowed modifications "directly query mask" (--labels mask: normalized point → mm → nearest voxel center → mask value, outside cropping box marked as outside)
     Only in small batches as control: 2 cases with official labels match (Dice 83.2 / 91.0 vs. 77.7 / 89.7), and fitting takes only about 10 seconds more when embree is present,
     The two reasons for modification (time-saving, consistent with evaluation protocol) are insufficient to justify not updating the official code, so the main run was not enabled.
  3. Remove volume_points not needed for Stage 1 training (officially calculates trimesh.sample.volume_mesh + contains and returns, but training does not need it).
     Consumes less random numbers; training point distribution remains unchanged.
  4. Do not export a 128³ preview grid every 500 steps (officially for visualization only, does not affect weights).
  5. One process per tree; set seed to 1997 during import; here one process fits multiple trees, so reset seed identically before each fitting
     (random / numpy / torch / cuda all set to 1997), results are identically distributed and initialized as "one process per tree".
     Note: Official Stage 1 cannot be bit-wise reproduced — in the author's environment with trimesh 3.23.5, mesh.sample(n) uses default_rng(None)
     (Entropy of the operating system), not controlled by np.random.seed; mesh.contains uses global random numbers to rejudge and redirect rays for inconsistent points.
     Here retain exactly as is (without providing seed for mesh.sample), running the same case twice will yield different results (see summary under "Re-run Differences").
  Normalized center and scale saved separately (officially not stored; must be present during decoding; recorded as 4 scalar edge information per case, not counted in "scalar count").
  Decoding: refer to center of all voxels in the grid → normalized coordinates → directly query INR, sigmoid > 0.5 (≡ logit > 0);
     Take values only within the official range [-1, 1]³; values outside this range are considered external (official extract_mesh_from_mlp takes values only on linspace(-1, 1, N)³).
     then tree_reconstruct.keep_components(connected_components_retained_by_this_method). do not follow the official 128³ grid (one cell approximately 2.3 mm when full tree is 300 mm).
  The sampling array is transferred to GPU once after each resampling (officially, each step copies the same batch of points from CPU with identical values).
ResnetFC(d_in=3, d_out=1), ReLU, no positional encoding; Adam lr=1e-3; sigmoid output with MSE; 6000 steps full-batch;
First sampling nsample = 10000, then resampling every 500 steps with hardcoded 10000; near-surface (σ = 0.01 / 0.02 / 0.03, normalized units) and
Uniform points 16:1, take half inside and half outside; **output the last snapshot saved officially** (at i = 5500, i.e., 5501 updates; official saves only when i % 500 == 0)
torch.save); the model at step 6000 is evaluated only using Dice for diagnosis.

Output per case per tier (--arm-template specified directory, e.g., outputs/baselines/trind_{tier}):
  masks/<uid>.npz    bits = np.packbits(mask.ravel()), shape (same as mask in bank, C order)
  weights/<uid>.pth official format state_dict (snapshot) + normalization center/scale; decoding reads only this file
  bytes.jsonl: uid, ds, tier, n_scalars (number of network parameters), bytes = 4 × n_scalars, ok and diagnostic fields
  logs/<uid>.json    loss curve (every 10 steps, same as official print frequency), number of inliers and outliers per resampling
ok = fitting completed; after snapshot write-back and re-read, bit-by-bit comparison with memory; decoding the file yields a mask with the same shape as the reference.
Must be run in conda environment trind (python 3.8, torch 1.12.0+cu113).
"""
import argparse, fcntl, importlib.util, json, os, random, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TRIND = ROOT / "third_party/trind"
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, load_mask, uids                                   # noqa: E402
from tree_reconstruct import keep_components                               # noqa: E402

TIERS = {"L1D32": (1, 32), "L1D64": (1, 64), "L5D128": (5, 128), "L1D48": (1, 48),   # L1D48: §82.42.23 Figure 4 byte range alignment new tier
         "L5D54": (5, 54)}   # L5D54: §82.42.55 User-defined, variant modification (parameter 29,971, equivalent to highest tier ①); all other settings identical to each tier
SEED = 1997            # official stage1.py: pl.seed_everything(1997), np.random.seed(1997), torch.cuda.manual_seed_all(1997)
EPOCHS = 6000          # official --epochs default
NSAMPLE = 10000        # official --nsample default; fixed at 10000 during resampling
LR = 1e-3              # official --lr default
EVERY = 500            # Resample and save disk when i % 500 == 0
CHUNK = 1 << 18        # Decode blocks (260,000 points; L5D128 activation consumes approximately 0.13 GB/layer, memory-controlled)
SIDE_SCALARS = 4       # Normalized center 3 + scale 1 (edge information, not counted in scalar count)


def official_models():
    spec = importlib.util.spec_from_file_location("trind_models", TRIND / "src/models.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def seed_like_official(seed=SEED):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)       # = pl.seed_everything(1997)
    torch.cuda.manual_seed_all(seed); torch.cuda.manual_seed(seed)
    os.environ["PL_GLOBAL_SEED"] = str(seed)


# mask → grid, normalize, innerouter labels

def mask_mesh(mk, sp):
    """Add 1 loop 0 → 0.5 isosurface (voxel center at i·sp, unit mm)."""
    import trimesh
    from skimage.measure import marching_cubes
    v, f, _, _ = marching_cubes(np.pad(mk, 1).astype(np.float32), level=0.5, spacing=tuple(float(s) for s in sp),
                                allow_degenerate=False)
    v = v - np.asarray(sp, np.float64)[None]                               # Remove offset of border padding
    return trimesh.Trimesh(v, f, process=False)


def normalise(mesh):
    """mesh.vertices -= bounding_box.centroid; *= 2 / max(bounding_box.extents)."""
    import trimesh
    length = float(max(mesh.bounding_box.extents)); center = np.asarray(mesh.bounding_box.centroid, np.float64)
    scale = 2.0 / length
    return trimesh.Trimesh((np.asarray(mesh.vertices) - center) * scale, mesh.faces, process=False), center, scale


def mask_labels(mk, sp, center, scale):
    """(--labels mask (reference) normalized points → mm → nearest voxel center → mask value; outside the box is external."""
    shape = np.asarray(mk.shape); sp = np.asarray(sp, np.float64)

    def f(p):
        idx = np.rint((np.asarray(p, np.float64) / scale + center) / sp).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        out = np.zeros(len(idx), bool); ii = idx[ok]
        out[ok] = mk[ii[:, 0], ii[:, 1], ii[:, 2]]
        return out
    return f


def trilinear_labels(mk, sp, center, scale):
    """(--labels tri, control) mask trilinear interpolation ≥ 0.5: voxel center matches mask individually, voxels between are 0.5 isosurface
    (The marching cubes grid approximates this face), but without ray casting. Out of bounds are recorded as 0."""
    shape = np.asarray(mk.shape); sp = np.asarray(sp, np.float64)
    m8 = mk.astype(np.uint8)

    def f(p):
        x = (np.asarray(p, np.float64) / scale + center) / sp
        i0 = np.floor(x).astype(np.int64); fr = x - i0
        val = np.zeros(len(x))
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    idx = i0 + np.array([dz, dy, dx])
                    ok = np.all((idx >= 0) & (idx < shape), axis=1)
                    w = (fr[:, 0] if dz else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * (fr[:, 2] if dx else 1 - fr[:, 2])
                    v = np.zeros(len(x)); ii = idx[ok]
                    v[ok] = m8[ii[:, 0], ii[:, 1], ii[:, 2]]
                    val += w * v
        return val >= 0.5
    return f


def sample_online(mesh, label_fn, num_sample_inout=10000):
    """official select_sampling_method_online (is_train=True)copy line by line; mark changes with[]."""
    def _subsample(points, labels, num):
        idx = np.random.randint(0, len(points), num)
        return points[idx], labels[idx]

    def _shuffle(sample_points, inside):
        index = list(range(len(sample_points)))
        np.random.shuffle(index)
        return sample_points[index], inside[index]

    nsurf = 4 * num_sample_inout
    surf = mesh.sample(nsurf)
    surface_points = surf + np.random.normal(scale=0.01, size=surf.shape)
    surface_points1 = surf + np.random.normal(scale=0.03, size=surf.shape)
    surface_points2 = surf + np.random.normal(scale=0.02, size=surf.shape)
    surface_inside = label_fn(surface_points)                              # main_protocol label_fn = mesh.contains("official")
    surface_inside1 = label_fn(surface_points1)
    surface_inside2 = label_fn(surface_points2)
    # [Change 3]Official volume_points = trimesh.sample.volume_mesh(mesh, nsurf) and its contains / _subsample are disabled for training; remove them
    random_points = np.random.rand(*surf.shape) * 2 - 1
    random_inside = label_fn(random_points)                                # As above
    sample_points = np.concatenate((surface_points, surface_points1, surface_points2), axis=0)
    sample_inside = np.concatenate((surface_inside, surface_inside1, surface_inside2), axis=0)
    k = 4                                                                  # official: sampling ratio k = 16 : 1
    sample_points, sample_label = _subsample(sample_points, sample_inside, k * num_sample_inout)
    random_points, random_label = _subsample(random_points, random_inside, num_sample_inout // k)
    sample_points = np.concatenate([sample_points, random_points], 0)
    inside = np.concatenate([sample_label, random_label], 0)
    sample_points, inside = _shuffle(sample_points, inside)
    inside_points = sample_points[inside >= 0.5]
    outside_points = sample_points[inside < 0.5]
    nin = inside_points.shape[0]
    inside_points = inside_points[: num_sample_inout // 2] if nin > num_sample_inout // 2 else inside_points
    outside_points = (outside_points[: num_sample_inout // 2] if nin > num_sample_inout // 2
                      else outside_points[: (num_sample_inout - nin)])
    samples = np.concatenate([inside_points, outside_points], 0).T
    labels = np.concatenate([np.ones((1, inside_points.shape[0])), np.zeros((1, outside_points.shape[0]))], 1)
    st = dict(n_in_pool=int(nin), n_in=int(inside_points.shape[0]), n_out=int(outside_points.shape[0]),
              frac_in_surface=round(float(sample_inside.mean()), 4), frac_in_uniform=round(float(random_inside.mean()), 5))
    return samples.astype(np.float32), labels.astype(np.float32), st


# Fitting (official overfit loop)

def fit(M, mesh_n, label_fn, L, D, dev, epochs=EPOCHS, seed=SEED, foreach=False):
    import torch
    seed_like_official(seed)                                               # [Change 5]
    model = M.ResnetFC(d_in=3, d_out=1, n_blocks=L, d_hidden=D).to(dev)
    # Official author environment: PyTorch 1.12.0, Adam default foreach=None → tensor-by-tensor implementation; --adam-foreach serves only as a reference (mathematically identical, floating-point rounding differences)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, foreach=foreach)
    s, l, st = sample_online(mesh_n, label_fn, num_sample_inout=NSAMPLE)
    pts = torch.from_numpy(s)[None].to(dev).transpose(2, 1); gt = torch.from_numpy(l)[None].to(dev).transpose(1, 2)
    stats, losses, snap, snap_i = [st], [], None, None
    for i in range(epochs):
        optimizer.zero_grad()
        pred = model(pts).sigmoid().squeeze(-1)
        loss = torch.nn.functional.mse_loss(pred, gt.squeeze(-1))
        loss.backward()
        optimizer.step()
        if i % 10 == 0:                                                    # Official prints loss every 10 steps
            losses.append(loss.detach())
        if i % EVERY == 0:
            # [Change 4] Official exports 128³ preview mesh (for visualization only)
            s, l, st = sample_online(mesh_n, label_fn, 10000)              # official hardcode 10000
            pts = torch.from_numpy(s)[None].to(dev).transpose(2, 1); gt = torch.from_numpy(l)[None].to(dev).transpose(1, 2)
            stats.append(st)
            snap = {k: v.detach().clone() for k, v in model.state_dict().items()}   # = official torch.save moment
            snap_i = i
    final = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return snap, snap_i, final, torch.stack(losses).cpu().numpy().tolist(), stats


def decode(M, sd, L, D, shape, sp, center, scale, dev):
    """Voxel center → normalized coordinates → logit > 0, and only within [-1, 1]³; return bool volume (no connected component preservation)."""
    import torch
    model = M.ResnetFC(d_in=3, d_out=1, n_blocks=L, d_hidden=D).to(dev); model.load_state_dict(sd); model.eval()
    D_, H, W = shape; N = int(np.prod(shape))
    spt = torch.tensor(np.asarray(sp, np.float64), device=dev); ct = torch.tensor(center, dtype=torch.float64, device=dev)
    out = torch.empty(N, dtype=torch.bool, device=dev)
    with torch.no_grad():
        for s0 in range(0, N, CHUNK):
            idx = torch.arange(s0, min(s0 + CHUNK, N), device=dev, dtype=torch.int64)
            z = torch.div(idx, H * W, rounding_mode="floor"); r = idx - z * (H * W); y = torch.div(r, W, rounding_mode="floor"); x = r - y * W
            p = ((torch.stack([z, y, x], 1).double() * spt - ct) * scale).float()
            out[s0:s0 + len(idx)] = (model(p)[:, 0] > 0) & (p.abs() <= 1.0).all(1)
    return out.view(*shape).cpu().numpy()


def keep(P):
    return keep_components(P) if P.any() else P


def dice(P, Lm):
    s = int(P.sum()) + int(Lm.sum())
    return 2.0 * int(np.logical_and(P, Lm).sum()) / s if s else 1.0


def append_jsonl(path, rec):
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); fcntl.flock(fh, fcntl.LOCK_UN)


def done_uids(arm):
    f = arm / "bytes.jsonl"
    return {r["uid"] for r in map(json.loads, open(f)) if r.get("ok")} if f.is_file() else set()


def run_tier(M, uid, ds, mk, sp, mesh_n, center, scale, label_fn, tier, arm, a, dev, mesh_info):
    import torch
    L, D = TIERS[tier]; t0 = time.monotonic()
    for sub in ("masks", "weights", "logs"):
        (arm / sub).mkdir(parents=True, exist_ok=True)
    snap, snap_i, final, losses, stats = fit(M, mesh_n, label_fn, L, D, dev, epochs=a.epochs, seed=a.seed, foreach=a.adam_foreach)
    torch.cuda.synchronize(); t1 = time.monotonic()
    wpath = arm / "weights" / f"{uid}.pth"
    torch.save(dict(state_dict={k: v.cpu() for k, v in snap.items()}, center=center.tolist(), scale=float(scale), n_blocks=L,
                    d_hidden=D, shape=list(mk.shape), spacing=[float(x) for x in sp], snapshot_iter=snap_i), wpath)
    z = torch.load(wpath, map_location="cpu")                              # Decode read-only file
    same = all(torch.equal(z["state_dict"][k], snap[k].cpu()) for k in snap)
    P_raw = decode(M, z["state_dict"], z["n_blocks"], z["d_hidden"], tuple(z["shape"]), z["spacing"], np.asarray(z["center"]), z["scale"], dev)
    t2 = time.monotonic()
    P = keep(P_raw); t3 = time.monotonic()
    np.savez(arm / "masks" / f"{uid}.npz", bits=np.packbits(P.ravel()), shape=np.array(P.shape))
    P6 = keep(decode(M, final, L, D, mk.shape, sp, center, scale, dev))   # Diagnosis: Step 6000 (updated 499 times after official save)
    n_par = int(sum(v.numel() for v in snap.values()))
    rec = dict(uid=uid, ds=ds, tier=tier, n_blocks=L, d_hidden=D, n_scalars=n_par, bytes=4 * n_par,
               ok=bool(same and P.shape == mk.shape), side_scalars=SIDE_SCALARS, labels=a.labels, snapshot_iter=snap_i,
               seed=a.seed, adam_foreach=bool(a.adam_foreach),
               dice=round(dice(P, mk), 6), dice_prekeep=round(dice(P_raw, mk), 6), dice_final6000=round(dice(P6, mk), 6),
               fg_ref=int(mk.sum()), fg_pred=int(P.sum()), fg_pred_prekeep=int(P_raw.sum()),
               loss_first=round(losses[0], 6), loss_last=round(losses[-1], 6),
               n_in_min=min(s["n_in"] for s in stats), frac_in_uniform_mean=round(float(np.mean([s["frac_in_uniform"] for s in stats])), 5),
               center=[round(float(x), 4) for x in center], scale=float(scale), shape=list(mk.shape), **mesh_info,
               fit_sec=round(t1 - t0, 2), decode_sec=round(t2 - t1, 2), keep_sec=round(t3 - t2, 2), total_sec=round(time.monotonic() - t0, 2),
               gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "?"), host_pid=os.getpid())
    (arm / "logs" / f"{uid}.json").write_text(json.dumps(dict(rec, loss_every10=[round(x, 6) for x in losses], resample_stats=stats), ensure_ascii=False))
    torch.cuda.empty_cache()                                               # Shared cache: return decoded cached blocks to driver; normally occupies only context + small network
    return rec


def resolve_uids(spec):
    if spec == "val":
        return [u for _, u in uids("Val")]
    if spec.startswith("@"):                                               # §82.42.85: @file, one uid per line (generated training fit comparison list)
        return [ln.strip() for ln in open(spec[1:]) if ln.strip()]
    return [u for u in spec.split(",") if u]


def claim(claim_dir, uid):
    """Dynamic process partitioning: atomically create claim_dir/<uid>, proceed only if successful (cases where processes exit mid-run remain in claim; rerun with a new claim directory to recover)."""
    if claim_dir is None:
        return True
    try:
        fd = os.open(str(claim_dir / uid), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {os.environ.get('CUDA_VISIBLE_DEVICES', '?')} {time.strftime('%F %T')}\n".encode()); os.close(fd)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uids", required=True, help="val | comma-separated uid | @file (one uid per line)")
    ap.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS))
    ap.add_argument("--arm-template", default=str(ROOT / "outputs/baselines/trind_{tier}"))
    ap.add_argument("--labels", default="mesh", choices=["mask", "mesh", "tri"],
                    help="mesh = official mesh.contains; mask = direct mask lookup (nearest voxel, pre-registration allowed modifications); tri = mask trilinear interpolation ≥ 0.5 (reference)")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--claim-dir", type=Path, default=None, help="Assign multiple processes dynamically by case (exclusive with --shard)")
    ap.add_argument("--shuffle", action="store_true", help="Randomize case order by fixed seed 0 (interleave across datasets for partial result inspection midway)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--oom-retries", type=int, default=20, help="Number of retry attempts for entire case when CUDA memory is insufficient")
    ap.add_argument("--oom-wait", type=int, default=90, help="Seconds to wait before each retry")
    ap.add_argument("--seed", type=int, default=SEED, help="Default 1997 = official; other values serve only as seed sensitivity diagnosis")
    ap.add_argument("--adam-foreach", action="store_true", help="Adam implemented using foreach (for comparison only; default is the per-tensor implementation matching the author’s environment)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda"); M = official_models()
    k, n = (int(x) for x in a.shard.split("/"))
    todo = resolve_uids(a.uids)
    if a.shuffle:
        todo = [todo[i] for i in np.random.RandomState(0).permutation(len(todo))]   # Independent random number object, not touching global seed
    todo = todo[k::n]
    if a.claim_dir is not None:
        a.claim_dir.mkdir(parents=True, exist_ok=True)
    arms = {t: Path(a.arm_template.format(tier=t)) for t in a.tiers}
    for arm in arms.values():
        arm.mkdir(parents=True, exist_ok=True)
    print(f"shard {k}/{n}: {len(todo)} case × {len(a.tiers)} tier, labels = {a.labels}", flush=True)
    for uid in todo:
        need = [t for t in a.tiers if uid not in done_uids(arms[t])]
        if not need or not claim(a.claim_dir, uid):
            continue
        ds = uid.split("__")[0]
        try:
            t0 = time.monotonic()
            d = np.load(BANK / f"{uid}.npz"); mk = load_mask(d); sp = d["spacing"].astype(np.float64)
            mesh = mask_mesh(mk, sp); mesh_n, center, scale = normalise(mesh)
            label_fn = {"mask": lambda: mask_labels(mk, sp, center, scale), "tri": lambda: trilinear_labels(mk, sp, center, scale),
                        "mesh": lambda: mesh_n.contains}[a.labels]()
            mesh_info = dict(mesh_faces=int(len(mesh.faces)), mesh_watertight=bool(mesh.is_watertight),
                             mesh_area_mm2=round(float(mesh.area), 1), length_mm=round(2.0 / scale, 3),
                             mesh_sec=round(time.monotonic() - t0, 2))
        except Exception as ex:
            import traceback; traceback.print_exc()
            for t in need:
                append_jsonl(arms[t] / "bytes.jsonl", dict(uid=uid, ds=ds, tier=t, ok=False, error=("prep: " + repr(ex))[:300]))
            continue
        for t in need:
            for attempt in range(a.oom_retries + 1):
                try:
                    rec = run_tier(M, uid, ds, mk, sp, mesh_n, center, scale, label_fn, t, arms[t], a, dev, mesh_info)
                    rec["oom_retries"] = attempt
                    break
                except RuntimeError as ex:
                    if "out of memory" in str(ex) and attempt < a.oom_retries:   # Shared GPU memory occupied by others: wait a moment and restart the entire case (reset seed starting with "fit", results remain unchanged)
                        print(f"OOM {uid} {t}, {a.oom_wait} s before retry (attempt {attempt + 1} )", flush=True)
                        torch.cuda.empty_cache(); time.sleep(a.oom_wait); continue
                    import traceback; traceback.print_exc()
                    rec = dict(uid=uid, ds=ds, tier=t, ok=False, error=repr(ex)[:300]); break
                except Exception as ex:
                    import traceback; traceback.print_exc()
                    rec = dict(uid=uid, ds=ds, tier=t, ok=False, error=repr(ex)[:300]); break
            append_jsonl(arms[t] / "bytes.jsonl", rec)
            print(json.dumps({kk: rec.get(kk) for kk in ("uid", "tier", "ok", "dice", "dice_prekeep", "dice_final6000", "loss_first", "loss_last",
                                                         "n_in_min", "mesh_faces", "mesh_sec", "fit_sec", "decode_sec", "keep_sec", "total_sec", "error")},
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
