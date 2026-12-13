#!/usr/bin/env python3
"""B1 VesselTok training entrypoint (EXPERIMENT_LOG §82.42.2, path B). Do not modify any files in `third_party/vessel_tok`,
Call all: training loop, model, loss, optimizer, learning rate schedule, checkpoint selection via their original function (`train_val.train_model`);
This script only performs the following adaptations (all at runtime, all within this file):

  Dataset: `MixBankDataset` inherits from `AbstractVesselDataset`, differing only in the specified VTP files to load and the class labels.
     Its category ID is parsed from the filename prefix; only recognizes 8 upstream dataset names (environment_setup.get_label_from_category_name),
     Mixed bank 21 dataset names throw ValueError; here changed to query by uid for 7 anatomy IDs. Stage-1 encoding, decoding, and loss do not read category IDs.
     occupy supervision of its `use_precomputed_gt_distance: True` branch (vt_prep.py generated true lumen cache); augmented closure
     (The release version crashes when taking non-existent tangential columns under 'Precomputed + Augmentation', see third_party/vessel_tok_MODIFICATIONS.md).
  2. Configuration: Each module imports and calls `load_config()` to read the OmegaConf dotlist from sys.argv; this script first parses its own parameters,
     Replace sys.argv with dotlist, then import the module to ensure all modules see the same configuration. Override all upstream hard-coded paths such as /mnt and upstream-user-home.
  3. Re-evaluation: its `sample_intermediate_pc` is decoded and scored with 512³ on the last val batch every `save_every` epochs
     (The only criterion for selecting best_model.pth, then decode the last train batch into 512³ and save as vtp (for visualization only),
     No scoring, does not affect weight or selection). The latter `grid_pts.expand(bs, ...).to(device)` materializes bs × 134 million × 3 floats in GPU memory
     (When training case 4505, the last batch of 25 cases ≈ 40 GB) causes OOM on shared cards. Here, replace with only the validation half of the identical function, copying validation portion line by line.
  4. Default patch two instances in vt_fast.py that only modify speed and VRAM, not math (batch FPS, SDPA attention; --no-fast flag), rationale and equivalence verification see this file.
  5. Checkpoint with resume capability: train_model saves checkpoints only when epoch % save_every == 0 (500 epochs ≈ over one day on shared GPU), with shared GPU memory fluctuations
     Once OOM occurs, it will lose a lot of progress. Here, record the AdamW and CosineAnnealingLR objects during construction, and use each epoch's final wandb.log call
     (wandb is off (empty operation); saves resume_latest.pth atomically every --resume-every epochs: format matches save_im_model_and_optimizer
     Identical (model / optimizer / scheduler state_dict, epoch, best_cl_dice), stored at the same location as itself (before scheduler.step),
     Thus its resume_ckpt mechanism allows direct continued training; best_cl_dice takes the maximum value recorded by this script during its re-evaluation (same as its local variable). Unchanged training mathematics.
  6. Single-card runtime. --gpu overrides CUDA_VISIBLE_DEVICES.
  Optional sensitivity to "input plus radius channel" (--radius-channel): normalize lumen radius (r / scale) in the 4th column of point cloud, with load_scaled_vtp
     Scale avg_radius (same protocol), model see vt_model_r.py (add zero-initialized radial Fourier embedding besides PointEmbed, decoding end unchanged). Default off.

  8. Capacity tier (§82.42.59, 2026-10-15): --model-type selects a built-in kl_d256_m512_l{1,2,4,8,16} (default l4 = original behavior).

Usage: python vt_train.py --arm main_b02 --band b02 --epochs 3000 [--mini N_TRAIN] [--resume resume_latest.pth] [--gpu 0] [--model-type kl_d256_m512_l4]
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

# Path default value remains unchanged; on another machine, use environment variables ARBOR_ROOT / VT_DATA pointing to the synchronized copy (§82.42.38 Rectification two, a6000)
ROOT = Path(os.environ.get("ARBOR_ROOT", Path(__file__).resolve().parents[3])).resolve()
VT = ROOT / "third_party" / "vessel_tok"
DATA = Path(os.environ.get("VT_DATA", ROOT / "data/vesseltok_mix")).resolve()
ANAT_ORDER = ["airway", "pulmonary", "cerebral", "coronary", "liver", "aorta", "mesenteric"]
MODEL_TYPES = [f"kl_d256_m512_l{c}" for c in (1, 2, 4, 8, 16)]     # §82.42.59: Only replace latent_dim, all being model names already registered in the bank


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, help="Run name (determines checkpoint and visualization directories under runs/<arm>/)")
    p.add_argument("--band", choices=["b02", "b05"], default=None, help="Shallow surface vibration tier (cache_<band> cache directory); --target real required")
    p.add_argument("--target", choices=["real", "paper"], default="real",
                   help="real (default, original behavior): path B, precomputed lumen cache; paper (§82.42.38 rectification two): paper / official default —"
                        "use_precomputed_gt_distance=false, supervision and sampling are entirely handled online by AbstractVesselDataset.__getitem__ "
                        "sampling_utils.surface_occupancy_sampling uses centerline points (25%%), points with N(0, surface_band²) noise (25%%) and "
                        "uniform points (50%%). The occupancy threshold is occupancy_radius = 0.016 from the centerline graph. No cache is used for this step. Checkpoint selection uses "
                        "ReconstructionMetricMediator._build_ground_truth_field self-built (512³, d ≤ 0.016 pseudo-radius tube)")
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--save-every", type=int, default=500, help="Its default configuration: save checkpoint every 500 epoch and perform 512³ validation")
    p.add_argument("--num-workers", type=int, default=4, help="Its configuration default 4")
    p.add_argument("--batch-size", type=int, default=32, help="Its configuration default 32")
    p.add_argument("--train-list", type=Path, default=DATA / "lists/train.txt")
    p.add_argument("--val-list", type=Path, default=None,
                   help="Default: real → lists/val32.txt; paper → lists/train32_paper.txt (32 cases from Train)")
    p.add_argument("--mini", type=int, default=0, help="Small batch: equally spaced N−1 cases + 1 case with most anchors")
    p.add_argument("--resume", default=None, help="Checkpoint filename (under runs/<arm>/ckpt/...), passed to its resume_ckpt")
    p.add_argument("--radius-channel", action="store_true")
    p.add_argument("--model-type", default="kl_d256_m512_l4", choices=MODEL_TYPES,
                   help="Its model registry name (built-in in vessel_tok.py). Default kl_d256_m512_l4 = original behavior (512 × 4 latent codes per case); "
                        "Only latent_dim varies in the channel ablation (l1 / l2 / l8 / l16), "
                        "width 256, token count 512, all else unchanged")
    p.add_argument("--no-fast", action="store_true", help="No vt_fast two equivalent replacements (batch FPS, SDPA attention)")
    p.add_argument("--gpu", default=None, help="CUDA device to expose (default: respect CUDA_VISIBLE_DEVICES)")
    p.add_argument("--resume-every", type=int, default=20,
                   help="Save a resume checkpoint resume_latest.pth every N epochs (it is saved only every save_every epochs)")
    return p.parse_args()


A = parse()
PAPER = A.target == "paper"
if PAPER:
    assert A.band is None and not A.radius_channel, "--target paper has only official default one tier (surface_band 0.05), without --band / --radius-channel"
else:
    assert A.band is not None, "--target real must be given --band"
if A.val_list is None:
    A.val_list = DATA / ("lists/train32_paper.txt" if PAPER else "lists/val32.txt")
RUN = DATA / "runs" / A.arm
DOT = [
    f"setup.ALL_CENTERLINES_PATH={DATA / 'centerlines'}",
    f"setup.MC_MESH_PATH={DATA / 'unused' if PAPER else DATA / f'cache_{A.band}'}",
    f"setup.GT_DISTANCE_FIELD_LOC={DATA / ('gt_paper_train32' if PAPER else 'gt_real')}",
    f"setup.GRAPH_POS_CACHE_DIR={DATA / 'unused'}",
    f"setup.CENTERLINE_GRAPH_ATTRIBUTE_PATH={DATA / 'unused'}",
    f"setup.ATM_INFILL_DATASET_DIR={DATA / 'unused'}",
    f"im_configs.training.epochs={A.epochs}",
    f"im_configs.training.save_every={A.save_every}",
    f"im_configs.training.batch_size={A.batch_size}",
    f"im_configs.training.num_workers={A.num_workers}",
    f"im_configs.training.ckpt_loc={RUN / 'ckpt'}",
    f"im_configs.training.result_save_dir={RUN / 'pc'}",
    "im_configs.training.use_data_augmentation=false",
    f"im_configs.training.use_precomputed_gt_distance={'false' if PAPER else 'true'}",
    "im_configs.training.ablate_pseudo_rad_effects=false",
    "im_configs.training.is_baseline=false",
    "im_configs.training.model_name=vessel_tok",
    "im_configs.training.use_eager=false",
    f"im_configs.training.resume_ckpt={A.resume if A.resume else 'null'}",
    "im_configs.dataset.dataset_type=mixbank",
    "im_configs.dataset.test_dataset=null",
    f"im_configs.model.model_type={A.model_type}",
    "im_configs.wandb.wandb_mode=disabled",
    f"im_configs.wandb.wandb_directory={RUN / 'wandb'}",
    f"im_diff_configs.training.ckpt_loc={DATA / 'unused'}",
    f"im_diff_configs.training.count_dict_loc={DATA / 'unused'}",
    f"im_diff_configs.training.result_save_dir={DATA / 'unused'}",
]


if A.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = A.gpu
sys.argv = [sys.argv[0]] + DOT
sys.path.insert(0, str(VT))
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                                                       # noqa: E402
import torch                                                                             # noqa: E402
from environment_setup import load_config                                                # noqa: E402
from implicit_fn_attempt.im_training import train_val as TV                              # noqa: E402
from implicit_fn_attempt.im_training.train_utils import set_reproducible_seed            # noqa: E402
from implicit_fn_attempt.im_dataset.individual_datasets.AbstractDataset import (         # noqa: E402
    AbstractVesselDataset, custom_collate_function)
from build_bank import ANATOMY                                                           # noqa: E402
from implicit_fn_attempt.im_models import vessel_tok as VTM                              # noqa: E402
import vt_fast                                                                           # noqa: E402

cfg = load_config()
STEMS = json.loads((DATA / "lists/stems.json").read_text())


def read_list(p):
    return [l.strip() for l in open(p) if l.strip()]


class MixBankDataset(AbstractVesselDataset):
    """Isomorphic to CombinedCenterlineDataset; only differs in file list and category ID (see Module Description Item 1)."""

    def __init__(self, cfg, split, uids, radius_channel=False):
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.data = [f"{STEMS[u]}.vtp" for u in uids]
        self._cat = {f"{STEMS[u]}.vtp": ANAT_ORDER.index(ANATOMY[u.split('__')[0]]) for u in uids}
        self.sampling_points = cfg.im_configs.dataset.sampling_points
        self.surface_band = cfg.im_configs.dataset.surface_band
        self.is_diffusion_dataset = False
        self.use_eager = cfg.im_configs.training.use_eager
        self.category_iden = "mixbank"
        self.radius_channel = radius_channel
        self.bootstrap_elements()
        if radius_channel:
            import pyvista as pv
            self._rnorm = {}
            for f in self.data:
                m = pv.read(os.path.join(cfg.setup.ALL_CENTERLINES_PATH, f))
                b = np.asarray(m.bounds, np.float64)
                scale = float(max(b[1] - b[0], b[3] - b[2], b[5] - b[4]) / 2.0)   # same load_scaled_vtp
                self._rnorm[f] = torch.as_tensor(np.asarray(m.point_data["radius"], np.float64) / scale,
                                                 dtype=torch.float32)

    def get_category_label_from_filename(self, filename):
        return self._cat[os.path.basename(filename)]

    # Its bootstrap loads load_scaled_vtp once for each vtp, here reads once, three tables share the same object
    def create_aux_dict(self):
        from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp
        self._meshes = {f: load_scaled_vtp(os.path.join(self.cfg.setup.ALL_CENTERLINES_PATH, f)) for f in self.data}
        return self._meshes

    def build_all_kd_trees(self):
        from scipy.spatial import cKDTree
        return {f: cKDTree(m.points) for f, m in self._meshes.items()}

    def build_all_segment_kd_trees(self):
        from collections import defaultdict
        from implicit_fn_attempt.im_dataset.sampling_utils import get_segment_endpoints_and_kd_tree
        out = defaultdict(dict)
        for f, m in self._meshes.items():
            P0, P1, tree_seg = get_segment_endpoints_and_kd_tree(mesh=m)
            out[f]["tree_seg"] = tree_seg; out[f]["P0"] = P0; out[f]["P1"] = P1
        return out

    def build_precomputed_df_cache(self):
        """Same per-file approach as AbstractVesselDataset.build_precomputed_df_cache (copy to torch tensors, labels = sdf ≤ 0), 4-thread parallel reading."""
        from concurrent.futures import ThreadPoolExecutor

        def one(fp):
            vtp_filename = os.path.basename(fp)
            with np.load(os.path.join(self.npz_base_path, vtp_filename.replace(".vtp", ".npz"))) as data:
                vol_points = torch.tensor(data["vol_points"], dtype=torch.float32)
                near_points = torch.tensor(data["near_points"], dtype=torch.float32)
                surface = torch.tensor(data["surface_points"], dtype=torch.float32)
                vol_label = torch.tensor((data["vol_sdf"] <= 0), dtype=torch.float32).reshape(-1)
                near_label = torch.tensor((data["near_sdf"] <= 0), dtype=torch.float32).reshape(-1)
            return vtp_filename, {"vol_points": vol_points, "vol_label": vol_label, "near_points": near_points,
                                  "near_label": near_label, "surface": surface, "n_vol": int(vol_points.shape[0]),
                                  "n_near": int(near_points.shape[0]), "n_surface": int(surface.shape[0]),
                                  "category_id": self.get_category_label_from_filename(vtp_filename)}
        with ThreadPoolExecutor(4) as ex:
            return dict(ex.map(one, self.data))

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        if self.radius_channel:
            r = self._rnorm[out["filename"]]
            assert len(r) == out["point_cloud"].shape[0]
            out["point_cloud"] = torch.cat([out["point_cloud"], r[:, None]], 1)
        return out


def build_model(radius_channel):
    if not radius_channel:
        return TV.create_im_model(cfg)
    import vt_model_r
    return vt_model_r.build(cfg)


@torch.inference_mode()
def sample_val_only(cfg, device, epoch, model, num_points_per_axis, data_dict_train, data_dict_val,
                    train_filenames, val_filenames, val_metric_mediator):
    """its sample_intermediate_pc's val is halved (copy line by line, only remove two empty_cache, see module description item 6); train half is only for visualization, remove (item 3)."""
    grid_pts = TV.grid_sampling(num_points_per_axis=num_points_per_axis)
    bs_val = data_dict_val["point_cloud"].shape[0]
    grid_pts = grid_pts.expand(bs_val, -1, -1)
    pred_val = TV.batched_chunked_prediction(grid_pts=grid_pts, model=model, data_dict=data_dict_val,
                                             device=device, cfg=cfg)
    pred_val = pred_val.reshape(-1, num_points_per_axis, num_points_per_axis, num_points_per_axis)
    _, val_metric_dict = TV.save_batched_point_cloud_as_vtp(cfg=cfg, pred=pred_val, filenames=val_filenames,
                                                            epoch=epoch, split="val", mediator=val_metric_mediator,
                                                            grid_pts=grid_pts)
    del pred_val, grid_pts
    if val_metric_dict is not None:
        _CAP["best"] = max(_CAP["best"], float(val_metric_dict["cl_dice"]))
        print(f"[Val Metrics] Epoch {epoch}: " + ", ".join([f"{k}: {v:.4f}" for k, v in val_metric_dict.items()]),
              flush=True)
    print(f"[VRAM] epoch {epoch}: peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB; {time.strftime('%m-%d %H:%M:%S')}", flush=True)
    return val_metric_dict


_CAP = {"opt": None, "sched": None, "model": None, "epoch": 0, "best": 0.0}


class _CapAdamW(torch.optim.AdamW):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); _CAP["opt"] = self


class _CapCosine(TV.CosineAnnealingLR):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); _CAP["sched"] = self


def _epoch_end_hook(*a, **k):
    """Log once per epoch via wandb.log at the end of each epoch (before scheduler.step); count epochs and save checkpoint every --resume-every."""
    _CAP["epoch"] += 1
    e = _CAP["epoch"]
    if A.resume_every and e % A.resume_every == 0 and _CAP["opt"] is not None:
        from implicit_fn_attempt.im_training.train_utils import get_checkpoint_dir
        d = get_checkpoint_dir(cfg); os.makedirs(d, exist_ok=True)
        ck = {"model_state_dict": _CAP["model"].state_dict(), "optimizer_state_dict": _CAP["opt"].state_dict(),
              "epoch": e, "best_cl_dice": _CAP["best"], "scheduler_state_dict": _CAP["sched"].state_dict()}
        tmp = os.path.join(d, ".resume_latest.tmp.pth")
        torch.save(ck, tmp); os.replace(tmp, os.path.join(d, "resume_latest.pth"))
        with open(os.path.join(d, "resume_latest.json"), "w") as fh:
            json.dump(dict(epoch=e, best_cl_dice=_CAP["best"], time=time.strftime("%Y-%m-%d %H:%M:%S")), fh)


def make_loader(ds, shuffle, nw=None):
    nw = cfg.im_configs.training.num_workers if nw is None else nw
    return torch.utils.data.DataLoader(ds, num_workers=nw, collate_fn=custom_collate_function,
                                       batch_size=cfg.im_configs.training.batch_size, shuffle=shuffle,
                                       prefetch_factor=None if nw == 0 else 2, persistent_workers=nw > 0,
                                       pin_memory=True)


def main():
    t0 = time.time()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    free0 = torch.cuda.mem_get_info(0)[0] // (1024 * 1024)
    tr, va = read_list(A.train_list), read_list(A.val_list)
    if A.mini:
        # Small batch: group the list by dataset, evenly sample N−1 cases across datasets, plus one additional anchor case (to measure worst-case memory usage)
        na = json.loads((DATA / "lists/n_anchor.json").read_text())
        big = max(tr, key=lambda u: na[u])
        if not 1 <= A.mini <= len(tr):
            raise ValueError("--mini must be between 1 and the training cohort size")
        step = max(1, len(tr) // max(1, A.mini - 1))
        others = [u for u in tr if u != big]
        tr = sorted([big] + others[::step][:A.mini - 1])
        print(f"small batch train {len(tr)} Example (with the most anchors) {big}, {na[big]} items)", flush=True)
    if PAPER:
        # Paper/official default: values from profile are used as-is; here we only verify no modifications; ground truth is built by its mediator and does not require caching
        assert float(cfg.im_configs.dataset.surface_band) == 0.05 and float(cfg.im_configs.training.occupancy_radius) == 0.016
        assert int(cfg.im_configs.dataset.sampling_points) == 2048 and not cfg.im_configs.training.use_precomputed_gt_distance
        assert not cfg.im_configs.training.use_data_augmentation and not cfg.im_configs.training.use_eager
        assert set(va) <= set(read_list(DATA / "lists/train.txt")), "All cases used to select the paper checkpoint must belong to Train"
    else:
        gt = DATA / "gt_real/occupancy/resolution_512"
        miss = [u for u in va if not (gt / f"{STEMS[u]}.nii.gz").is_file() or not (gt / f"{STEMS[u]}_pc.npy").is_file()]
        assert not miss, f"val ground truth missing {len(miss)} cases: {miss[:3]}"
        cache = Path(cfg.setup.MC_MESH_PATH) / "occupancy/resolution_512/sampled_points"
        miss = [u for u in tr + va if not (cache / f"{STEMS[u]}.npz").is_file()]
        assert not miss, f"Cache miss {len(miss)} cases: {miss[:3]}"
    RUN.mkdir(parents=True, exist_ok=True)
    meta = dict(arm=A.arm, target=A.target, model_type=A.model_type, val_list=str(A.val_list), band=A.band, epochs=A.epochs, save_every=A.save_every, n_train=len(tr), n_val=len(va),
                radius_channel=A.radius_channel, resume=A.resume, mini=A.mini, fast=not A.no_fast, dotlist=DOT,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), gpu_free_before_mib=free0, pid=os.getpid(),
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (RUN / f"launch_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))

    # As per train_val.main(): fix seed → wandb (off) → print configuration → modeling → training
    set_reproducible_seed(42)
    import wandb
    from omegaconf import OmegaConf
    wandb.init(name=f"mixbank_{A.arm}", project=cfg.im_configs.wandb.wandb_project, mode="disabled",
               dir=str(RUN), resume="allow" if A.resume else None)
    print(OmegaConf.to_yaml(cfg), flush=True)
    patched = [] if A.no_fast else vt_fast.install(VTM)
    print(f"runtime equivalent substitution: {patched or 'none'}", flush=True)
    model = build_model(A.radius_channel)
    assert A.radius_channel or model.num_latents == 512 and model.proj.in_features == int(A.model_type.rsplit("_l", 1)[1]), A.model_type
    print(f"parameter count {sum(p.numel() for p in model.parameters()):,}", flush=True)
    device = torch.device("cuda")
    t1 = time.time()
    train_ds = MixBankDataset(cfg, "train", tr, A.radius_channel)
    val_ds = MixBankDataset(cfg, "val", va, A.radius_channel)
    print(f"Dataset ready: train {len(train_ds)}, val {len(val_ds)}, loading {time.time()-t1:.0f}s", flush=True)
    TV.sample_intermediate_pc = sample_val_only
    _CAP["model"] = model
    if A.resume:                                                     # Continuation: epoch counting and best from checkpoint connection
        from implicit_fn_attempt.im_training.train_utils import get_checkpoint_dir
        c = torch.load(os.path.join(get_checkpoint_dir(cfg), A.resume), map_location="cpu", weights_only=False)
        _CAP["epoch"] = int(c["epoch"]); _CAP["best"] = float(c.get("best_cl_dice", 0.0)); del c
    TV.torch.optim.AdamW = _CapAdamW
    TV.CosineAnnealingLR = _CapCosine
    TV.wandb.log = _epoch_end_hook
    TV.train_model(model, A.epochs, device, make_loader(train_ds, True), make_loader(val_ds, False, nw=min(2, A.num_workers)), cfg=cfg)
    print(f"[VRAM] Peak allocation fully assigned {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
    print(f"Training finished, total duration {(time.time()-t0)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
