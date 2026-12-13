#!/usr/bin/env python3
"""External generation comparison: VesselTok official Stage 2a (EDM latent space diffusion, anatomy-category conditioned) training/sampling entry on this project's data
 (EXPERIMENT_LOG §82.42.84).

Do not modify any files in `third_party/vessel_tok`. Training directly calls its `diffusion_on_implicit_fn.run_diffusion_training.main()`
((Cycle, model, loss, optimizer, learning rate schedule, checkpoint saving, cycle sampling are all their original functions; only global module names below are replaced at runtime (necessary data adaptation)):

  1. `create_dataloaders` → project list: training = outputs/repr/g1/split.json's "train" (G1 training set 3,561 cases = Train 4,505)
     − sel_ref 704 − same patient group as sel_ref (group 240), `is_diffusion_dataset=True`, batch size / num_workers / shuffle same as its factory function;
     Its main() val_loader is only used to print EDM loss every eval_every steps (not involved in any selection), here giving sel_ref 704 cases (holdout from Train),
     Do not read Val / Test.
  2. Category: Its environment_setup.category_id_to_name has only 4 types (airway / costa / pas / pulmonayAV). Originally changed to 7 types
      (= experiments/repr/g1_common.AN_ORDER: airway, cerebral, pulmonary, coronary, liver, aorta, mesenteric),
     Its EDMPrecond's category embedding table is built with len(this dictionary), thus 7 rows; each case category id = AN_ORDER.index(of its anatomical key in split.json).
  Periodic sampling: its sample_from_diffusion_model iterates over all categories if dataset_name == "combined", otherwise only recognizes 8 upstream dataset names.
     This project corpus (mixbank) is synonymous with "combined", so replace "mixbank" with "combined" and call it verbatim (all other parameters unchanged).
  4. Continuation state: wrap it with train_diffusion_one_epoch, save resume_latest.pth for every --resume-every epoch:
     model / optimizer state_dict, epoch, scaler (its NativeScaler, i.e., GradScaler; its own archive does not include it),
     Random number state (python / numpy / torch CPU / CUDA). Key name is the same as save_diffusion_model_and_optimizer,
     Thus, the resume_ckpt_name mechanism allows direct continued training; random numbers are restored after load_diffusion_model_and_optimizer (including the layer).
     The learning rate is a pure function of epoch (adjust_learning_rate), without scheduler state.
  Autoencoder = frozen main_paper (kl_d256_m512_l4, 512 × 4 latent codes per case; §82.42.38 amendment two), from its setup_stage_one_im_model
     Load best_model.pth (epoch 3000, sha256 8a81557c...) via configuration path. Its configuration matches the same dotlist used in Stage 1 (vt_train.py --target paper):
     use_data_augmentation=false (Stage 1 registration bias, Stage 2 reuses the same configuration—Stage 1/2 already shares the same configuration file).
  6. Autoencoder encoding patch in vt_fast.py with two equivalent replacements (batch FPS, SDPA attention; main_paper applies the same during training and reconstruction, equivalent validation available in this file).
     EDM itself (edm_models.CrossAttention) applies no replacements.

training config always takes im_diff_configs from configs/base_config.yaml (without command-line modification): kl_d256_m512_l4_d24_edm, lr 1e-4, batch 16,
epochs 16000, warmup 100, min_lr 1e-5, save_every 1000, eval_every 1000; only covers path (and --mini batch size epochs).

Subcommands
  train (default full-batch; --mini N for mini-batch: N cases; --epochs / --save-every from command line)
  export latent codes of 3,561 training tree cases using frozen autoencoder (for records and statistics; training encodes online by code, does not read this cache):
          Each case: torch.manual_seed(42 + crc32(uid) % 10⁶) (same inference protocol as in vt_recon.py), random starting FPS, save posterior samples x, mean, logvar
  sample's inference() conditional sampling part: load a diffusion checkpoint, n samples per class (code 320, paper 500), 256³ decode → move cube .vtp
          + Occupy .nii.gz (filename: condn_oncategory_<class>-<index>.vtp). Only call perform_conditional_sampling.

Must run in vesseltok environment (A100: envs/vesseltok/bin/python). --gpu must be set before import torch.
"""
from __future__ import annotations

import argparse, json, os, sys, time, zlib
from pathlib import Path

ROOT = Path(os.environ.get("ARBOR_ROOT", Path(__file__).resolve().parents[3])).resolve()
VT = ROOT / "third_party" / "vessel_tok"
DATA = Path(os.environ.get("VT_DATA", ROOT / "data/vesseltok_mix")).resolve()
SPLIT = ROOT / "outputs/repr/g1/split.json"
AN_ORDER = ["airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric"]   # = g1_common.AN_ORDER
OUT = ROOT / "outputs/gen6/ext/vesseltok_edm"
AE_ARM = "main_paper"
AE_SHA256 = os.environ.get("VT_AE_SHA256", "8a81557c37f3e4bee02cc9da6d8f6b23164b20e84b61ad3ced3bc5bcd03193f5")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["train", "export", "sample"])
    p.add_argument("--paper-counts", action="store_true", help="Require 3561 training and 704 selection cases")
    p.add_argument("--gpu", required=True, help="Physical device ID (set CUDA_VISIBLE_DEVICES before importing torch)")
    p.add_argument("--arm", default="full", help="Run name: outputs/gen6/ext/vesseltok_edm/<arm>/")
    p.add_argument("--mini", type=int, default=0, help="Small batch: training selects only N cases (equally spaced across each anatomy), sel_ref selects only N cases")
    p.add_argument("--epochs", type=int, default=None, help="Default take configuration 16000; only allow change when --mini")
    p.add_argument("--save-every", type=int, default=None, help="Default take config 1000; allow modification only when --mini")
    p.add_argument("--eval-every", type=int, default=None, help="Default take config 1000; allow modification only when --mini")
    p.add_argument("--resume-every", type=int, default=10, help="Save resume_latest.pth every N rounds")
    p.add_argument("--resume", default=None, help="Continuation: diffusion checkpoint filename (within its ckpt directory), e.g., resume_latest.pth")
    p.add_argument("--ckpt", default=None, help="sample: diffusion checkpoint filename")
    p.add_argument("--n", type=int, default=320, help="sample: number of samples per class (its inference() is 320)")
    p.add_argument("--batch", type=int, default=None, help="sample: number of samples per batch (default = --n, same as its inference())")
    p.add_argument("--anats", default=",".join(AN_ORDER), help="sample: which classes to select")
    p.add_argument("--out-name", default="epoch_inference", help="sample: output subdirectory name (under its pc directory)")
    return p.parse_args()


A = parse()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(A.gpu)
if not A.mini:
    # Full training: checkpoint and evaluation intervals take their configured values; total epochs default to configured 16000; only the "paper-step version" (§82.42.84 Supplementary Pre-registration) is available --epochs explicitly modified
    assert A.save_every is None and A.eval_every is None, "Archive/evaluation interval for full training is taken from configuration"
    assert A.epochs is None or A.arm != "full", "arm full is 16000 rounds official configuration version, total rounds unchanged"
RUN = OUT / A.arm
DOT = [   # The autoencoder part is identical to the dotlist in vt_train.py --target paper (main_paper), except for the path
    f"setup.ALL_CENTERLINES_PATH={DATA / 'centerlines'}",
    f"setup.MC_MESH_PATH={DATA / 'unused'}",
    f"setup.GT_DISTANCE_FIELD_LOC={DATA / 'unused'}",
    f"setup.GRAPH_POS_CACHE_DIR={DATA / 'unused'}",
    f"setup.CENTERLINE_GRAPH_ATTRIBUTE_PATH={DATA / 'unused'}",
    f"setup.ATM_INFILL_DATASET_DIR={DATA / 'unused'}",
    f"im_configs.training.ckpt_loc={DATA / 'runs' / AE_ARM / 'ckpt'}",
    f"im_configs.training.result_save_dir={RUN / 'ae_pc_unused'}",
    "im_configs.training.use_data_augmentation=false",
    "im_configs.training.use_precomputed_gt_distance=false",
    "im_configs.training.ablate_pseudo_rad_effects=false",
    "im_configs.training.is_baseline=false",
    "im_configs.training.model_name=vessel_tok",
    "im_configs.training.use_eager=false",
    "im_configs.dataset.dataset_type=mixbank",
    "im_configs.dataset.test_dataset=null",
    "im_configs.model.model_type=kl_d256_m512_l4",
    "im_configs.wandb.wandb_mode=disabled",
    f"im_diff_configs.training.ckpt_loc={RUN / 'ckpt'}",
    f"im_diff_configs.training.count_dict_loc={RUN / 'unused'}",
    f"im_diff_configs.training.result_save_dir={RUN / 'pc'}",
    f"im_diff_configs.training.resume_ckpt_name={A.resume if A.resume else (A.ckpt if A.ckpt else 'null')}",
]
if A.epochs is not None:
    DOT.append(f"im_diff_configs.training.epochs={A.epochs}")
if A.save_every is not None:
    DOT.append(f"im_diff_configs.training.save_every={A.save_every}")
if A.eval_every is not None:
    DOT.append(f"im_diff_configs.training.eval_every={A.eval_every}")
sys.argv = [sys.argv[0]] + DOT
os.chdir(VT)                                         # Its PROJECT_ROOT_DIR etc. are resolved by package path; chdir is only for relative paths for robustness
sys.path.insert(0, str(VT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                                                       # noqa: E402
import torch                                                                             # noqa: E402
import environment_setup as ES                                                           # noqa: E402

# Article 2: 7 categories (in-place modification, edm_models / run_diffusion_training uses the same dictionary object)
_ORIG_CATS = dict(ES.category_id_to_name)
ES.category_id_to_name.clear()
ES.category_id_to_name.update({i: a for i, a in enumerate(AN_ORDER)})

from implicit_fn_attempt.im_dataset.individual_datasets.AbstractDataset import (         # noqa: E402
    AbstractVesselDataset, custom_collate_function)
from implicit_fn_attempt.im_models import vessel_tok as VTM                              # noqa: E402
from diffusion_on_implicit_fn import run_diffusion_training as RDT                       # noqa: E402
from diffusion_on_implicit_fn import edm_models as EDM                                   # noqa: E402
import vt_fast                                                                           # noqa: E402

assert EDM.category_id_to_name is ES.category_id_to_name and RDT.category_id_to_name is ES.category_id_to_name
cfg = ES.load_config()
STEMS = json.loads((DATA / "lists/stems.json").read_text())


def split_lists():
    sp = json.loads(SPLIT.read_text())
    def pairs(key):
        groups = sp[key]
        if set(groups) - set(AN_ORDER):
            raise ValueError(f"Unknown anatomy in {key}")
        return [(uid, an) for an in AN_ORDER for uid in groups.get(an, [])]

    tr, ref = pairs("train"), pairs("sel_ref")
    ids = [u for u, _ in tr + ref]
    if not tr or not ref or len(set(ids)) != len(ids):
        raise ValueError("Expected nonempty train and sel_ref with unique, disjoint IDs")
    if A.paper_counts and (len(tr), len(ref)) != (3561, 704):
        raise ValueError(f"Expected paper counts 3561/704, got {len(tr)}/{len(ref)}")
    return tr, ref


def mini_pick(items, n):
    step = max(1, len(items) // n)
    return items[::step][:n]


class MixBankDiffDataset(AbstractVesselDataset):
    """Isomorphic to CombinedCenterlineDataset (is_diffusion_dataset=True); only replace file list and class index.
    Its bootstrap reads each vtp three times to build three tables, where one read serves all three tables (shared with vt_train.MixBankDataset, same objects)."""

    def __init__(self, cfg, split, items):
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.data = [f"{STEMS[u]}.vtp" for u, _ in items]
        self._cat = {f"{STEMS[u]}.vtp": AN_ORDER.index(an) for u, an in items}
        self._uid = {f"{STEMS[u]}.vtp": u for u, _ in items}
        self.sampling_points = cfg.im_configs.dataset.sampling_points
        self.surface_band = cfg.im_configs.dataset.surface_band
        self.is_diffusion_dataset = True
        self.use_eager = cfg.im_configs.training.use_eager
        self.category_iden = "mixbank"
        self.bootstrap_elements()

    def get_category_label_from_filename(self, filename):
        return self._cat[os.path.basename(filename)]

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


def _loader(ds, shuffle, batch_size):
    """parameters same as create_combined_centerlines_dataloaders."""
    nw = cfg.im_configs.training.num_workers
    return torch.utils.data.DataLoader(ds, num_workers=nw, collate_fn=custom_collate_function, batch_size=batch_size,
                                       shuffle=shuffle, prefetch_factor=None if nw == 0 else 2,
                                       persistent_workers=nw > 0, pin_memory=True)


def create_dataloaders_mixbank(cfg, batch_size=None, is_diffusion_dataset=False, is_eval=False):
    assert is_diffusion_dataset and not is_eval
    tr, ref = split_lists()
    if A.mini:
        tr, ref = mini_pick(tr, A.mini), mini_pick(ref, A.mini)
    t0 = time.time()
    tds = MixBankDiffDataset(cfg, "train", tr)
    rds = MixBankDiffDataset(cfg, "sel_ref", ref)
    bs = cfg.im_configs.training.batch_size if batch_size is None else batch_size
    print(f"[data] train {len(tds)} Example ({ {a: sum(1 for _, x in tr if x == a) for a in AN_ORDER} }), "
          f"sel_ref (print only loss){len(rds)} cases, batch {bs}, loading {time.time() - t0:.0f}s", flush=True)
    (RUN / "train_uids.txt").write_text("".join(f"{u}\t{a}\n" for u, a in tr))
    return _loader(tds, True, bs), _loader(rds, False, bs), None, None


_ORIG_SAMPLE = RDT.sample_from_diffusion_model


def sample_from_diffusion_model_mixbank(*args, **kw):
    if kw.get("dataset_name") == "mixbank":
        kw["dataset_name"] = "combined"
    t0 = time.time()
    out = _ORIG_SAMPLE(*args, **kw)
    sd = kw.get("save_dir")
    n_vtp = len(list(Path(sd).glob("*.vtp"))) if sd else -1
    print(f"[Sampling] {sd}: {n_vtp} A .vtp, elapsed time {time.time() - t0:.0f}s; {time.strftime('%m-%d %H:%M:%S')}", flush=True)
    return out


_ORIG_TRAIN_EPOCH = RDT.train_diffusion_one_epoch
_ORIG_LOAD = RDT.load_diffusion_model_and_optimizer
_STATE = {"t_epoch": None}


def _rng_state():
    import random
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def train_one_epoch_wrapped(model, ae, criterion, data_loader, optimizer, device, accum_iter, loss_scaler, cfg, epoch, max_norm=0):
    t0 = time.time()
    stats = _ORIG_TRAIN_EPOCH(model=model, ae=ae, criterion=criterion, data_loader=data_loader, optimizer=optimizer,
                              device=device, accum_iter=accum_iter, loss_scaler=loss_scaler, cfg=cfg, epoch=epoch,
                              max_norm=max_norm)
    dt = time.time() - t0
    lr = optimizer.param_groups[0]["lr"]
    rec = dict(epoch=epoch, loss=stats["loss"], lr=lr, sec=round(dt, 2), steps=len(data_loader),
               it_s=round(len(data_loader) / dt, 3), time=time.strftime("%Y-%m-%d %H:%M:%S"),
               mem_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    with open(RUN / "train_log.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"[epoch {epoch}] loss {stats['loss']:.5f} lr {lr:.3e} {dt:.1f}s ({rec['it_s']} its) peak {rec['mem_gib']} GiB", flush=True)
    total = int(cfg.im_diff_configs.training.epochs)
    if epoch == total and epoch % int(cfg.im_diff_configs.training.save_every) != 0:
        # When the epoch is not a multiple of save_every (paper-step version 5166 epochs), main() does not save weights at the endpoint; here, we supplement the save once (only save, no training modification)
        RDT.save_diffusion_model_and_optimizer(cfg=cfg, model=model, optimizer=optimizer, name=f"diff_model_epoch_{epoch}.pth",
                                               im_ckpt_dir=_STATE["im_ckpt_dir"], epoch=epoch)
        print(f"[End save] diff_model_epoch_{epoch}.pth", flush=True)
    if A.resume_every and (epoch % A.resume_every == 0 or epoch == total):
        d = RDT.get_diffusion_checkpoint_dir(cfg=cfg, im_ckpt_dir=_STATE["im_ckpt_dir"])
        os.makedirs(d, exist_ok=True)
        ck = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
              "scaler": loss_scaler.state_dict(), "rng": _rng_state(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmp = os.path.join(d, ".resume_latest.tmp.pth")
        torch.save(ck, tmp); os.replace(tmp, os.path.join(d, "resume_latest.pth"))
        (Path(d) / "resume_latest.json").write_text(json.dumps(dict(epoch=epoch, loss=stats["loss"], time=ck["time"])))
    return stats


def load_wrapped(cfg, resume_ckpt_name, model, optimizer, loss_scaler, im_ckpt_dir):
    start = _ORIG_LOAD(cfg=cfg, resume_ckpt_name=resume_ckpt_name, model=model, optimizer=optimizer,
                       loss_scaler=loss_scaler, im_ckpt_dir=im_ckpt_dir)
    d = RDT.get_diffusion_checkpoint_dir(cfg=cfg, im_ckpt_dir=im_ckpt_dir)
    ck = torch.load(os.path.join(d, resume_ckpt_name), map_location="cpu", weights_only=False)
    if "rng" in ck and optimizer is not None:
        import random
        random.setstate(ck["rng"]["python"]); np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"]); torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        print(f"Random number state has been restored (epoch {ck['epoch']})", flush=True)
    return start


_ORIG_SETUP = RDT.setup_stage_one_im_model


def setup_ae_checked(cfg, device):
    import hashlib
    from implicit_fn_attempt.im_training.train_utils import get_checkpoint_dir
    p = Path(get_checkpoint_dir(cfg)) / cfg.im_diff_configs.training.im_model_checkpoint_name
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert h == AE_SHA256, f"autoencoder checkpoint sha256 {h} ≠ freeze value {AE_SHA256} ({p})"
    print(f"[Autoencoder] {p} sha256 consistent (freeze main_paper)", flush=True)
    ae, im_ckpt_dir, im_pc_dir = _ORIG_SETUP(cfg=cfg, device=device)
    _STATE["im_ckpt_dir"] = im_ckpt_dir
    return ae, im_ckpt_dir, im_pc_dir


def install():
    patched = vt_fast.install(VTM)
    RDT.create_dataloaders = create_dataloaders_mixbank
    RDT.sample_from_diffusion_model = sample_from_diffusion_model_mixbank
    RDT.train_diffusion_one_epoch = train_one_epoch_wrapped
    RDT.load_diffusion_model_and_optimizer = load_wrapped
    RDT.setup_stage_one_im_model = setup_ae_checked
    return patched


def check_gpu():
    assert torch.cuda.device_count() == 1, torch.cuda.device_count()
    import subprocess
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    uid = {l.split(",")[0].strip(): l.split(",")[1].strip() for l in q.strip().splitlines()}[str(A.gpu)]
    got = "GPU-" + str(torch.cuda.get_device_properties(0).uuid)
    assert got == uid, (got, uid)
    return uid


def cmd_train():
    RUN.mkdir(parents=True, exist_ok=True)
    uid = check_gpu()
    patched = install()
    meta = dict(cmd="train", arm=A.arm, mini=A.mini, gpu=A.gpu, gpu_uuid=uid, pid=os.getpid(), resume=A.resume,
                patched_ae=patched, categories=dict(ES.category_id_to_name), orig_categories=_ORIG_CATS,
                dotlist=DOT, python=sys.executable, torch=torch.__version__, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    from omegaconf import OmegaConf
    meta["im_diff_configs"] = OmegaConf.to_container(cfg.im_diff_configs)
    (RUN / f"launch_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    print(f"[Start] {json.dumps({k: meta[k] for k in ('arm', 'mini', 'gpu', 'pid', 'resume', 'patched_ae')}, ensure_ascii=False)}", flush=True)
    t0 = time.time()
    RDT.main()
    print(f"[End] Total duration {(time.time() - t0) / 3600:.2f} h; peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


@torch.inference_mode()
def cmd_export():
    """3,561 training tree latent codes (records/statistics)."""
    check_gpu(); vt_fast.install(VTM)
    device = torch.device("cuda")
    ae, _, _ = setup_ae_checked(cfg, device)
    tr, _ = split_lists()
    if A.mini:
        tr = mini_pick(tr, A.mini)
    ds = MixBankDiffDataset(cfg, "export", tr)
    od = OUT / "latents"; od.mkdir(parents=True, exist_ok=True)
    X, M, LV, U, C = [], [], [], [], []
    cap = {}
    ae.logvar_fc.register_forward_hook(lambda mod, inp, out: cap.__setitem__("lv", out))   # its encode does not return logvar, hook pulls from the same tensor
    t0 = time.time()
    for i in range(len(ds)):
        d = custom_collate_function([ds[i]])
        f = d["filename"][0]; u = ds._uid[f]
        torch.manual_seed(42 + zlib.crc32(u.encode()) % 1_000_000)
        enc = ae.encode(d["point_cloud"].to(device), mask=d["padding_mask"].to(device), deterministic_fps=False, extra_data=d)
        X.append(enc["x"][0].float().cpu().numpy()); M.append(enc["mean"][0].float().cpu().numpy())
        LV.append(cap["lv"][0].float().cpu().numpy()); U.append(u); C.append(int(d["category"][0]))
        if (i + 1) % 500 == 0:
            print(f"[Export] {i + 1}/{len(ds)}, {time.time() - t0:.0f}s", flush=True)
    X, M, LV = np.stack(X), np.stack(M), np.stack(LV)
    name = f"train{len(U)}" if not A.mini else f"mini{A.mini}"
    np.savez(od / f"{name}_latents.npz", uid=np.array(U), category=np.array(C, np.int64), x=X, mean=M, logvar=LV)
    st = dict(n=len(U), shape=list(X.shape), finite=bool(np.isfinite(X).all() and np.isfinite(M).all() and np.isfinite(LV).all()),
              x_mean=float(X.mean()), x_std=float(X.std()), x_std_per_channel=X.reshape(-1, X.shape[-1]).std(0).tolist(),
              mean_std=float(M.std()), sigma_median=float(np.median(np.exp(0.5 * LV))),
              by_category={AN_ORDER[c]: int((np.array(C) == c).sum()) for c in range(len(AN_ORDER))},
              seed_rule="torch.manual_seed(42 + crc32(uid) % 1e6), random starting FPS, x = posterior sampling", ae_sha256=AE_SHA256,
              note="EDM training is online encoded by its code (random starting point + posterior sampling at each step with FPS refresh), not reading this cache; this file is for recording and statistics only",
              sec=round(time.time() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (od / f"{name}_latents_stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    print(json.dumps(st, ensure_ascii=False), flush=True)


@torch.inference_mode()
def cmd_sample():
    """its inference() conditional sampling part (per class --n, batch --batch, 256³, seed = batch index, same as perform_conditional_sampling)."""
    assert A.ckpt, "--ckpt required"
    check_gpu(); install()
    RDT.set_reproducible_seed(42)
    device = torch.device("cuda")
    ae, im_ckpt_dir, im_pc_dir = setup_ae_checked(cfg, device)
    model, _ = RDT.create_diff_model_and_optim(cfg=cfg, device=device, create_optim=False)
    _ORIG_LOAD(cfg=cfg, model=model, optimizer=None, loss_scaler=None, resume_ckpt_name=A.ckpt, im_ckpt_dir=im_ckpt_dir)
    model.to(device).eval()
    save_dir = os.path.join(RDT.get_generated_point_cloud_dir(cfg=cfg, im_pc_dir=im_pc_dir), A.out_name)
    os.makedirs(save_dir, exist_ok=True)
    grid_pts = RDT.grid_sampling(num_points_per_axis=256).view(-1, 3).unsqueeze(0).to(device)
    chunk_size = max(cfg.im_configs.training.chunk_size, 128)
    bs = A.batch or A.n
    for an in A.anats.split(","):
        cid = AN_ORDER.index(an); t0 = time.time()
        RDT.perform_conditional_sampling(ae=ae, batch_size=bs, category_id=cid, chunk_size=chunk_size, cond_key="category",
                                         cond_tensor=torch.Tensor([cid] * bs).long().to(device), device=device, grid_pts=grid_pts,
                                         model=model, node_sampler=None, num_grid_points_per_axis=256, num_samples=A.n,
                                         save_dir=save_dir)
        print(f"[Sampling] {an}: {A.n} items, elapsed {time.time() - t0:.0f}s → {save_dir}", flush=True)


if __name__ == "__main__":
    {"train": cmd_train, "export": cmd_export, "sample": cmd_sample}[A.cmd]()
