#!/usr/bin/env python3
"""§82.42.85 TrIND Official Stage 2 (INR weight space diffusion) driven by this project's data: anatomizing an unconditional model.

official code third_party/trind @ 25651a3 (MIT) src/ unchanged, all imports from official module:
  DiffusionTrainer (src/trainer.py), Transformer (src/transformer.py), ResnetFC (src/models.py),
  flatten_mlp_params / get_mlp_params_as_matrix / generate_mlp_from_weights (src/utils.py), GaussianDiffusion (via DiffusionTrainer).
This file = official stage2.py's run() with necessary adaptations. Hyperparameters (DEFAULTS) copied item by item from official stage2.py's argparse defaults,
Only two changes according to paper.pdf Section 3 Implementation Details: timesteps 500 → 1000, scheduler_step 100 → 200.

Differences from official stage2.py (only these; numbering matches EXPERIMENT_LOG §82.42.85 «Stage 2 Necessary Adaptations»):
  Data: Replace the hardcoded path in the author's code with the Stage 1 weights (state_dict from weights/<uid>.pth in trind_fit.py) in VascWeightDataset;
     __getitem__ returns the same five-tuple (w, w, w, matrix, name), name = "<anatomy>_data<index>".
  Minimal patch for bug in official stage2.py: add Transformer import; cfg → args; method → "trind";
     Deleting this line in subclass; apply the same to other lines as in official implementation.
  3. No validation (officially computes MMD / COV / 1-NNA every 100 epochs on author's val split; this project must not use Val for selection) → do not pass validation set,
     No best-val-* checkpoint selected by val metric; use final model from epoch 6000.
  4. No visualization: official training_epoch_end samples 4 samples every 100 epochs, renders with pyrender, sends to wandb → retains only epoch_loss recording.
  5. wandb → disabled (WANDB_MODE=disabled), switch to Lightning CSVLogger.
  6. Save: save last every 50 epoch (officially every epoch), and take snapshot every 1000 epoch; checkpoints include random number states for resume training.
  7. pl.seed_everything(seed) (official --seed 1997 not integrated).
  8. Single-card DDPStrategy (same as official Lightning strategy object, with DistributedSampler injecting shuffle for single-card case); MASTER_PORT explicitly specified.
  Efficiency and bugs (without modifying math): DataLoader persistent_workers=True; in PyTorch 1.12.0, during fine-tuning, AdamW's state["step"] is moved to GPU, triggering an assertion → move back to CPU in on_train_start;
     save_hyperparameters does not include the training dataset object or the model in the checkpoint; the Pace callback only prints progress.

Subcommands
  train --anat <anatomy> --stage1 <Stage 1 arm directory> --run <output directory> [--epochs 6000] [--limit N] [--resume]
  sample --run <output_directory> --ckpt <checkpoint> --n <count> --out <directory> [--seed S] [--batch B]
          → out/weights_s<seed>.pth (flattened weights, same as official sample_x_0s.pth), out/masks/<anat>_s<seed>_<i>.npz (bits / shape / spacing),
            Same as g0_common.save_mask (gen_eval measure readable), out/samples.jsonl (per-sample metadata).
Run in conda environment trind (python 3.8, torch 1.12.0+cu113, pytorch-lightning 1.7.5). Read only Train (G1 training set), do not read Val / Test.
"""
import argparse, hashlib, json, os, random, sys, time
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")                # Official stage2.py also set
os.environ["WANDB_MODE"] = "disabled"                             # Adapt 5
ROOT = Path(__file__).resolve().parents[3]
TRIND = ROOT / "third_party/trind"
os.environ.setdefault("TORCH_HOME", str(ROOT / "outputs/baselines/trind_logs/torch_home"))   # Shared cache Inception weights are truncation file (MANIFEST)
sys.path.insert(0, str(TRIND))

import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402
import pytorch_lightning as pl                                    # noqa: E402
from pytorch_lightning.callbacks import ModelCheckpoint           # noqa: E402
from torch.utils.data import Dataset                              # noqa: E402

from src.models import ResnetFC                                   # noqa: E402
from src.trainer import DiffusionTrainer                          # noqa: E402
from src.transformer import Transformer                           # noqa: E402 (official stage2.py missed this import, adapt 2)
from src.utils import flatten_mlp_params, get_mlp_params_as_matrix, generate_mlp_from_weights   # noqa: E402

from train_lists import SPLIT_JSON, train_lists
# official stage2.py argparse defaults (verbatim copy; line end annotated with paper values)
DEFAULTS = dict(
    batch_size=8, dset_name="vasc", epochs=6000, accum_iter=1, ckpt_path=None, weight_decay=5e-5, lr=1e-3, nsample=10000,
    seed=1997, test_only=False, num_workers=4, pin_mem=False, beta_schedule="linear", test_sample_mult=1.1, augment="",
    augment_amount=0.0,
    timesteps=1000,            # Official default 500; paper "1k diffusion time-steps"
    scheduler_step=200,        # Official default 100; paper "0.9 × α decay per 200 epoch"
    sampling="ddim", num_points=5000, mlp_dims=128, mlp_type="mlp", d_hidden=128, n_blocks=5, n_embed=128, n_layers=4, n_heads=4,
    condition="no", split_policy="layer_by_layer", use_global_residual=False, model_mean_type="START_X",
    model_var_type="FIXED_LARGE", loss_type="MSE", method="trind",   # method: officially undefined (adapt 2)
)
# Export: median minimum voxel spacing per case in anatomy training set (mm), §82.42.85 pre-registration
EXPORT_SPACING = dict(airway=0.625, cerebral=0.469, pulmonary=0.762, coronary=0.350, liver=0.700, aorta=1.500, mesenteric=0.700)
CHUNK = 1 << 18


def make_args(**over):
    d = dict(DEFAULTS); d.update(over)
    return Namespace(**d)


# Adaptation 1: Data
class ArborWeightDataset(Dataset):
    """Official VascWeightDataset's __getitem__ proceeds line by line as in (when augmentation is empty, get_weights returns unchanged); only the data source is replaced."""

    def __init__(self, anat, stage1_dir, uids):
        self.sample_sd = ResnetFC(d_in=3, d_latent=0, d_out=1).state_dict()
        self.uids = list(uids); self.anat = anat
        self.mlps = []
        for u in self.uids:
            z = torch.load(Path(stage1_dir) / "weights" / f"{u}.pth", map_location="cpu")
            sd = z["state_dict"]
            assert list(sd) == list(self.sample_sd) and all(sd[k].shape == self.sample_sd[k].shape for k in sd), u
            self.mlps.append(sd)
        self.names = [f"{anat}_data{i}" for i in range(len(self.uids))]

    def __len__(self):
        return len(self.mlps)

    def __getitem__(self, idx):
        params = flatten_mlp_params(self.mlps[idx])
        matrix = get_mlp_params_as_matrix(params, self.sample_sd)
        wts, prev_wts = params, params.clone()
        return wts.float(), prev_wts.float(), prev_wts.float(), matrix.float(), self.names[idx]


# Adapt 2 / 4 / 6
class TrainerArbor(DiffusionTrainer):
    def save_hyperparameters(self, *args, **kwargs):
        """The self.save_hyperparameters() in the official __init__ saves the entire training dataset object (all Stage 1 weights, lung approximately 1 GB) along with the model into each checkpoint;
        Here only ignore these objects (cfg etc. preserved), no impact on training (adapt 6's save part)."""
        import inspect
        kwargs.setdefault("ignore", ["model", "train_dt", "val_dt", "test_dt"])
        kwargs.setdefault("frame", inspect.currentframe().f_back)
        return super().save_hyperparameters(*args, **kwargs)

    def training_step(self, train_batch, batch_idx):
        """official DiffusionTrainer.training_step line-by-line copy, only remove `shape_id = int(name.split("_data")[-1])` (batch names are list, would throw error; result is not used)."""
        input_data = train_batch[0]
        self.mlp_kwargs = dict(mlp_type=self.cfg.mlp_type, model_type=self.cfg.mlp_type, output_type="occ",
                               mlp_dims=self.cfg.mlp_dims, out_size=1, out_act="sigmoid")
        t = torch.randint(0, high=self.diff.num_timesteps, size=(input_data.shape[0],)).long().to(self.device)
        loss_terms = self.diff.training_losses(self.model, input_data * self.cfg.normalization_factor, t, self.mlp_kwargs,
                                               self.logger, model_kwargs=None)
        loss_mse = loss_terms["loss"].mean()
        self.log("train_loss", loss_mse)
        return loss_mse

    def training_epoch_end(self, outputs) -> None:
        epoch_loss = sum(output["loss"] for output in outputs) / len(outputs)
        self.log("epoch_loss", epoch_loss)
        # Official every 100 epoch: ddim sample 4 samples → marching cubes → pyrender render → wandb (for visualization), remove (adapt to 4)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["rng_state"] = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                                       cuda=torch.cuda.get_rng_state_all())

    def on_train_start(self):
        """Known issue in torch 1.12.0: Lightning transfers entire Adam state to GPU during continued training, including state["step"],
        and for AdamW with capturable=False, the step must raise an error on CPU at the first training step; here, the step is moved back to CPU (value unchanged, only storage location changed)."""
        for opt in self.trainer.optimizers:
            for stt in opt.state.values():
                if torch.is_tensor(stt.get("step")) and stt["step"].is_cuda:
                    stt["step"] = stt["step"].cpu()

    def on_load_checkpoint(self, checkpoint):
        r = checkpoint.get("rng_state")
        if r:
            random.setstate(r["python"]); np.random.set_state(r["numpy"]); torch.set_rng_state(r["torch"])
            try:
                torch.cuda.set_rng_state_all(r["cuda"])
            except Exception as ex:                                # when swapping cards
                print("cuda rng not recovered: ", ex, flush=True)


class LastEvery(pl.Callback):
    """Write last.ckpt atomically once per epoch (first write as .tmp then rename; includes all training state from Lightning + random numbers added by on_save_checkpoint)."""

    def __init__(self, path, every):
        self.path, self.every = Path(path), every

    def on_train_epoch_end(self, trainer, pl_module):
        if (trainer.current_epoch + 1) % self.every == 0:
            self.path.parent.mkdir(parents=True, exist_ok=True); tmp = self.path.with_suffix(".tmp")
            trainer.save_checkpoint(str(tmp)); os.replace(tmp, self.path)


class Pace(pl.Callback):
    """Only print progress (step, epoch, wall time, s/step, latest loss) for monitoring; do not affect training."""

    def __init__(self, every=1000):
        self.every, self.t0, self.s0 = every, None, None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        g = trainer.global_step
        if self.t0 is None:
            self.t0, self.s0 = time.time(), g
        elif g % self.every == 0:
            dt = time.time() - self.t0; loss = outputs["loss"].item() if isinstance(outputs, dict) else float("nan")
            print(json.dumps(dict(t=time.strftime("%F %T"), step=g, epoch=trainer.current_epoch, s_per_step=round(dt / max(g - self.s0, 1), 4),
                                  loss=round(loss, 6), finite=bool(np.isfinite(loss)))), flush=True)


def build_model(args):
    """official stage2.py: mlp = ResnetFC(d_in=3, d_latent=0, d_out=1); one token per tensor in state_dict."""
    mlp = ResnetFC(d_in=3, d_latent=0, d_out=1)
    state_dict = mlp.state_dict()
    layers, layer_names = [], []
    for l in state_dict:
        layers.append(np.prod(state_dict[l].shape)); layer_names.append(l)
    trans_kwargs = dict(n_embd=args.n_embed, n_layer=args.n_layers, n_head=args.n_heads, split_policy=args.split_policy,
                        use_global_residual=args.use_global_residual, condition=args.condition)
    return Transformer(layers, layer_names, **trans_kwargs).cuda(), int(sum(layers))


def mlp_kwargs_of(args):
    return dict(mlp_type=args.mlp_type, model_type=args.mlp_type, output_type="occ", mlp_dims=args.mlp_dims, out_size=1, out_act="sigmoid")


# ------------------------------------------------------------------------------------------------ train
def cmd_train(a):
    from pytorch_lightning.loggers import CSVLogger
    run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
    args = make_args(epochs=a.epochs, output_dir=run, seed=a.seed)
    pl.seed_everything(args.seed)                                 # Adapt 7
    uids = train_lists(a.split)[a.anat]
    if a.exclude_file:                                             # Stage 1 cases failing after retry (record per case in EXPERIMENT_LOG)
        bad = set(Path(a.exclude_file).read_text().splitlines()); uids = [u for u in uids if u not in bad]
    if a.limit:
        uids = uids[: a.limit]
    if not uids:
        raise ValueError(f"No training examples for {a.anat}")
    t0 = time.time()
    ds = ArborWeightDataset(a.anat, a.stage1, uids)
    print(f"{a.anat}: {len(ds)} Example Stage 1 weight loading {time.time() - t0:.1f} s", flush=True)
    model, D = build_model(args)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=args.pin_mem,
                                         drop_last=False, prefetch_factor=2,          # Official stage2.py with same parameters (no shuffle, Lightning DDP injected)
                                         persistent_workers=True)   # For efficiency (officially, 4 workers are restarted per epoch; small anatomy requires only a few steps per epoch, with overhead approximately 2 s/epoch)
    input_data = next(iter(loader))[0]
    print("Input data shape, min, max:", input_data.shape, input_data.min(), input_data.max(), flush=True)
    diffuser = TrainerArbor(model, ds, None, None, mlp_kwargs_of(args), input_data.shape, args.method, args)
    meta = dict(anat=a.anat, n_cases=len(ds), n_params_inr=D, n_params_diffusion=int(sum(p.numel() for p in model.parameters())),
                uids_sha256=hashlib.sha256("\n".join(uids).encode()).hexdigest(), stage1=str(a.stage1), args={k: str(v) for k, v in vars(args).items()},
                steps_per_epoch=int(np.ceil(len(ds) / args.batch_size)), host=os.uname().nodename, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                pid=os.getpid(), started=time.strftime("%F %T"), resume=bool(a.resume))
    (run / ("meta_resume.json" if a.resume else "meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    (run / "uids.txt").write_text("\n".join(uids) + "\n")
    last_saver = LastEvery(run / "ckpt" / "last.ckpt", a.save_every)   # Lightning 1.7's save_last ignores every_n_epochs and saves 0.5 GB every epoch
    snap_saver = ModelCheckpoint(dirpath=run / "snap", filename="ep{epoch:05d}", save_on_train_epoch_end=True,
                                 every_n_epochs=a.snap_every, save_top_k=-1, auto_insert_metric_name=False)
    os.environ.setdefault("MASTER_PORT", str(a.port))
    trainer = pl.Trainer(
        accelerator="gpu", devices=1, max_epochs=args.epochs, precision=32,
        strategy=pl.strategies.ddp.DDPStrategy(find_unused_parameters=False, process_group_backend="nccl"),
        gradient_clip_val=2.0, logger=CSVLogger(str(run), name="csv"), default_root_dir=str(run),
        callbacks=[last_saver, snap_saver, pl.callbacks.LearningRateMonitor(logging_interval="epoch"), Pace(a.pace_every)],
        num_sanity_val_steps=0, limit_val_batches=0, accumulate_grad_batches=args.accum_iter, enable_progress_bar=False,
        log_every_n_steps=a.log_every)
    ck = None
    if a.resume:
        ck = str(run / "ckpt" / "last.ckpt")
        assert Path(ck).exists(), ck
    t1 = time.time()
    trainer.fit(diffuser, loader, ckpt_path=ck)
    dt = time.time() - t1
    trainer.save_checkpoint(str(run / "final.ckpt"))
    done = dict(finished=time.strftime("%F %T"), wall_sec=round(dt, 1), global_step=int(trainer.global_step), epoch=int(trainer.current_epoch))
    (run / ("done_resume.json" if a.resume else "done.json")).write_text(json.dumps(done, ensure_ascii=False))
    print("done", done, flush=True)


# ------------------------------------------------------------------------------------------------ sample
def load_diffuser(run, ckpt):
    meta = json.loads((Path(run) / "meta.json").read_text())
    args = make_args(output_dir=Path(run))
    model, D = build_model(args)
    diffuser = TrainerArbor(model, None, None, None, mlp_kwargs_of(args), (1, D), args.method, args)
    ck = torch.load(ckpt, map_location="cpu")
    diffuser.load_state_dict(ck["state_dict"])
    diffuser = diffuser.cuda().eval()
    return diffuser, meta, args, int(ck.get("global_step", -1)), int(ck.get("epoch", -1))


@torch.no_grad()
def decode_grid(weights, args, N):
    """official generate_mlp_from_weights → [-1, 1]³ upper N³ grid (same as official run_marching_cubes linspace) → sigmoid > 0.5."""
    mlp = generate_mlp_from_weights(weights.float().cpu(), mlp_kwargs_of(args)).cuda().eval()
    x = torch.linspace(-1, 1, N, device="cuda")
    out = torch.empty(N ** 3, dtype=torch.bool, device="cuda")
    for s0 in range(0, N ** 3, CHUNK):
        idx = torch.arange(s0, min(s0 + CHUNK, N ** 3), device="cuda")
        i = torch.div(idx, N * N, rounding_mode="floor"); r = idx - i * N * N; j = torch.div(r, N, rounding_mode="floor"); k = r - j * N
        p = torch.stack([x[i], x[j], x[k]], 1)
        out[s0:s0 + len(idx)] = mlp(p).sigmoid().squeeze(-1) > 0.5
    return out.view(N, N, N).cpu().numpy()


def cmd_sample(a):
    run = Path(a.run); out = Path(a.out); (out / "masks").mkdir(parents=True, exist_ok=True)
    diffuser, meta, args, gstep, ep = load_diffuser(run, a.ckpt)
    anat = meta["anat"]; uids = (run / "uids.txt").read_text().splitlines()
    stage1 = a.stage1 or Path(meta["stage1"])
    lengths = np.array([2.0 / float(torch.load(stage1 / "weights" / f"{u}.pth", map_location="cpu")["scale"]) for u in uids])
    sp = EXPORT_SPACING[anat]
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    xs = []
    t0 = time.time()
    for b0 in range(0, a.n, a.batch):
        b = min(a.batch, a.n - b0)
        xs.append(diffuser.diff.ddim_sample_loop(diffuser.model, (b, diffuser.image_size[1])).float().cpu())   # official calc_metrics sync call
    X = torch.cat(xs) / args.normalization_factor
    t_samp = time.time() - t0
    torch.save(dict(sample=X, ckpt=str(a.ckpt), global_step=gstep, epoch=ep, seed=a.seed), out / f"weights_s{a.seed}.pth")
    rng = np.random.RandomState(a.seed)
    rows = []
    for i in range(len(X)):
        t1 = time.time()
        L = float(lengths[rng.randint(len(lengths))])
        N = int(round(L / sp)) + 1
        P = decode_grid(X[i], args, N)
        nz = np.argwhere(P)
        if len(nz):
            lo = np.maximum(nz.min(0) - 1, 0); hi = np.minimum(nz.max(0) + 2, N)
            P = P[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        sid = f"{anat}_s{a.seed}_{i:04d}"
        f = out / "masks" / f"{sid}.npz"; tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, bits=np.packbits(P.ravel()), shape=np.array(P.shape), spacing=np.array([sp, sp, sp], np.float64),
                 length_mm=np.float64(L), grid_n=np.int64(N))
        tmp.replace(f)
        rows.append(dict(sid=sid, anat=anat, length_mm=round(L, 3), grid_n=N, spacing=sp, shape=list(P.shape), fg=int(P.sum()),
                         w_absmax=float(X[i].abs().max()), finite=bool(torch.isfinite(X[i]).all()), decode_sec=round(time.time() - t1, 2)))
    with open(out / "samples.jsonl", "a") as fh:
        for r in rows:
            fh.write(json.dumps(dict(r, ckpt=str(a.ckpt), global_step=gstep, epoch=ep, seed=a.seed), ensure_ascii=False) + "\n")
    print(json.dumps(dict(n=len(X), sample_sec=round(t_samp, 1), nonempty=sum(r["fg"] > 0 for r in rows),
                          fg_median=float(np.median([r["fg"] for r in rows]))), ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("train")
    p.add_argument("--split", type=Path, default=SPLIT_JSON)
    p.add_argument("--anat", required=True, choices=list(EXPORT_SPACING)); p.add_argument("--stage1", required=True)
    p.add_argument("--run", required=True); p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--limit", type=int, default=0, help="Use only the first N cases (small batch)"); p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"]); p.add_argument("--port", type=int, default=29600)
    p.add_argument("--save-every", type=int, default=50); p.add_argument("--snap-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50); p.add_argument("--exclude-file", default=None)
    p.add_argument("--pace-every", type=int, default=1000)
    p = sp.add_parser("sample")
    p.add_argument("--stage1", type=Path, help="Override the stage-one directory after moving a run")
    p.add_argument("--run", required=True); p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=0); p.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    {"train": cmd_train, "sample": cmd_sample}[a.cmd](a)


if __name__ == "__main__":
    main()
