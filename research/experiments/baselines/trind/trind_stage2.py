#!/usr/bin/env python3
"""§82.42.85 TrIND 官方 Stage 2（INR 权重空间扩散）在本项目数据上的驱动：每解剖一个无条件模型。

官方代码 third_party/trind @ 25651a3（MIT）的 src/ 一字不改，全部从官方模块导入：
  DiffusionTrainer（src/trainer.py）、Transformer（src/transformer.py）、ResnetFC（src/models.py）、
  flatten_mlp_params / get_mlp_params_as_matrix / generate_mlp_from_weights（src/utils.py）、GaussianDiffusion（经 DiffusionTrainer）。
本文件 = 官方 stage2.py 的 run() 加必要适配。超参数（DEFAULTS）逐项抄官方 stage2.py 的 argparse 缺省，
只有两项按论文（paper.pdf 第 3 节 Implementation Details）改：timesteps 500 → 1000、scheduler_step 100 → 200。

与官方 stage2.py 的差别（只有这些；编号同 EXPERIMENT_LOG §82.42.85「Stage 2 必要适配」）：
  1. 数据：读本项目 Stage 1 权重（trind_fit.py 的 weights/<uid>.pth 里的 state_dict）代替作者本机硬编码路径的 VascWeightDataset；
     __getitem__ 返回与官方相同的五元组 (w, w, w, matrix, name)，name = "<解剖>_data<序号>"。
  2. 官方 stage2.py 跑不起来的 bug 的最小修补：补导入 Transformer；cfg → args；method → "trind"；
     training_step 对整批名字（list）调 .split 会抛错、得到的 shape_id 也没被用 → 子类里删这一行，其余逐行同官方。
  3. 不做验证（官方每 100 epoch 在作者 val split 上算 MMD / COV / 1-NNA；本项目不得用 Val 选择）→ 不传验证集，
     不存按 val 指标挑的 best-val-* 检查点；取第 6000 epoch 的最终模型。
  4. 不做可视化：官方 training_epoch_end 每 100 epoch 采 4 个样本、pyrender 渲染、传 wandb → 只保留 epoch_loss 记录。
  5. wandb → 关闭（WANDB_MODE=disabled），改用 Lightning CSVLogger。
  6. 存盘：每 50 epoch 存 last（官方每 epoch），另每 1000 epoch 留快照；检查点另含随机数状态，续训时恢复。
  7. pl.seed_everything(seed)（官方 --seed 1997 未接入）。
  8. 单卡 DDPStrategy（与官方相同的 Lightning 策略对象，单卡时也注入 shuffle 的 DistributedSampler）；MASTER_PORT 显式指定。
  9. 效率与 bug（不改数学）：DataLoader persistent_workers=True；torch 1.12.0 续训时 AdamW 的 state["step"] 被搬上 GPU 触发断言 → on_train_start 放回 CPU；
     save_hyperparameters 不把训练集对象与模型写进检查点；Pace 回调只打印进度。

子命令
  train   --anat <解剖> --stage1 <Stage 1 臂目录> --run <输出目录> [--epochs 6000] [--limit N] [--resume]
  sample  --run <输出目录> --ckpt <检查点> --n <个数> --out <目录> [--seed S] [--batch B]
          → out/weights_s<seed>.pth（展平权重，同官方 sample_x_0s.pth）、out/masks/<anat>_s<seed>_<i>.npz（bits / shape / spacing，
            同 g0_common.save_mask，gen_eval measure 可读）、out/samples.jsonl（逐样本元数据）。
须在 conda 环境 trind（python 3.8、torch 1.12.0+cu113、pytorch-lightning 1.7.5）中运行。只读 Train（G1 训练集），不读 Val / Test。
"""
import argparse, hashlib, json, os, random, sys, time
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")                # 官方 stage2.py 同设
os.environ["WANDB_MODE"] = "disabled"                             # 适配 5
ROOT = Path(__file__).resolve().parents[3]
TRIND = ROOT / "third_party/trind"
os.environ.setdefault("TORCH_HOME", str(ROOT / "outputs/baselines/trind_logs/torch_home"))   # 共享缓存的 Inception 权重是截断文件（MANIFEST）
sys.path.insert(0, str(TRIND))

import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402
import pytorch_lightning as pl                                    # noqa: E402
from pytorch_lightning.callbacks import ModelCheckpoint           # noqa: E402
from torch.utils.data import Dataset                              # noqa: E402

from src.models import ResnetFC                                   # noqa: E402
from src.trainer import DiffusionTrainer                          # noqa: E402
from src.transformer import Transformer                           # noqa: E402（官方 stage2.py 漏了这行导入，适配 2）
from src.utils import flatten_mlp_params, get_mlp_params_as_matrix, generate_mlp_from_weights   # noqa: E402

from train_lists import SPLIT_JSON, train_lists
# 官方 stage2.py argparse 缺省（逐项抄录；行尾注明论文改值）
DEFAULTS = dict(
    batch_size=8, dset_name="vasc", epochs=6000, accum_iter=1, ckpt_path=None, weight_decay=5e-5, lr=1e-3, nsample=10000,
    seed=1997, test_only=False, num_workers=4, pin_mem=False, beta_schedule="linear", test_sample_mult=1.1, augment="",
    augment_amount=0.0,
    timesteps=1000,            # 官方缺省 500；论文「1k diffusion time-steps」
    scheduler_step=200,        # 官方缺省 100；论文「0.9 × α decay per 200 epoch」
    sampling="ddim", num_points=5000, mlp_dims=128, mlp_type="mlp", d_hidden=128, n_blocks=5, n_embed=128, n_layers=4, n_heads=4,
    condition="no", split_policy="layer_by_layer", use_global_residual=False, model_mean_type="START_X",
    model_var_type="FIXED_LARGE", loss_type="MSE", method="trind",   # method：官方未定义（适配 2）
)
# 导出：每解剖训练集逐例最小体素间距的中位数（mm），§82.42.85 预登记
EXPORT_SPACING = dict(airway=0.625, cerebral=0.469, pulmonary=0.762, coronary=0.350, liver=0.700, aorta=1.500, mesenteric=0.700)
CHUNK = 1 << 18


def make_args(**over):
    d = dict(DEFAULTS); d.update(over)
    return Namespace(**d)


# ------------------------------------------------------------------------------------------------ 适配 1：数据
class ArborWeightDataset(Dataset):
    """官方 VascWeightDataset 的 __getitem__ 逐行同（augment 为空时 get_weights 原样返回）；只换数据来源。"""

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


# ------------------------------------------------------------------------------------------------ 适配 2 / 4 / 6
class TrainerArbor(DiffusionTrainer):
    def save_hyperparameters(self, *args, **kwargs):
        """官方 __init__ 里的 self.save_hyperparameters() 会把整个训练集对象（全部 Stage 1 权重，肺约 1 GB）和模型一起写进每个检查点；
        这里只忽略这几个对象（cfg 等照存），不影响训练（适配 6 的存盘部分）。"""
        import inspect
        kwargs.setdefault("ignore", ["model", "train_dt", "val_dt", "test_dt"])
        kwargs.setdefault("frame", inspect.currentframe().f_back)
        return super().save_hyperparameters(*args, **kwargs)

    def training_step(self, train_batch, batch_idx):
        """官方 DiffusionTrainer.training_step 逐行照抄，只删去 `shape_id = int(name.split("_data")[-1])`（整批名字是 list，会抛错；结果未被使用）。"""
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
        # 官方此后每 100 epoch：ddim 采 4 个样本 → marching cubes → pyrender 渲染 → wandb（只为可视化），删去（适配 4）

    def on_save_checkpoint(self, checkpoint):
        checkpoint["rng_state"] = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                                       cuda=torch.cuda.get_rng_state_all())

    def on_train_start(self):
        """torch 1.12.0 已知问题：续训时 Lightning 把 Adam 状态整体搬上 GPU，连 state["step"] 也搬了，
        而 capturable=False 的 AdamW 断言 step 必须在 CPU → 续训第一步就抛错。这里把 step 放回 CPU（数值不变，只是存放位置）。"""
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
            except Exception as ex:                                # 换卡数时
                print("cuda rng 未恢复：", ex, flush=True)


class LastEvery(pl.Callback):
    """每 every 个 epoch 原子地写一次 last.ckpt（先写 .tmp 再改名；含 Lightning 的全部训练状态 + on_save_checkpoint 加的随机数）。"""

    def __init__(self, path, every):
        self.path, self.every = Path(path), every

    def on_train_epoch_end(self, trainer, pl_module):
        if (trainer.current_epoch + 1) % self.every == 0:
            self.path.parent.mkdir(parents=True, exist_ok=True); tmp = self.path.with_suffix(".tmp")
            trainer.save_checkpoint(str(tmp)); os.replace(tmp, self.path)


class Pace(pl.Callback):
    """只打印进度（步数、epoch、墙钟、s/步、最近损失），供监察；不影响训练。"""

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
    """官方 stage2.py：mlp = ResnetFC(d_in=3, d_latent=0, d_out=1)；按 state_dict 每个张量一个 token。"""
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
    pl.seed_everything(args.seed)                                 # 适配 7
    uids = train_lists(a.split)[a.anat]
    if a.exclude_file:                                             # Stage 1 重试后仍失败的病例（逐例记入 EXPERIMENT_LOG）
        bad = set(Path(a.exclude_file).read_text().splitlines()); uids = [u for u in uids if u not in bad]
    if a.limit:
        uids = uids[: a.limit]
    if not uids:
        raise ValueError(f"No training examples for {a.anat}")
    t0 = time.time()
    ds = ArborWeightDataset(a.anat, a.stage1, uids)
    print(f"{a.anat}：{len(ds)} 例 Stage 1 权重读入 {time.time() - t0:.1f} s", flush=True)
    model, D = build_model(args)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=args.pin_mem,
                                         drop_last=False, prefetch_factor=2,          # 官方 stage2.py 同参数（无 shuffle，Lightning DDP 注入）
                                         persistent_workers=True)   # 只为效率（官方每个 epoch 重开 4 个 worker；小解剖一个 epoch 只有几步，开销约 2 s/epoch）
    input_data = next(iter(loader))[0]
    print("Input data shape, min, max:", input_data.shape, input_data.min(), input_data.max(), flush=True)
    diffuser = TrainerArbor(model, ds, None, None, mlp_kwargs_of(args), input_data.shape, args.method, args)
    meta = dict(anat=a.anat, n_cases=len(ds), n_params_inr=D, n_params_diffusion=int(sum(p.numel() for p in model.parameters())),
                uids_sha256=hashlib.sha256("\n".join(uids).encode()).hexdigest(), stage1=str(a.stage1), args={k: str(v) for k, v in vars(args).items()},
                steps_per_epoch=int(np.ceil(len(ds) / args.batch_size)), host=os.uname().nodename, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                pid=os.getpid(), started=time.strftime("%F %T"), resume=bool(a.resume))
    (run / ("meta_resume.json" if a.resume else "meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    (run / "uids.txt").write_text("\n".join(uids) + "\n")
    last_saver = LastEvery(run / "ckpt" / "last.ckpt", a.save_every)   # Lightning 1.7 的 save_last 无视 every_n_epochs、每个 epoch 都写 0.5 GB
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
    print("完成", done, flush=True)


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
    """官方 generate_mlp_from_weights → [-1, 1]³ 上 N³ 规则网格（同官方 run_marching_cubes 的 linspace）→ sigmoid > 0.5。"""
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
        xs.append(diffuser.diff.ddim_sample_loop(diffuser.model, (b, diffuser.image_size[1])).float().cpu())   # 官方 calc_metrics 同调用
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
    p.add_argument("--limit", type=int, default=0, help="只用前 N 例（小批量）"); p.add_argument("--resume", action="store_true")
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
