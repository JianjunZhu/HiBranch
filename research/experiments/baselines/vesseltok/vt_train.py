#!/usr/bin/env python3
"""B1 VesselTok 训练入口（EXPERIMENT_LOG §82.42.2，路径 B）。不改 `third_party/vessel_tok` 的任何文件，
训练循环、模型、损失、优化器、学习率表、检查点选择全部调用其原函数（`train_val.train_model`）；
本脚本只做下面几处适配（都在运行时、都在本文件里）：

  1. 数据集：`MixBankDataset` 继承其 `AbstractVesselDataset`，只换「读哪些 vtp」与「类别号」两件事。
     其类别号从文件名前缀解析，只认 8 个上游数据集名（environment_setup.get_label_from_cateogory_name），
     混合库 21 个数据集名会抛 ValueError；这里改为按 uid 查 7 类解剖编号。Stage-1 的编码、解码、损失都不读类别号。
     占据监督走其 `use_precomputed_gt_distance: True` 分支（vt_prep.py 生成的真实管腔缓存）；增广关
     （发布版在「预计算 + 增广」下取不存在的切向列而崩，见 third_party/vessel_tok_MODIFICATIONS.md）。
  2. 配置：其每个模块 import 时都调 `load_config()` 读 sys.argv 里的 OmegaConf dotlist；本脚本先解析自己的参数，
     再把 sys.argv 换成 dotlist，然后才 import 其模块，保证所有模块看到同一份配置。上游写死的 /mnt、upstream-user-home 路径全部覆盖。
  3. 重评估：其 `sample_intermediate_pc` 每 save_every 个 epoch 先在最后一个 val batch 上做 512³ 解码与打分
     （选 best_model.pth 的唯一依据），**再把最后一个 train batch 也做 512³ 解码存成 vtp**（只作可视化，
     不打分、不影响权重与选择）。后者 `grid_pts.expand(bs, …).to(device)` 会在显存里实化 bs × 1.34 亿 × 3 个浮点
     （Train 4505 例时最后一批 25 例 ≈ 40 GB），在共用卡上会 OOM。这里换成只做 val 那一半的同名函数，val 部分逐行照抄。
  4. 缺省打 vt_fast.py 的两处只改速度与显存、不改数学的替换（批量 FPS、SDPA 注意力；--no-fast 关），理由与等价核对见该文件。
  5. 可续训检查点：其 train_model 只在 epoch % save_every == 0 时存检查点（500 epoch ≈ 共享卡上 1 天以上），共享卡显存波动
     一旦 OOM 会丢大量进度。这里在构造时记下其 AdamW 与 CosineAnnealingLR 对象，借其每个 epoch 末尾那次 wandb.log 调用
     （wandb 已关，原本是空操作），每 --resume-every 个 epoch 原子地写 resume_latest.pth：格式与其 save_im_model_and_optimizer
     相同（model / optimizer / scheduler state_dict、epoch、best_cl_dice），写的位置也与其自身存检查点相同（scheduler.step 之前），
     故其 resume_ckpt 机制可直接续训；best_cl_dice 取本脚本在其重评估里记下的最大值（与其局部变量同值）。不改训练数学。
  6. 选卡与显存先占：共享卡上显存随时被别的任务吃满（本任务第一次正式启动在载完数据 20 分钟后 model.to(cuda) 即 OOM）。
     **import torch 之前**在 --gpus（缺省 4–7）里选卡、设 CUDA_VISIBLE_DEVICES（先挑本任务 vt_train 进程少的，再挑空闲多的）；
     CUDA 初始化后断言只见 1 张卡且 uuid 就是选定的那张，再用一次 torch.empty 占住 --reserve-gib（缓存分配器保留，不还给驱动）；
     被别人抢先就 60 s 后原地重新执行（同一 PID）重新选卡。（第一版在 import 之后才设环境变量，实际落在物理 0 号卡，已停、已改。）
     重评估里不再调 torch.cuda.empty_cache()（只影响显存是否还给驱动，不影响计算）。
     载数据：每个 vtp 只读一次（其 bootstrap 读三次，对象相同），占据缓存用 4 线程读（逐文件做法与其相同）。
  7. 可选「输入加半径通道」敏感性（--radius-channel）：点云第 4 列放归一化管腔半径（r / 尺度，与 load_scaled_vtp
     缩放 avg_radius 同口径），模型见 vt_model_r.py（其 PointEmbed 之外加零初始化的半径傅立叶嵌入，解码端不变）。默认关。

  8. 容量档（§82.42.59，2026-10-15）：--model-type 选其仓库自带的 kl_d256_m512_l{1,2,4,8,16}（缺省 l4 = 原行为）。

用法：python vt_train.py --arm main_b02 --band b02 --epochs 3000 [--mini N_TRAIN] [--resume resume_latest.pth] [--gpus 4,5,6,7] [--model-type kl_d256_m512_l4]
须在 conda 环境 vesseltok 中运行；卡由本脚本自己选（见第 6 条；调用方设的 CUDA_VISIBLE_DEVICES 会被覆盖，要限定用 --gpus）。单卡；其仓库没有多卡训练。
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

# 路径缺省值不变；另一台机器上用环境变量 ARBOR_ROOT / VT_DATA 指到同步过去的副本（§82.42.38 整改二，a6000）
ROOT = Path(os.environ.get("ARBOR_ROOT", Path(__file__).resolve().parents[3]))
VT = ROOT / "third_party" / "vessel_tok"
DATA = Path(os.environ.get("VT_DATA", "data/vesseltok_mix"))
ANAT_ORDER = ["airway", "pulmonary", "cerebral", "coronary", "liver", "aorta", "mesenteric"]
MODEL_TYPES = [f"kl_d256_m512_l{c}" for c in (1, 2, 4, 8, 16)]     # §82.42.59：只换 latent_dim，均为其仓库已注册的模型名


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, help="运行名（决定 runs/<arm>/ 下的检查点与可视化目录）")
    p.add_argument("--band", choices=["b02", "b05"], default=None, help="近表面抖动档（缓存目录 cache_<band>）；--target real 时必填")
    p.add_argument("--target", choices=["real", "paper"], default="real",
                   help="real（缺省，原行为）：路径 B，真实管腔预计算缓存；paper（§82.42.38 整改二）：论文 / 官方缺省——"
                        "use_precomputed_gt_distance=false，监督与采样全部由其 AbstractVesselDataset.__getitem__ 在线调 "
                        "sampling_utils.surface_occupancy_sampling 给出（中心线点 25% + 中心线点加 N(0, surface_band²) 25% + "
                        "均匀 50%；标签 = 到中心线图距离 ≤ occupancy_radius 0.016），不读任何缓存；挑检查点的真值由其 "
                        "ReconstructionMetricMediator._build_ground_truth_field 自建（512³、d ≤ 0.016 的伪半径管）")
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--save-every", type=int, default=500, help="其配置缺省 500：每 500 epoch 存检查点并做 512³ 重评估")
    p.add_argument("--num-workers", type=int, default=4, help="其配置缺省 4")
    p.add_argument("--batch-size", type=int, default=32, help="其配置缺省 32")
    p.add_argument("--train-list", type=Path, default=DATA / "lists/train.txt")
    p.add_argument("--val-list", type=Path, default=None,
                   help="缺省：real → lists/val32.txt；paper → lists/train32_paper.txt（从 Train 取的 32 例）")
    p.add_argument("--mini", type=int, default=0, help="小批量：等距取 N−1 例 + 锚点最多的 1 例")
    p.add_argument("--resume", default=None, help="续训：检查点文件名（在 runs/<arm>/ckpt/... 下），交给其 resume_ckpt")
    p.add_argument("--radius-channel", action="store_true")
    p.add_argument("--model-type", default="kl_d256_m512_l4", choices=MODEL_TYPES,
                   help="其模型注册名（vessel_tok.py 自带）。缺省 kl_d256_m512_l4 = 原行为（每例潜码 512 × 4）；"
                        "§82.42.59 容量档只换潜码通道数 latent_dim（其仓库「Ablation on Channel dimensions」那一组：l1 / l2 / l8 / l16），"
                        "宽度 256、令牌数 512 与其余一切不变")
    p.add_argument("--no-fast", action="store_true", help="不打 vt_fast 的两处等价替换（批量 FPS、SDPA 注意力）")
    p.add_argument("--gpu", default=None, help="CUDA device to expose (default: respect CUDA_VISIBLE_DEVICES)")
    p.add_argument("--resume-every", type=int, default=20,
                   help="每 N 个 epoch 另存一份可续训检查点 resume_latest.pth（其自身只每 save_every 个 epoch 存一次）")
    return p.parse_args()


A = parse()
PAPER = A.target == "paper"
if PAPER:
    assert A.band is None and not A.radius_channel, "--target paper 只有官方缺省一档（surface_band 0.05），不带 --band / --radius-channel"
else:
    assert A.band is not None, "--target real 须给 --band"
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
    """与其 CombinedCenterlineDataset 同构；只换文件清单与类别号（见模块说明第 1 条）。"""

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
                scale = float(max(b[1] - b[0], b[3] - b[2], b[5] - b[4]) / 2.0)   # 同 load_scaled_vtp
                self._rnorm[f] = torch.as_tensor(np.asarray(m.point_data["radius"], np.float64) / scale,
                                                 dtype=torch.float32)

    def get_category_label_from_filename(self, filename):
        return self._cat[os.path.basename(filename)]

    # 以下三个只改「读几次」：其 bootstrap 对每个 vtp 各 load_scaled_vtp 一次建三张表，这里读一次、三表共用同一对象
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
        """逐文件做法与其 AbstractVesselDataset.build_precomputed_df_cache 相同（拷贝成 torch 张量、标签 = sdf ≤ 0），4 线程并行读。"""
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
    """其 sample_intermediate_pc 的 val 一半（逐行照抄，只去掉两次 empty_cache，见模块说明第 6 条）；train 一半只作可视化，删去（第 3 条）。"""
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
    print(f"[显存] epoch {epoch}：峰值已分配 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB，"
          f"峰值保留 {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB；{time.strftime('%m-%d %H:%M:%S')}", flush=True)
    return val_metric_dict


_CAP = {"opt": None, "sched": None, "model": None, "epoch": 0, "best": 0.0}


class _CapAdamW(torch.optim.AdamW):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); _CAP["opt"] = self


class _CapCosine(TV.CosineAnnealingLR):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); _CAP["sched"] = self


def _epoch_end_hook(*a, **k):
    """其每个 epoch 末尾调一次 wandb.log（scheduler.step 之前）；这里计 epoch，并按 --resume-every 存可续训检查点。"""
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
        # 小批量：清单按数据集分组，等距取 N−1 例跨各数据集，外加锚点最多的一例（测最坏情况的显存）
        na = json.loads((DATA / "lists/n_anchor.json").read_text())
        big = max(tr, key=lambda u: na[u])
        step = max(1, len(tr) // (A.mini - 1))
        tr = sorted(set(tr[::step][:A.mini - 1]) | {big})
        print(f"小批量 train {len(tr)} 例（含锚点最多的 {big}，{na[big]} 个）", flush=True)
    if PAPER:
        # 论文 / 官方缺省：配置文件里的值原样使用，这里只核对没被改动；真值由其 mediator 自建，不需要缓存
        assert float(cfg.im_configs.dataset.surface_band) == 0.05 and float(cfg.im_configs.training.occupancy_radius) == 0.016
        assert int(cfg.im_configs.dataset.sampling_points) == 2048 and not cfg.im_configs.training.use_precomputed_gt_distance
        assert not cfg.im_configs.training.use_data_augmentation and not cfg.im_configs.training.use_eager
        assert set(va) <= set(read_list(DATA / "lists/train.txt")), "paper 臂挑检查点的例必须全在 Train 里"
    else:
        gt = DATA / "gt_real/occupancy/resolution_512"
        miss = [u for u in va if not (gt / f"{STEMS[u]}.nii.gz").is_file() or not (gt / f"{STEMS[u]}_pc.npy").is_file()]
        assert not miss, f"val 真值缺 {len(miss)} 例：{miss[:3]}"
        cache = Path(cfg.setup.MC_MESH_PATH) / "occupancy/resolution_512/sampled_points"
        miss = [u for u in tr + va if not (cache / f"{STEMS[u]}.npz").is_file()]
        assert not miss, f"占据缓存缺 {len(miss)} 例：{miss[:3]}"
    RUN.mkdir(parents=True, exist_ok=True)
    meta = dict(arm=A.arm, target=A.target, model_type=A.model_type, val_list=str(A.val_list), band=A.band, epochs=A.epochs, save_every=A.save_every, n_train=len(tr), n_val=len(va),
                radius_channel=A.radius_channel, resume=A.resume, mini=A.mini, fast=not A.no_fast, dotlist=DOT,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), gpu_free_before_mib=free0, pid=os.getpid(),
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (RUN / f"launch_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))

    # 以下照其 train_val.main()：固定种子 → wandb（关）→ 打印配置 → 建模 → 训练
    set_reproducible_seed(42)
    import wandb
    from omegaconf import OmegaConf
    wandb.init(name=f"mixbank_{A.arm}", project=cfg.im_configs.wandb.wandb_project, mode="disabled",
               dir=str(RUN), resume="allow" if A.resume else None)
    print(OmegaConf.to_yaml(cfg), flush=True)
    patched = [] if A.no_fast else vt_fast.install(VTM)
    print(f"运行时等价替换：{patched or '无'}", flush=True)
    model = build_model(A.radius_channel)
    assert A.radius_channel or model.num_latents == 512 and model.proj.in_features == int(A.model_type.rsplit("_l", 1)[1]), A.model_type
    print(f"参数量 {sum(p.numel() for p in model.parameters()):,}", flush=True)
    device = torch.device("cuda")
    t1 = time.time()
    train_ds = MixBankDataset(cfg, "train", tr, A.radius_channel)
    val_ds = MixBankDataset(cfg, "val", va, A.radius_channel)
    print(f"数据集就绪：train {len(train_ds)}，val {len(val_ds)}，载入 {time.time()-t1:.0f}s", flush=True)
    TV.sample_intermediate_pc = sample_val_only
    _CAP["model"] = model
    if A.resume:                                                     # 续训：epoch 计数与 best 从检查点接上
        from implicit_fn_attempt.im_training.train_utils import get_checkpoint_dir
        c = torch.load(os.path.join(get_checkpoint_dir(cfg), A.resume), map_location="cpu", weights_only=False)
        _CAP["epoch"] = int(c["epoch"]); _CAP["best"] = float(c.get("best_cl_dice", 0.0)); del c
    TV.torch.optim.AdamW = _CapAdamW
    TV.CosineAnnealingLR = _CapCosine
    TV.wandb.log = _epoch_end_hook
    TV.train_model(model, A.epochs, device, make_loader(train_ds, True), make_loader(val_ds, False, nw=min(2, A.num_workers)), cfg=cfg)
    print(f"[显存] 全程峰值已分配 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB，"
          f"峰值保留 {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
    print(f"训练结束，总耗时 {(time.time()-t0)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
