"""§82.42.37 对比方法 B9 MedVAE（官方代码 third_party/MedVAE、官方权重）的公用部分：路径、名单、Test 硬拦截、读库掩膜。

只依赖 numpy，conda 环境 medvae（GPU 段）与 nnunet_v4（码流段）都能 import。不写库目录。
病例名单只从 configs/experiments/splits_v2.json 取（Train / Val）；Test 一律不读。

轴约定：库掩膜是 (z, y, x)。官方重建脚本 medvae3d_reconstruction_inference.py 把 SimpleITK 的 [D, H, W] 排成 [H, W, D]
再送模型（img.permute(1, 2, 0)），这里照做：送模型的张量 = 库掩膜.transpose(1, 2, 0)，解码后 transpose(2, 0, 1) 换回。
输入映射（预登记写死）：背景 → −1，前景 → +1（官方 loaders 的归一化值域 [−1, 1] 的两端）；阈值 = 值域中点 0。
填充：各轴补到 16 的倍数，补在末端，值 −1（官方 MVAERecon._process_3d 的同一做法，4× 与 8× 都用 16），解码后裁回。
"""
import fcntl, json, os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BANK = (Path(__file__).resolve().parents[3] / "data/mixed_bank_v1")
SPLITS = ROOT / "configs/experiments/splits_v2.json"
BL = ROOT / "outputs/baselines"
MV = BL / "medvae"                                   # 笔记、日志、选步长子集
WORK = BL / "medvae_work"                            # 潜张量、直方图
WEIGHTS = ROOT / "third_party/MedVAE_weights/model_weights"
MODELS = {"4x": dict(name="medvae_4_1_3d", cf=4, cfg=WEIGHTS / "medvae_4x1.yaml", ckpt=WEIGHTS / "vae_4x_1c_3D.ckpt", arm="medvae_4x_pre"),
          "8x": dict(name="medvae_8_1_3d", cf=8, cfg=WEIGHTS / "medvae_8x1.yaml", ckpt=WEIGHTS / "vae_8x_1c_3D.ckpt", arm="medvae_8x_pre"),
          # 臂 2：在本项目 Train 上微调 30 轮后的最后一轮权重（mv_ft_export.py 从官方训练产物 model.pt 导出；训练完才存在）
          "4x_ft": dict(name="medvae_4_1_3d", cf=4, cfg=WEIGHTS / "medvae_4x1.yaml", ckpt=MV / "ft/full/vae_4x_1c_3D_ft_last.ckpt", arm="medvae_4x_ft")}
PAD_K = 16
FG, BG, THR = 1.0, -1.0, 0.0
TAGS = ("q64", "q32", "q16", "q08", "q04", "q02")


def _split(split):
    if split not in ("Train", "Val"):
        raise SystemExit(f"拒绝读取划分 {split!r}：只用 Train / Val")
    sp = json.load(open(SPLITS, encoding="utf-8"))["datasets"]
    return [(ds, f"{ds}__{c.replace('/', '~')}") for ds, e in sp.items() for c in e[split]]


_TEST = None


def test_uids():
    global _TEST
    if _TEST is None:
        sp = json.load(open(SPLITS, encoding="utf-8"))["datasets"]
        _TEST = {f"{ds}__{c.replace('/', '~')}" for ds, e in sp.items() for c in e["Test"]}
    return _TEST


def assert_not_test(ids):
    bad = [u for u in ids if u in test_uids()]
    if bad:
        raise SystemExit(f"拒绝处理 Test 病例 {len(bad)} 例：{bad[:3]}")
    return list(ids)


def _first(split, n):
    ids = _split(split)
    return [x[1] for ds in sorted({d for d, _ in ids}) for x in [y for y in ids if y[0] == ds][:n]]


def uids_of(split):
    """val：Val 704 例；train：Train 4505 例；sel：选步长子集，与 rb_common.uids_of('sel') 同一表达式（= inr_codec.train20()）。"""
    if split == "val":
        out = [u for _, u in _split("Val")]
    elif split == "train":
        out = [u for _, u in _split("Train")]
    elif split == "sel":
        out = _first("Train", 2)[:20]
    else:
        raise SystemExit(split)
    return assert_not_test(out)


def load_mask(uid):
    assert_not_test([uid])
    d = np.load(BANK / f"{uid}.npz")
    shape = tuple(int(x) for x in d["crop_shape"])
    m = np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    return m, d["spacing"].astype(np.float64)


def grid_of(uid):
    assert_not_test([uid])
    d = np.load(BANK / f"{uid}.npz")
    return tuple(int(x) for x in d["crop_shape"]), tuple(float(x) for x in np.asarray(d["spacing"], np.float32))


def lat_shape(crop_shape, cf):
    """库裁剪框形状 (z, y, x) → 潜张量形状（模型轴序 [y, x, z]，各轴补到 16 的倍数后除以压缩倍数）。"""
    z, y, x = crop_shape
    return tuple((-(-n // PAD_K) * PAD_K) // cf for n in (y, x, z))


def append_jsonl(path, rec):
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); fcntl.flock(fh, fcntl.LOCK_UN)


def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if Path(path).is_file() else []


def dice(P, L):
    s = int(P.sum()) + int(L.sum())
    return 2.0 * int(np.logical_and(P, L).sum()) / s if s else 1.0


def save_mask(arm, uid, P):
    """eval_masks.py 的约定（bits = packbits、shape）；压缩 npz。"""
    (arm / "masks").mkdir(parents=True, exist_ok=True)
    tmp = arm / "masks" / f".{uid}.{os.getpid()}.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape))
    tmp.replace(arm / "masks" / f"{uid}.npz")


def arm_dir(model, tag, split):
    """Val：outputs/baselines/medvae_<档>_pre（fp32）或 …_pre_q<步长>；选步长子集：outputs/baselines/medvae/select/ 下。"""
    name = MODELS[model]["arm"] + ("" if tag == "fp32" else f"_{tag}")
    if split == "val":
        return BL / name
    return MV / "select" / (name + ("_fp32" if tag == "fp32" else ""))
