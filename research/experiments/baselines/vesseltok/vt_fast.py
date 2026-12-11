"""B1 VesselTok 的两处**只改速度与显存、不改数学**的运行时替换（EXPERIMENT_LOG §82.42.2；不改其文件，install() 时打补丁）。

为什么要：GPU 4–7 与本项目其他任务共用（每卡 ~10 个进程、SM 占用 100%），实测原实现在共享卡上每步 ~4.5 s
（混合 Train 4505 例 = 141 步 / epoch → 3000 epoch 约 20 天），峰值显存 ~28 GiB（共享卡上常放不下）。分解（GPU 6，批 32）：
  FPS 2.6 s（其 fps_batch_with_mask 对批内 32 例逐例调 pytorch3d FPS：32 次单线程块内核 + 32 次布尔索引同步）；
  其余前向 0.7 s、反向 1.2 s；显存大头是其 einsum 注意力为反向保存的 (B·h, n, n) 矩阵（24 层自注意力 × 每层 ~0.6 GB）。

1. fps_batch_with_mask → 一次批量 pytorch3d.ops.sample_farthest_points(points, lengths=每例真实点数, K=512)。
   同一个 FPS 算法、同一个库函数；其 collate 用 pad_sequence 把补位放在末尾，故「每例前 lengths[b] 个点」= 其
   `pts[~mask]`，逐例结果相同（固定起点时逐位相同，见 vt_fast_check 的核对；随机起点只是随机数的取法不同）。
   要求每例真实点数 > 512（vt_prep.py 已把稀疏图加密到 ≥ 1024，断言）。
2. Attention.forward → torch.nn.functional.scaled_dot_product_attention。同一公式 softmax(q·kᵀ·dim_head^-0.5)·v，
   键补位掩膜同义（其 True = 补位 → SDPA 的 False = 不看）；其代码只在 context_mask 上用到掩膜，query_mask 恒为 None
   （FPS 掩膜返回 None），这里断言之；整行全被遮的情形（其 isnan→0 的分支）在本数据上不会出现（每例 ≥ 1024 个真实点）。
   DropPath、to_out 照旧。数值差别只来自不同的浮点累加顺序（核对见 vt_fast_check）。
"""
import torch
import torch.nn.functional as F
from einops import rearrange

_ORIG = {}


def fps_batch_with_mask_batched(xyz, mask, M, deterministic_fps, cfg=None, extra_data=None):
    from pytorch3d.ops import sample_farthest_points
    lengths = (~mask).sum(1)
    assert int(lengths.min()) > M, f"每例真实点数须 > {M}（最少 {int(lengths.min())}）"
    pts, _ = sample_farthest_points(points=xyz, lengths=lengths, K=M, random_start_point=not deterministic_fps)
    return pts, None


def fps_batch_with_mask_batched_idx(xyz, mask, M, deterministic_fps):
    """同上，另返回下标（vt_model_r 用来带出关键点的半径）。"""
    from pytorch3d.ops import sample_farthest_points
    lengths = (~mask).sum(1)
    assert int(lengths.min()) > M, f"每例真实点数须 > {M}（最少 {int(lengths.min())}）"
    return sample_farthest_points(points=xyz, lengths=lengths, K=M, random_start_point=not deterministic_fps)


def attention_forward_sdpa(self, x, context=None, context_mask=None, query_mask=None, return_attn_weights=False):
    if return_attn_weights or query_mask is not None:
        return _ORIG["attn"](self, x, context=context, context_mask=context_mask, query_mask=query_mask,
                             return_attn_weights=return_attn_weights)
    h = self.heads
    q = self.to_q(x)
    context = x if context is None else context
    k, v = self.to_kv(context).chunk(2, dim=-1)
    q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=h) for t in (q, k, v))
    am = None
    if context_mask is not None:
        cm = context_mask.reshape(context_mask.shape[0], -1)
        am = (~cm)[:, None, None, :]                                   # True = 参与注意力
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=am, scale=self.scale)
    out = rearrange(out, "b h n d -> b n (h d)")
    return self.drop_path(self.to_out(out))


def install(VTM, fps=True, sdpa=True):
    """VTM = implicit_fn_attempt.im_models.vessel_tok 模块。返回实际打上的补丁名。"""
    done = []
    if fps and "fps" not in _ORIG:
        _ORIG["fps"] = VTM.fps_batch_with_mask
        VTM.fps_batch_with_mask = fps_batch_with_mask_batched           # encode 里按模块全局名调用
        done.append("fps_batched")
    if sdpa and "attn" not in _ORIG:
        _ORIG["attn"] = VTM.Attention.forward
        VTM.Attention.forward = attention_forward_sdpa
        done.append("attention_sdpa")
    return done
