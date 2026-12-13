"""Two runtime replacements for B1 VesselTok solely modifying speed and VRAM, without altering mathematics (EXPERIMENT_LOG §82.42.2; file unchanged, patch applied during install()).

Why: GPU 4–7 share with other tasks in this project (10 processes per card, 100% SM utilization), measured original implementation achieves ~4.5 s per step on shared cards
(Mixed Train case 4505 = 141 steps/epoch → 3000 epochs (~20 days), peak memory ~28 GiB (does not fit on shared GPU). Decomposed (GPU 6, batch 32):
  FPS 2.6 s (its fps_batch_with_mask per batch of 32 cases with pytorch3d FPS: 32 single-threaded block kernels + 32 boolean indexing synchronizations);
  The remaining forward: 0.7 s, backward: 1.2 s; VRAM bottleneck is due to einsum attention storing the (B·h, n, n) matrix in backward pass (24 layers of self-attention × ~0.6 GB per layer).

1. fps_batch_with_mask → batch sampling with mask pytorch3d.ops.sample_farthest_points(points, lengths=per_case_true_point_count, K=512).
   Same FPS algorithm, same library function; collate uses pad_sequence with padding at the end, thus "the first lengths[b] points of each case" = its
   `pts[~mask]`, per-case results are identical (identical bit-by-bit when start point is fixed, see vt_fast_check verification; random start point only differs in random number selection).
   require each case true point count > 512 (vt_prep.py already encrypts sparse graph to ≥ 1024, assertion).
2. Attention.forward → torch.nn.functional.scaled_dot_product_attention. Same formula softmax(q·kᵀ·dim_head^-0.5)·v,
   Key padding mask synonym (its True = padding → SDPA's False = ignore); its code is only used on context_mask, query_mask is always None
   ((FPS mask returns None) — assertion triggered; the branch where isnan → 0 does not occur in this dataset (each case has ≥ 1024 real points).
   DropPath, to_out unchanged. Numerical differences arise only from different floating-point accumulation orders (verify via vt_fast_check).
"""
import torch
import torch.nn.functional as F
from einops import rearrange

_ORIG = {}


def fps_batch_with_mask_batched(xyz, mask, M, deterministic_fps, cfg=None, extra_data=None):
    from pytorch3d.ops import sample_farthest_points
    lengths = (~mask).sum(1)
    assert int(lengths.min()) > M, f"The number of real points per case must > {M}(minimum {int(lengths.min())})"
    pts, _ = sample_farthest_points(points=xyz, lengths=lengths, K=M, random_start_point=not deterministic_fps)
    return pts, None


def fps_batch_with_mask_batched_idx(xyz, mask, M, deterministic_fps):
    """As above, also return index (vt_model_r used to carry keypoint radius)."""
    from pytorch3d.ops import sample_farthest_points
    lengths = (~mask).sum(1)
    assert int(lengths.min()) > M, f"The number of real points per case must > {M}(minimum {int(lengths.min())})"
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
        am = (~cm)[:, None, None, :]                                   # True = participates in attention
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=am, scale=self.scale)
    out = rearrange(out, "b h n d -> b n (h d)")
    return self.drop_path(self.to_out(out))


def install(VTM, fps=True, sdpa=True):
    """VTM = implicit_fn_attempt.im_models.vessel_tok.module.returns_actual_patched_name."""
    done = []
    if fps and "fps" not in _ORIG:
        _ORIG["fps"] = VTM.fps_batch_with_mask
        VTM.fps_batch_with_mask = fps_batch_with_mask_batched           # call by global name of block in encode
        done.append("fps_batched")
    if sdpa and "attn" not in _ORIG:
        _ORIG["attn"] = VTM.Attention.forward
        VTM.Attention.forward = attention_forward_sdpa
        done.append("attention_sdpa")
    return done
