"""B1 VesselTok「输入加半径通道」敏感性的模型（EXPERIMENT_LOG §82.42.2；默认不用）。

在其 KLAutoEncoder 之外只加一处：编码端的点嵌入 = 其 PointEmbed(xyz) + 半径傅立叶嵌入（log 归一化半径，零初始化，
初始化时与原模型逐位相同）；作用于 FPS 关键点与全部中心线点；解码端、损失、KL 都不变。点云第 4 列 = r / 尺度
（与其 load_scaled_vtp 缩放 avg_radius 同口径）。须在调用方已把 VesselTok 的 sys.argv dotlist 设好之后再 import。
"""
import numpy as np
import torch
from torch import nn

from implicit_fn_attempt.im_models import vessel_tok as VTM


class KLAutoEncoderR(VTM.KLAutoEncoder):
    N_FREQ = 8

    def __init__(self, **kw):
        super().__init__(**kw)
        dim = self.point_embed.mlp.out_features
        self.radius_embed = nn.Linear(2 * self.N_FREQ + 1, dim)
        nn.init.zeros_(self.radius_embed.weight); nn.init.zeros_(self.radius_embed.bias)
        self.register_buffer("rfreq", (2.0 ** torch.arange(self.N_FREQ)).float() * np.pi / 8.0)

    def r_feat(self, r):
        lr = torch.log(r.clamp_min(1e-4))[..., None]                       # 归一化半径约 1e-3 … 1e-1 → log 约 −7 … −2
        ang = lr * self.rfreq
        return self.radius_embed(torch.cat([lr, ang.sin(), ang.cos()], -1))

    def encode(self, graph, mask=None, deterministic_fps=False, save_fps=False, filename=None, save_dir=None,
               extra_data=None):
        import vt_fast
        B, N, D = graph.shape
        assert D == 4 and mask is not None
        pc, r = graph[:, :, :3], graph[:, :, 3]
        sampled_pc, ix = vt_fast.fps_batch_with_mask_batched_idx(pc, mask, self.num_latents, deterministic_fps)
        sampled_r = torch.gather(r, 1, ix)                     # 同一批量 FPS（vt_fast 第 1 条），按下标带出关键点半径
        q = self.point_embed(sampled_pc) + self.r_feat(sampled_r)
        ctx = self.point_embed(pc) + self.r_feat(r)
        cross_attn, cross_ff = self.cross_attend_blocks
        x = cross_attn(q, context=ctx, query_mask=None, context_mask=mask) + q
        x = cross_ff(x) + x
        for self_attn, self_ff in self.encoder_self_attn_layers:
            x = self_attn(x, query_mask=None, context_mask=None) + x
            x = self_ff(x) + x
        mean = self.mean_fc(x); logvar = self.logvar_fc(x)
        posterior = VTM.DiagonalGaussianDistribution(mean, logvar)
        return {"kl": posterior.kl(), "x": posterior.sample(), "mean": mean, "adaptive_latent_mask": None}


def build(cfg):
    assert cfg.im_configs.model.model_type == "kl_d256_m512_l4"
    return KLAutoEncoderR(encoder_num_self_attn_layers=8, decoder_num_self_attn_layers=16, dim=256, queries_dim=256,
                          output_dim=1, num_latents=512, latent_dim=4, heads=8, dim_head=64, cfg=cfg)
