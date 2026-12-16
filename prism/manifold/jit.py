"""JiT-style transformer components for unordered periodic crystal tokens.

Architecture reference: Li and He, "Back to Basics: Let Denoising Generative
Models Denoise", arXiv:2511.13720v2, and the authors' LTH14/JiT implementation.
This is a crystal adaptation: preserve periodic pair biases and token masks;
do not impose image patches, image-grid RoPE or sequence-order positions.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from prism.models.common import RMSNorm, ResidualFFN, zero_module
from prism.models.crystal_dit.attention import FullAttention
from prism.models.crystal_dit.blocks import PairBiasLayerModulation


class JiTGeometryEmbedding(nn.Sequential):
    """Two linear projections with a narrow intermediate feature space.

 Keep low-dimensional crystal inputs at their native rank; only compress
 the concatenated, higher-dimensional noisy geometry descriptors. There
 is no activation between the projections, as in JiT's patch embedding.
 """

    def __init__(self, in_features: int, d_model: int, bottleneck_dim: int):
        if in_features <= 0 or not 0 < bottleneck_dim < d_model:
            raise ValueError("JiT geometry dimensions require 0 < bottleneck_dim < d_model")
        rank = min(in_features, bottleneck_dim)
        super().__init__(
            nn.Linear(in_features, rank, bias=False),
            nn.Linear(rank, d_model, bias=True),
        )


class JiTCrystalAttention(FullAttention):
    """Q/K RMSNorm, biased projections and fixed scaled dot-product logits."""

    def __init__(self, dim: int, num_heads: int, *, dropout: float, backend: str):
        super().__init__(dim, num_heads, dropout=dropout, qk_norm=True, backend=backend)
 # Reuse the masked attention backends, not SALA's learned logit scale.
        del self.logit_temperature
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.qkv_proj._sala_muon = True
        self.qkv_proj._sala_muon_chunk_sizes = (dim, dim, dim)
        self.out_proj._sala_muon = True

    def _qkv(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, length, _ = hidden.shape
        qkv = self.qkv_proj(hidden).view(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        return self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), v.transpose(1, 2)


class JiTCrystalBlock(nn.Module):
    """JiT additive AdaLN-Zero residuals with crystal pair-bias conditioning."""

    def __init__(
        self, *, d_model: int, d_cond: int, num_heads: int, d_ffn: int,
        attention_backend: str, dropout: float = 0.0,
    ):
        super().__init__()
        self.norm_attn = RMSNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.norm_ffn = RMSNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), zero_module(nn.Linear(d_cond, 6 * d_model)))
        self.pair_bias_modulation = PairBiasLayerModulation(num_heads=num_heads)
        self.attention = JiTCrystalAttention(
            d_model, num_heads, dropout=dropout, backend=attention_backend,
        )
        self.ffn = ResidualFFN(d_model, d_ffn, dropout=dropout)
        self.attn_projection_dropout = nn.Dropout(dropout)

    def forward(
        self, hidden: Tensor, *, condition: Tensor, token_valid: Tensor,
        attention_bias: Tensor | None,
    ) -> Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(condition).chunk(6, dim=-1)
        attn_input = self.norm_attn(hidden) * (1 + scale_a[:, None]) + shift_a[:, None]
        branch = self.attention(
            attn_input, query_valid=token_valid, key_valid=token_valid,
            attention_bias=self.pair_bias_modulation(attention_bias),
        )
        hidden = hidden + gate_a[:, None] * self.attn_projection_dropout(branch)
        ffn_input = self.norm_ffn(hidden) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden = hidden + gate_f[:, None] * self.ffn(ffn_input)
        return hidden * token_valid.unsqueeze(-1).to(hidden.dtype)
