"""Pure-GPU PXRD adapter for StandardOrbitDiT with condition-only spectral modulation.

Supports two PXRD conditioning modes (pxrd_conditioning_mode):
1. condition_only (default, hardware-optimal):
 - Encodes the 7-channel physical-Q spectrum + live GPU Bragg comb into 256
 spectral features via PatternEncoder (with _all_valid FlashAttention-2).
 - Pools the 256 Q-tokens via Multi-Query Attentive Spectral Pooling
 (SpectralConditionPooler, 8 learnable spectral query heads + mean/max)
 into:
 (a) Global AdaLN condition vector cond (modulating every DiT block),
 (b) Direct 3-axis lattice token spectral bias hidden[:, :3] (constraining
 the 3 reciprocal/real lattice rows from peak positions, augmented by
 Reciprocal-Axis Bragg Comb Feedback axis_comb_proj),
 (c) Broadcast Wyckoff orbit spectral context hidden[:, 3:].
 - Appends ZERO pattern tokens to the DiT self-attention sequence (pattern_tokens = 0),
 keeping the DiT sequence length at 3 + O (~32-48 tokens) and cutting DiT
 token FLOPs and activation memory by ~6x.
2. sequence_tokens:
 - Appends the 256 pattern tokens to the 3 + O sequence with attention_bias=None.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from prism.models.common import RMSNorm, zero_module
from prism.manifold.data import PeriodicBatch
from prism.manifold.model_standard_dit import StandardOrbitDiT, StandardOrbitDiTConfig
from prism.manifold.orbit import OrbitGeometry, fp32
from .contracts import GridSpec
from .pattern_encoder import (
    HYPOTHESIS_KEY,
    PUBLIC_OBSERVATION_KEY,
    PatternEncoder,
    _CandidateFeedbackScope,
    _FEEDBACK_SCOPE_KEY,
    _bin_integrated_gaussians,
    _selected_render_batch,
    _training_candidate_comb,
    periodic_candidate_render,
)

_GPU_HKL_CACHE: dict[tuple[torch.device, int], Tensor] = {}
_GPU_HKL_SUBSET_CACHE: dict[tuple[torch.device, int, int], Tensor] = {}


def _halfspace_hkl_grid(device: torch.device, max_h: int = 8) -> Tensor:
    """Return unique half-space integer Miller indices (M, 3) on device."""
    key = (device, int(max_h))
    cached = _GPU_HKL_CACHE.get(key)
    if cached is not None:
        return cached
    axis = torch.arange(-max_h, max_h + 1, device=device, dtype=torch.long)
    grid = torch.cartesian_prod(axis, axis, axis)
    pos = (
        (grid[:, 0] > 0)
        | ((grid[:, 0] == 0) & (grid[:, 1] > 0))
        | ((grid[:, 0] == 0) & (grid[:, 1] == 0) & (grid[:, 2] > 0))
    )
    hkl = grid[pos].to(dtype=torch.float32)
    _GPU_HKL_CACHE[key] = hkl
    return hkl


def _hkl_subset_indices(device: torch.device, from_max_h: int, to_max_h: int) -> Tensor:
    key = (device, int(from_max_h), int(to_max_h))
    cached = _GPU_HKL_SUBSET_CACHE.get(key)
    if cached is not None:
        return cached
    hkl_from = _halfspace_hkl_grid(device, max_h=from_max_h)
    mask = hkl_from.abs().amax(dim=-1) <= float(to_max_h) + 0.1
    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    _GPU_HKL_SUBSET_CACHE[key] = idx
    return idx


def _ensure_hkl_extinction_tables(batch: PeriodicBatch, device: torch.device, max_h: int) -> tuple[Tensor, Tensor]:
    cache = getattr(batch, "cache", None)
    rot_id = (batch.rot.data_ptr(), batch.rot._version)
    ext_key = ("gpu_fast_extinction_weights", max_h, *rot_id)
    sf_key = ("gpu_fast_sf_allowed_weights", max_h, *rot_id)
    if isinstance(cache, dict):
        w = cache.get(ext_key)
        aw = cache.get(sf_key)
        if w is not None and aw is not None:
            return w, aw
        if max_h < 8:
            w8 = cache.get(("gpu_fast_extinction_weights", 8, *rot_id))
            aw8 = cache.get(("gpu_fast_sf_allowed_weights", 8, *rot_id))
            if w8 is not None and aw8 is not None:
                sub_idx = _hkl_subset_indices(device, 8, max_h)
                w = w8.index_select(1, sub_idx)
                aw = aw8.index_select(1, sub_idx)
                cache[ext_key] = w
                cache[sf_key] = aw
                return w, aw

    with torch.no_grad():
        hkl = _halfspace_hkl_grid(device, max_h=max_h)
        rot = batch.rot.float()      # [B, G, 3, 3]
        trans = batch.trans.float()  # [B, G, 3]
        op_valid = batch.op_valid    # [B, G]
        hr = torch.einsum("mk,bgkj->bmgj", hkl, rot)
        invariant = (hr - hkl[None, :, None, :]).abs().amax(dim=-1) < 1e-3
        invariant = invariant & op_valid[:, None, :]
        phase = torch.cos(2.0 * math.pi * torch.einsum("mk,bgk->bmg", hkl, trans))
        inv_sum = (phase * invariant.float()).sum(dim=-1).abs()
        inv_count = invariant.float().sum(dim=-1).clamp_min(1.0)
        allowed = (inv_sum / inv_count) > 1e-3
        allowed_f = allowed.float()
        mult = (2.0 * batch.n_ops[:, None].float() / inv_count) * allowed_f
        weights = torch.log1p(mult)
        allowed_weights = 2.0 * allowed_f
        if isinstance(cache, dict):
            cache[ext_key] = weights
            cache[sf_key] = allowed_weights
            if max_h == 8:
                sub6 = _hkl_subset_indices(device, 8, 6)
                cache[("gpu_fast_extinction_weights", 6, *rot_id)] = weights.index_select(1, sub6)
                cache[("gpu_fast_sf_allowed_weights", 6, *rot_id)] = allowed_weights.index_select(1, sub6)
        return weights, allowed_weights


def _bin_integrated_multi_gaussians(
    q: Tensor,
    areas: Tensor,
    index: Tensor,
    bsz: int,
    sigma: float,
    grid: GridSpec,
) -> Tensor:
    """Multi-channel Gaussian bin-integrated density sharing a single erf stencil [bsz, C, n_bins]."""
    num_ch = areas.shape[1]
    chunk = 8192 if (torch.is_grad_enabled() and (q.requires_grad or areas.requires_grad)) else 262144
    if q.numel() > chunk:
        result = q.new_zeros((bsz, num_ch, grid.n_bins))
        for start in range(0, q.numel(), chunk):
            sl = slice(start, start + chunk)
            result = result + _bin_integrated_multi_gaussians(
                q[sl], areas[sl], index[sl], bsz, sigma, grid
            )
        return result
    width = (grid.q_max - grid.q_min) / grid.n_bins
    half = int(math.ceil(6 * sigma / width)) + 1
    offsets = torch.arange(-half, half + 1, device=q.device)
    center = torch.floor((q.detach() - grid.q_min) / width).long()
    raw = center[:, None] + offsets[None]
    inside = (raw >= 0) & (raw < grid.n_bins)
    slots = raw.clamp(0, grid.n_bins - 1)
    left = grid.q_min + raw.to(q.dtype) * width
    scale = math.sqrt(2) * sigma
    integral = (
        0.5
        * (
            torch.erf((left + width - q[:, None]) / scale)
            - torch.erf((left - q[:, None]) / scale)
        )
        * inside
        / width
    )  # [K, W]
    values = (integral.unsqueeze(-1) * areas.unsqueeze(1)).reshape(-1, num_ch)
    slot_idx = (index[:, None] * grid.n_bins + slots).reshape(-1)
    out = q.new_zeros((bsz * grid.n_bins, num_ch))
    out.index_add_(0, slot_idx, values)
    return out.view(bsz, grid.n_bins, num_ch).permute(0, 2, 1).contiguous()


@torch.no_grad()
@fp32
def gpu_fast_candidate_comb(
    batch: PeriodicBatch,
    lattice: Tensor,
    grid: GridSpec,
    *,
    max_h: int = 8,
    return_axis_combs: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Pure-GPU reciprocal-lattice Bragg position comb (and optional 3-axis combs) without CPU HKL enumeration."""
    bsz = lattice.shape[0]
    device = lattice.device
    hkl = _halfspace_hkl_grid(device, max_h=max_h)  # [M, 3]
    recip = 2.0 * math.pi * torch.linalg.inv(lattice.float()).transpose(-1, -2)  # [B, 3, 3]
    q_vec = torch.matmul(hkl.unsqueeze(0), recip)  # [B, M, 3]
    q = q_vec.norm(dim=-1)  # [B, M]

    weights, _ = _ensure_hkl_extinction_tables(batch, device, max_h)

    upper = grid.q_max + 0.03
    lower = max(0.0, grid.q_min - 0.03)
    keep = (q >= lower) & (q <= upper) & (weights > 0)
    b_idx, m_idx = torch.nonzero(keep, as_tuple=True)
    if b_idx.numel() == 0:
        zero_comb = lattice.new_zeros((bsz, grid.n_bins))
        if return_axis_combs:
            return zero_comb, lattice.new_zeros((bsz, 3, grid.n_bins))
        return zero_comb

    flat_bm = b_idx * q.shape[1] + m_idx
    q_sel = q.reshape(-1).index_select(0, flat_bm)
    w_sel_1d = weights.reshape(-1).index_select(0, flat_bm)

    if not return_axis_combs:
        out = _bin_integrated_gaussians(
            q_sel,
            w_sel_1d,
            b_idx,
            bsz,
            0.004,
            grid,
        )
        return out / out.amax(dim=-1, keepdim=True).clamp_min(1e-12)

    astar_norm = recip.norm(dim=-1)  # [B, 3]
    hkl_sel = hkl.index_select(0, m_idx)  # [K, 3]
    axis_e = (hkl_sel * astar_norm.index_select(0, b_idx)).square()  # [K, 3]
    axis_frac = axis_e / axis_e.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    w_sel = w_sel_1d.unsqueeze(-1)  # [K, 1]
    areas = torch.cat((w_sel, w_sel * axis_frac), dim=-1)  # [K, 4]
    multi = _bin_integrated_multi_gaussians(
        q_sel,
        areas,
        b_idx,
        bsz,
        0.004,
        grid,
    )  # [B, 4, n_bins]
    comb = multi[:, 0, :]
    scale = comb.amax(dim=-1, keepdim=True).clamp_min(1.0e-12)
    return comb / scale, multi[:, 1:4, :] / scale.unsqueeze(1)


@fp32
def gpu_differentiable_bragg_comb(
    batch: PeriodicBatch,
    lattice: Tensor,
    grid: GridSpec,
    *,
    max_h: int | None = 6,
    sigma: float = 0.012,
    q_cutoff: float | None = None,
    max_h_cap: int = 12,
) -> Tensor:
    """Differentiable reciprocal-lattice Bragg comb with respect to lattice parameters."""
    bsz = lattice.shape[0]
    device = lattice.device
    q_lim = float(grid.q_max if q_cutoff is None else min(float(q_cutoff), float(grid.q_max)))
    eff_max_h = (
        dynamic_max_h_for_lattice(lattice, q_max=q_lim, min_h=6, max_h_cap=max_h_cap)
        if max_h is None
        else int(max_h)
    )

    hkl = _halfspace_hkl_grid(device, max_h=eff_max_h)  # [M, 3]
    recip = 2.0 * math.pi * torch.linalg.inv(lattice.float()).transpose(-1, -2)  # [B, 3, 3]
    q_vec = torch.matmul(hkl.unsqueeze(0), recip)  # [B, M, 3]
    q = (q_vec.square().sum(dim=-1) + 1.0e-12).sqrt()  # [B, M]

    weights, _ = _ensure_hkl_extinction_tables(batch, device, eff_max_h)

    upper = grid.q_max + 6.0 * sigma
    lower = max(0.0, grid.q_min - 6.0 * sigma)
    keep = (q.detach() >= lower) & (q.detach() <= upper) & (weights > 0)
    b_idx, m_idx = torch.nonzero(keep, as_tuple=True)
    if b_idx.numel() == 0:
        return lattice.new_zeros((bsz, grid.n_bins))
    flat_bm = b_idx * q.shape[1] + m_idx
    q_sel = q.reshape(-1).index_select(0, flat_bm)
    w_sel = weights.reshape(-1).index_select(0, flat_bm) / (1.0 + (q_sel / 2.0).square())
    out = _bin_integrated_gaussians(
        q_sel,
        w_sel,
        b_idx,
        bsz,
        sigma,
        grid,
    )
    return out / out.amax(dim=-1, keepdim=True).clamp_min(1.0e-12)


def dynamic_max_h_for_lattice(
    lattice: Tensor,
    *,
    q_max: float = 3.60,
    min_h: int = 6,
    max_h_cap: int = 12,
) -> int:
    """Choose integer Miller cutoff h_max covering reflections up to q_max for the given cell(s)."""
    with torch.no_grad():
        lat = lattice.detach().float()
        if lat.ndim == 2:
            lat = lat.unsqueeze(0)
        lengths = torch.linalg.vector_norm(lat, dim=-1)
        finite_len = lengths[torch.isfinite(lengths)]
        if finite_len.numel() == 0:
            return int(min_h)
        max_len = float(finite_len.max().item())
        needed = int(math.ceil(float(q_max) * max_len / (2.0 * math.pi)))
        return max(int(min_h), min(int(max_h_cap), needed))


@fp32
def gpu_fast_structure_factor_pattern(
    batch: PeriodicBatch,
    lattice: Tensor,
    frac: Tensor,
    grid: GridSpec,
    *,
    max_h: int | None = 6,
    sigma: float = 0.006,
    q_cutoff: float | None = None,
    max_h_cap: int = 12,
) -> Tensor:
    """Pure-GPU differentiable structure-factor PXRD pattern asinh(I_per_mass(Q; frac, lattice)).

 Supports `max_h=None` for adaptive Ewald-sphere Miller cutoff and pre-filters reflections
 to `q <= q_cutoff + 6*sigma` before evaluating atomic structure factors for high speed.
 """
    bsz = lattice.shape[0]
    device = lattice.device
    q_lim = float(grid.q_max if q_cutoff is None else min(float(q_cutoff), float(grid.q_max)))
    eff_max_h = (
        dynamic_max_h_for_lattice(lattice, q_max=q_lim, min_h=6, max_h_cap=max_h_cap)
        if max_h is None
        else int(max_h)
    )

    hkl = _halfspace_hkl_grid(device, max_h=eff_max_h)  # [M, 3]
    recip = 2.0 * math.pi * torch.linalg.inv(lattice.float()).transpose(-1, -2)  # [B, 3, 3]
    q_vec = torch.matmul(hkl.unsqueeze(0), recip)  # [B, M, 3]
    q = q_vec.norm(dim=-1)  # [B, M]

    _, allowed_weights = _ensure_hkl_extinction_tables(batch, device, eff_max_h)

    upper = q_lim + 6.0 * sigma
    lower = max(0.0, grid.q_min - 6.0 * sigma)
    keep = (q.detach() >= lower) & (q.detach() <= upper) & (allowed_weights > 0)
    active_m = keep.any(dim=0)
    if not bool(active_m.any()):
        return lattice.new_zeros((bsz, grid.n_bins))

 # Pre-filter to active Ewald-sphere reflections before O(B*N*M) structure-factor bmm
    active_idx = torch.nonzero(active_m, as_tuple=False).squeeze(-1)
    hkl_a = hkl.index_select(0, active_idx)
    q_a = q.index_select(1, active_idx)
    aw_a = allowed_weights.index_select(1, active_idx)
    keep_a = keep.index_select(1, active_idx)

    if getattr(batch, "atom_nh_count", None) is not None and getattr(batch, "atom_nh_count_known", None) is not None:
        nh = torch.where(
            batch.atom_nh_count_known,
            batch.atom_nh_count,
            torch.zeros_like(batch.atom_nh_count),
        ).clamp(0, 8)
    else:
        nh = torch.where(batch.atom_nh <= 4, batch.atom_nh, torch.zeros_like(batch.atom_nh)).clamp(0, 4)

    valid_f = batch.atom_valid.float()
    z_raw = batch.atom_z.float()
    nh_f = nh.float()
 # Two-shell Q-dependent atomic scattering factor f_Z(s): core electrons + valence/H electrons
    z_core = (z_raw - 6.0).clamp(min=0.0, max=118.0) * valid_f
    z_val = ((z_raw - (z_raw - 6.0).clamp(min=0.0, max=118.0)) + nh_f) * valid_f
    z_shells = torch.stack((z_core, z_val), dim=1)  # [B, 2, N]
    mass = ((2.0 * z_raw + nh_f) * valid_f).sum(dim=-1).clamp_min(1.0)  # [B]
    volume = torch.det(lattice.float()).abs().clamp_min(1.0)  # [B]

    phases = (2.0 * math.pi) * torch.matmul(frac.float(), hkl_a.t())  # [B, N, M_act]
    f_cos_sh = torch.bmm(z_shells, torch.cos(phases))  # [B, 2, M_act]
    f_sin_sh = torch.bmm(z_shells, torch.sin(phases))  # [B, 2, M_act]
    s2 = (q_a / (4.0 * math.pi)).square()
    env_core = torch.exp(-2.2 * s2)
    env_val = torch.exp(-7.5 * s2)
    f_cos = f_cos_sh[:, 0, :] * env_core + f_cos_sh[:, 1, :] * env_val
    f_sin = f_sin_sh[:, 0, :] * env_core + f_sin_sh[:, 1, :] * env_val
 # Cu Ka (lambda = 1.5406 A) powder polarization modulation (1 + cos^2(2*theta)) / 2
    sin2_th = (s2 * (1.5406 ** 2)).clamp(0.0, 0.92)
    cos_2th = 1.0 - 2.0 * sin2_th
    pol_factor = 0.5 * (1.0 + cos_2th.square())
    f2 = (f_cos.square() + f_sin.square()) * torch.exp(-4.0 * s2) * pol_factor
    denom = (volume[:, None] * mass[:, None] * q_a.square()).clamp_min(1.0e-12)
    area = (2.0 * math.pi ** 2) * aw_a * f2 / denom

    b_idx, m_idx = torch.nonzero(keep_a, as_tuple=True)
    if b_idx.numel() == 0:
        return lattice.new_zeros((bsz, grid.n_bins))
    flat_bm = b_idx * q_a.shape[1] + m_idx
    profile = _bin_integrated_gaussians(
        q_a.reshape(-1).index_select(0, flat_bm),
        area.reshape(-1).index_select(0, flat_bm),
        b_idx,
        bsz,
        sigma,
        grid,
    )
    return torch.asinh(profile)


class SpectralConditionPooler(nn.Module):
    """Multi-query attentive spectral pooler mapping [B, 256, d_pattern] -> condition & token biases."""

    def __init__(self, d_pattern: int, d_cond: int, d_model: int, num_queries: int = 8) -> None:
        super().__init__()
        self.d_pattern = int(d_pattern)
        self.num_queries = int(num_queries)
        self.scale = 1.0 / math.sqrt(float(d_pattern))
        self.queries = nn.Parameter(torch.randn(num_queries, d_pattern) * 0.02)
        self.k_norm = RMSNorm(d_pattern)
        self.v_proj = nn.Linear(d_pattern, d_pattern, bias=False)
        self.v_proj._sala_muon = True

 # (num_queries + 2) * d_pattern -> d_pattern square-aligned bottleneck -> outputs
        pooled_dim = (num_queries + 2) * d_pattern
        self.compress = nn.Sequential(
            nn.Linear(pooled_dim, d_pattern, bias=False),
            nn.SiLU(),
            nn.Linear(d_pattern, d_pattern, bias=False),
        )
        self.compress[2]._sala_muon = True
        self.to_cond = zero_module(nn.Linear(d_pattern, d_cond))
        self.to_lattice = zero_module(nn.Linear(d_pattern, 3 * d_model))
        self.to_orbit = zero_module(nn.Linear(d_pattern, d_model))

    def forward(self, ptok: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        bsz = ptok.shape[0]
        k = self.k_norm(ptok)
        v = self.v_proj(ptok)
        q = self.queries.to(dtype=k.dtype)
        scores = torch.einsum("qd,btd->bqt", q, k) * self.scale
        weights = scores.float().softmax(dim=-1).to(dtype=v.dtype)
        q_pooled = torch.einsum("bqt,btd->bqd", weights, v).reshape(bsz, -1)
        mean_pooled = ptok.mean(dim=1)
        max_pooled = ptok.amax(dim=1)
        joint = torch.cat((q_pooled, mean_pooled, max_pooled), dim=-1)
        h = F.silu(self.compress(joint))
        return (
            self.to_cond(h),
            self.to_lattice(h).view(bsz, 3, -1),
            self.to_orbit(h).unsqueeze(1),
        )


class _FastVarlenCrossAttn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_q: Tensor,
        cu_k: Tensor,
        max_q: int,
        max_k: int,
        scale: float,
        dropout_p: float,
    ) -> Tensor:
        out, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_q, cu_k, int(max_q), int(max_k), float(dropout_p), False, False, scale=float(scale)
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, rng_state, unused)
        ctx.max_q = int(max_q)
        ctx.max_k = int(max_k)
        ctx.scale = float(scale)
        ctx.dropout_p = float(dropout_p)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        q, k, v, out, lse, cu_q, cu_k, rng_state, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(), q, k, v, out, lse, cu_q, cu_k,
            ctx.max_q, ctx.max_k, ctx.dropout_p, False, rng_state, unused, scale=ctx.scale
        )
        return dq, dk, dv, None, None, None, None, None, None


class AtomSpectralCrossAttention(nn.Module):
    """Lightweight O(O_total * 256) Orbit-to-Spectrum Cross-Attention block using Varlen FlashAttention-2."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = max(1, int(num_heads))
        self.head_dim = self.d_model // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.norm_q = RMSNorm(self.d_model, elementwise_affine=False, eps=1.0e-6)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_proj._sala_muon = True
        self.q_norm = RMSNorm(self.head_dim)
        self.out_proj = zero_module(nn.Linear(self.d_model, self.d_model, bias=False))
        self.out_proj._sala_muon = True
        self.gate = nn.Parameter(torch.full((self.d_model,), 0.1))
        self.dropout = float(dropout)

    def forward(
        self,
        pooled_orbits: Tensor,
        k_spec_flat: Tensor,
        v_spec_flat: Tensor,
        cu_q: Tensor,
        cu_k: Tensor,
        max_q: int,
        n_spec: int,
        orbit_present: Tensor,
        orbit_batch: Tensor,
        bsz: int,
    ) -> Tensor:
        n_orbits, d = pooled_orbits.shape
        if n_orbits == 0:
            return pooled_orbits
        q = self.q_proj(self.norm_q(pooled_orbits)).view(n_orbits, self.num_heads, self.head_dim)
        q = self.q_norm(q)
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            ks = k_spec_flat.to(dtype=q.dtype)
            vs = v_spec_flat.to(dtype=q.dtype)
            attn_out = _FastVarlenCrossAttn.apply(
                q, ks, vs, cu_q, cu_k, max_q, n_spec, self.scale, self.dropout if self.training else 0.0
            ).reshape(n_orbits, d)
        else:
 # CPU / FP32 fallback: gather per-orbit crystal spectrum [O_total, H, 256, Dh]
            ks_b = k_spec_flat.view(bsz, n_spec, self.num_heads, self.head_dim).permute(0, 2, 1, 3).index_select(0, orbit_batch).to(dtype=q.dtype)
            vs_b = v_spec_flat.view(bsz, n_spec, self.num_heads, self.head_dim).permute(0, 2, 1, 3).index_select(0, orbit_batch).to(dtype=q.dtype)
            q_b = q.unsqueeze(2)  # [O_total, H, 1, Dh]
            attn_out = F.scaled_dot_product_attention(
                q_b, ks_b, vs_b, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, scale=self.scale
            ).reshape(n_orbits, d)
        delta = self.out_proj(attn_out) * orbit_present.to(dtype=pooled_orbits.dtype)
        g = torch.tanh(self.gate).to(dtype=pooled_orbits.dtype)
        return g * delta


class PXRDStandardOrbitDiT(StandardOrbitDiT):
    """StandardOrbitDiT coupled with the 7-channel PXRD pattern encoder."""

    def __init__(self, cfg) -> None:
        from prism.simulation.pxrd_model import _crystal_kwargs

        crystal_dict = dict(cfg.crystal)
        comb_mode = crystal_dict.pop("comb_mode", "gpu_fast")
        if comb_mode not in {"gpu_fast", "exact_cpu"}:
            raise ValueError("comb_mode must be 'gpu_fast' or 'exact_cpu'")
        self.comb_mode = comb_mode

        pxrd_conditioning_mode = crystal_dict.pop("pxrd_conditioning_mode", "condition_only")
        if pxrd_conditioning_mode not in {"condition_only", "sequence_tokens"}:
            raise ValueError("pxrd_conditioning_mode must be 'condition_only' or 'sequence_tokens'")
        self.pxrd_conditioning_mode = pxrd_conditioning_mode

        crystal_cfg = StandardOrbitDiTConfig(
            **_crystal_kwargs(StandardOrbitDiTConfig, crystal_dict, "standard_orbit_dit")
        )
        super().__init__(crystal_cfg)
        self.pcfg = cfg
        d = crystal_cfg.d_model
        d_cond = self.d_cond

        self.pattern = PatternEncoder(
            cfg.d_pattern,
            d_cond,
            cfg.pattern_layers,
            cfg.pattern_heads,
            cfg.pattern_ffn,
        )
        self.absent = nn.Parameter(torch.zeros(d_cond))
        if self.pxrd_conditioning_mode == "condition_only":
            self.spectral_pooler = SpectralConditionPooler(
                cfg.d_pattern, d_cond, d, num_queries=8
            )
            self.axis_comb_proj = nn.Sequential(
                nn.Linear(1024, d, bias=False),
                nn.SiLU(),
                zero_module(nn.Linear(d, d, bias=False)),
            )
            self.axis_comb_proj[0]._sala_muon = True
            self.axis_comb_proj[2]._sala_muon = True
            self.pattern_summary = self.spectral_pooler.to_cond
            self.pattern_out = None
            self.modality = None
            if bool(getattr(crystal_cfg, "spectral_cross_attn", False)):
                head_dim = d // crystal_cfg.num_heads
                self.spec_kv_proj = nn.Linear(cfg.d_pattern, 2 * d, bias=False)
                if cfg.d_pattern >= 128 and (d / max(1, cfg.d_pattern)) <= 8.0:
                    self.spec_kv_proj._sala_muon = True
                    self.spec_kv_proj._sala_muon_chunk_sizes = (d, d)
                self.spec_k_norm = RMSNorm(head_dim)
                n_cross = max(1, crystal_cfg.num_layers // 2)
                self.spec_cross_blocks = nn.ModuleList(
                    [
                        AtomSpectralCrossAttention(d, crystal_cfg.num_heads, dropout=crystal_cfg.dropout)
                        for _ in range(n_cross)
                    ]
                )
            else:
                self.spec_kv_proj = None
                self.spec_k_norm = None
                self.spec_cross_blocks = None
        else:
            self.spectral_pooler = None
            self.axis_comb_proj = None
            self.spec_kv_proj = None
            self.spec_k_norm = None
            self.spec_cross_blocks = None
            self.pattern_out = nn.Linear(cfg.d_pattern, d)
            self.modality = nn.Parameter(torch.zeros(d))
            self.pattern_summary = zero_module(nn.Linear(cfg.d_pattern, d_cond))

    @torch.no_grad()
    def feedback_channels(
        self,
        batch: PeriodicBatch,
        lattice: Tensor,
        frac_clean: Tensor | None,
        lattice_clean: Tensor | None,
        present_sc: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        scope = batch.cache.get(_FEEDBACK_SCOPE_KEY)
        if isinstance(scope, _CandidateFeedbackScope) and scope.value is not None:
            return scope.value

        if self.comb_mode == "gpu_fast":
            if self.axis_comb_proj is not None:
                comb, axis_combs = gpu_fast_candidate_comb(
                    batch, lattice, self.pattern.grid, return_axis_combs=True
                )
                batch.cache["_live_axis_combs"] = axis_combs
            else:
                comb = gpu_fast_candidate_comb(batch, lattice, self.pattern.grid)
        else:
            contexts = batch.cache[HYPOTHESIS_KEY]
            comb = _training_candidate_comb(batch, lattice, contexts, self.pattern.grid)

        rendered = torch.zeros_like(comb)
        if frac_clean is None and self.comb_mode == "gpu_fast":
            live_frac = batch.cache.get("_live_state_frac")
            if live_frac is not None:
                rendered = gpu_fast_structure_factor_pattern(
                    batch,
                    lattice,
                    live_frac.detach(),
                    self.pattern.grid,
                    max_h=6,
                )
        elif frac_clean is not None and present_sc is not None:
            indices = torch.nonzero(present_sc != 0, as_tuple=False).flatten()
            if indices.numel():
                contexts = batch.cache[HYPOTHESIS_KEY]
                if indices.numel() == batch.batch_size:
                    selected_batch, selected_contexts = batch, contexts
                    selected_lattice, selected_frac = lattice_clean, frac_clean
                else:
                    selected_batch = _selected_render_batch(batch, indices)
                    selected_contexts = tuple(contexts[i] for i in indices.tolist())
                    selected_lattice = lattice_clean.index_select(0, indices)
                    selected_frac = frac_clean.index_select(0, indices)
                values = periodic_candidate_render(
                    selected_batch,
                    selected_lattice,
                    selected_frac,
                    selected_contexts,
                    grid=self.pattern.grid,
                )
                rendered.index_copy_(
                    0,
                    indices,
                    torch.asinh(values) * present_sc.index_select(0, indices)[:, None],
                )
        result = (rendered, comb)
        if isinstance(scope, _CandidateFeedbackScope):
            scope.value = result
        return result

    def pattern_tokens(
        self,
        batch: PeriodicBatch,
        cond: Tensor,
        lattice: Tensor,
        frac_clean: Tensor | None,
        lattice_clean: Tensor | None,
        present_sc: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        public = batch.cache[PUBLIC_OBSERVATION_KEY]
        present = batch.cache["pxrd_present"].float()[:, None]
        rendered, comb = self.feedback_channels(
            batch, lattice, frac_clean, lattice_clean, present_sc
        )
        live_sf_active = (
            present_sc is None
            and self.comb_mode == "gpu_fast"
            and batch.cache.get("_live_state_frac") is not None
        )
        sc_flag = (
            present_sc.float()
            if present_sc is not None
            else (
                batch.cache["pxrd_present"].float()
                if live_sf_active
                else torch.zeros(batch.batch_size, device=public.device)
            )
        )[:, None].expand_as(comb)
        channels = torch.cat(
            [
                public * present[:, None],
                torch.stack([rendered, sc_flag, comb], dim=1),
            ],
            dim=1,
        )
        return self.pattern(channels, cond), present

    def extend_sequence(
        self,
        batch: PeriodicBatch,
        hidden: Tensor,
        valid: Tensor,
        cond: Tensor,
        bias: Tensor | None,
        state: dict,
    ):
        if (
            not self.training
            and self.pxrd_conditioning_mode == "condition_only"
            and not bool(batch.cache["pxrd_present"].any())
        ):
            return hidden, valid, cond + self.absent.to(cond.dtype), None
        if not self.training and self.pxrd_conditioning_mode == "condition_only":
            state_ver = batch.cache.get("state_version")
            last_ver = batch.cache.get("_pxrd_last_state_ver")
            if state_ver is not None and state_ver is last_ver:
                step_cnt = int(batch.cache.get("_pxrd_spec_step_cnt", 1)) - 1
            else:
                step_cnt = int(batch.cache.get("_pxrd_spec_step_cnt", 0))
                batch.cache["_pxrd_spec_step_cnt"] = step_cnt + 1
                batch.cache["_pxrd_last_state_ver"] = state_ver
            total_steps = int(batch.cache.get("ode_total_steps", 24))
            t_now_val = float(batch.cache.get("_ode_t_now", 1.0))
            can_skip_spec = (total_steps > 20) and (t_now_val >= 0.40) and (step_cnt % 2 == 1)
            cached_spec = batch.cache.get("_pxrd_spec_cached_out")
            if cached_spec is not None and can_skip_spec and cached_spec[0].shape[0] == hidden.shape[0]:
                summary_c, lat_delta_c, orb_bias_c, present_c, present_h, spec_kv_c = cached_spec
                if spec_kv_c is not None:
                    state["_spec_kv"] = spec_kv_c
                cond = cond + present_c * summary_c.to(cond.dtype) + (1.0 - present_c) * self.absent
                orbit_mask = valid[:, 3:, None].to(hidden.dtype)
                lat_part = hidden[:, :3] + present_h * lat_delta_c.to(hidden.dtype)
                orb_part = hidden[:, 3:] + (present_h * orb_bias_c.to(hidden.dtype)) * orbit_mask
                return torch.cat((lat_part, orb_part), dim=1), valid, cond, None
        w, z = state["w"], state["z"]
        frac_clean = lattice_clean = present_sc = None
        if self.cfg.self_conditioning and state.get("self_condition") is not None:
            sc = state["self_condition"]
            dw, dz, present_sc = sc[:3]
            decode = batch.cache.get("decode_z")
            if len(sc) == 4 or decode is not None:
                with torch.no_grad():
                    lattice_clean = sc[3] if len(sc) == 4 else decode(z.float() + dz.float())
                    frac_clean, _ = OrbitGeometry(batch, lattice_clean).expand(
                        w.float() + dw.float() * self.cfg.coord_scale
                    )
        if "frac" in state:
            batch.cache["_live_state_frac"] = state["frac"]
        try:
            ptok, present = self.pattern_tokens(
                batch, cond, state["lattice"], frac_clean, lattice_clean, present_sc
            )
            axis_combs = batch.cache.pop("_live_axis_combs", None)
        finally:
            batch.cache.pop("_live_state_frac", None)
            batch.cache.pop("_live_axis_combs", None)
        present_c = present.to(cond.dtype)

        if self.pxrd_conditioning_mode == "condition_only":
            summary, lat_bias, orb_bias = self.spectral_pooler(ptok)
            cond = cond + present_c * summary.to(cond.dtype) + (1.0 - present_c) * self.absent
            present_h = present[:, :, None].to(hidden.dtype)
            orbit_mask = valid[:, 3:, None].to(hidden.dtype)
            lat_delta = lat_bias.to(hidden.dtype)
            if self.axis_comb_proj is not None and axis_combs is not None:
                bsz = hidden.shape[0]
                public = batch.cache[PUBLIC_OBSERVATION_KEY]
                obs_w = (public[:, 0:1, :].float() * present[:, None].float()).view(bsz, 1, 256, 32)
                comb_w = axis_combs.float().view(bsz, 3, 256, 32)
                axis_feat = torch.cat(
                    (
                        comb_w.mean(dim=-1),
                        comb_w.amax(dim=-1),
                        (obs_w * comb_w).mean(dim=-1),
                        ((obs_w - comb_w) * comb_w).mean(dim=-1),
                    ),
                    dim=-1,
                )  # [B, 3, 1024]
                lat_delta = lat_delta + self.axis_comb_proj(axis_feat.to(hidden.dtype))
            p_lat_drop = float(getattr(self.cfg, "lattice_dropout", 0.0) or 0.0)
            if self.training and p_lat_drop > 0.0:
                lat_delta = F.dropout(lat_delta, p=p_lat_drop, training=True)
            spec_kv_tuple = None
            if self.spec_kv_proj is not None and self.spec_cross_blocks is not None:
                bsz, n_spec, _ = ptok.shape
                p_spec_drop = float(getattr(self.cfg, "spec_token_dropout", 0.0) or 0.0)
                ptok_in = F.dropout(ptok, p=p_spec_drop, training=True) if (self.training and p_spec_drop > 0.0) else ptok
                kv = self.spec_kv_proj(ptok_in.to(hidden.dtype)).view(
                    bsz * n_spec, 2, self.cfg.num_heads, self.cfg.d_model // self.cfg.num_heads
                )
                k_spec_flat = self.spec_k_norm(kv[:, 0])  # [B*256, H, Dh]
                v_spec_flat = kv[:, 1]  # [B*256, H, Dh]
                o_cnt = torch.zeros(bsz, device=hidden.device, dtype=torch.int32).index_add_(
                    0, batch.orbit_batch, torch.ones_like(batch.orbit_batch, dtype=torch.int32)
                )
                cu_q = torch.zeros(bsz + 1, device=hidden.device, dtype=torch.int32)
                cu_q[1:] = torch.cumsum(o_cnt, dim=0)
                cu_k = torch.arange(0, (bsz + 1) * n_spec, step=n_spec, device=hidden.device, dtype=torch.int32)
                max_q = max(1, int(batch.orbit_z.shape[0]))
                orbit_present = present.index_select(0, batch.orbit_batch)  # [O_total, 1]
                spec_kv_tuple = (k_spec_flat, v_spec_flat, cu_q, cu_k, max_q, n_spec, orbit_present)
                state["_spec_kv"] = spec_kv_tuple
            if not self.training:
                batch.cache["_pxrd_spec_cached_out"] = (summary, lat_delta, orb_bias, present_c, present_h, spec_kv_tuple)
            lat_part = hidden[:, :3] + present_h * lat_delta
            orb_part = hidden[:, 3:] + (present_h * orb_bias.to(hidden.dtype)) * orbit_mask
            hidden = torch.cat((lat_part, orb_part), dim=1)
            return hidden, valid, cond, None

        summary = self.pattern_summary(ptok.mean(dim=1))
        cond = cond + present_c * summary + (1.0 - present_c) * self.absent
        pattern = self.pattern_out(ptok.to(hidden.dtype)) + self.modality
        hidden = torch.cat([hidden, pattern], dim=1)
        valid = torch.cat(
            [
                valid,
                torch.ones(
                    valid.shape[0],
                    pattern.shape[1],
                    device=valid.device,
                    dtype=torch.bool,
                ),
            ],
            dim=1,
        )
        return hidden, valid, cond, None


    def get_orbit_spectral_fn(
        self,
        layer_idx: int,
        batch: PeriodicBatch,
        state: dict,
    ):
        if (
            self.spec_cross_blocks is None
            or (layer_idx % 2 != 1)
            or "_spec_kv" not in state
        ):
            return None
        cross_idx = layer_idx // 2
        if cross_idx >= len(self.spec_cross_blocks):
            return None
        k_spec_flat, v_spec_flat, cu_q, cu_k, max_q, n_spec, orbit_present = state["_spec_kv"]
        blk = self.spec_cross_blocks[cross_idx]
        return lambda pooled: blk(
            pooled, k_spec_flat, v_spec_flat, cu_q, cu_k, max_q, n_spec, orbit_present, batch.orbit_batch, batch.batch_size
        )


__all__ = [
    "AtomSpectralCrossAttention",
    "SpectralConditionPooler",
    "PXRDStandardOrbitDiT",
    "gpu_differentiable_bragg_comb",
    "gpu_fast_candidate_comb",
    "gpu_fast_structure_factor_pattern",
]
