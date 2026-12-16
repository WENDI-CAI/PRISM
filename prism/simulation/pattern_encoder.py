""" public-observation encoder and candidate-only differentiable feedback.

No function in this module consumes a truth reflection list, private scene,
instrument nuisance values, or simulator audit fields. Discrete reflection
support is rebuilt from the candidate cell and public hypothesis operations;
continuous Q positions, form factors and phases retain their Torch gradients.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from prism.models.common import RMSNorm, zero_module
from prism.models.crystal_dit.blocks import CrystalDiTBlock
from prism.simulation.runtime import q_adapter_contract
from prism.simulation.simulate import Sticks, reflection_q, structure_f2
from .contracts import GridSpec, HypothesisContext, ModelObservation, SIMULATION_VERSION

PUBLIC_OBSERVATION_KEY = "pxrd_public_observation"
HYPOTHESIS_KEY = "pxrd_hypothesis"
PATTERN_CHANNELS = 7
PATTERN_TOKENS = 256


def public_contexts(batch, *, max_cell_length_A=200.0, max_index=96,
                    max_candidates=2000000, max_reflections=200000) -> tuple[HypothesisContext, ...]:
    """Only prescribed SG operations are read; no cell/coordinates/truth HKLs."""
 # Headers need host integers for the public-context objects. Transfer each
 # vector once rather than synchronizing CUDA twice per structure. Integerize
 # the operation table in one kernel; padding is sliced away as before.
    groups = batch.sg.detach().cpu().tolist()
    operation_counts = batch.n_ops.detach().cpu().tolist()
    translations24 = torch.round(batch.trans * 24).long().detach()
    return tuple(HypothesisContext(
        spacegroup=groups[i],
        max_cell_length_A=max_cell_length_A, max_index=max_index,
        max_candidates=max_candidates, max_reflections=max_reflections,
        rotations=batch.rot[i, :operation_counts[i]].detach(),
        translations24=translations24[i, :operation_counts[i]],
    ) for i in range(batch.batch_size))


def _public_operations(context: HypothesisContext):
    if (context.rotations is None) != (context.translations24 is None):
        raise ValueError("public rotations and translations24 must be supplied together")
    if context.rotations is not None:
        return context.rotations, context.translations24
 # The public number denotes the standard setting. Nonstandard settings
 # must provide their public operation table explicitly.
    import gemmi
    group = gemmi.find_spacegroup_by_number(context.spacegroup)
    if group is None:
        raise ValueError("invalid public spacegroup")
    ops = list(group.operations())
    rotations = torch.tensor([op.rot for op in ops], dtype=torch.int64) // 24
    translations = torch.tensor([op.tran for op in ops], dtype=torch.int64)
    return rotations, translations


def _validate_candidate_capacity(context):
 # These are finite ordinary-path capacity thresholds, not support bounds
 # on manifold-decoded noisy or predicted lattices.
    try:
        length, index = float(context.max_cell_length_A), float(context.max_index)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("candidate cell-length and reflection-index budgets must be finite and positive") from None
    if (not math.isfinite(length) or length <= 0 or not math.isfinite(index)
            or index <= 0 or index != math.floor(index)
            or isinstance(context.max_index, bool)):
        raise ValueError("candidate cell-length and reflection-index budgets must be finite and positive")


def candidate_sticks(lattice: Tensor, contexts, grid: GridSpec | None = None) -> Sticks:
    """Budgeted candidate support, deliberately independent of batch.cache."""
    from .scattering import enumerate_candidate_reflections
    grid = grid or GridSpec()
    if lattice.ndim != 3 or lattice.shape[1:] != (3, 3) or len(contexts) != len(lattice):
        raise ValueError("candidate cell/context batch mismatch")
    if not torch.isfinite(lattice).all() or bool((torch.det(lattice.float()) <= 0).any()):
        raise ValueError("candidate cell must be finite and right handed")
    hs, ms, bs = [], [], []
    for i, context in enumerate(contexts):
        if not isinstance(context, HypothesisContext):
            raise TypeError("candidate rendering requires public HypothesisContext objects")
        _validate_candidate_capacity(context)
        if context.q_min > grid.q_min or context.q_max < grid.q_max or context.q_margin < 0:
            raise ValueError("public reflection coverage does not contain the model Q grid")
        lengths = lattice[i].detach().float().norm(dim=-1)
        if bool((lengths > context.max_cell_length_A).any()):
            raise ValueError("candidate cell exceeds the declared public cell-length budget")
        upper = grid.q_max + context.q_margin
        hmax = torch.floor(lengths * (upper / (2 * math.pi)))
        if bool((hmax > context.max_index).any()):
            raise ValueError("candidate cell exceeds the declared public reflection-index budget")
        rotations, translations = _public_operations(context)
        hkl, mult = enumerate_candidate_reflections(
            lattice[i], rotations=rotations, translations24=translations,
            q_max=upper, q_min=max(0.0, grid.q_min - context.q_margin),
            max_candidates=context.max_candidates, max_reflections=context.max_reflections,
        )
        hs.append(torch.as_tensor(hkl, device=lattice.device, dtype=torch.float32).reshape(-1, 3))
        ms.append(torch.as_tensor(mult, device=lattice.device, dtype=torch.float32).reshape(-1))
        bs.append(torch.full((len(hkl),), i, device=lattice.device, dtype=torch.long))
    return Sticks(torch.cat(bs), torch.cat(hs), torch.cat(ms),
                  torch.zeros(sum(len(x) for x in hs), device=lattice.device))


def _candidate_capacity_overflow(error):
 # All four ordinary-path capacity guards select complete streaming.
 # In manifold mode neither noisy nor predicted lattice lengths are limited
 # by these renderer settings. Invalid geometry/public support still fails.
    message = str(error)
    return (message.startswith("candidate reflection box ") and " exceeds budget " in message
            or message.startswith("candidate reflections exceed budget ")
            or message == "candidate cell exceeds the declared public cell-length budget"
            or message == "candidate cell exceeds the declared public reflection-index budget")


_STREAMING_NOTIFIED = set()


def _streaming_candidate_support(lattice, contexts, grid, error):
    """Freeze complete candidate support, independent of fast-path capacities.

 The model's manifold lattice decoder has wider support than legacy length
 and index capacities. They may choose an execution algorithm but must not
 clamp the lattice, remove reflections or reject a valid training sample.
 candidate_sticks retains its strict materialization API for direct callers.
 """
    import numpy as np
    import warnings
    frozen = []
    for i, context in enumerate(contexts):
        if not isinstance(context, HypothesisContext):
            raise TypeError("candidate rendering requires public HypothesisContext objects")
        _validate_candidate_capacity(context)
        if context.q_min > grid.q_min or context.q_max < grid.q_max or context.q_margin < 0:
            raise ValueError("public reflection coverage does not contain the model Q grid")
        upper = grid.q_max + context.q_margin
        rotations, translations = _public_operations(context)
        def array(value):
            if isinstance(value, Tensor):
                value = value.detach().cpu().numpy()
            return np.array(value, copy=True)
        frozen.append((array(lattice[i]), array(rotations), array(translations),
                       upper, max(0., grid.q_min - context.q_margin),
                       context.max_candidates, context.max_reflections))
    message = str(error)
    reason = ("length" if "cell-length" in message else "index" if "reflection-index" in message
              else "box" if message.startswith("candidate reflection box ") else "reflections")
    if reason not in _STREAMING_NOTIFIED:
        largest = max(frozen, key=lambda value: float(np.linalg.norm(value[0].astype(np.float64), axis=1).max()))
        lengths = np.linalg.norm(largest[0].astype(np.float64), axis=1)
        indices = np.floor(lengths * (largest[3] / (2 * math.pi)))
        warnings.warn(
            f"PXRD online candidate uses complete streaming support ({error}); "
            f"largest_cell_lengths_A={lengths.tolist()}, hmax={indices.tolist()}; "
            "no reflections or structures are dropped", RuntimeWarning, stacklevel=2,
        )
        _STREAMING_NOTIFIED.add(reason)
    return tuple(frozen)


def _stream_candidate_sticks(support, device, chunk_size):
    from .candidate_streaming import iter_candidate_reflections
    cell, rotations, translations, upper, lower, candidates, reflections = support
    for hkl, mult in iter_candidate_reflections(
        cell, rotations, translations, upper, q_min=lower,
        max_candidates=candidates, max_reflections=reflections, chunk_size=chunk_size,
    ):
 # All integers up to 2**24 are exactly representable in FP32. Beyond
 # that, retain FP64 integers and evaluate that slab's geometry in FP64.
        wide = hkl.size and (int(hkl.min()) < -(2**24) or int(hkl.max()) > 2**24)
        yield Sticks(
            torch.zeros(len(hkl), device=device, dtype=torch.long),
            torch.as_tensor(hkl, device=device, dtype=torch.float64 if wide else torch.float32),
            torch.as_tensor(mult, device=device, dtype=torch.float32),
            torch.zeros(len(hkl), device=device),
        )


def _stream_periodic_block(sticks, cell, frac, z, nh, valid, sigma, grid):
    """The same periodic equations as prepare_periodic_candidate, one slab."""
    if sticks.hkl.dtype == torch.float64:
        cell, frac = cell.double(), frac.double()
    f2 = structure_f2(sticks, frac, z, nh, valid, cell)
    q, _ = reflection_q(sticks, cell)
    masses = cell.new_tensor(_mass_table())
    mass = ((masses[z] + nh * masses[1]) * valid).sum(-1)
    volume = torch.det(cell)
    area = 2 * math.pi ** 2 * sticks.mult * f2 * torch.exp(-4.0 * (q / (4 * math.pi)).square())
    area = area / (volume[sticks.batch] * mass[sticks.batch] * q.square()).clamp_min(1e-20)
    return _bin_integrated_gaussians(q, area, sticks.batch, 1, sigma, grid)


class _StreamPeriodicRender(torch.autograd.Function):
    """Bounded first-order autograd: recompute one slab at a time in backward.

 Saving all chunk graphs would still make memory proportional to reflection
 count. Only the original inputs and frozen CPU geometry are retained here.
 The gradient treats discrete support as fixed, just like candidate_sticks.
 """
    @staticmethod
    def forward(ctx, lattice, frac, z, nh, valid, supports, grid, sigma):
        ctx.save_for_backward(lattice, frac, z, nh, valid)
        ctx.supports, ctx.grid, ctx.sigma = supports, grid, sigma
        ctx.amp_enabled = torch.is_autocast_enabled(lattice.device.type)
        ctx.amp_dtype = torch.get_autocast_dtype(lattice.device.type)
        out = lattice.new_zeros(len(lattice), grid.n_bins)
        for i, support in enumerate(supports):
            for sticks in _stream_candidate_sticks(support, lattice.device, 1024):
                out[i:i+1].add_(_stream_periodic_block(
                    sticks, lattice[i:i+1], frac[i:i+1], z[i:i+1],
                    nh[i:i+1], valid[i:i+1], sigma, grid,
                ))
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        lattice, frac, z, nh, valid = ctx.saved_tensors
        need_cell, need_frac = ctx.needs_input_grad[:2]
        grad_cell = torch.zeros_like(lattice) if need_cell else None
        grad_frac = torch.zeros_like(frac) if need_frac else None
        for i, support in enumerate(ctx.supports):
            for sticks in _stream_candidate_sticks(support, lattice.device, 1024):
                with torch.enable_grad(), torch.autocast(
                    device_type=lattice.device.type, enabled=ctx.amp_enabled, dtype=ctx.amp_dtype,
                ):
                    cell = lattice[i:i+1].detach().requires_grad_(need_cell)
                    coords = frac[i:i+1].detach().requires_grad_(need_frac)
                    inputs = tuple(x for x in (cell, coords) if x.requires_grad)
                    out = _stream_periodic_block(
                        sticks, cell, coords, z[i:i+1], nh[i:i+1], valid[i:i+1],
                        ctx.sigma, ctx.grid,
                    )
                    gradients = iter(torch.autograd.grad(
                        out, inputs, grad_outputs=grad_output[i:i+1],
                    ))
                    if need_cell:
                        grad_cell[i:i+1].add_(next(gradients))
                    if need_frac:
                        grad_frac[i:i+1].add_(next(gradients))
        return grad_cell, grad_frac, None, None, None, None, None, None


@dataclass(frozen=True)
class _StreamedPeriodicCandidate:
    lattice: Tensor
    frac: Tensor
    z: Tensor
    nh: Tensor
    valid: Tensor
    supports: tuple
    grid: GridSpec
    q_margin: float


def _bin_integrated_gaussians(q: Tensor, area: Tensor, index: Tensor, bsz: int,
                              sigma: float, grid: GridSpec) -> Tensor:
    """Gaussian bin-integrated density with a six-sigma candidate-local stencil."""
    has_grad = torch.is_grad_enabled() and (q.requires_grad or area.requires_grad)
    chunk = 8192 if has_grad else 262144
    if q.numel() > chunk:
        from torch.utils.checkpoint import checkpoint
        result = q.new_zeros(bsz, grid.n_bins)
        for start in range(0, q.numel(), chunk):
            sl = slice(start, start + chunk)
            def block(qq, aa, bb=index[sl]):
                return _bin_integrated_gaussians(qq, aa, bb, bsz, sigma, grid)
            if has_grad:
                part = checkpoint(block, q[sl], area[sl], use_reentrant=False)
            else:
                part = block(q[sl], area[sl])
            result = result + part
        return result
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive")
    width = (grid.q_max - grid.q_min) / grid.n_bins
    half = int(math.ceil(6 * sigma / width)) + 1
    offsets = torch.arange(-half, half + 1, device=q.device)
    center = torch.floor((q.detach() - grid.q_min) / width).long()
    raw = center[:, None] + offsets[None]
    inside = (raw >= 0) & (raw < grid.n_bins)
    slots = raw.clamp(0, grid.n_bins - 1)
    left = grid.q_min + raw.to(q.dtype) * width
    scale = math.sqrt(2) * sigma
    integral = 0.5 * (torch.erf((left + width - q[:, None]) / scale)
                      - torch.erf((left - q[:, None]) / scale))
    values = integral * area[:, None] * inside / width
    out = q.new_zeros(bsz * grid.n_bins)
    out = out.index_add(0, (index[:, None] * grid.n_bins + slots).reshape(-1), values.reshape(-1))
    return out.view(bsz, grid.n_bins)


@lru_cache(maxsize=1)
def _mass_table():
    import gemmi
    return tuple([0.] + [float(gemmi.Element(z).weight) for z in range(1, 120)])


@dataclass(frozen=True)
class PreparedPeriodicCandidate:
    """Differentiable, candidate-owned Bragg terms for one immutable state.

 Preparation owns its reflection support; it never accepts truth HKLs.
 Keep this object within the operation that prepared it. A changed lattice,
 coordinates, composition, public operations or grid requires preparation
 again. Rendering multiple widths shares the same autograd graph.
 Oversized support instead uses _StreamedPeriodicCandidate, which recomputes
 per width and backward to keep memory independent of reflection count.
 """
    q: Tensor
    area: Tensor
    index: Tensor
    batch_size: int
    grid: GridSpec
    q_margin: float
    gradient_anchor: Tensor


def prepare_periodic_candidate(batch, lattice: Tensor, frac: Tensor, contexts, *,
                               grid: GridSpec | None = None) -> PreparedPeriodicCandidate | _StreamedPeriodicCandidate:
    """Prepare Q and area once, retaining coordinate and lattice gradients.

 area_h = 2*pi^2*m_h*|F_h|^2*exp(-2B*s_h^2)/(V*M*Q_h^2).
 Exact known H counts sit at their parent atom; unknown counts contribute
 zero. Fractional positions must satisfy the public SG, for example through
 OrbitGeometry.expand. Width-specific rendering is deliberately separate.
 """
    grid = grid or GridSpec()
    lattice, frac = lattice.float(), frac.float()
    try:
        sticks = candidate_sticks(lattice, contexts, grid)
    except ValueError as error:
        if not _candidate_capacity_overflow(error):
            raise
 # Release support already materialized in the failed ordinary path.
        error.__traceback__ = None
        supports = _streaming_candidate_support(lattice, contexts, grid, error)
        nh = torch.where(batch.atom_nh_count_known, batch.atom_nh_count,
                         torch.zeros_like(batch.atom_nh_count))
        return _StreamedPeriodicCandidate(
            lattice, frac, batch.atom_z, nh, batch.atom_valid, supports, grid,
            min(c.q_margin for c in contexts),
        )
    nh = torch.where(batch.atom_nh_count_known, batch.atom_nh_count,
                     torch.zeros_like(batch.atom_nh_count))
    if torch.is_grad_enabled() and (frac.requires_grad or lattice.requires_grad) and len(sticks.hkl) * frac.shape[1] > 4_194_304:
        from torch.utils.checkpoint import checkpoint
        parts = []
        for start in range(0, len(sticks.hkl), 2048):
            sl = slice(start, start + 2048)
            local = Sticks(sticks.batch[sl], sticks.hkl[sl], sticks.mult[sl], sticks.f2[sl])
            def block(ff, ll, support=local):
                return structure_f2(support, ff, batch.atom_z, nh, batch.atom_valid, ll)
            parts.append(checkpoint(block, frac, lattice, use_reentrant=False))
        f2 = torch.cat(parts)
    else:
        f2 = structure_f2(sticks, frac, batch.atom_z, nh, batch.atom_valid, lattice)
    q, _ = reflection_q(sticks, lattice)
    masses = lattice.new_tensor(_mass_table())
    mass = ((masses[batch.atom_z] + nh * masses[1]) * batch.atom_valid).sum(-1)
    volume = torch.det(lattice)
    area = 2 * math.pi ** 2 * sticks.mult * f2 * torch.exp(-4.0 * (q / (4 * math.pi)).square())
    area = area / (volume[sticks.batch] * mass[sticks.batch] * q.square()).clamp_min(1e-20)
    return PreparedPeriodicCandidate(
        q, area, sticks.batch, len(lattice), grid,
        min(c.q_margin for c in contexts),
        lattice.sum() * 0.0 + frac.sum() * 0.0,
    )


def render_prepared_candidate(prepared: PreparedPeriodicCandidate, *,
                              sigma: float = 0.006) -> Tensor:
    """Render one width without repeating support or structure-factor work."""
    if not isinstance(prepared, (PreparedPeriodicCandidate, _StreamedPeriodicCandidate)):
        raise TypeError("expected a PreparedPeriodicCandidate")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive")
    if prepared.q_margin < 6 * sigma:
        raise ValueError("public Q margin is insufficient for the declared profile width")
    if isinstance(prepared, _StreamedPeriodicCandidate):
        return _StreamPeriodicRender.apply(
            prepared.lattice, prepared.frac, prepared.z, prepared.nh, prepared.valid,
            prepared.supports, prepared.grid, sigma,
        )
    return _bin_integrated_gaussians(
        prepared.q, prepared.area, prepared.index, prepared.batch_size,
        sigma, prepared.grid,
    ) + prepared.gradient_anchor


def periodic_candidate_render(batch, lattice: Tensor, frac: Tensor, contexts, *,
                              sigma: float = 0.006, grid: GridSpec | None = None) -> Tensor:
    """Ideal periodic Bragg density per mass, retaining the single-width API."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive")
    if any(c.q_margin < 6 * sigma for c in contexts):
        raise ValueError("public Q margin is insufficient for the declared profile width")
    prepared = prepare_periodic_candidate(batch, lattice, frac, contexts, grid=grid)
    return render_prepared_candidate(prepared, sigma=sigma)


@torch.no_grad()
def candidate_comb(lattice: Tensor, contexts, grid: GridSpec | None = None) -> Tensor:
    grid = grid or GridSpec()
    try:
        sticks = candidate_sticks(lattice.float(), contexts, grid)
    except ValueError as error:
        if not _candidate_capacity_overflow(error):
            raise
 # A traceback would retain earlier cells' GPU support during streaming.
        error.__traceback__ = None
        cells = lattice.float()
        supports = _streaming_candidate_support(cells, contexts, grid, error)
        out = cells.new_zeros(len(cells), grid.n_bins)
        for i, support in enumerate(supports):
            for local in _stream_candidate_sticks(support, cells.device, 4096):
                local_cell = cells[i:i+1]
                if local.hkl.dtype == torch.float64:
                    local_cell = local_cell.double()
                q, _ = reflection_q(local, local_cell)
                out[i:i+1].add_(_bin_integrated_gaussians(
                    q, torch.log1p(local.mult), local.batch, 1, .004, grid,
                ))
        return out / out.amax(-1, keepdim=True).clamp_min(1e-12)
    q, _ = reflection_q(sticks, lattice.float())
    out = _bin_integrated_gaussians(q, torch.log1p(sticks.mult), sticks.batch,
                                   len(lattice), 0.004, grid)
    return out / out.amax(-1, keepdim=True).clamp_min(1e-12)


def validate_model_observation(observation: ModelObservation, grid: GridSpec) -> None:
    if not isinstance(observation, ModelObservation):
        raise TypeError("expected an adapted public ModelObservation")
    if observation.grid != grid or observation.channels.shape != (4, grid.n_bins):
        raise ValueError("ModelObservation grid/channel semantics do not match ")
    if not torch.isfinite(observation.channels).all():
        raise ValueError("nonfinite public model channels")
    if not math.isfinite(observation.public_scale) or observation.public_scale <= 0:
        raise ValueError("public robust scale must be finite and positive")
    values = (observation.intensity, observation.coverage,
              observation.valid_fraction, observation.saturated_fraction)
    if any(v.shape != (grid.n_bins,) or not torch.isfinite(v).all() for v in values):
        raise ValueError("invalid adapted public observation values")
    expected = torch.stack([torch.asinh(observation.intensity / observation.public_scale),
                            observation.valid_fraction, observation.saturated_fraction,
                            observation.coverage])
    if not torch.allclose(observation.channels, expected.to(observation.channels), atol=2e-6, rtol=2e-6):
        raise ValueError("public channels disagree with signed-asinh observation semantics")
    fractions = observation.channels[1:]
    if bool(((fractions < 0) | (fractions > 1)).any()):
        raise ValueError("public observation fractions must lie in [0,1]")
    if bool((fractions[0] + fractions[1] > fractions[2] + 1e-5).any()):
        raise ValueError("valid/saturated fractions exceed coverage")


class PatternEncoder(nn.Module):
    """8192 bins -> 256 tokens, physical Q features and 1/8,1/16,1/32 scales."""
    def __init__(self, d_pattern: int, d_cond: int, layers: int, heads: int, ffn: int):
        super().__init__()
        self.grid = GridSpec()
        self.n_tokens = PATTERN_TOKENS
        channels = [64, 128, 256, 384, 512, 512]
        self.stem = nn.Sequential(nn.Conv1d(PATTERN_CHANNELS, 64, 9, padding=4), nn.GELU())
        self.stages = nn.ModuleList(nn.Sequential(
            nn.Conv1d(a, b, 5, stride=2, padding=2), nn.GroupNorm(8, b), nn.GELU(),
        ) for a, b in zip(channels[:-1], channels[1:]))
        self.scale_projections = nn.ModuleList(nn.Linear(c, d_pattern) for c in channels[-3:])
        token_q = self.grid.centers(dtype=torch.float32).reshape(self.n_tokens, 32).mean(-1)
        frequencies = 2 * math.pi * 2.0 ** torch.arange(-2, 6, dtype=torch.float32)
        phase = token_q[:, None] * frequencies[None]
        physical = torch.cat([token_q[:, None], torch.log1p(token_q[:, None]),
                              phase.sin(), phase.cos()], dim=-1)
        self.register_buffer("physical_q_features", physical, persistent=False)
        self.position_projection = nn.Linear(physical.shape[-1], d_pattern, bias=False)
        self.cond_proj = nn.Linear(d_cond, d_pattern)
        self.blocks = nn.ModuleList(CrystalDiTBlock(
            d_model=d_pattern, d_cond=d_pattern, num_heads=heads, d_ffn=ffn,
            attention_backend="sdpa", pair_bias_enabled=False,
        ) for _ in range(layers))
        self.norm = RMSNorm(d_pattern)

    def get_extra_state(self):
        return None

    def set_extra_state(self, state):
        return None

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1:] != (PATTERN_CHANNELS, self.grid.n_bins):
            raise ValueError(" pattern encoder requires [B,7,8192]")
        h = self.stem(x)
        features = []
        for i, stage in enumerate(self.stages):
            h = stage(h)
            if i >= 2:
                if h.is_cuda and h.shape[-1] % self.n_tokens == 0:
                    stride = h.shape[-1] // self.n_tokens
                    pooled_h = (
                        h
                        if stride == 1
                        else h.view(h.shape[0], h.shape[1], self.n_tokens, stride).mean(dim=-1)
                    )
                    features.append(pooled_h.transpose(1, 2))
                else:
                    features.append(F.adaptive_avg_pool1d(h, self.n_tokens).transpose(1, 2))
        h = sum(proj(value) for proj, value in zip(self.scale_projections, features)) / math.sqrt(3)
        h = h + self.position_projection(self.physical_q_features.to(h.dtype))[None]
        c = self.cond_proj(cond)
        valid = torch.ones(h.shape[:2], device=h.device, dtype=torch.bool)
        valid._all_valid = True
        valid._has_valid_prefix = True
        for block in self.blocks:
            h = block(h, condition=c, token_valid=valid, attention_bias=None)
        return self.norm(h)


_FEEDBACK_SCOPE_KEY = "_pxrd_candidate_feedback_scope"


@dataclass
class _CandidateFeedbackScope:
    value: tuple[Tensor, Tensor] | None = None


@contextmanager
def candidate_feedback_scope(batch):
    """Reuse only physical feedback within one flow prediction's CFG pair.

 Conditional and unconditional calls have identical candidate state and
 self-condition; only public observation presence changes. This scope must
 not span timesteps or training pre-pass/main-pass calls. No encoded tokens,
 time features or neural activations are retained. The cache entry is removed
 even when either CFG branch fails.
 """
    sentinel = object()
    previous = batch.cache.get(_FEEDBACK_SCOPE_KEY, sentinel)
    batch.cache[_FEEDBACK_SCOPE_KEY] = _CandidateFeedbackScope()
    try:
        yield
    finally:
        if previous is sentinel:
            batch.cache.pop(_FEEDBACK_SCOPE_KEY, None)
        else:
            batch.cache[_FEEDBACK_SCOPE_KEY] = previous


_TRAINING_COMB_SCOPE_KEY = "_pxrd_training_candidate_comb_scope"


@dataclass
class _TrainingCandidateCombScope:
    state_factory: object = None
    key: tuple | None = None
    value: Tensor | None = None
    references: tuple = ()


@contextmanager
def training_candidate_comb_scope(batch):
    """Reuse detached current-cell combs only during one training_loss call.

 This is separate from the CFG feedback scope: the SC prediction and every
 neural encoding are always recomputed. Nested calls restore the outer scope,
 and exceptional exits release the cached tensors as well.
 """
    sentinel = object()
    previous = batch.cache.get(_TRAINING_COMB_SCOPE_KEY, sentinel)
    batch.cache[_TRAINING_COMB_SCOPE_KEY] = _TrainingCandidateCombScope()
    try:
        yield
    finally:
        if previous is sentinel:
            batch.cache.pop(_TRAINING_COMB_SCOPE_KEY, None)
        else:
            batch.cache[_TRAINING_COMB_SCOPE_KEY] = previous


@contextmanager
def training_candidate_comb_state(batch, state_factory):
    """Bind the decoder's original inputs for one current-state prediction.

 The decoder makes a new lattice tensor on each SC/main pass. A factory
 reads the original state, prior and public-chart tensors at feedback time,
 so replacing or changing any input invalidates the previous detached comb.
 """
    scope = batch.cache.get(_TRAINING_COMB_SCOPE_KEY)
    if not isinstance(scope, _TrainingCandidateCombScope):
        yield
        return
    previous = scope.state_factory
    scope.state_factory = state_factory
    try:
        yield
    finally:
        scope.state_factory = previous


def _training_candidate_comb(batch, lattice, contexts, grid):
    scope = batch.cache.get(_TRAINING_COMB_SCOPE_KEY)
    if not isinstance(scope, _TrainingCandidateCombScope) or scope.state_factory is None:
        return candidate_comb(lattice, contexts, grid)
    tensors, settings = scope.state_factory()
    context_key = []
    references = list(tensors)
    for context in contexts:
        if not isinstance(context, HypothesisContext):
            scope.key, scope.value, scope.references = None, None, ()
            return candidate_comb(lattice, contexts, grid)
        context_key.append((
            id(context), context.spacegroup, context.max_candidates,
            context.q_margin, context.q_min, context.q_max,
            context.max_reflections, context.max_index, context.max_cell_length_A,
        ))
        references.extend(value for value in (context.rotations, context.translations24)
                          if value is not None)
    if any(not isinstance(value, Tensor) for value in references):
 # Public operations historically also accept mutable NumPy arrays and
 # lists. Preserve that API, but never cache without mutation counters.
        scope.key, scope.value, scope.references = None, None, ()
        return candidate_comb(lattice, contexts, grid)
    try:
        tensor_key = tuple((id(value), value._version) for value in references)
    except RuntimeError:
 # Inference tensors have no version counter. They can be mutated in
 # inference_mode, so fail closed instead of trusting identity alone.
        scope.key, scope.value, scope.references = None, None, ()
        return candidate_comb(lattice, contexts, grid)
    token = batch.cache.get("state_version")
    device_type = lattice.device.type
    autocast = torch.is_autocast_enabled(device_type)
    precision = (autocast, torch.get_autocast_dtype(device_type) if autocast else None,
                 torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
    key = (tensor_key, tuple(context_key), settings, grid, id(token), precision)
    if scope.key == key and scope.value is not None:
        return scope.value
    value = candidate_comb(lattice, contexts, grid).detach()
    scope.key, scope.value = key, value
 # Keep every identity-bearing object alive to prevent Python id reuse.
    scope.references = (*references, *contexts, token)
    return value


def _selected_render_batch(batch, indices):
 # Candidate rendering uses public chemical composition only, so an atom
 # tensor view avoids rebuilding orbit/graph metadata for the active subset.
    return SimpleNamespace(**{
        name: getattr(batch, name).index_select(0, indices)
        for name in ("atom_z", "atom_nh_count", "atom_nh_count_known", "atom_valid")
    })






# Keep the historical orbit/JiT factories separate: old parameter and output
# contracts are not shape-mapped into this architecture.


