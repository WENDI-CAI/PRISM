"""Orbit-token JiT/DiT fields with versioned periodic environments.

The transformer sees three lattice tokens and one token per Wyckoff orbit.
The legacy path retains its bounded image field and orbit-row logsumexp;
subsequent learned head mixing is not an exact full-cell softmax quotient.
The noncovalent_v2 path uses complete per-crystal periodic neighbourhoods,
image-specific chemical exclusions, and learned orbit environment descriptors.
Physical neighbour counts and global orbit topology are distinct quantities.

The geometric head combines radial-weighted neighbour displacement vectors and
projects predictions onto each orbit's allowed degrees of freedom. Optional
frame features and the direct clean-coordinate head select a coordinate frame;
the complete model does not claim representative/frame invariance.
Self-conditioning supplies a separate clean-endpoint environment, whose absent
samples are masked after affine projections in the noncovalent_v2 path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from prism.core.lattice_manifold import NUM_LATTICE_TEMPLATES
from prism.models.common import GaussianRBF, RMSNorm, TimeEmbedding, zero_module
from prism.models.crystal_dit.blocks import CrystalDiTBlock, FinalAdaNorm
from prism.manifold.data import CATEGORIES, MAX_HOPS, PeriodicBatch
from prism.manifold.model_fullcell import (  # noqa: F401 (re-exported helpers)
    PeriodicGraphEncoder,
    formal_charge_features,
    edge_bond_ids,
    graph_hops,
    image_shifts,
    multi_image_rbf,
    quintic_envelope,
)
from prism.manifold.orbit import OrbitGeometry, fp32
from prism.manifold.graph import representative_hops
from prism.periodic.chemical_features import NUM_BOND_TYPES

TOKEN_ALIGN = 8  # pad the token sequence to a multiple of this (tensor-core alignment)


@dataclass
class PRISMDiTConfig:
    d_model: int = 1024
    num_heads: int = 16
    num_layers: int = 24
    d_ffn: int = 2816
    d_pair: int = 128
    num_rbf: int = 32
    num_vector_rbf: int = 16
    head_rank: int = 16
    contact_cutoff: float = 8.0
    num_graph_layers: int = 2
    coord_scale: float = 8.0
    self_conditioning: bool = True
    pair_bias: bool = True  # kept for config compatibility; the orbit model always uses it
    gradient_checkpointing: bool = False
    attention_backend: str = "sdpa"
    max_images: int = 343
    num_fourier: int = 4  # unused (no absolute-position features); kept for old configs
    num_self_rbf: int = 24
    self_cutoff: float = 48.0
    head_pair: bool = True  # pair features (hops, relations, distance RBF) in the head coefficients
    frame_features: bool = False  # representative absolute position + linear head (not equivariant)
    prediction_type: str = "velocity"  # legacy checkpoint default; "x" predicts clean state
    backbone: str = "dit"  # legacy Crystal-DiT or the JiT crystal adaptation
    jit_bottleneck_dim: int = 64
    jit_dropout: float = 0.0  # applied in the middle half of JiT blocks only
    chemical_features: bool = False  # explicit, provenance-backed chemistry
 # Opt-in full-cell instance/context and image-specific interaction attention.
    entity_attention: bool = False
    entity_bias_backend: str = "reference"  # compact keeps dense attention and all learned biases
    minimum_image_backend: str = "torch"  # reference default for existing checkpoints
    entity_context_dim: int = 64
    entity_pair_dim: int = 16
    entity_pair_chunk: int = 262144
    geometry_time_floor: float = 0.1
 # Legacy defaults preserve existing checkpoint execution. Optimized mode
 # retains cutoff/budgets, with a versioned tie rule at truncated image shells.
    compute_geometry_mode: str = "legacy"
    geometry_query_chunk: int = 32
    geometry_key_chunk: int = 128
    geometry_image_chunk: int = 27
    geometry_chunk_elements: int = 16_777_216
 # Reversible execution option; image candidates and model weights are unchanged.
    active_self_condition_geometry: bool = False
 # New recipes explicitly opt into physical, image-aware local environments.
 # Legacy checkpoints keep their original radial field and LSE aggregation.
    periodic_bias_mode: str = "legacy"  # legacy | noncovalent_v2
    periodic_neighbor_work_elements: int = 134_217_728
    periodic_edge_chunk_size: int = 65_536
    periodic_reduction: str = "auto"  # auto | sparse | dense; same physical field


# ---------------------------------------------------------------------------
# Orbit layout helpers
# ---------------------------------------------------------------------------


def orbit_layout(batch: PeriodicBatch):
    """Padded orbit indexing: ``(orbit_valid [B,O], rep_atom [B,O], key_slot [B,N])``."""

    cached = batch.cache.get("orbit_layout")
    if cached is not None:
        return cached
    b, n = batch.atom_valid.shape
    o = max(1, batch.max_orbits)
    device = batch.atom_valid.device
    valid = torch.zeros(b, o, dtype=torch.bool, device=device)
    valid[batch.orbit_batch, batch.orbit_slot] = True
    rep = torch.zeros(b, o, dtype=torch.long, device=device)
    rep[batch.orbit_batch, batch.orbit_slot] = batch.orbit_atom
 # orbit slot of every atom (global orbit index -> slot within its graph)
    key_slot = batch.orbit_slot[batch.atom_orbit.clamp(0, batch.orbit_slot.numel() - 1)]
    key_slot = torch.where(batch.atom_valid, key_slot, torch.zeros_like(key_slot))
    out = (valid, rep, key_slot)
    batch.cache["orbit_layout"] = out
    return out


@torch.no_grad()
@fp32
def representative_geometry(frac: Tensor, lattice: Tensor, atom_valid: Tensor, rep: Tensor, orbit_valid: Tensor, rbf: GaussianRBF, vrbf: GaussianRBF | None, cutoff: float, max_images: int):
    """Rows = orbit representatives, columns = all full-cell atoms, all images.

 Returns ``feat [B,O,N,R]`` (sum of enveloped RBFs of the distances to all
 lattice images of atom j within ``cutoff``), ``vec [B,O,N,Rv,3]`` (the
 same with unit displacement vectors, for the equivariant head) and
 ``dmin [B,O,N]``. The zero image of the representative itself is
 excluded; its other lattice images are included.
 """

    bsz, n, _ = frac.shape
    o = rep.shape[1]
    q = torch.gather(frac, 1, rep[..., None].expand(bsz, o, 3))
    delta = frac[:, None, :, :] - q[:, :, None, :]
    delta = delta - delta.round()
    shifts = image_shifts(lattice, cutoff, max_images)
    r = rbf.centers.numel()
    rv = vrbf.centers.numel() if vrbf is not None else 0
    feat = torch.zeros(bsz, o, n, r, device=frac.device, dtype=frac.dtype)
    vec = torch.zeros(bsz, o, n, rv, 3, device=frac.device, dtype=frac.dtype) if vrbf is not None else None
    dmin = torch.full((bsz, o, n), 1e4, device=frac.device, dtype=frac.dtype)
    cols = torch.arange(n, device=frac.device)
    is_rep = (cols[None, None, :] == rep[:, :, None]).unsqueeze(-1)
    pair_valid = (orbit_valid[:, :, None] & atom_valid[:, None, :]).unsqueeze(-1)
    per_shift = bsz * o * n * max(r, 3 * rv + 3)
    chunk = max(1, min(27, int(1.5e8 // max(1, per_shift))))
    for s in shifts.split(chunk):
        d_frac = delta.unsqueeze(-2) + s  # [B,O,N,S,3]
        d_cart = torch.einsum("bonsk,bkl->bonsl", d_frac, lattice)
        d = d_cart.norm(dim=-1)
        zero_shift = (s.abs().sum(-1) == 0)
        usable = pair_valid & ~(is_rep & zero_shift) & (d < cutoff)
        dmin = torch.minimum(dmin, torch.where(usable, d, torch.full_like(d, 1e4)).amin(-1))
        if not bool(usable.any()):
            continue
        env = quintic_envelope(d, cutoff) * usable
        feat = feat + torch.einsum("bons,bonsr->bonr", env, rbf(d))
        if vec is not None:
            unit = d_cart / d.clamp_min(1e-6).unsqueeze(-1)
            vec = vec + torch.einsum("bons,bonsr,bonsx->bonrx", env, vrbf(d), unit)
    return feat, vec, dmin


@torch.no_grad()
@fp32
def self_image_geometry(frac: Tensor, lattice: Tensor, atom_valid: Tensor, rep: Tensor, orbit_valid: Tensor, key_slot: Tensor, rbf: GaussianRBF):
    """Each representative to the closest lattice image of every other atom of
 its own orbit, at any distance (no cutoff).

 These displacements encode where the atom sits relative to the symmetry
 elements (twice its distance to an inversion centre, axis or plane), the
 only absolute-position information that is physically meaningful.
 Returns ``feat [B,O,R]`` and ``vec [B,O,R,3]`` (radial-basis-weighted unit
 vectors).
 """

    bsz, n, _ = frac.shape
    o = rep.shape[1]
    q = torch.gather(frac, 1, rep[..., None].expand(bsz, o, 3))
    delta = frac[:, None, :, :] - q[:, :, None, :]
    delta = delta - delta.round()
    cols = torch.arange(n, device=frac.device)
    same = (key_slot[:, None, :] == torch.arange(o, device=frac.device)[None, :, None]) & atom_valid[:, None, :] & orbit_valid[:, :, None]
    same = same & (cols[None, None, :] != rep[:, :, None])
    best = torch.full((bsz, o, n), 1e4, device=frac.device, dtype=frac.dtype)
    best_vec = torch.zeros(bsz, o, n, 3, device=frac.device, dtype=frac.dtype)
    grid = torch.tensor([-1.0, 0.0, 1.0], device=frac.device, dtype=frac.dtype)
    for sx in grid:
        for sy in grid:
            for sz in grid:
                cart = (delta + torch.stack([sx, sy, sz])) @ lattice[:, None]
                d = cart.norm(dim=-1)
                better = d < best
                best = torch.where(better, d, best)
                best_vec = torch.where(better.unsqueeze(-1), cart, best_vec)
    weight = same.to(frac.dtype)
    basis = rbf(best) * weight.unsqueeze(-1)  # [B,O,N,R]
    count = weight.sum(-1).clamp_min(1.0)[..., None]
    feat = basis.sum(2) / count
    unit = best_vec / best.clamp_min(1e-6).unsqueeze(-1)
    vec = torch.einsum("bonr,bonx->borx", basis, unit) / count[..., None]
    return feat, vec


@torch.no_grad()
@fp32
def representative_geometry_chunked(
    frac: Tensor, lattice: Tensor, atom_valid: Tensor, rep: Tensor,
    orbit_valid: Tensor, rbf: GaussianRBF, vrbf: GaussianRBF | None,
    cutoff: float, max_images: int, *, query_chunk: int = 32,
    key_chunk: int = 128, image_chunk: int = 27,
    max_chunk_elements: int = 16_777_216,
    shifts: Tensor | None = None, chunk_batch_size: int | None = None,
):
    """The representative field with bounded query/key/image temporaries.

 The image set is selected once for the whole batch with the bounded,
 deterministic optimized image enumeration. At a truncated shell its
 lexicographic tie rule can differ from legacy argsort. Output tensors
 remain dense because pair biases/vector heads consume every atom pair.
 Chunking preserves the selected pairs, cutoff, envelope, RBF/vector sum
 and self-image exclusion, but changes floating-point reduction order.
 """
    bsz, n, _ = frac.shape
    o = rep.shape[1]
    q = torch.gather(frac, 1, rep[..., None].expand(bsz, o, 3))
    if shifts is None:
        shifts = image_shifts(lattice, cutoff, max_images, mode="optimized")
 # A selected graph subset retains the parent batch's tile boundaries.
    tile_batch_size = bsz if chunk_batch_size is None else chunk_batch_size
    r = rbf.centers.numel()
    rv = vrbf.centers.numel() if vrbf is not None else 0
    feat = frac.new_zeros(bsz, o, n, r)
    vec = frac.new_zeros(bsz, o, n, rv, 3) if vrbf is not None else None
    dmin = frac.new_full((bsz, o, n), 1e4)
 # Limit query/key tiles as well when batch size or feature width grows.
    width = max(r, 3 * rv + 3)
    pair_budget = max(1, max_chunk_elements // max(1, tile_batch_size * width))
    k_size = max(1, min(n, key_chunk, pair_budget))
    q_size = max(1, min(o, query_chunk, pair_budget // k_size))
    for qi in range(0, o, q_size):
        qs = slice(qi, min(qi + q_size, o))
        for ki in range(0, n, k_size):
            ks = slice(ki, min(ki + k_size, n))
            delta = frac[:, None, ks, :] - q[:, qs, None, :]
            delta = delta - delta.round()
            cols = torch.arange(ki, ks.stop, device=frac.device)
            is_rep = (cols[None, None, :] == rep[:, qs, None]).unsqueeze(-1)
            pair_valid = (
                orbit_valid[:, qs, None] & atom_valid[:, None, ks]
            ).unsqueeze(-1)
            field = feat[:, qs, ks]
            direction = vec[:, qs, ks] if vec is not None else None
            nearest = dmin[:, qs, ks]
            per_image = tile_batch_size * (qs.stop - qi) * (ks.stop - ki) * width
            s_size = max(1, min(image_chunk, max_chunk_elements // max(1, per_image)))
            for shift in shifts.split(s_size):
                d_frac = delta.unsqueeze(-2) + shift
                d_cart = torch.einsum("bonsk,bkl->bonsl", d_frac, lattice)
                zero = shift.abs().sum(-1) == 0
                distance = d_cart.norm(dim=-1)
                usable = pair_valid & ~(is_rep & zero) & (distance < cutoff)
                nearest.copy_(torch.minimum(
                    nearest, torch.where(usable, distance, torch.full_like(distance, 1e4)).amin(-1)
                ))
                envelope = quintic_envelope(distance, cutoff) * usable
 # No per-tile device -> host synchronization for usable.any.
                field.add_(torch.einsum("bons,bonsr->bonr", envelope, rbf(distance)))
                if direction is not None:
                    unit = d_cart / distance.clamp_min(1e-6).unsqueeze(-1)
                    direction.add_(
                        torch.einsum("bons,bonsr,bonsx->bonrx", envelope, vrbf(distance), unit)
                    )
    return feat, vec, dmin



def self_image_pairs(
    batch: PeriodicBatch, rep: Tensor, orbit_valid: Tensor, key_slot: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Static (batch, atom, owning orbit) indices for N-O valid pairs."""
    cached = batch.cache.get("self_image_pairs")
    if cached is not None:
        return cached
    bb, atom = batch.atom_valid.nonzero(as_tuple=True)
    owner = key_slot[bb, atom]
    keep = orbit_valid[bb, owner] & (atom != rep[bb, owner])
    pairs = (bb[keep], atom[keep], owner[keep])
    batch.cache["self_image_pairs"] = pairs
    return pairs


@torch.no_grad()
@fp32
def self_image_geometry_sparse(
    frac: Tensor, lattice: Tensor, rep: Tensor,
    rbf: GaussianRBF, pairs: tuple[Tensor, Tensor, Tensor],
):
    """Own-orbit nearest-image features evaluated only on valid N-O pairs.

 Retains the legacy 27-image search, strict first-improvement tie rule,
 1e4 sentinel, unit vectors and per-orbit mean. No pair cutoff is added.
 """
    bsz, o = rep.shape
    r = rbf.centers.numel()
    feat = frac.new_zeros(bsz * o, r)
    vec = frac.new_zeros(bsz * o, r, 3)
    bb, atom, owner = pairs
    if atom.numel() == 0:
        return feat.reshape(bsz, o, r), vec.reshape(bsz, o, r, 3)
    delta = frac[bb, atom] - frac[bb, rep[bb, owner]]
    delta = delta - delta.round()
 # Keep the original atom-row GEMM shape [B,N,3] rather than [P,1,3].
 # A singleton-row bmm rounds differently near equal image distances and
 # can flip the selected direction. This remains O(B*N), with no O axis.
    delta_rows = torch.zeros_like(frac)
    delta_rows[bb, atom] = delta
    best = frac.new_full((atom.numel(),), 1e4)
    best_vec = frac.new_zeros(atom.numel(), 3)
 # Python scalars avoid GPU scalar iteration; order matches the legacy grid.
    for sx in (-1.0, 0.0, 1.0):
        for sy in (-1.0, 0.0, 1.0):
            for sz in (-1.0, 0.0, 1.0):
                shift = frac.new_tensor((sx, sy, sz))
                cart = ((delta_rows + shift) @ lattice)[bb, atom]
                distance = cart.norm(dim=-1)
                better = distance < best
                best = torch.where(better, distance, best)
                best_vec = torch.where(better[:, None], cart, best_vec)
    basis = rbf(best)
    unit = best_vec / best.clamp_min(1e-6)[:, None]
    group = bb * o + owner
    feat.index_add_(0, group, basis)
    vec.index_add_(0, group, basis[:, :, None] * unit[:, None, :])
    count = frac.new_zeros(bsz * o).index_add_(
        0, group, torch.ones_like(best)
    ).clamp_min(1.0)
    feat = feat / count[:, None]
    vec = vec / count[:, None, None]
    return feat.reshape(bsz, o, r), vec.reshape(bsz, o, r, 3)


def segment_logsumexp(values: Tensor, segment: Tensor, num_segments: int, valid: Tensor) -> Tensor:
    """log-sum-exp of ``values [B,O,N,H]`` over N grouped by ``segment [B,N]``."""

    bsz, o, n, h = values.shape
    neg = torch.finfo(values.dtype).min / 4
    values = torch.where(valid[:, None, :, None], values, torch.full_like(values, neg))
    index = segment[:, None, :, None].expand(bsz, o, n, h)
    peak = torch.full((bsz, o, num_segments, h), neg, device=values.device, dtype=values.dtype)
    peak = peak.scatter_reduce(2, index, values, reduce="amax", include_self=True)
    shifted = torch.exp(values - torch.gather(peak, 2, index))
    total = torch.zeros_like(peak).scatter_add(2, index, shifted)
    return peak + torch.log(total.clamp_min(1e-30))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class PRISMDiT(nn.Module):
    def __init__(self, cfg: PRISMDiTConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.periodic_bias_mode not in {"legacy", "noncovalent_v2"}:
            raise ValueError("periodic_bias_mode must be legacy or noncovalent_v2")
        self.periodic_environment = cfg.periodic_bias_mode == "noncovalent_v2"
        if cfg.periodic_reduction not in {"auto", "sparse", "dense"}:
            raise ValueError("periodic_reduction must be auto, sparse, or dense")
        for name in ("periodic_neighbor_work_elements", "periodic_edge_chunk_size"):
            value = getattr(cfg, name)
            minimum = (24 + 3 * cfg.num_rbf + 10 * cfg.num_vector_rbf) if name == "periodic_neighbor_work_elements" else 1
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if cfg.prediction_type not in {"velocity", "x"}:
            raise ValueError("prediction_type must be velocity or x")
        if cfg.backbone not in {"dit", "jit"}:
            raise ValueError("backbone must be dit or jit")
        if cfg.prediction_type == "x" and not cfg.frame_features:
            raise ValueError("direct clean-coordinate prediction requires frame_features=true")
        if not 0 <= cfg.jit_dropout < 1:
            raise ValueError("jit_dropout must lie in [0, 1)")
        if cfg.compute_geometry_mode not in {"legacy", "optimized"}:
            raise ValueError("compute_geometry_mode must be legacy or optimized")
        for name in (
            "geometry_query_chunk", "geometry_key_chunk",
            "geometry_image_chunk", "geometry_chunk_elements",
        ):
            if not isinstance(getattr(cfg, name), int) or getattr(cfg, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
 # Prevent a shared batch from reusing another model's radial bases.
        self._geometry_cache_owner = object()
        d, h = cfg.d_model, cfg.num_heads
 # invariant atom / site chemistry
        self.element = nn.Embedding(120, d)
        self.nh = nn.Embedding(6, d)
        self.hyb = nn.Embedding(5, d)
        self.degree = nn.Embedding(13, d)
        self.dof = nn.Embedding(4, d)
        self.site_pg = nn.Embedding(33, d)
        self.comp_dim = nn.Embedding(4, d)
        self.mult_proj = nn.Linear(2, d)
        self.chem_norm = RMSNorm(d)
        self.graph = PeriodicGraphEncoder(d, cfg.num_graph_layers, cfg.chemical_features)
        self.formal_charge = nn.Linear(2, d, bias=False) if cfg.chemical_features else None
        self.self_rbf = GaussianRBF(num_rbf=cfg.num_self_rbf, cutoff=cfg.self_cutoff)
        if cfg.backbone == "jit":
            from prism.manifold.jit import JiTGeometryEmbedding

            geometry_dim = cfg.num_rbf + int(self.periodic_environment) + cfg.num_self_rbf + (27 if cfg.frame_features else 0)
            self.geometry_in = JiTGeometryEmbedding(geometry_dim, d, cfg.jit_bottleneck_dim)
        else:
            self.environment = nn.Sequential(nn.Linear(cfg.num_rbf + int(self.periodic_environment), d), nn.SiLU(), nn.Linear(d, d))
            self.self_environment = nn.Sequential(nn.Linear(cfg.num_self_rbf, d), nn.SiLU(), nn.Linear(d, d))
        self.orbit_sc = zero_module(nn.Linear(2, d)) if cfg.self_conditioning else None
 # invariant lattice tokens
        if cfg.backbone == "jit":
            self.lattice_in = JiTGeometryEmbedding(18, d, cfg.jit_bottleneck_dim)
        else:
            self.lattice_in = nn.Sequential(nn.Linear(6 + 6 + 6, d), nn.SiLU(), nn.Linear(d, d))
        self.axis = nn.Embedding(3, d)
        self.lattice_sc = zero_module(nn.Linear(6, d)) if cfg.self_conditioning else None
 # global condition
        self.time = TimeEmbedding(d, num_fourier_freqs=16, hidden_dim=d)
        self.sg = nn.Embedding(231, d)
        self.template = nn.Embedding(NUM_LATTICE_TEMPLATES, d)
        self.category = nn.Embedding(len(CATEGORIES), d)
        self.counts = nn.Sequential(nn.Linear(5, d), nn.SiLU(), nn.Linear(d, d))
        self.cond_norm = RMSNorm(d)
 # pair bias (representative -> full-cell atom, then aggregated per orbit)
        self.rbf = GaussianRBF(num_rbf=cfg.num_rbf, cutoff=cfg.contact_cutoff)
        self.vrbf = GaussianRBF(num_rbf=cfg.num_vector_rbf, cutoff=cfg.contact_cutoff)
        if self.periodic_environment:
            from prism.manifold.noncovalent import NoncovalentEnvironment
            self.noncovalent = NoncovalentEnvironment(
                cfg.num_rbf, h, cfg.d_pair, edge_chunk_size=cfg.periodic_edge_chunk_size,
            )
            self.bond_count_bias = nn.Linear(1, h, bias=False)
            self.contact_mlp = None
        else:
            self.contact_mlp = nn.Sequential(nn.Linear(cfg.num_rbf, cfg.d_pair), nn.SiLU(), nn.Linear(cfg.d_pair, h))
        self.bond_rbf = GaussianRBF(num_rbf=16, cutoff=4.0)
        self.bond_type_bias = nn.Embedding(NUM_BOND_TYPES, h) if cfg.chemical_features else None
        self.bond_mlp = nn.Sequential(nn.Linear(16 + 2, cfg.d_pair), nn.SiLU(), nn.Linear(cfg.d_pair, h))
        self.hop = nn.Embedding(MAX_HOPS + 2, h)
        self.same_orbit = nn.Parameter(torch.zeros(h))
        self.same_component = nn.Parameter(torch.zeros(h))
        self.same_type = nn.Parameter(torch.zeros(h))
        self.token_pair = nn.Parameter(torch.zeros(4, h))
        if cfg.self_conditioning:
            if self.periodic_environment:
                self.sc_environment_gate = nn.Parameter(torch.zeros(h))
                self.sc_pair = None
            else:
                self.sc_pair = nn.Sequential(nn.Linear(cfg.num_rbf, cfg.d_pair), nn.SiLU(), zero_module(nn.Linear(cfg.d_pair, h)))
        if cfg.backbone == "jit":
            from prism.manifold.jit import JiTCrystalBlock

            self.blocks = nn.ModuleList(
                JiTCrystalBlock(
                    d_model=d, d_cond=d, num_heads=h, d_ffn=cfg.d_ffn,
                    attention_backend=cfg.attention_backend,
                    dropout=cfg.jit_dropout if cfg.num_layers // 4 <= i < 3 * cfg.num_layers // 4 else 0.0,
                )
                for i in range(cfg.num_layers)
            )
        else:
            self.blocks = nn.ModuleList(
                CrystalDiTBlock(d_model=d, d_cond=d, num_heads=h, d_ffn=cfg.d_ffn, attention_backend=cfg.attention_backend, pair_bias_enabled=True)
                for _ in range(cfg.num_layers)
            )
        self.final = FinalAdaNorm(d, d)
 # geometric vector head: bilinear coefficients x radial basis vectors
        k = cfg.head_rank
        self.head_q = nn.Linear(d, cfg.num_vector_rbf * k)
        self.head_k = nn.Linear(d, cfg.num_vector_rbf * k)
        self.head_gate = nn.Parameter(torch.zeros(cfg.num_vector_rbf))
        self.head_self = nn.Linear(d, cfg.num_self_rbf)
        if cfg.head_pair:
            self.head_pair_mlp = nn.Sequential(nn.Linear(cfg.num_rbf + MAX_HOPS + 2 + 3, 64), nn.SiLU(), nn.Linear(64, cfg.num_vector_rbf))
        if cfg.frame_features:
            if cfg.backbone != "jit":
                self.frame_geom = nn.Sequential(nn.Linear(3 + 24, d), nn.SiLU(), nn.Linear(d, d))
            if cfg.prediction_type == "velocity":
                self.frame_head = zero_module(nn.Linear(d, 3))
        self.head_self_gate = nn.Parameter(torch.zeros(cfg.num_self_rbf))
        if cfg.prediction_type == "x":
 # Direct endpoints, with no identity/noisy-state skip connection.
 # Separate parameter names reject velocity weights loaded as x.
            self.clean_orbit_head = zero_module(nn.Linear(d, 3))
            self.clean_lattice_head = zero_module(nn.Linear(3 * d, 6))
        else:
            self.lattice_head = nn.Sequential(RMSNorm(3 * d), nn.Linear(3 * d, d), nn.SiLU(), zero_module(nn.Linear(d, 6)))

 # ------------------------------------------------------------------
    def orbit_tokens(self, batch: PeriodicBatch, rep: Tensor, orbit_valid: Tensor, env_feat: Tensor | None, self_feat: Tensor, sc_norm: Tensor | None, frame_feat: Tensor | None = None, *, node_environment: Tensor | None = None, sc_present: Tensor | None = None) -> Tensor:
        orbit = batch.atom_orbit
        mult = batch.orbit_mult[orbit].float()
        g = batch.n_ops.float()[:, None].expand_as(mult)
        site = torch.stack([torch.log(g / mult.clamp_min(1)), torch.log(mult.clamp_min(1)) / 5], dim=-1)
        chem = (
            self.element(batch.atom_z.clamp(0, 119))
            + self.nh(batch.atom_nh)
            + self.hyb(batch.atom_hyb)
            + self.degree(batch.atom_degree)
            + self.dof(batch.orbit_dof[orbit])
            + self.site_pg(batch.orbit_site_pg[orbit].clamp(0, 32))
            + self.comp_dim(batch.atom_comp_dim.clamp(0, 3))
            + self.mult_proj(site)
        )
        if self.formal_charge is not None:
            chem = chem + self.formal_charge(formal_charge_features(batch).to(chem.dtype))
        chem = self.graph(self.chem_norm(chem) * batch.atom_valid.unsqueeze(-1), batch)
        d = chem.shape[-1]
        tokens = torch.gather(chem, 1, rep[..., None].expand(*rep.shape, d))
 # invariant radial environment of the representative (all images, 8 A)
        env = node_environment if node_environment is not None else env_feat.sum(2) / 16.0
        if self.cfg.backbone == "jit":
            features = [env, self_feat]
            if frame_feat is not None:
                features.append(frame_feat)
            tokens = tokens + self.geometry_in(torch.cat(features, dim=-1).to(tokens.dtype))
        else:
            tokens = tokens + self.environment(env.to(tokens.dtype)) + self.self_environment(self_feat.to(tokens.dtype))
        if self.orbit_sc is not None and sc_norm is not None:
            update = self.orbit_sc(sc_norm.to(tokens.dtype))
            if self.periodic_environment and sc_present is not None:
                update = update * sc_present[:, None, None].to(update.dtype)
            tokens = tokens + update
        return tokens * orbit_valid.unsqueeze(-1)

    def lattice_tokens(self, lattice: Tensor, z: Tensor, q_mask: Tensor, n_atoms: Tensor, sc_q: Tensor | None, *, sc_present: Tensor | None = None) -> Tensor:
        bsz = lattice.shape[0]
        with torch.autocast("cuda", enabled=False):
            lat = lattice.float()
            inv_t = torch.linalg.inv(lat).transpose(-1, -2)
            volume = torch.det(lat).abs().clamp_min(1e-6)
            lengths = lat.norm(dim=-1)  # [B,3]
            recip = inv_t.norm(dim=-1)
            unit = lat / lengths[..., None]
            cosines = unit @ unit.transpose(-1, -2)  # [B,3,3]
 # per axis k: |a_k|, |a*_k|, cos to the next and previous axis, log V/N
        nxt = torch.tensor([1, 2, 0], device=lattice.device)
        prv = torch.tensor([2, 0, 1], device=lattice.device)
        ar = torch.arange(3, device=lattice.device)
        feats = torch.stack(
            [
                lengths / (self.cfg.coord_scale * 4),
                recip * self.cfg.coord_scale,
                cosines[:, ar, nxt],
                cosines[:, ar, prv],
                cosines[:, nxt, prv],
                (torch.log(volume / n_atoms.float().clamp_min(1)) / 3.0)[:, None].expand(bsz, 3),
            ],
            dim=-1,
        )
        feats = torch.cat([feats, z[:, None, :].expand(bsz, 3, 6), q_mask[:, None, :].expand(bsz, 3, 6)], dim=-1)
        tokens = self.lattice_in(feats) + self.axis.weight[None]
        if self.lattice_sc is not None and sc_q is not None:
            update = self.lattice_sc(sc_q)
            if self.periodic_environment and sc_present is not None:
                update = update * sc_present[:, None].to(update.dtype)
            tokens = tokens + update[:, None, :]
        return tokens

    def condition(self, batch: PeriodicBatch, t: Tensor) -> Tensor:
        n = batch.n_atoms.float()
        dim_mean = (batch.atom_comp_dim.float() * batch.atom_valid).sum(-1) / n.clamp_min(1)
        special = torch.zeros_like(n).index_add_(0, batch.orbit_batch, (batch.orbit_dof < 3).float())
        counts = torch.stack(
            [torch.log1p(n), torch.log1p(batch.n_orbits.float()), torch.log(batch.n_ops.float()), dim_mean, special / batch.n_orbits.float().clamp_min(1)],
            dim=-1,
        )
        cond = self.time(t * 1000.0) + self.sg(batch.sg) + self.template(batch.template) + self.category(batch.category) + self.counts(counts)
        return self.cond_norm(cond)

    def representative_hops(self, batch: PeriodicBatch, rep: Tensor, orbit_valid: Tensor) -> Tensor:
        if self.cfg.compute_geometry_mode == "optimized":
            return representative_hops(batch, rep, orbit_valid)
        bsz, o = rep.shape
        return torch.gather(
            graph_hops(batch), 1, rep[..., None].expand(bsz, o, batch.max_atoms)
        ).long()

    def representative_geometry(self, frac, lattice, atom_valid, rep, orbit_valid, vectors=True, *, shifts=None, chunk_batch_size=None):
        vrbf = self.vrbf if vectors else None
        args = (
            frac, lattice, atom_valid, rep, orbit_valid, self.rbf, vrbf,
            self.cfg.contact_cutoff, self.cfg.max_images,
        )
        if self.cfg.compute_geometry_mode == "legacy":
            return representative_geometry(*args)
        return representative_geometry_chunked(
            *args, query_chunk=self.cfg.geometry_query_chunk,
            key_chunk=self.cfg.geometry_key_chunk,
            image_chunk=self.cfg.geometry_image_chunk,
            max_chunk_elements=self.cfg.geometry_chunk_elements,
            shifts=shifts, chunk_batch_size=chunk_batch_size,
        )

    def self_condition_geometry(self, frac, lattice, atom_valid, rep, orbit_valid, present):
        """Clean-SC field, preserving the original batch's image candidates.

 Only the expensive radial field is subsetted. Orbit expansion and
 the noisy-state cache keep their original full-batch semantics.
 """
        if not (self.cfg.compute_geometry_mode == "optimized" and
                self.cfg.active_self_condition_geometry):
            feat, _, _ = self.representative_geometry(
                frac, lattice, atom_valid, rep, orbit_valid, vectors=False,
            )
            return feat * present[:, None, None, None].to(feat.dtype)
        active = present.nonzero(as_tuple=True)[0]
        bsz, o = rep.shape
        if active.numel() == 0:
            return frac.new_zeros(bsz, o, frac.shape[1], self.cfg.num_rbf)
        if active.numel() == bsz:
            feat, _, _ = self.representative_geometry(
                frac, lattice, atom_valid, rep, orbit_valid, vectors=False,
            )
            return feat
        shifts = image_shifts(
            lattice, self.cfg.contact_cutoff, self.cfg.max_images, mode="optimized",
        )
        selected, _, _ = self.representative_geometry(
            frac[active], lattice[active], atom_valid[active], rep[active],
            orbit_valid[active], vectors=False, shifts=shifts, chunk_batch_size=bsz,
        )
        feat = frac.new_zeros(bsz, o, frac.shape[1], self.cfg.num_rbf)
        feat.index_copy_(0, active, selected)
        return feat

    def periodic_field(self, batch, frac, lattice, rep, orbit_valid, *, vectors=True):
        from prism.manifold.periodic_fields import build_periodic_field
        return build_periodic_field(
            batch, frac, lattice, rep, orbit_valid, self.rbf,
            self.vrbf if vectors else None, self.cfg.contact_cutoff,
            max_work_elements=self.cfg.periodic_neighbor_work_elements,
            edge_chunk_size=self.cfg.periodic_edge_chunk_size,
            reduction=self.cfg.periodic_reduction,
        )

    def environment_pair_bias(self, batch, frac, lattice, rep, orbit_valid, key_slot,
                              environment_bias, sc_environment_bias, dtype):
        """Learned orbit descriptors, not an exact full-cell softmax quotient."""
        from prism.manifold.periodic_fields import orbit_pair_mean
        from prism.manifold.periodic_topology import periodic_bonds
        bsz, n = batch.atom_valid.shape
        o, h = rep.shape[1], self.cfg.num_heads
        rows = self.representative_hops(batch, rep, orbit_valid)
        rep_orbit = batch.atom_orbit.gather(1, rep)
        rep_comp = batch.atom_component.gather(1, rep)
        rep_type = batch.atom_comp_type.gather(1, rep)
        same_comp = rep_comp[:, :, None] == batch.atom_component[:, None, :]
        topology = (
            self.hop(rows)
            + (rep_orbit[:, :, None] == batch.atom_orbit[:, None, :])[..., None] * self.same_orbit
            + same_comp[..., None] * self.same_component
            + ((rep_type[:, :, None] == batch.atom_comp_type[:, None, :]) & ~same_comp)[..., None] * self.same_type
        )
        orbit_bias = orbit_pair_mean(topology.float(), key_slot, batch.atom_valid, o)
 # Bond lengths use their recorded raw image, independently of NC cutoff.
        bond_sum = frac.new_zeros(bsz * o * o, h)
        bond_count = frac.new_zeros(bsz * o * o, 1)
        rep_slot = torch.full((bsz, n), -1, dtype=torch.long, device=frac.device)
        graph, query = orbit_valid.nonzero(as_tuple=True)
        rep_slot[graph, rep[graph, query]] = query
        bonds = periodic_bonds(batch)
        slot = rep_slot[bonds.graph, bonds.src]
        use = (slot >= 0).nonzero(as_tuple=True)[0]
        if use.numel():
            eb, src, dst = bonds.graph[use], bonds.src[use], bonds.dst[use]
            delta = frac[eb, dst] + bonds.shift[use] - frac[eb, src]
 # Explicit row arithmetic preserves full FP32 geometry under TF32.
            lat = lattice[eb].float()
            vector = sum(delta[:, k:k+1].float() * lat[:, k] for k in range(3))
            dist = vector.norm(dim=-1)
 # Last channel is bond presence, not a wrapping-dependent crossing bit.
            features = torch.cat([self.bond_rbf(dist), (dist / 2)[:, None],
                                  torch.ones_like(dist[:, None])], dim=-1)
            bond = self.bond_mlp(features.to(self.bond_mlp[0].weight.dtype))
            if self.bond_type_bias is not None:
                bond = bond + self.bond_type_bias(bonds.bond_type_ids[use])
            index = (eb * o + slot[use]) * o + key_slot[eb, dst]
            bond_sum.index_add_(0, index, bond.float())
            bond_count.index_add_(0, index, torch.ones_like(dist[:, None]))
        bond_descriptor = bond_sum / (1 + bond_count)
        bond_descriptor = bond_descriptor + self.bond_count_bias(
            bond_count.log1p().to(self.bond_count_bias.weight.dtype),
        ).float()
        orbit_bias = orbit_bias + bond_descriptor.reshape(bsz, o, o, h)
        orbit_bias = orbit_bias + environment_bias.permute(0, 2, 3, 1).float()
        if sc_environment_bias is not None:
            orbit_bias = orbit_bias + (
                sc_environment_bias.permute(0, 2, 3, 1).float()
                * self.sc_environment_gate.tanh()
            )
        full = orbit_bias.new_zeros(bsz, o + 3, o + 3, h)
        full[:, 3:, 3:] = orbit_bias
        full[:, :3, :3] = self.token_pair[0]
        full[:, :3, 3:] = self.token_pair[1]
        full[:, 3:, :3] = self.token_pair[2]
        valid = torch.cat([torch.ones(bsz, 3, device=frac.device, dtype=torch.bool), orbit_valid], 1)
        full = full * (valid[:, :, None] & valid[:, None, :])[..., None]
        return full.permute(0, 3, 1, 2).to(dtype).contiguous()

    def packed_vector_head(self, batch, orbit_h, rep, orbit_valid, key_slot, field):
        """Apply the original pair-conditioned vector head on physical pairs."""
        bsz, o, _ = orbit_h.shape
        rv, k = self.cfg.num_vector_rbf, self.cfg.head_rank
        q = self.head_q(orbit_h).view(bsz, o, rv, k)
        keys = self.head_k(orbit_h).view(bsz, o, rv, k)
        graph, query, atom = field.pair_graph, field.pair_query, field.pair_atom
        result = orbit_h.new_zeros(bsz * o, 3, dtype=torch.float32)
        hops = self.representative_hops(batch, rep, orbit_valid) if self.cfg.head_pair else None
        for start in range(0, graph.numel(), self.cfg.periodic_edge_chunk_size):
            sl = slice(start, start + self.cfg.periodic_edge_chunk_size)
            b, r, j = graph[sl], query[sl], atom[sl]
            coefficients = (
                q[b, r].float() * keys[b, key_slot[b, j]].float()
            ).sum(-1) / math.sqrt(k)
            if self.cfg.head_pair:
                source = rep[b, r]
                hop = hops[b, r, j]
                relations = torch.stack([
                    (batch.atom_orbit[b, source] == batch.atom_orbit[b, j]).float(),
                    (batch.atom_component[b, source] == batch.atom_component[b, j]).float(),
                    (hop == 1).float(),
                ], -1)
                inputs = torch.cat([
                    field.pair_radial[sl], torch.nn.functional.one_hot(hop, MAX_HOPS + 2).float(),
                    relations,
                ], -1)
                coefficients = coefficients + self.head_pair_mlp(
                    inputs.to(self.head_pair_mlp[0].weight.dtype),
                ).float()
            contribution = (
                (coefficients * self.head_gate.float())[:, :, None] * field.pair_vector[sl]
            ).sum(1)
            result.index_add_(0, b * o + r, contribution)
        return result.reshape(bsz, o, 3)

    def pair_bias(self, batch, frac, lattice, rep, orbit_valid, key_slot, feat, sc_feat, dtype,
                  *, environment_bias=None, sc_environment_bias=None):
        if self.periodic_environment:
            return self.environment_pair_bias(
                batch, frac, lattice, rep, orbit_valid, key_slot,
                environment_bias, sc_environment_bias, dtype,
            )
        bsz, n = batch.atom_valid.shape
        o = rep.shape[1]
        h = self.cfg.num_heads
        rows = self.representative_hops(batch, rep, orbit_valid)
        bias = self.contact_mlp(feat.to(self.contact_mlp[0].weight.dtype)) + self.hop(rows)
        rep_orbit = torch.gather(batch.atom_orbit, 1, rep)
        rep_comp = torch.gather(batch.atom_component, 1, rep)
        rep_type = torch.gather(batch.atom_comp_type, 1, rep)
        same_orbit = (rep_orbit[:, :, None] == batch.atom_orbit[:, None, :]).unsqueeze(-1)
        same_comp = (rep_comp[:, :, None] == batch.atom_component[:, None, :]).unsqueeze(-1)
        same_type = (rep_type[:, :, None] == batch.atom_comp_type[:, None, :]).unsqueeze(-1) & ~same_comp
        bias = bias + same_orbit * self.same_orbit + same_comp * self.same_component + same_type * self.same_type
        if sc_feat is not None:
            bias = bias + self.sc_pair(sc_feat.to(self.sc_pair[0].weight.dtype))
        if batch.edge_src.numel():
 # bonds that start at a representative: invariant length features
            rep_slot = torch.full((bsz, n), -1, dtype=torch.long, device=frac.device)
            rep_slot.scatter_(1, rep, torch.arange(o, device=frac.device).expand(bsz, o).masked_fill(~orbit_valid, -1))
            slot = rep_slot[batch.edge_batch, batch.edge_src]
            use = slot >= 0
            if bool(use.any()):
                eb = batch.edge_batch[use]
                fi = frac[eb, batch.edge_src[use]]
                fj = frac[eb, batch.edge_dst[use]]
                with torch.autocast("cuda", enabled=False):
                    vec = torch.einsum("ek,ekl->el", (fj + batch.edge_shift[use] - fi).float(), lattice[eb].float())
                dist = vec.norm(dim=-1)
                crosses = (batch.edge_shift[use].abs().sum(-1) > 0).float()
                feats = torch.cat([self.bond_rbf(dist), (dist / 2.0)[:, None], crosses[:, None]], dim=-1)
                bond = self.bond_mlp(feats.to(self.bond_mlp[0].weight.dtype))
                if self.bond_type_bias is not None:
                    bond = bond + self.bond_type_bias(edge_bond_ids(batch)[use]).to(bond.dtype)
                flat = bias.reshape(bsz * o * n, h)
                index = (eb * o + slot[use]) * n + batch.edge_dst[use]
                bias = flat.index_add(0, index, bond.to(flat.dtype)).reshape(bsz, o, n, h)
 # Legacy orbit-row aggregation, before learned per-layer head mixing
        orbit_bias = segment_logsumexp(bias.float(), key_slot, o, batch.atom_valid)
        full = torch.zeros(bsz, o + 3, o + 3, h, device=frac.device, dtype=orbit_bias.dtype)
        full[:, 3:, 3:] = orbit_bias
        full[:, :3, :3] = self.token_pair[0]
        full[:, :3, 3:] = self.token_pair[1]
        full[:, 3:, :3] = self.token_pair[2]
        valid = torch.cat([torch.ones(bsz, 3, device=frac.device, dtype=torch.bool), orbit_valid], dim=1)
        full = full * (valid[:, :, None] & valid[:, None, :]).unsqueeze(-1)
        return full.permute(0, 3, 1, 2).to(dtype).contiguous()

 # ------------------------------------------------------------------
    def extend_sequence(self, batch: PeriodicBatch, hidden: Tensor, valid: Tensor, cond: Tensor, bias: Tensor, state: dict):
        """Hook for conditioning streams: append tokens after the ``3 + O``
 crystal tokens (and extend ``valid``, ``bias``) or modify ``cond``."""

        return hidden, valid, cond, bias

    def forward(self, batch: PeriodicBatch, w: Tensor, lattice: Tensor, z: Tensor, q_mask: Tensor, t: Tensor, self_condition=None):
        """Predict normalized velocity or clean endpoint ``([O,3], [B,6])``.

 ``w`` free orbit coordinates (Å), ``lattice`` the current decoded
 lattice, ``z`` the whitened lattice state; ``self_condition`` is
 ``(dw [O,3] normalized clean-minus-current, dz [B,6], present [B])``.
 """

        orbit_valid, rep, key_slot = orbit_layout(batch)
        bsz, o = rep.shape
        geo = OrbitGeometry(batch, lattice.float())
        frac, _ = geo.expand(w.float())
        version = batch.cache.get("state_version")
        field = None
        environment_bias = sc_environment_bias = node_environment = None
        if self.periodic_environment:
            cached = batch.cache.get("periodic_environment_geometry")
            if version is not None and cached is not None and cached[0] is version and cached[1] is self._geometry_cache_owner:
                field, self_feat, self_vec = cached[2]
            else:
                batch.cache.pop("periodic_environment_geometry", None)
                cached = None
                field = self.periodic_field(batch, frac, lattice.float(), rep, orbit_valid)
                from prism.manifold.periodic_fields import self_orbit_geometry
                self_feat, self_vec = self_orbit_geometry(
                    frac, lattice.float(), rep, self.self_rbf,
                    self_image_pairs(batch, rep, orbit_valid, key_slot),
                    max_work_elements=self.cfg.periodic_neighbor_work_elements,
                )
                if version is not None:
                    batch.cache["periodic_environment_geometry"] = (
                        version, self._geometry_cache_owner, (field, self_feat, self_vec),
                    )
            environment_bias, node, counts = self.noncovalent.forward_pairs(
                batch, rep, orbit_valid, key_slot, field.pairs,
                field.nc_radial, field.nc_count,
            )
            node_environment = torch.cat([node, counts.sum(2).log1p()[..., None]], -1)
            feat = vec = None
        elif self.cfg.compute_geometry_mode == "optimized":
            cached = batch.cache.get("orbit_geometry")
            if (
                version is not None and cached is not None
                and cached[0] is version and cached[1] is self._geometry_cache_owner
            ):
                feat, vec, self_feat, self_vec = cached[2]
            else:
 # Release the previous no-grad field before allocating the
 # current one; no stale field is needed after a state change.
                batch.cache.pop("orbit_geometry", None)
                cached = None
                feat, vec, _ = self.representative_geometry(
                    frac, lattice.float(), batch.atom_valid, rep, orbit_valid,
                )
                self_feat, self_vec = self_image_geometry_sparse(
                    frac, lattice.float(), rep, self.self_rbf,
                    self_image_pairs(batch, rep, orbit_valid, key_slot),
                )
                if version is not None:
 # Pure no-grad geometry only. Chemistry/message passing
 # must be recomputed in the main pass with gradients.
                    batch.cache["orbit_geometry"] = (
                        version, self._geometry_cache_owner,
                        (feat, vec, self_feat, self_vec),
                    )
        else:
            cached = batch.cache.get("rep_geometry")
            if version is not None and cached is not None and cached[0] is version:
                feat, vec = cached[1]
            else:
                feat, vec, _ = self.representative_geometry(
                    frac, lattice.float(), batch.atom_valid, rep, orbit_valid,
                )
                if version is not None:
                    batch.cache["rep_geometry"] = (version, (feat, vec))
            self_feat, self_vec = self_image_geometry(
                frac, lattice.float(), batch.atom_valid, rep, orbit_valid, key_slot, self.self_rbf,
            )
        sc_feat = sc_norm = sc_q = None
        sc_present = self_condition[2] if self_condition is not None and self.periodic_environment else None
        if self.cfg.self_conditioning and self_condition is not None:
            dw, dz, present = self_condition[:3]
            clean_w = w.float() + dw.float() * self.cfg.coord_scale
 # Explicit endpoint-aware flows supply the same clean lattice
 # used by their geometry losses; legacy residual tuples stay valid.
            clean_lattice = self_condition[3] if len(self_condition) == 4 else lattice
            clean_geo = OrbitGeometry(batch, clean_lattice.float()) if len(self_condition) == 4 else geo
            clean_frac, _ = clean_geo.expand(clean_w)
            if self.periodic_environment:
                clean_field = self.periodic_field(
                    batch, clean_frac, clean_lattice.float(), rep,
                    orbit_valid & present[:, None], vectors=False,
                )
                sc_environment_bias, _, _ = self.noncovalent.forward_pairs(
                    batch, rep, orbit_valid, key_slot, clean_field.pairs,
                    clean_field.nc_radial, clean_field.nc_count,
                )
            else:
                sc_feat = self.self_condition_geometry(
                    clean_frac, clean_lattice.float(), batch.atom_valid, rep, orbit_valid, present,
                )
            norms = torch.zeros(bsz, o, 2, device=w.device)
            mag = (dw.float() * geo.dof_mask).norm(dim=-1)
            norms[batch.orbit_batch, batch.orbit_slot] = torch.stack([mag, torch.log1p(mag)], dim=-1)
            sc_norm = norms * present[:, None, None].float()
            sc_q = dz * present.unsqueeze(-1).to(dz.dtype) * q_mask

        frame_feat = None
        if self.cfg.frame_features:
            from prism.manifold.model_fullcell import fourier

            rep_frac = torch.gather(frac, 1, rep[..., None].expand(bsz, o, 3))
            rep_cart = rep_frac @ lattice.float()
            frame_feat = torch.cat([rep_cart / self.cfg.coord_scale, fourier(rep_frac, 4)], dim=-1)
        tokens = self.orbit_tokens(
            batch, rep, orbit_valid, feat, self_feat, sc_norm, frame_feat,
            node_environment=node_environment, sc_present=sc_present,
        )
        if frame_feat is not None and self.cfg.backbone != "jit":
            tokens = tokens + self.frame_geom(frame_feat.to(tokens.dtype)) * orbit_valid.unsqueeze(-1)
        lat = self.lattice_tokens(
            lattice.float(), z.float(), q_mask.float(), batch.n_atoms, sc_q,
            sc_present=sc_present,
        )
        hidden = torch.cat([lat.to(tokens.dtype), tokens], dim=1)
        valid = torch.cat([torch.ones(bsz, 3, device=w.device, dtype=torch.bool), orbit_valid], dim=1)
        cond = self.condition(batch, t)
        bias = self.pair_bias(
            batch, frac, lattice.float(), rep, orbit_valid, key_slot, feat, sc_feat, hidden.dtype,
            environment_bias=environment_bias, sc_environment_bias=sc_environment_bias,
        )
        hidden, valid, cond, bias = self.extend_sequence(batch, hidden, valid, cond, bias, dict(w=w, lattice=lattice, z=z, t=t, geo=geo, self_condition=self_condition))
 # masked padding tokens at the end make the sequence length a multiple of
 # 8: with an odd B * L^2 the bias-mixing weight gradient falls off the
 # tensor-core GEMM path (~500x slower) and attention re-pads its bias
        pad = (-hidden.shape[1]) % TOKEN_ALIGN
        if pad:
            hidden = torch.cat([hidden, hidden.new_zeros(bsz, pad, hidden.shape[2])], dim=1)
            valid = torch.cat([valid, valid.new_zeros(bsz, pad)], dim=1)
            bias = torch.nn.functional.pad(bias, (0, pad, 0, pad))
        for block in self.blocks:
            if self.cfg.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = checkpoint(lambda hh, blk=block: blk(hh, condition=cond, token_valid=valid, attention_bias=bias), hidden, use_reentrant=False)
            else:
                hidden = block(hidden, condition=cond, token_valid=valid, attention_bias=bias)
        hidden = self.final(hidden, cond)
        orbit_h = hidden[:, 3 : 3 + o]

        if self.periodic_environment:
            v_rep = self.packed_vector_head(batch, orbit_h, rep, orbit_valid, key_slot, field)
        else:
 # equivariant head: v_r = sum_j sum_k c_rjk * vec_rjk
            rv, k = self.cfg.num_vector_rbf, self.cfg.head_rank
            q = self.head_q(orbit_h).view(bsz, o, rv, k)
            kk = self.head_k(orbit_h).view(bsz, o, rv, k)
            k_atoms = torch.gather(kk, 1, key_slot[:, :, None, None].expand(bsz, key_slot.shape[1], rv, k))
            coeff = torch.einsum("bork,bnrk->bonr", q.float(), k_atoms.float()) / math.sqrt(k)
            if self.cfg.head_pair:
                hops = self.representative_hops(batch, rep, orbit_valid)
                rep_orbit = torch.gather(batch.atom_orbit, 1, rep)
                rep_comp = torch.gather(batch.atom_component, 1, rep)
                rel = torch.stack(
                    [
                        (rep_orbit[:, :, None] == batch.atom_orbit[:, None, :]).float(),
                        (rep_comp[:, :, None] == batch.atom_component[:, None, :]).float(),
                        (hops == 1).float(),
                    ],
                    dim=-1,
                )
                pair_in = torch.cat([feat, torch.nn.functional.one_hot(hops, MAX_HOPS + 2).float(), rel], dim=-1)
                coeff = coeff + self.head_pair_mlp(pair_in.to(self.head_pair_mlp[0].weight.dtype)).float()
            coeff = coeff * self.head_gate.float()
            v_rep = torch.einsum("bonr,bonrx->box", coeff, vec)  # [B,O,3] Cartesian
 # position relative to the symmetry elements: own symmetry images, any distance
        c_self = self.head_self(orbit_h).float() * self.head_self_gate.float()
        v_rep = v_rep + torch.einsum("bor,borx->box", c_self, self_vec)
        if self.cfg.frame_features and self.cfg.prediction_type == "velocity":
            v_rep = v_rep + self.frame_head(orbit_h).float()
        v_orbit = v_rep[batch.orbit_batch, batch.orbit_slot]
        v_w = (v_orbit.unsqueeze(1) @ geo.C.transpose(-1, -2)).squeeze(1) * geo.dof_mask
        if self.cfg.prediction_type == "x":
            direct = self.clean_orbit_head(orbit_h).float()[batch.orbit_batch, batch.orbit_slot]
            clean_w = (v_w + direct) * geo.dof_mask
            clean_z = self.clean_lattice_head(hidden[:, :3].reshape(bsz, -1)).float() * q_mask
            return clean_w, clean_z
        v_z = self.lattice_head(hidden[:, :3].reshape(bsz, -1)).float() * q_mask
        return v_w, v_z


def build_model(config: dict | None) -> nn.Module:
    """Construct a legacy velocity field or explicitly configured denoiser.

 ``architecture: orbit`` (default) is the symmetry-invariant orbit-token
 model above; ``architecture: fullcell`` is the full-cell Crystal-DiT kept
 for ablations. The opt-in fullcell_jit_mic architecture uses unwrapped
 full-cell JiT tokens. manifold_periodic restores the original PRISM
 modules with periodic/Wyckoff adapters and rejects unknown model settings.
 Historical architectures retain their original permissive configuration.
 """

    from dataclasses import fields

    cfg = dict(config or {})
    arch = cfg.pop("architecture", "orbit")
    if arch == "standard_orbit_dit":
        from prism.manifold.model_standard_dit import StandardOrbitDiT, StandardOrbitDiTConfig

        names = {f.name for f in fields(StandardOrbitDiTConfig)}
        unknown = set(cfg) - names
        if unknown:
            raise ValueError(f"unknown standard_orbit_dit model settings: {sorted(unknown)}")
        return StandardOrbitDiT(StandardOrbitDiTConfig(**cfg))
    if arch == "manifold_periodic":
        from prism.manifold.model_sala1 import SALA1Periodic, SALA1PeriodicConfig

        names = {f.name for f in fields(SALA1PeriodicConfig)}
        unknown = set(cfg) - names
        if unknown:
            raise ValueError(f"unknown manifold_periodic model settings: {sorted(unknown)}")
        return SALA1Periodic(SALA1PeriodicConfig(**cfg))
    if arch == "fullcell_jit_mic":
        from prism.manifold.model_fullcell_jit import PRISMDiT as FullCellJiTSALA2

        names = {f.name for f in fields(PRISMDiTConfig)}
        return FullCellJiTSALA2(PRISMDiTConfig(**{k: v for k, v in cfg.items() if k in names}))
    if arch == "fullcell":
        if cfg.get("prediction_type", "velocity") != "velocity" or cfg.get("backbone", "dit") != "dit":
            raise ValueError("JiT/x prediction is supported by architecture=orbit; fullcell is legacy velocity only")
        from prism.manifold.model_fullcell import PRISMDiT as FullCellSALA2
        from prism.manifold.model_fullcell import PRISMDiTConfig as FullCellConfig

        names = {f.name for f in fields(FullCellConfig)}
        return FullCellSALA2(FullCellConfig(**{k: v for k, v in cfg.items() if k in names}))
    if arch != "orbit":
        raise ValueError(f"unknown architecture {arch!r}")
    names = {f.name for f in fields(PRISMDiTConfig)}
    return PRISMDiT(PRISMDiTConfig(**{k: v for k, v in cfg.items() if k in names}))
