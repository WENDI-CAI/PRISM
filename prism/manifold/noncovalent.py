"""Chemistry-conditioned, image-aware noncovalent orbit environments.

Periodic edge identity and covalent exclusions are supplied by the neighbour
builder. Each surviving image contributes its smooth cutoff weight once.
Aggregation is by query orbit and key orbit, without an orbit-multiplicity prior.
"""
from __future__ import annotations

from typing import Protocol

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from prism.manifold.data import NH_UNKNOWN, PeriodicBatch
from prism.manifold.model_fullcell import formal_charge_features


class PeriodicEdges(Protocol):
    """Indices of directed representative-to-atom periodic neighbours."""

    graph: Tensor  # [E], graph within the batch
    query: Tensor  # [E], query orbit slot within the graph
    atom: Tensor  # [E], full-cell key atom within the graph


class NoncovalentEnvironment(nn.Module):
    """Reduce local chemical environments to invariant orbit features.

 The chemical gate is bounded in (0, 2) and evaluated at RBF width. Element,
 implicit-H category, and formal charge with its known bit condition the
 directed source/key gate. This distinguishes known-neutral from unknown
 charge without introducing inferred donor/acceptor labels.

 For each orbit pair, S is the weighted gated-RBF sum and C is the physical
 weighted neighbour count. The bias descriptor is [S/(1+C), log(1+C)].
 Subtracting the network's zero-input output removes a learned background;
 empty pairs are also explicitly zeroed for exact finite-precision masking.
 """

    def __init__(
        self,
        num_rbf: int,
        num_heads: int,
        d_pair: int,
        chemistry_dim: int = 16,
        edge_chunk_size: int = 65_536,
    ):
        super().__init__()
        for name, value in (
            ("num_rbf", num_rbf), ("num_heads", num_heads), ("d_pair", d_pair),
            ("chemistry_dim", chemistry_dim), ("edge_chunk_size", edge_chunk_size),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.num_rbf = num_rbf
        self.num_heads = num_heads
        self.edge_chunk_size = edge_chunk_size
        self.element = nn.Embedding(120, chemistry_dim)
        self.hydrogen = nn.Embedding(NH_UNKNOWN + 1, chemistry_dim)
        self.charge = nn.Linear(2, chemistry_dim, bias=False)
        self.source_gate = nn.Linear(chemistry_dim, num_rbf)
        self.key_gate = nn.Linear(chemistry_dim, num_rbf, bias=False)
 # The final bias would cancel identically against the zero descriptor.
        self.pair_mlp = nn.Sequential(
            nn.Linear(num_rbf + 1, d_pair), nn.SiLU(),
            nn.Linear(d_pair, num_heads, bias=False),
        )

    def atom_chemistry(self, batch: PeriodicBatch) -> Tensor:
        """Small invariant features; padding is masked when edges are selected."""
        chemistry = (
            self.element(batch.atom_z.clamp(0, self.element.num_embeddings - 1))
            + self.hydrogen(batch.atom_nh.clamp(0, NH_UNKNOWN))
        )
        return chemistry + self.charge(formal_charge_features(batch).to(chemistry.dtype))

    @staticmethod
    def _edge_features(
        source: Tensor, key: Tensor, graph: Tensor, query: Tensor,
        atom: Tensor, radial: Tensor, weight: Tensor | None,
    ) -> Tensor:
        gate = 2.0 * torch.sigmoid(source[graph, query] + key[graph, atom])
        values = radial.float() * gate.float()
        return values if weight is None else values * weight.float().unsqueeze(-1)

    def forward(
        self,
        batch: PeriodicBatch,
        rep: Tensor,
        orbit_valid: Tensor,
        key_slot: Tensor,
        edges: PeriodicEdges,
        relations: Tensor,
        rbf_values: Tensor,
        envelope: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return bias [B,H,O,O], node environment [B,O,R], count [B,O,O].

 relations are 0 for noncovalent, 1 for directly bonded, and 2 for
 two-hop covalent neighbours, including their cumulative lattice shift.
 Geometry can be detached by the caller, but learned chemistry remains
 differentiable. FP32 accumulation is used even under mixed precision.
 """
        edge_count = edges.graph.numel()
        if rbf_values.shape != (edge_count, self.num_rbf):
            raise ValueError("rbf_values must have shape [number of edges, num_rbf]")
        if envelope.shape != (edge_count,) or relations.shape != (edge_count,):
            raise ValueError("envelope and relations must have one entry per edge")
        return self._aggregate(
            batch, rep, orbit_valid, key_slot, edges, rbf_values, envelope,
            relations=relations, radial_is_weighted=False,
        )

    def forward_pairs(
        self,
        batch: PeriodicBatch,
        rep: Tensor,
        orbit_valid: Tensor,
        key_slot: Tensor,
        pairs: PeriodicEdges,
        radial_sum: Tensor,
        weighted_count: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode pre-aggregated, noncovalent query-to-atom pairs.

 radial_sum[P,R] is sum_image envelope*RBF after image-specific direct
 and two-hop bond exclusions. weighted_count[P] is sum_image envelope
 over exactly those images. pairs.graph/query/atom retain the full-cell
 atom identity, not just its orbit. Chemistry is independent of image
 shift, so applying its gate after this sum is mathematically equivalent
 to forward. The smaller P*R activations need no gate recomputation.

 Pairs with nonpositive counts contribute zero, including floating-point
 subtraction residuals left when every physical image was excluded.
 """
        pair_count = pairs.graph.numel()
        if radial_sum.shape != (pair_count, self.num_rbf):
            raise ValueError("radial_sum must have shape [number of pairs, num_rbf]")
        if weighted_count.shape != (pair_count,):
            raise ValueError("weighted_count must have one entry per pair")
        return self._aggregate(
            batch, rep, orbit_valid, key_slot, pairs, radial_sum, weighted_count,
            relations=None, radial_is_weighted=True,
        )

    def _aggregate(
        self, batch, rep, orbit_valid, key_slot, edges, radial_values,
        count_values, *, relations, radial_is_weighted,
    ):
        bsz, orbits = rep.shape
        chemistry = self.atom_chemistry(batch)
        source = self.source_gate(chemistry).gather(
            1, rep.unsqueeze(-1).expand(-1, -1, self.num_rbf),
        )
        key = self.key_gate(chemistry)
        shape = (bsz, orbits, orbits)
        sums = torch.zeros(
            bsz * orbits * orbits, self.num_rbf, device=rep.device, dtype=torch.float32,
        )
        counts = torch.zeros(bsz * orbits * orbits, device=rep.device, dtype=torch.float32)
        graph, query, atom = edges.graph, edges.query, edges.atom
        slots = key_slot[graph, atom]
        eligible = (
            orbit_valid[graph, query]
            & batch.atom_valid[graph, atom] & orbit_valid[graph, slots]
        )
        if relations is not None:
            eligible &= relations == 0
        if radial_is_weighted:
            eligible &= count_values > 0
        selected = torch.nonzero(eligible, as_tuple=False).flatten()
        for ids in selected.split(self.edge_chunk_size):
            if ids.numel() == 0:
                continue
            g, q, a = graph[ids], query[ids], atom[ids]
            radial, count = radial_values[ids], count_values[ids]
            weight = None if radial_is_weighted else count
            args = (source, key, g, q, a, radial, weight)
            if (not radial_is_weighted and torch.is_grad_enabled()
                    and (source.requires_grad or key.requires_grad)):
 # Recompute the cheap gate in backward instead of retaining an
 # E*R activation. Inputs are shared projections and geometry.
                values = checkpoint(self._edge_features, *args, use_reentrant=False)
            else:
                values = self._edge_features(*args)
            pair = (g * orbits + q) * orbits + slots[ids]
            sums.index_add_(0, pair, values)
            counts.index_add_(0, pair, count.float())

 # All-empty ranks still participate in DDP for the chemistry parameters.
        sums = sums + 0.0 * (source.float().sum() + key.float().sum())
        sums = sums.view(*shape, self.num_rbf)
        counts = counts.view(shape)
        descriptors = torch.cat(
            (sums / (1.0 + counts.unsqueeze(-1)), counts.log1p().unsqueeze(-1)), dim=-1,
        )
        background = self.pair_mlp(torch.zeros_like(descriptors[0, 0, :1]))
        bias = self.pair_mlp(descriptors) - background
        bias = torch.where((counts > 0).unsqueeze(-1), bias, torch.zeros_like(bias))
        node = sums.sum(dim=2) / (1.0 + counts.sum(dim=2).unsqueeze(-1))
        return bias.permute(0, 3, 1, 2).contiguous(), node, counts
