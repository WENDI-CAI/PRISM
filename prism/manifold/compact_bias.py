"""Deferred dense bias from small static tables and exact sparse pair overrides.

The attention remains dense. Only the representation and head mixing of the
bias change: affected pairs retain the reference per-layer arithmetic order.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import torch
from torch import Tensor
import torch.nn.functional as F


@dataclass(frozen=True)
class CompactBiasParts:
    codes: Tensor  # [B,L,L], 0=padding, 1..3=lattice, 4+=hop/relation
    table: Tensor  # [4+8*num_hops,H]
    atom_indices: Tensor  # unique [P], indexing [B,N,N]
    static: Tensor  # [P,H], includes recorded-image bond types
    covalent: Tensor  # [P,H]
    noncovalent: Tensor  # [P,H], includes the original SC sum
    atoms: int

    @property
    def dtype(self):
        return self.table.dtype

    def pad(self, count: int):
        return replace(self, codes=F.pad(self.codes, (0, count, 0, count))) if count else self

    @cached_property
    def full_pair_indices(self):
        n, length = self.atoms, self.codes.shape[-1]
        graph = torch.div(self.atom_indices, n * n, rounding_mode="floor")
        source = torch.div(self.atom_indices, n, rounding_mode="floor") % n
        destination = self.atom_indices % n
        return (graph * length + source + 3) * length + destination + 3

    @cached_property
    def packed_layout(self):
        from .compact_bias_triton import prepare_layout
        return prepare_layout(self.codes, self.full_pair_indices, self.table.shape[0])

    def layer(self, scales: Tensor, gate: Tensor):
        return CompactLayerBias(self, scales, gate)


@dataclass(frozen=True)
class CompactLayerBias:
    parts: CompactBiasParts
    scales: Tensor  # [2,H]
    gate: Tensor  # [B]

    def materialize(self, modulation) -> Tensor:
        p = self.parts
        n, length = p.atoms, p.codes.shape[-1]
        graph = torch.div(p.atom_indices, n * n, rounding_mode="floor")
 # Keep the same multiply/add and dtype sequence as the reference path.
        geometry = p.covalent * self.scales[0]
        geometry = geometry + p.noncovalent * self.scales[1]
        overrides = p.static + self.gate[graph, None] * geometry
        vectors = torch.cat([p.table, overrides], dim=0)
        mixing = modulation.identity.to(modulation.mixing_delta) + modulation.mixing_delta
        mixing = mixing * torch.rsqrt(
            mixing.float().square().sum(dim=-1, keepdim=True) + modulation.eps,
        ).to(mixing.dtype)
        mixed = F.linear(vectors, mixing.to(vectors.dtype))
        scale = modulation.log_scale.clamp(-2.0, 2.0).exp().to(mixed.dtype)
        mixed = mixed * scale
        table, overrides = mixed[:p.table.shape[0]], mixed[p.table.shape[0]:]
        if mixed.device.type == "cuda":
            from .compact_bias_triton import pack_bias
            return pack_bias(table, overrides, p.packed_layout)
 # The fresh gather result is safe to overwrite; index_copy backward
 # removes those rows from the table gradient and preserves edge gradients.
        flat = F.embedding(p.codes.reshape(-1), table)
        flat.index_copy_(0, p.full_pair_indices, overrides)
        return flat.view(p.codes.shape[0], length, length, -1).permute(0, 3, 1, 2).contiguous()
