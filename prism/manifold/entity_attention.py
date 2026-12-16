"""Entity context and image-aware chemical/geometric attention components.

Entity IDs are used only for pooling and equality. No identifier is embedded,
and raw coordinates are never wrapped. Static chemical terms remain available
to global attention; only geometric terms receive the noise-time schedule.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from prism.manifold.entities import (
    ENTITY_STATS_DIM, ENTITY_STAT_LOG_COUNT, ENTITY_STAT_FORMAL_CHARGE,
    ENTITY_STAT_DIMENSION, ensure_entity_metadata, entity_relations, pool_by_entity,
)
from prism.manifold.mic_topology import minimum_image_relations
from prism.manifold.model_fullcell import edge_bond_ids


class EntityContext(nn.Module):
    """Broadcast complete chemistry and independent current-instance contexts."""

    def __init__(self, cfg):
        super().__init__()
        width, context = cfg.d_model, cfg.entity_context_dim
        if context < 1:
            raise ValueError("entity_context_dim must be positive")
        self.chemical_in = nn.Linear(width, context)
        self.statistics_in = nn.Linear(ENTITY_STATS_DIM, context, bias=False)
        self.position_in = nn.Linear(width, context)
        self.component_out = nn.Sequential(nn.SiLU(), nn.Linear(context, width, bias=False))
        self.instance_out = nn.Sequential(nn.SiLU(), nn.Linear(context, width, bias=False))
        self.component_gate = nn.Parameter(torch.tensor(-2.0))
        self.instance_gate = nn.Parameter(torch.tensor(-2.0))

    @staticmethod
    def normalized_statistics(metadata) -> Tensor:
        stats = metadata.stats.float().clone()
        stats[:, ENTITY_STAT_LOG_COUNT] /= 8.0
        denominator = metadata.component_sizes.float().clamp_min(1).sqrt() * 4.0
        stats[:, ENTITY_STAT_FORMAL_CHARGE] /= denominator
        stats[:, ENTITY_STAT_DIMENSION] /= 3.0
        return stats

    @staticmethod
    def _broadcast(pooled, ids, width):
        if not pooled.shape[0]:
            return pooled.new_zeros(*ids.shape, width)
        return pooled[ids.clamp_min(0)] * (ids >= 0)[..., None].to(pooled.dtype)

    def forward(self, batch, chemical_tokens: Tensor, positioned_tokens: Tensor) -> Tensor:
        if chemical_tokens.shape != positioned_tokens.shape or chemical_tokens.shape[:2] != batch.atom_valid.shape:
            raise ValueError("entity context requires aligned [B,N,D] token tensors")
        metadata = ensure_entity_metadata(batch)
        chemical = pool_by_entity(self.chemical_in(chemical_tokens),
                                  metadata.component, metadata.component_sizes)
        stats = self.normalized_statistics(metadata).to(self.statistics_in.weight.dtype)
        component = self.component_out(chemical + self.statistics_in(stats))
        positioned = pool_by_entity(self.position_in(positioned_tokens),
                                    metadata.instance, metadata.instance_sizes)
        instance = self.instance_out(positioned)
        width = positioned_tokens.shape[-1]
        update = self.component_gate.sigmoid() * self._broadcast(component, metadata.component, width)
        update = update + self.instance_gate.sigmoid() * self._broadcast(instance, metadata.instance, width)
        return (positioned_tokens + update.to(positioned_tokens.dtype)) * batch.atom_valid[..., None]


class EntityInteractionBias(nn.Module):
    """Separate static chemistry, recorded covalent geometry and selected-image NC."""

    def __init__(self, cfg):
        super().__init__()
        if not 0 < cfg.entity_pair_chunk <= 262144:
            raise ValueError("entity_pair_chunk must lie in [1,262144]")
        if cfg.entity_pair_dim < 1 or not 0 <= cfg.geometry_time_floor <= 1:
            raise ValueError("invalid entity pair dimension or geometry-time floor")
        self.backend = getattr(cfg, "entity_bias_backend", "reference")
        if self.backend not in {"reference", "compact"}:
            raise ValueError("entity_bias_backend must be reference or compact")
        self.pair_chunk = int(cfg.entity_pair_chunk)
        self.cutoff = float(cfg.contact_cutoff)
        self.geometry_time_floor = float(cfg.geometry_time_floor)
        self.chemical_in = nn.Linear(cfg.d_model, cfg.entity_pair_dim)
        self.relation = nn.Embedding(3, 8)
        self.noncovalent_residual = nn.Sequential(
            nn.Linear(cfg.num_rbf + 2 * cfg.entity_pair_dim + 8, 64),
            nn.SiLU(), nn.Linear(64, cfg.num_heads),
        )
        self.residual_gate = nn.Parameter(torch.tensor(-2.0))
        self.geometry_log_scales = nn.Parameter(torch.zeros(cfg.num_layers, 2, cfg.num_heads))

    def envelope(self, distance: Tensor) -> Tensor:
        x = (distance.float() / self.cutoff).clamp(0.0, 1.0)
        return (1.0 - 10.0 * x.pow(3) + 15.0 * x.pow(4) - 6.0 * x.pow(5)).clamp(0.0, 1.0)

    @staticmethod
    def _full(atom_bias, batch, token_pair=None):
 # F.pad only adds the existing three lattice tokens.
        full = F.pad(atom_bias.permute(0, 3, 1, 2), (3, 0, 3, 0))
        if token_pair is not None:
            full[:, :, :3, :3] = token_pair[0][None, :, None, None]
            full[:, :, :3, 3:] = token_pair[1][None, :, None, None]
            full[:, :, 3:, :3] = token_pair[2][None, :, None, None]
        valid = torch.cat([batch.atom_valid.new_ones(batch.batch_size, 3), batch.atom_valid], dim=1)
        return (full * (valid[:, None, :, None] & valid[:, None, None, :])).contiguous()

    def _noncovalent_chunks(self, owner, batch, metadata, distances, shifts,
                           projected, *, self_condition=False, present=None):
        """Only materialize radial/chemical activations for eligible NC pairs."""
        bsz, atoms = batch.atom_valid.shape
        relations = minimum_image_relations(
            batch, shifts, distances=distances, cutoff=self.cutoff, pair_chunk=self.pair_chunk,
        )
        valid = batch.atom_valid[:, :, None] & batch.atom_valid[:, None, :]
        valid &= distances < self.cutoff
        valid &= relations == 0
        diagonal = torch.arange(atoms, device=distances.device)
        valid[:, diagonal, diagonal] &= ~(shifts[:, diagonal, diagonal] == 0).all(-1)
        if present is not None:
            valid &= present[:, None, None]
 # Compact once. Chunking the eligible pairs yields useful GEMM sizes
 # without repeated dense-pair divisions or one host sync per dense tile.
        all_graph, all_source, all_destination = valid.nonzero(as_tuple=True)
        del valid, relations
        indices, values = [], []
        for start in range(0, all_graph.numel(), self.pair_chunk):
            stop = min(start + self.pair_chunk, all_graph.numel())
            graph = all_graph[start:stop]
            source = all_source[start:stop]
            destination = all_destination[start:stop]
            index = (graph * atoms + source) * atoms + destination
            distance = distances[graph, source, destination]
            radial = owner.rbf(distance)
            if self_condition:
                value = owner.sc_pair(radial.to(owner.sc_pair[0].weight.dtype))
            else:
                value = owner.contact_mlp(radial.to(owner.contact_mlp[0].weight.dtype))
                left, right = projected[graph, source], projected[graph, destination]
                relation = entity_relations(metadata, graph, source, destination, shifts[graph, source, destination])
                features = torch.cat([
                    radial, left + right, left * right, self.relation(relation),
                ], dim=-1)
                residual = self.noncovalent_residual(features.to(self.noncovalent_residual[0].weight.dtype))
                value = value + self.residual_gate.sigmoid() * residual
            indices.append(index)
            values.append(value * self.envelope(distance)[:, None].to(value.dtype))
        return indices, values

    def _compact(self, owner, batch, frac, lattice, distances, shifts, sc_distances,
                 sc_shifts, sc_present, dtype, chemical_tokens):
        from prism.manifold.compact_bias import CompactBiasParts

        bsz, atoms = batch.atom_valid.shape
        heads = owner.cfg.num_heads
        metadata = ensure_entity_metadata(batch)
        projected = self.chemical_in(chemical_tokens)
        flags = torch.arange(8, device=distances.device)
        table = owner.hop.weight[:, None, :] + ((flags & 1) != 0)[None, :, None] * owner.same_orbit
        table = table + ((flags & 2) != 0)[None, :, None] * owner.same_component
        table = table + ((flags & 4) != 0)[None, :, None] * owner.same_type
        table = torch.cat([table.new_zeros(1, heads), owner.token_pair,
                           table.reshape(-1, heads)], dim=0).to(dtype)
        same_instance = metadata.instance[:, :, None] == metadata.instance[:, None, :]
        code = owner.topology_hops(batch).to(torch.int32) * 8
        code = code + (batch.atom_orbit[:, :, None] == batch.atom_orbit[:, None, :]).to(torch.int32)
        code = code + same_instance.to(torch.int32) * 2
        code = code + ((metadata.species[:, :, None] == metadata.species[:, None, :])
                       & ~same_instance).to(torch.int32) * 4 + 4
        codes = F.pad(code, (3, 0, 3, 0))
        codes[:, :3, :3] = 1
        codes[:, :3, 3:] = 2
        codes[:, 3:, :3] = 3
        valid = torch.cat([batch.atom_valid.new_ones(bsz, 3), batch.atom_valid], dim=1)
        codes = codes.masked_fill(~(valid[:, :, None] & valid[:, None, :]), 0)

        graph, source, destination = batch.edge_batch, batch.edge_src, batch.edge_dst
        bond_indices = (graph * atoms + source) * atoms + destination
        covalent_values = table.new_empty((0, heads))
        if bond_indices.numel():
            with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
                delta = frac[graph, destination].float() + batch.edge_shift.float() - frac[graph, source].float()
                lat = lattice[graph].float()
                vector = sum(delta[:, axis:axis + 1] * lat[:, axis] for axis in range(3))
                length = vector.norm(dim=-1)
                crosses = (batch.edge_shift.abs().sum(-1) > 0).float()
                features = torch.cat([owner.bond_rbf(length), (length / 2)[:, None], crosses[:, None]], -1)
            covalent_values = owner.bond_mlp(features.to(owner.bond_mlp[0].weight.dtype)).to(dtype)
        indices, values = self._noncovalent_chunks(owner, batch, metadata, distances, shifts, projected)
        if owner.sc_pair is not None and sc_distances is not None:
            if sc_shifts is None or sc_present is None:
                raise ValueError("SC geometry requires its selected shifts and presence mask")
            sc_indices, sc_values = self._noncovalent_chunks(
                owner, batch, metadata, sc_distances, sc_shifts, projected,
                self_condition=True, present=sc_present,
            )
            indices.extend(sc_indices)
            values.extend(sc_values)
        nc_indices = torch.cat(indices) if indices else bond_indices.new_empty(0)
        nc_values = torch.cat(values).to(dtype) if values else table.new_empty((0, heads))
        unique, inverse = torch.unique(torch.cat([bond_indices, nc_indices]), sorted=True, return_inverse=True)
        bi, ni = inverse[:bond_indices.numel()], inverse[bond_indices.numel():]
        static = F.embedding(code.reshape(-1)[unique], table)
        if owner.bond_type_bias is not None and bond_indices.numel():
            static = static.index_add(0, bi, owner.bond_type_bias(edge_bond_ids(batch)).to(dtype))
        covalent = table.new_zeros((unique.numel(), heads)).index_add(0, bi, covalent_values)
        noncovalent = table.new_zeros((unique.numel(), heads)).index_add(0, ni, nc_values)
        return CompactBiasParts(codes, table, unique, static, covalent, noncovalent, atoms)

    def forward(self, owner, batch, frac, lattice, distances, shifts, sc_distances,
                sc_shifts, sc_present, dtype, chemical_tokens):
        bsz, atoms = batch.atom_valid.shape
        heads = owner.cfg.num_heads
        if distances.shape != (bsz, atoms, atoms) or shifts.shape != (bsz, atoms, atoms, 3):
            raise ValueError("interaction bias expects full-cell selected-image geometry")
        if self.backend == "compact":
            return self._compact(owner, batch, frac, lattice, distances, shifts, sc_distances,
                                 sc_shifts, sc_present, dtype, chemical_tokens)
        metadata = ensure_entity_metadata(batch)
        projected = self.chemical_in(chemical_tokens)
        same_orbit = batch.atom_orbit[:, :, None] == batch.atom_orbit[:, None, :]
        same_instance = metadata.instance[:, :, None] == metadata.instance[:, None, :]
        same_species = metadata.species[:, :, None] == metadata.species[:, None, :]
        static = owner.hop(owner.topology_hops(batch))
        static = static + same_orbit[..., None] * owner.same_orbit
        static = static + same_instance[..., None] * owner.same_component
        static = static + (same_species & ~same_instance)[..., None] * owner.same_type
        static = static.to(dtype).reshape(bsz * atoms * atoms, heads)
        covalent = static.new_zeros(bsz * atoms * atoms, heads)
        if batch.edge_src.numel():
            graph, source, destination = batch.edge_batch, batch.edge_src, batch.edge_dst
            index = (graph * atoms + source) * atoms + destination
            if owner.bond_type_bias is not None:
                static = static.index_add(0, index, owner.bond_type_bias(edge_bond_ids(batch)).to(dtype))
 # Keep the existing recorded-image bond descriptor in full FP32.
            with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
                delta = frac[graph, destination].float() + batch.edge_shift.float() - frac[graph, source].float()
                lat = lattice[graph].float()
                vector = sum(delta[:, axis:axis + 1] * lat[:, axis] for axis in range(3))
                length = vector.norm(dim=-1)
                crosses = (batch.edge_shift.abs().sum(-1) > 0).float()
                features = torch.cat([owner.bond_rbf(length), (length / 2)[:, None], crosses[:, None]], -1)
            value = owner.bond_mlp(features.to(owner.bond_mlp[0].weight.dtype))
            covalent = covalent.index_add(0, index, value.to(dtype))

        indices, values = self._noncovalent_chunks(
            owner, batch, metadata, distances, shifts, projected,
        )
        if owner.sc_pair is not None and sc_distances is not None:
            if sc_shifts is None or sc_present is None:
                raise ValueError("SC geometry requires its selected shifts and presence mask")
            sc_indices, sc_values = self._noncovalent_chunks(
                owner, batch, metadata, sc_distances, sc_shifts, projected,
                self_condition=True, present=sc_present,
            )
            indices.extend(sc_indices)
            values.extend(sc_values)
        noncovalent = static.new_zeros(bsz * atoms * atoms, heads)
        if indices:
            noncovalent = noncovalent.index_add(0, torch.cat(indices), torch.cat(values).to(dtype))
        shape = (bsz, atoms, atoms, heads)
        return (
            self._full(static.reshape(shape), batch, owner.token_pair.to(dtype)),
            self._full(covalent.reshape(shape), batch),
            self._full(noncovalent.reshape(shape), batch),
        )

    def layer_bias(self, parts, t: Tensor, layer: int) -> Tensor:
        from prism.manifold.compact_bias import CompactBiasParts

        if not 0 <= layer < self.geometry_log_scales.shape[0]:
            raise ValueError("layer index is outside the configured depth")
        dtype = parts.dtype if isinstance(parts, CompactBiasParts) else parts[0].dtype
        scales = self.geometry_log_scales[layer].clamp(-2.0, 2.0).exp().to(dtype)
        gate = self.geometry_time_floor + (1.0 - self.geometry_time_floor) * (1.0 - t)
        if isinstance(parts, CompactBiasParts):
            return parts.layer(scales, gate.to(dtype))
        static, covalent, noncovalent = parts
        geometry = covalent * scales[0][None, :, None, None]
        geometry = geometry + noncovalent * scales[1][None, :, None, None]
        return static + gate.to(static.dtype)[:, None, None, None] * geometry
