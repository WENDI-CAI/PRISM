"""All-image distance bias for translation-label-free partner constraints."""
from __future__ import annotations

import torch
from torch import nn

from prism.models.crystal_dit.pair import (
    DIFFERENT_COMPONENT_TYPE, component_relation_index, quintic_cutoff,
)
from prism.manifold.periodic_images import directed_pair_queries, enumerate_pair_images
from prism.manifold.periodic_ports import directed_connections


class PortPairEmbedding(nn.Module):
    """Sum real image-distance features inside the cutoff onto full-cell pairs.

 Each image contributes once per directed query, including nonzero self
 images. Integer image indices are search bookkeeping, never MLP inputs.
 Partner types/counts are static chemical bias; they do not select an image
 or overwrite noncovalent geometry. Relation labels describe the base tokens.
 """
    def __init__(self, original):
        super().__init__()
        self.original = original
        old = original.atom_pair_mlp
 # This architecture version encodes radial distances, not modulo-one
 # displacements. The legacy module is untouched in its own branch.
        original.atom_pair_mlp = nn.Sequential(
            nn.Linear(original.rbf.centers.numel(), old[0].out_features),
            nn.SiLU(), nn.Linear(old[0].out_features, original.num_heads),
        )

    def _images(self, state, batch, queries):
        """Reuse input geometry across SC passes, never learned features.

 Flow refreshes state_version per noisy state. Exact value checks also
 protect standalone callers and ensure that a reused token is not an
 assumption about coordinates. Gradient-bearing geometry always takes
 the live path, including after a no-grad self-conditioning pass.
 """
        module = self.original
        frac, lattice = state.full.frac, state.lattice
        cacheable = (getattr(self, "cache_input_geometry", True)
                     and not frac.requires_grad and not lattice.requires_grad)
        version = batch.cache.get("state_version")
        key = "partner_port_input_geometry_v1"
        identity = (version, tuple((id(q), q._version) for q in queries),
                    module.inter_component_cutoff,
                    module.periodic.max_image_candidates,
                    module.periodic.pair_chunk_size, module.periodic.image_chunk_size)
        cached = batch.cache.get(key) if cacheable else None
        if cached is not None:
            old_key, old_frac, old_lattice, old_versions, images = cached
            if (old_key == identity
                    and old_versions == (old_frac._version, old_lattice._version)
                    and torch.equal(frac, old_frac) and torch.equal(lattice, old_lattice)):
                return images
        images = enumerate_pair_images(
            frac, lattice, *queries, module.inter_component_cutoff,
            max_image_candidates=module.periodic.max_image_candidates,
            pair_chunk_size=module.periodic.pair_chunk_size,
            image_chunk_size=module.periodic.image_chunk_size,
        )
        if cacheable:
 # Geometry has no graph; keep references so tensor-version checks
 # detect in-place edits without cloning large coordinate arrays.
            batch.cache[key] = (identity, frac, lattice,
                                (frac._version, lattice._version), images)
        else:
            batch.cache.pop(key, None)
        return images

    def forward(self, state, plan, batch, *, dtype):
        module = self.original
        valid = plan.full_valid
        b, n = valid.shape
        pair_valid = valid[:, :, None] & valid[:, None, :]
        same_instance = (plan.full_component_instance[:, :, None] == plan.full_component_instance[:, None, :]) & pair_valid
        same_base = (plan.full_base_component[:, :, None] == plan.full_base_component[:, None, :]) & pair_valid
        same_type = (plan.full_component_type[:, :, None] == plan.full_component_type[:, None, :]) & pair_valid
        relation = component_relation_index(same_type, same_base, same_instance)
        same_orbit = (plan.full_orbit[:, :, None] == plan.full_orbit[:, None, :]) & pair_valid
 # Query identities are static; input distances may also be reused when
 # the exact same non-differentiable noisy state is evaluated twice.
        key = ("partner_port_pair_queries_v1", valid.data_ptr(), valid._version)
        queries = batch.cache.get(key)
        if queries is None:
            queries = directed_pair_queries(valid)
            batch.cache[key] = queries
        graph, src, dst = queries
        images = self._images(state, batch, queries)
        geometry = torch.zeros(b*n*n, module.num_heads, device=valid.device, dtype=torch.float32)
        flat_query = graph*n*n + src*n + dst
        rel = relation.flatten()
        for start in range(0, images.distance.numel(), module.feature_chunk_size):
            stop = start + module.feature_chunk_size
            index = flat_query[images.pair_index[start:stop]]
            distance = images.distance[start:stop]
            values = module.atom_pair_mlp(module.rbf(distance).to(module.atom_pair_mlp[0].weight.dtype))
            scale = module.relation_geometry_log_scale[rel[index]].clamp(-2, 2).exp()
            values = values * scale.to(values.dtype) * quintic_cutoff(distance, module.inter_component_cutoff)[:, None]
            geometry.index_add_(0, index, values.float())
        edge_graph, edge_src, edge_dst, edge_type = directed_connections(plan.connections)
        if edge_src.numel():
            index = edge_graph*n*n + edge_src*n + edge_dst
            chemistry = module.bond_delta(edge_type + 1).to(dtype)
            geometry.index_add_(0, index, chemistry.float())
        relation_bias = module.component_relation_delta(rel.clamp(max=DIFFERENT_COMPONENT_TYPE-1)).to(dtype)
        relation_bias = relation_bias * (rel < DIFFERENT_COMPONENT_TYPE)[:, None]
        atom_bias = geometry + relation_bias + same_orbit.flatten()[:, None] * module.orbit_delta.to(dtype)
        atom_bias = atom_bias * pair_valid.flatten()[:, None]
        atom_bias = atom_bias.reshape(b, n, n, module.num_heads)
        pair_type = torch.zeros(b, n+3, n+3, device=valid.device, dtype=torch.long)
        pair_type[:, :3, 3:] = 1
        pair_type[:, 3:, :3] = 2
        pair_type[:, 3:, 3:] = 3
        bias = module.token_pair_bias(pair_type).to(dtype)
        bias[:, 3:, 3:] = bias[:, 3:, 3:] + atom_bias
        return bias.permute(0, 3, 1, 2).contiguous().to(dtype)
