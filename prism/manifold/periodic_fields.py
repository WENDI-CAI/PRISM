"""Bounded periodic fields, independent of the number of image edges.

Complete image sums are streamed by the geometry backend. Only packed valid
atom-pair summaries survive. Noncovalent fields subtract the finite set of
specific chemical images, before learned chemistry is applied.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import Tensor

from prism.manifold.periodic_neighbors import periodic_pair_sums, nearest_periodic_displacements
from prism.manifold.periodic_topology import periodic_short_paths
from prism.manifold.orbit import fp32


@dataclass(frozen=True)
class PeriodicPairs:
    graph: Tensor
    query: Tensor
    atom: Tensor


@dataclass(frozen=True)
class PeriodicField:
    pairs: PeriodicPairs
    pair_radial: Tensor
    pair_vector: Tensor | None
    nc_radial: Tensor
    nc_count: Tensor
    image_count: Tensor

    @property
    def pair_graph(self):
        return self.pairs.graph

    @property
    def pair_query(self):
        return self.pairs.query

    @property
    def pair_atom(self):
        return self.pairs.atom


def smooth_envelope(distance: Tensor, cutoff: float) -> Tensor:
    """Nonnegative, cancellation-free form of the original quintic envelope."""
    x = (distance / cutoff).clamp(0, 1)
    return (1 - x).pow(3) * (1 + 3 * x + 6 * x.square())


@torch.no_grad()
@fp32
def build_periodic_field(
    batch, frac, lattice, rep, orbit_valid, rbf, vrbf, cutoff, *,
    max_work_elements=134_217_728, edge_chunk_size=65_536, reduction="auto",
) -> PeriodicField:
    sums = periodic_pair_sums(
        frac, lattice, batch.atom_valid, rep, orbit_valid, rbf, vrbf, cutoff,
        max_work_elements=max_work_elements, reduction=reduction,
    )
    orbits, atoms = rep.shape[1], frac.shape[1]
 # Remove zero-image-count summaries from both learned pair and vector work.
    keep = sums.image_count > 0
    graph, query, atom = sums.graph[keep], sums.query[keep], sums.atom[keep]
    radial = sums.radial[keep]
    count, image_count = sums.count[keep], sums.image_count[keep]
    vector = sums.vector[keep] if sums.vector is not None else None
    nc_radial, nc_count = radial.clone(), count.clone()
    excluded_count = torch.zeros_like(image_count)
    keys = (graph * orbits + query) * atoms + atom
    if keys.numel():
        paths = periodic_short_paths(batch, rep)
        path_keys = (paths.graph * orbits + paths.query) * atoms + paths.atom
        positions = torch.searchsorted(keys, path_keys)
        found = (positions < keys.numel()) & (
            keys[positions.clamp_max(keys.numel() - 1)] == path_keys
        )
        selected = found.nonzero(as_tuple=True)[0]
        for ids in selected.split(edge_chunk_size):
            if not ids.numel():
                continue
            g, q, a = paths.graph[ids], paths.query[ids], paths.atom[ids]
            delta = frac[g, a] + paths.shift[ids] - frac[g, rep[g, q]]
            lat = lattice[g].to(radial.dtype)
            delta = delta.to(radial.dtype)
            cart = sum(delta[:, k:k+1] * lat[:, k] for k in range(3))
            distance = cart.norm(dim=-1)
            inside = distance < cutoff
            index, distance = positions[ids][inside], distance[inside]
            weight = smooth_envelope(distance, cutoff)
            nc_radial.index_add_(0, index, -rbf(distance) * weight[:, None])
            nc_count.index_add_(0, index, -weight)
            excluded_count.index_add_(0, index, torch.ones_like(index))
 # Exact integer counts distinguish no NC neighbours from cancellation noise.
    nc_present = image_count > excluded_count
    nc_radial = torch.where(nc_present[:, None], nc_radial.clamp_min(0), 0)
    nc_count = torch.where(nc_present, nc_count.clamp_min(0), 0)
    return PeriodicField(
        PeriodicPairs(graph, query, atom), radial, vector,
        nc_radial, nc_count, image_count,
    )


def orbit_pair_mean(values: Tensor, key_slot: Tensor, atom_valid: Tensor, orbits: int) -> Tensor:
    """Average a global topology descriptor over key-orbit members.

 This is an orbit descriptor, with no implicit log multiplicity prior.
 It is deliberately separate from counts of physical local neighbours.
 """
    bsz, queries, atoms, width = values.shape
    slots = key_slot[:, None, :, None].expand(bsz, queries, atoms, width)
    valid = atom_valid[:, None, :, None].to(values.dtype)
    total = values.new_zeros(bsz, queries, orbits, width).scatter_add(
        2, slots, values * valid,
    )
    count = values.new_zeros(bsz, orbits).scatter_add(
        1, key_slot, atom_valid.to(values.dtype),
    )
    return total / count[:, None, :, None].clamp_min(1)


@torch.no_grad()
@fp32
def self_orbit_geometry(frac, lattice, rep, rbf, pairs, *, max_work_elements=67_108_864):
    """Own-orbit position features using a complete nearest-image search."""
    bsz, orbits = rep.shape
    graph, atom, owner = pairs
    width = rbf.centers.numel()
    feature = frac.new_zeros(bsz * orbits, width)
    vector = frac.new_zeros(bsz * orbits, width, 3)
    if atom.numel():
        delta = frac[graph, atom] - frac[graph, rep[graph, owner]]
        distance, displacement = nearest_periodic_displacements(
            delta, graph, lattice, max_work_elements=max_work_elements,
        )
        basis = rbf(distance)
        unit = displacement / distance.clamp_min(1e-6)[:, None]
        group = graph * orbits + owner
        feature.index_add_(0, group, basis)
        vector.index_add_(0, group, basis[:, :, None] * unit[:, None, :])
        count = frac.new_zeros(bsz * orbits).index_add_(
            0, group, torch.ones_like(distance),
        ).clamp_min(1)
        feature = feature / count[:, None]
        vector = vector / count[:, None, None]
    return feature.reshape(bsz, orbits, width), vector.reshape(bsz, orbits, width, 3)
