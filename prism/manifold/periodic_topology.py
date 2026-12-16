"""Image-specific covalent relations for periodic noncovalent environments.

A lifted edge is (graph, source, destination, integer lattice shift): the
destination is frac[destination] + shift relative to the source. Bonds are
physically undirected, with reverse shifts negated. Only direct and two-bond
paths are excluded; connected component membership is irrelevant. The legacy
directed quotient-hop embeddings are intentionally unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from prism.manifold.data import PeriodicBatch
from prism.periodic.chemical_features import NUM_BOND_TYPES


class PeriodicEdges(Protocol):
    graph: Tensor
    query: Tensor
    atom: Tensor
    shift: Tensor


@dataclass(frozen=True)
class PeriodicShortPaths:
    """Unique non-self periodic images reachable by one or two chemical bonds."""
    graph: Tensor
    query: Tensor
    atom: Tensor
    shift: Tensor
    relation: Tensor


@dataclass(frozen=True)
class PeriodicBonds:
    """Physical undirected bonds, represented once in each directed orientation."""
    graph: Tensor
    src: Tensor
    dst: Tensor
    shift: Tensor
    bond_type_ids: Tensor


@dataclass
class _BondTopology:
    signature: tuple
    sources: tuple
    bonds: PeriodicBonds
    cpu_rows: tuple
    atom_valid: list


@dataclass
class _TopologyLookup:
    signature: tuple
 # Keep source tensors alive: allocator pointer reuse cannot alias this cache.
    sources: tuple
    rows: Tensor
    values: Tensor
    bounds: tuple[tuple[int, int], ...]
    keys: Tensor | None
    paths: PeriodicShortPaths | None = None


def _tensor_signature(value: Tensor | None) -> tuple | None:
    if value is None:
        return None
    return (
        value.data_ptr(), value._version, tuple(value.shape), tuple(value.stride()),
        value.dtype, value.device,
    )


def _bond_topology(batch: PeriodicBatch) -> _BondTopology:
    types = getattr(batch, "edge_bond_type", None)
    known = getattr(batch, "edge_bond_type_known", None)
    sources = (batch.edge_batch, batch.edge_src, batch.edge_dst, batch.edge_shift,
               batch.atom_valid, types, known)
    signature = tuple(_tensor_signature(value) for value in sources)
    cached = batch.cache.get("periodic_bond_topology_v1")
    if cached is not None and cached.signature == signature:
        return cached
    count = batch.edge_src.numel()
    if batch.edge_batch.shape != (count,) or batch.edge_src.shape != (count,) or batch.edge_dst.shape != (count,) or batch.edge_shift.shape != (count, 3):
        raise ValueError("periodic bond arrays must have shapes [E], [E], [E], [E,3]")
 # Only bounded static metadata crosses to CPU; geometric neighbor lists do
 # not. Preserve int64 shifts even above float64's exact-integer range.
    indices = torch.stack((batch.edge_batch, batch.edge_src, batch.edge_dst), dim=-1).detach().cpu()
    shifts = batch.edge_shift.detach().cpu()
    if shifts.is_floating_point():
        if not bool(torch.isfinite(shifts).all()) or not bool((shifts == shifts.round()).all()):
            raise ValueError("periodic image shifts must be finite integers")
        if bool(((shifts < -(2**63)) | (shifts >= 2**63)).any()):
            raise ValueError("periodic image shifts must fit int64")
    elif shifts.dtype != torch.long:
        raise ValueError("periodic image shifts must be floating point or int64")
    if indices.dtype != torch.long:
        raise ValueError("periodic bond indices must be int64")
    shifts = shifts.long()
    if bool((shifts == -(2**63)).any()):
        raise ValueError("reverse periodic image shift must fit int64")
    rows = torch.cat((indices, shifts), dim=-1).tolist()
    if types is not None and known is not None:
        if types.shape != (count,) or known.shape != (count,) or types.dtype != torch.long or known.dtype != torch.bool:
            raise ValueError("bond types/known mask must be long/bool arrays with one entry per bond")
        type_ids = torch.where(known, types, torch.zeros_like(types)).detach().cpu()
        if bool(((type_ids < 0) | (type_ids >= NUM_BOND_TYPES)).any()):
            raise ValueError("periodic bond type is outside the supported vocabulary")
        type_ids = type_ids.tolist()
    else:
        type_ids = [0] * count
    valid = batch.atom_valid.detach().cpu().tolist()
    physical = {}
    for (g, src, dst, sx, sy, sz), bond_type in zip(rows, type_ids):
        if not (0 <= g < batch.batch_size and 0 <= src < batch.max_atoms and 0 <= dst < batch.max_atoms and valid[g][src] and valid[g][dst]):
            raise ValueError("periodic bond refers to an invalid graph or atom")
        if src == dst and sx == sy == sz == 0:
            raise ValueError("periodic chemistry contains a zero-image self bond")
        forward = (g, src, dst, sx, sy, sz)
        reverse = (g, dst, src, -sx, -sy, -sz)
        canonical = min(forward, reverse)
        if canonical in physical and physical[canonical] != bond_type:
            raise ValueError("conflicting bond types for the same periodic physical bond")
        physical[canonical] = bond_type
    directed = {}
    for (g, src, dst, sx, sy, sz), bond_type in physical.items():
        directed[(g, src, dst, sx, sy, sz)] = bond_type
        directed[(g, dst, src, -sx, -sy, -sz)] = bond_type
    ordered = tuple(sorted(directed))
    packed = torch.tensor(ordered, device=batch.edge_src.device, dtype=torch.long).reshape(-1, 6)
    ids = torch.tensor([directed[row] for row in ordered], device=packed.device, dtype=torch.long)
    bonds = PeriodicBonds(packed[:, 0], packed[:, 1], packed[:, 2], packed[:, 3:], ids)
    cached = _BondTopology(signature, sources, bonds, ordered, valid)
    batch.cache["periodic_bond_topology_v1"] = cached
    return cached


@torch.no_grad()
def periodic_bonds(batch: PeriodicBatch) -> PeriodicBonds:
    """Return duplicate-free bonds with explicit reverse images and stable types.

 Both orientations are supplied exactly once, for representative-rooted
 consumption. Conflicting effective bond types (including known/unknown
 conflicts) raise instead of making bond identity depend on input order.
 """
    return _bond_topology(batch).bonds


def _encode_rows(rows, bounds):
    keys = []
    for row in rows:
        key = 0
        for value, (lower, upper) in zip(row, bounds):
            key = key * (upper - lower + 1) + value - lower
        keys.append(key)
    return keys


def _build_lookup(batch: PeriodicBatch, rep: Tensor, signature: tuple, sources: tuple) -> _TopologyLookup:
    """Expand short chemical paths once on CPU; never transfer geometric edges."""
    b, o = rep.shape
    n = batch.max_atoms
    topology = _bond_topology(batch)
    representatives = rep.detach().cpu().tolist()
    valid = topology.atom_valid
    n_orbits = batch.n_orbits.detach().cpu().tolist()
    adjacency: dict[tuple[int, int], set[tuple[int, int, int, int]]] = {}
    for g, src, dst, sx, sy, sz in topology.cpu_rows:
        adjacency.setdefault((g, src), set()).add((dst, sx, sy, sz))

    relations = {}
    for g in range(b):
        if not 0 <= n_orbits[g] <= o:
            raise ValueError("orbit counts exceed representative layout")
        for q, src in enumerate(representatives[g][:n_orbits[g]]):
            if not (0 <= src < n and valid[g][src]):
                raise ValueError("representative refers to an invalid atom")
            direct = adjacency.get((g, src), ())
            for dst, sx, sy, sz in direct:
                relations[(g, q, dst, sx, sy, sz)] = 1
            for middle, ax, ay, az in direct:
                for dst, bx, by, bz in adjacency.get((g, middle), ()):
                    shift = (ax + bx, ay + by, az + bz)
                    if any(value < -(2**63) or value >= 2**63 for value in shift):
                        raise ValueError("two-hop periodic image shift exceeds int64")
 # A direct bond wins if an alternate two-bond path exists.
                    relations.setdefault((g, q, dst, *shift), 2)

    ordered = sorted(relations)
    device = rep.device
    rows = torch.tensor(ordered, dtype=torch.long, device=device).reshape(-1, 6)
    values = torch.tensor([relations[row] for row in ordered], dtype=torch.long, device=device)
    if not ordered:
        return _TopologyLookup(signature, sources, rows, values, (), rows.new_empty(0))
    bounds = tuple((min(row[k] for row in ordered), max(row[k] for row in ordered)) for k in range(6))
    capacity = 1
    for lower, upper in bounds:
        capacity *= upper - lower + 1
 # Normal chemical shifts use the fast exact mixed-radix search. Unusually
 # wide raw shifts retain exact identity through the lexicographic fallback.
    keys = torch.tensor(_encode_rows(ordered, bounds), dtype=torch.long, device=device) if capacity < 2**63 else None
    return _TopologyLookup(signature, sources, rows, values, bounds, keys)


def _lookup_rows(lookup: _TopologyLookup, columns: tuple[Tensor, ...]) -> Tensor:
    if lookup.rows.shape[0] == 0:
        return torch.zeros_like(columns[0])
    if lookup.keys is not None:
        encoded = torch.zeros_like(columns[0])
        within = torch.ones_like(columns[0], dtype=torch.bool)
        for column, (lower, upper) in zip(columns, lookup.bounds):
            within &= (column >= lower) & (column <= upper)
 # Clamp before subtracting/multiplying to avoid overflow for distant
 # images; out-of-range rows are explicitly returned as noncovalent.
            offset = column.clamp(lower, upper) - lower
            encoded = encoded * (upper - lower + 1) + offset
        index = torch.searchsorted(lookup.keys, encoded)
        safe = index.clamp_max(lookup.keys.numel() - 1)
        matches = within & (index < lookup.keys.numel()) & (lookup.keys[safe] == encoded)
    else:
        query = torch.stack(columns, dim=-1)
        low = torch.zeros_like(columns[0])
        high = torch.full_like(low, lookup.rows.shape[0])
        for _ in range(lookup.rows.shape[0].bit_length()):
            middle = (low + high) // 2
            row = lookup.rows[middle.clamp_max(lookup.rows.shape[0] - 1)]
            smaller = torch.zeros_like(low, dtype=torch.bool)
            equal = torch.ones_like(smaller)
            for column in range(6):
                smaller |= equal & (row[:, column] < query[:, column])
                equal &= row[:, column] == query[:, column]
            active = low < high
            high = torch.where(active & ~smaller, middle, high)
            low = torch.where(active & smaller, middle + 1, low)
        index = low
        safe = index.clamp_max(lookup.rows.shape[0] - 1)
        matches = (index < lookup.rows.shape[0]) & (lookup.rows[safe] == query).all(dim=-1)
    return torch.where(matches, lookup.values[safe], 0)


@torch.no_grad()
def periodic_edge_relations(batch: PeriodicBatch, rep: Tensor, edges: PeriodicEdges) -> Tensor:
    """Return [E] integer relations: 0 noncovalent, 1 direct, 2 two-bond path.

 edges.query indexes the supplied [B,O] representative layout. edges.shift
 is the raw image shift in the original lattice basis, not the additional
 shift after minimum-image wrapping or basis reduction. Geometric neighbors
 must already exclude the atom's zero-image self edge.

 Cached data contain only immutable topology, never results for a particular
 neighbor list. Replacing or mutating bond metadata/representatives rebuilds
 the lookup, and moving a PeriodicBatch clears its normal per-batch cache.
 """
    if rep.ndim != 2 or rep.shape[0] != batch.batch_size or rep.dtype != torch.long:
        raise ValueError("representatives must be a long [B,O] tensor")
    columns = (edges.graph, edges.query, edges.atom)
    count = edges.graph.numel()
    if any(column.shape != (count,) for column in columns) or edges.shift.shape != (count, 3):
        raise ValueError("periodic neighbor indices must be [E] and shifts [E,3]")
    if any(value.device != rep.device or value.dtype != torch.long for value in (*columns, edges.shift)):
        raise ValueError("periodic neighbor indices/shifts must be long on the representative device")
    lookup = _get_lookup(batch, rep)
    return _lookup_rows(lookup, (*columns, *edges.shift.unbind(-1)))


def _get_lookup(batch: PeriodicBatch, rep: Tensor) -> _TopologyLookup:
    if rep.ndim != 2 or rep.shape[0] != batch.batch_size or rep.dtype != torch.long:
        raise ValueError("representatives must be a long [B,O] tensor")
    if rep.device != batch.edge_src.device:
        raise ValueError("representatives and periodic chemistry must share a device")
    topology = _bond_topology(batch)
    sources = (*topology.sources, rep, batch.n_orbits)
    signature = tuple(_tensor_signature(value) for value in sources)
    lookup = batch.cache.get("periodic_topology_lookup_v1")
    if lookup is None or lookup.signature != signature:
        lookup = _build_lookup(batch, rep, signature, sources)
        batch.cache["periodic_topology_lookup_v1"] = lookup
    return lookup


@torch.no_grad()
def periodic_short_paths(batch: PeriodicBatch, rep: Tensor) -> PeriodicShortPaths:
    """Return finite one/two-hop images, with direct precedence and no self zero.

 This representation permits subtracting covalent contributions from an
 all-image summed field without classifying every geometric neighbor.
 """
    lookup = _get_lookup(batch, rep)
    if lookup.paths is None:
        rows = lookup.rows
        zero_self = (
            (rows[:, 2] == rep[rows[:, 0], rows[:, 1]])
            & (rows[:, 3:] == 0).all(dim=-1)
        )
        selected = ~zero_self
        kept = rows[selected]
        lookup.paths = PeriodicShortPaths(
            kept[:, 0], kept[:, 1], kept[:, 2], kept[:, 3:], lookup.values[selected],
        )
    return lookup.paths
