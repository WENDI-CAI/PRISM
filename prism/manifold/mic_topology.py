"""Image-specific one/two-bond relations for selected minimum-image pairs.

Dynamic geometry stays on the input device. A cached topology-only all-atom
layout adapts the existing exact periodic-edge lookup; only static bond metadata
and representatives cross to CPU once per batch. No dense geometric pair list
is converted to Python.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
from torch import Tensor

from prism.manifold.data import PeriodicBatch
from prism.manifold.periodic_topology import PeriodicShortPaths, periodic_short_paths


@dataclass
class _AllAtomTopology:
    """Minimal topology view: every valid atom is a representative."""
    atom_valid: Tensor
    n_orbits: Tensor
    edge_batch: Tensor
    edge_src: Tensor
    edge_dst: Tensor
    edge_shift: Tensor
    edge_bond_type: Tensor | None
    edge_bond_type_known: Tensor | None
    cache: dict = field(default_factory=dict)

    @property
    def batch_size(self):
        return self.atom_valid.shape[0]

    @property
    def max_atoms(self):
        return self.atom_valid.shape[1]


@dataclass
class _Context:
    signature: tuple
    topology: _AllAtomTopology
    representatives: Tensor
    paths: PeriodicShortPaths
    pair_index: Tensor


def _signature(tensor):
    if tensor is None:
        return None
    return (tensor.data_ptr(), tensor._version, tuple(tensor.shape),
            tuple(tensor.stride()), tensor.dtype, tensor.device)


def _context(batch: PeriodicBatch) -> _Context:
    types = getattr(batch, "edge_bond_type", None)
    known = getattr(batch, "edge_bond_type_known", None)
    sources = (batch.atom_valid, batch.edge_batch, batch.edge_src, batch.edge_dst,
               batch.edge_shift, types, known)
    signature = tuple(_signature(value) for value in sources)
    cached = batch.cache.get("mic_all_atom_topology_v1")
    if cached is not None and cached.signature == signature:
        return cached
 # Pack valid atoms first, also supporting masks with internal padding.
    representatives = torch.argsort((~batch.atom_valid).long(), dim=1, stable=True)
    topology = _AllAtomTopology(
        batch.atom_valid, batch.atom_valid.sum(-1), batch.edge_batch,
        batch.edge_src, batch.edge_dst, batch.edge_shift, types, known,
    )
 # One/two-hop images are sparse, static and unique by (g,src,dst,shift).
 # A direct bond already takes precedence over a two-bond path.
    paths = periodic_short_paths(topology, representatives)
    source = representatives[paths.graph, paths.query]
    pair_index = (paths.graph * batch.max_atoms + source) * batch.max_atoms + paths.atom
    cached = _Context(signature, topology, representatives, paths, pair_index)
    batch.cache["mic_all_atom_topology_v1"] = cached
    return cached


@torch.no_grad()
def minimum_image_relations(
    batch: PeriodicBatch,
    shifts: Tensor,
    *,
    distances: Tensor | None = None,
    cutoff: float | None = None,
    pair_chunk: int = 262144,
) -> Tensor:
    """Return uint8 [B,N,N]: 0 nonbonded/inactive, 1 direct, 2 two-bond path.

 shifts use the original unwrapped convention f_j + shift[i,j] - f_i.
 Padding and the atom's zero-image self pair return 0. When cutoff is given,
 only pairs with distance < cutoff are queried; 0 outside that region means
 inactive, not a statement that the corresponding chemical relation is absent.
 Direct bonds win over two-bond paths. Distinct images of the same atom pair
 remain distinct, and reverse physical bond orientations are recognized.

 Only the P static one/two-bond paths are checked, in bounded device chunks.
 A selected MIC pair can match at most one unique path image, so matching
 relations scatter without duplicate destinations. Dense N*N pairs never
 enter a topology search. Cached paths refresh after bond/mask edits.
 """
    bsz, atoms = batch.atom_valid.shape
    if shifts.shape != (bsz, atoms, atoms, 3) or shifts.dtype != torch.long:
        raise ValueError("shifts must be an int64 [B,N,N,3] tensor")
    if shifts.device != batch.atom_valid.device:
        raise ValueError("shifts and batch must share a device")
    if not isinstance(pair_chunk, int) or pair_chunk < 1:
        raise ValueError("pair_chunk must be a positive integer")
    if cutoff is not None:
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        if distances is None:
            raise ValueError("cutoff requires minimum-image distances")
    if distances is not None and (
        distances.shape != (bsz, atoms, atoms) or distances.device != shifts.device
        or not distances.is_floating_point()
    ):
        raise ValueError("distances must be a floating [B,N,N] tensor on the shift device")
    relations = torch.zeros((bsz, atoms, atoms), device=shifts.device, dtype=torch.uint8)
    if atoms == 0 or bsz == 0:
        return relations
    with torch.profiler.record_function("mic_topology/static_prepare"):
        context = _context(batch)
    with torch.profiler.record_function("mic_topology/selected_pairs"):
        flat_relations = relations.reshape(-1)
        flat_shifts = shifts.reshape(-1, 3)
        flat_distances = None if distances is None else distances.reshape(-1)
        paths = context.paths
        for start in range(0, context.pair_index.numel(), pair_chunk):
            stop = min(start + pair_chunk, context.pair_index.numel())
            index = context.pair_index[start:stop]
            matches = (flat_shifts[index] == paths.shift[start:stop]).all(-1)
            if cutoff is not None:
                matches &= flat_distances[index] < cutoff
            selected = matches.nonzero(as_tuple=True)[0]
            if selected.numel():
 # Static paths already exclude padding and zero-image self.
 # Different shifts at the same (g,src,dst) cannot both match
 # its single selected MIC shift; no scatter collision occurs.
                flat_relations[index[selected]] = paths.relation[start:stop][selected].to(torch.uint8)
    return relations
