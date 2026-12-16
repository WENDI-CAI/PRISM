"""Sparse quotient-graph distances for Orbit features and contact exclusions.

Image shifts are deliberately ignored, matching the original graph-hop
embedding. Directed edges remain directed. CPU collation performs bounded BFS;
the model transfers only representative rows and sparse <=2-hop exclusions.
The full-cell model keeps its existing dense graph_hops interface.
"""

from __future__ import annotations

from collections import deque
import numpy as np
import torch
from torch import Tensor

from prism.manifold.data import MAX_HOPS, PeriodicBatch

HOP_CUTOFF = MAX_HOPS
UNREACHED = HOP_CUTOFF + 1


def quotient_csr(n_atoms: int, edge_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted, duplicate-free directed CSR, without image-shift expansion."""
    edges = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    if edges.size and (edges.min() < 0 or edges.max() >= n_atoms):
        raise ValueError("quotient graph has an out-of-range atom index")
    keys = np.unique(edges[0] * n_atoms + edges[1]) if edges.size else np.empty(0, dtype=np.int64)
    src, dst = keys // max(1, n_atoms), keys % max(1, n_atoms)
    counts = np.bincount(src, minlength=n_atoms)
    indptr = np.concatenate([np.zeros(1, dtype=np.int64), counts.cumsum(dtype=np.int64)])
    return indptr, dst.astype(np.int64, copy=False)


def _bounded_row(csr: tuple[np.ndarray, np.ndarray], source: int, width: int, cutoff: int) -> np.ndarray:
    indptr, indices = csr
    n_atoms = len(indptr) - 1
    if not 0 <= source < width:
        raise ValueError("representative atom is outside the padded graph")
    distance = np.full(width, UNREACHED, dtype=np.uint8)
 # The legacy dense matrix has a zero diagonal even on padded nodes.
    distance[source] = 0
    queue = deque([source]) if source < n_atoms else deque()
    while queue:
        node = queue.popleft()
        depth = int(distance[node])
        if depth >= cutoff:
            continue
        for neighbor in indices[indptr[node] : indptr[node + 1]]:
            neighbor = int(neighbor)
            if distance[neighbor] == UNREACHED:
                distance[neighbor] = depth + 1
                queue.append(neighbor)
    return distance


def _representative_rows(csrs, representatives: np.ndarray, width: int, cutoff: int) -> np.ndarray:
    rows = np.full((*representatives.shape, width), UNREACHED, dtype=np.uint8)
    for graph, csr in enumerate(csrs):
        unique_rows = {}
        for slot, source in enumerate(representatives[graph]):
            source = int(source)
            if source not in unique_rows:
                unique_rows[source] = _bounded_row(csr, source, width, cutoff)
            rows[graph, slot] = unique_rows[source]
    return rows


def _near_pairs(csrs) -> np.ndarray:
    """All graph/source/destination triples at distance <=2, including self.

 This is deliberately computed for every atom, not only representatives:
 non-representative contacts need the same covalent exclusion as before.
 """
    groups, sources, destinations = [], [], []
    for graph, (indptr, indices) in enumerate(csrs):
        for source in range(len(indptr) - 1):
            one_hop = indices[indptr[source] : indptr[source + 1]]
            reachable = {source, *map(int, one_hop)}
            for middle in one_hop:
                reachable.update(map(int, indices[indptr[middle] : indptr[middle + 1]]))
            ordered = sorted(reachable)
            groups.extend([graph] * len(ordered))
            sources.extend([source] * len(ordered))
            destinations.extend(ordered)
    return np.asarray([groups, sources, destinations], dtype=np.int64)


def collate_graph_metadata(samples: list[dict], representative_atoms: list[Tensor]) -> dict:
    """Build reusable CPU topology after symmetry augmentation selected reps."""
    width = max(1, max(len(sample["atom_z"]) for sample in samples))
    orbit_width = max(1, max(len(rep) for rep in representative_atoms))
    representatives = np.zeros((len(samples), orbit_width), dtype=np.int64)
    csrs = []
    for graph, (sample, rep) in enumerate(zip(samples, representative_atoms)):
        representatives[graph, : len(rep)] = rep.numpy()
        csrs.append(quotient_csr(len(sample["atom_z"]), sample["edge_index"]))
    csrs = tuple(csrs)
    return {
        "graph_csr": csrs,
        "graph_rep_atoms": torch.from_numpy(representatives),
        "graph_rep_hops": torch.from_numpy(_representative_rows(csrs, representatives, width, HOP_CUTOFF)),
        "graph_near_pairs": torch.from_numpy(_near_pairs(csrs)),
    }


def _batch_csr(batch: "PeriodicBatch"):
    if batch.graph_csr is not None:
        return batch.graph_csr
    cached = batch.cache.get("quotient_csr_cpu")
    if cached is not None:
        return cached
 # Compatibility for batches made by older callers: one bulk host transfer,
 # then CPU BFS. Normal optimized loaders already supply the CSR and rows.
    groups = batch.edge_batch.detach().cpu().numpy()
    sources = batch.edge_src.detach().cpu().numpy()
    destinations = batch.edge_dst.detach().cpu().numpy()
    csrs = tuple(
        quotient_csr(batch.max_atoms, np.stack([sources[groups == graph], destinations[groups == graph]]))
        for graph in range(batch.batch_size)
    )
    batch.cache["quotient_csr_cpu"] = csrs
    return csrs


@torch.no_grad()
def representative_hops(
    batch: "PeriodicBatch", rep: Tensor, orbit_valid: Tensor, cutoff: int = HOP_CUTOFF
) -> Tensor:
    """Return legacy-equivalent [B,O,N] long hop ids (0..8; 9 unreachable).

 Rows follow the supplied representatives, including rep=0 padding rows.
 A changed representative mapping falls back to bounded CPU BFS rather than
 silently reusing rows for the old mapping. Topology is immutable per batch.
 """
    if not 0 <= cutoff <= HOP_CUTOFF:
        raise ValueError("hop cutoff must lie in [0, 8]")
    if rep.ndim != 2 or rep.shape[0] != batch.batch_size or orbit_valid.shape != rep.shape:
        raise ValueError("representative and orbit-valid shapes must be [B,O]")
    key = ("representative_hops", cutoff, rep.data_ptr(), rep._version, tuple(rep.shape))
    cached = batch.cache.get(key)
    if cached is not None:
        return cached
    if (
        batch.graph_rep_hops is not None
        and batch.graph_rep_atoms is not None
        and batch.graph_rep_atoms.shape == rep.shape
        and torch.equal(batch.graph_rep_atoms, rep)
    ):
        rows = batch.graph_rep_hops.long()
        if cutoff < HOP_CUTOFF:
            rows = rows.masked_fill(rows > cutoff, UNREACHED)
    else:
        representatives = rep.detach().cpu().numpy()
        rows = torch.from_numpy(_representative_rows(_batch_csr(batch), representatives, batch.max_atoms, cutoff))
        rows = rows.to(device=rep.device, dtype=torch.long)
    batch.cache[key] = rows
    return rows


@torch.no_grad()
def two_hop_pairs(batch: "PeriodicBatch") -> Tensor:
    """Sparse [3,P] graph/source/destination exclusions for every atom."""
    if batch.graph_near_pairs is not None:
        return batch.graph_near_pairs
    cached = batch.cache.get("two_hop_pairs")
    if cached is None:
        cached = torch.from_numpy(_near_pairs(_batch_csr(batch))).to(batch.atom_valid.device)
        batch.cache["two_hop_pairs"] = cached
    return cached
