"""Chunked reference-contact search and sparse predicted contact geometry."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from prism.manifold.data import PeriodicBatch
from prism.manifold.graph import two_hop_pairs
from prism.manifold.model_fullcell import image_shifts
from prism.manifold.orbit import fp32


@dataclass(frozen=True)
class ReferenceContacts:
    graph: Tensor
    source: Tensor
    destination: Tensor
    distance: Tensor
    shift: Tensor


@torch.no_grad()
@fp32
def sparse_reference_contacts(
    batch: PeriodicBatch,
    lattice: Tensor,
    cutoff: float,
    block_size: int = 128,
    max_images: int = 125,
    *,
    active_graphs: Tensor | None = None,
) -> ReferenceContacts:
    """Find the original closest-image contacts without dense N*N distances.

 Preserve batch-wide image reach and the Manhattan truncation budget;
 optimized image search defines a lexicographic tie order at that boundary.
 Preserve the wrapped/raw convention, strict search cutoff, directed <=2-hop
 exclusion and upper-triangular pair selection. Only temporary atom tiles
 are dense. No predicted-only contact or dynamic clash pairs are added.
 An optional [B] boolean mask skips inactive crystals while retaining the
 full batch image candidates, chunk bound, padding width and graph IDs.
 """
    if block_size < 1:
        raise ValueError("contact block_size must be positive")
    frac = batch.ref_frac.float()
    lattice = lattice.float()
    b, n, _ = frac.shape
    original_batch_size = b
    device = frac.device
    atom_valid = batch.atom_valid
    graph_ids = torch.arange(b, device=device)
    if active_graphs is not None:
        if active_graphs.shape != (b,) or active_graphs.dtype != torch.bool or active_graphs.device != device:
            raise ValueError("active_graphs must be a boolean [B] tensor on the batch device")
        graph_ids = graph_ids[active_graphs]
        if not graph_ids.numel():
            empty = torch.empty(0, dtype=torch.long, device=device)
            return ReferenceContacts(empty, empty, empty, frac.new_empty(0), frac.new_empty((0, 3)))
 # Generate candidates and determine chunk ties before graph selection.
 # A small inactive cell can enlarge the image set used by active cells.
    shifts = image_shifts(lattice, cutoff, max_images, mode="optimized")
    image_chunk = max(1, min(27, int(1.5e8 // max(1, b * n * n * 3))))
    near_graph, near_source, near_destination = two_hop_pairs(batch)
    if active_graphs is not None:
        graph_lookup = torch.full((b,), -1, dtype=torch.long, device=device)
        graph_lookup[graph_ids] = torch.arange(graph_ids.numel(), device=device)
        mapped_graph = graph_lookup[near_graph]
        keep = mapped_graph >= 0
        near_graph, near_source, near_destination = mapped_graph[keep], near_source[keep], near_destination[keep]
        frac, lattice, atom_valid = frac[graph_ids], lattice[graph_ids], atom_valid[graph_ids]
        b = graph_ids.numel()
        if b == 1 and original_batch_size > 1:
 # A singleton einsum can switch from batched GEMM to TF32 GEMM.
 # One invalid row preserves the original batched arithmetic without
 # reintroducing inactive crystals or changing the selected pairs.
            frac = frac.expand(2, -1, -1)
            lattice = lattice.expand(2, -1, -1)
            atom_valid = torch.cat((atom_valid, torch.zeros_like(atom_valid)))
            graph_ids = graph_ids.expand(2)
            b = 2
    all_graph, all_source, all_destination, all_distance, all_shift = [], [], [], [], []
    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        ni = i1 - i0
 # A boolean strip, rather than dense graph-distance or N*N*3 arrays.
        excluded = torch.zeros(b, ni, n, dtype=torch.bool, device=device)
        inside = (near_source >= i0) & (near_source < i1)
        excluded[near_graph[inside], near_source[inside] - i0, near_destination[inside]] = True
        row_index = torch.arange(i0, i1, device=device)
        for j0 in range(i0, n, block_size):
            j1 = min(j0 + block_size, n)
            nj = j1 - j0
            col_index = torch.arange(j0, j1, device=device)
            raw_delta = frac[:, None, j0:j1, :] - frac[:, i0:i1, None, :]
            wrapped = raw_delta - raw_delta.round()
            pair_valid = atom_valid[:, i0:i1, None] & atom_valid[:, None, j0:j1]
            selected = pair_valid & ~excluded[:, :, j0:j1] & (row_index[:, None] <= col_index[None, :])
            minimum = torch.full((b, ni, nj), 1e4, device=device, dtype=frac.dtype)
            closest = torch.zeros((b, ni, nj, 3), device=device, dtype=frac.dtype)
            same_atom = (row_index[:, None] == col_index[None, :])[None, :, :, None]
            for shift_chunk in shifts.split(image_chunk):
                delta = wrapped.unsqueeze(-2) + shift_chunk
                distance = torch.einsum("bijsk,bkl->bijsl", delta, lattice).norm(dim=-1)
                self_image = same_atom & (shift_chunk.abs().sum(-1) == 0)
                usable = pair_valid.unsqueeze(-1) & ~self_image
                distance = torch.where(usable, distance, torch.full_like(distance, 1e4))
                best, arg = distance.min(dim=-1)
                better = best < minimum
                minimum = torch.where(better, best, minimum)
                picked = torch.gather(delta, 3, arg[..., None, None].expand(b, ni, nj, 1, 3)).squeeze(3)
                closest = torch.where(better.unsqueeze(-1), picked, closest)
            graph, source, destination = (selected & (minimum < cutoff)).nonzero(as_tuple=True)
            all_graph.append(graph_ids[graph])
            all_source.append(source + i0)
            all_destination.append(destination + j0)
            all_distance.append(minimum[graph, source, destination])
            raw_shift = torch.round(closest - raw_delta)
            all_shift.append(raw_shift[graph, source, destination])
    graph = torch.cat(all_graph)
    source = torch.cat(all_source)
    destination = torch.cat(all_destination)
    distance = torch.cat(all_distance)
    shift = torch.cat(all_shift)
 # Store selected pairs in dense-row order, independent of tile traversal.
    order = ((graph * n + source) * n + destination).argsort()
    return ReferenceContacts(graph[order], source[order], destination[order], distance[order], shift[order])
