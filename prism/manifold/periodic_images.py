"""Complete, bounded periodic-image descriptors for unwrapped coordinates.

Integer images are internal search metadata, never a model condition or a
coordinate-state rewrite. Selection is discrete/detached; returned geometry is
recomputed from live tensors so position and lattice gradients are retained.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from prism.manifold.orbit import fp32


@dataclass(frozen=True)
class PeriodicImages:
    pair_index: Tensor  # [K], index into caller's directed pair queries
    image: Tensor  # [K,3] int64, INTERNAL: dst + image - src
    delta_cart: Tensor  # [K,3], differentiable Cartesian displacement
    distance: Tensor  # [K], differentiable Cartesian distance


def directed_pair_queries(valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """All directed valid-atom pairs, including self queries for self images."""
    if valid.ndim != 2:
        raise ValueError("valid must have shape [B,N]")
    graphs, sources, destinations = [], [], []
    for graph in range(valid.shape[0]):
        atoms = torch.nonzero(valid[graph], as_tuple=False).flatten()
        count = atoms.numel()
        if not count:
            continue
        sources.append(atoms.repeat_interleave(count))
        destinations.append(atoms.repeat(count))
        graphs.append(torch.full((count * count,), graph, device=valid.device, dtype=torch.long))
    empty = torch.empty(0, device=valid.device, dtype=torch.long)
    if not graphs:
        return empty, empty.clone(), empty.clone()
    return torch.cat(graphs), torch.cat(sources), torch.cat(destinations)


@fp32
def enumerate_pair_images(
    frac: Tensor,
    lattice: Tensor,
    pair_batch: Tensor,
    pair_src: Tensor,
    pair_dst: Tensor,
    cutoff: float,
    *,
    max_image_candidates: int = 65536,
    pair_chunk_size: int = 2048,
    image_chunk_size: int = 256,
    exclude_zero_self: bool = True,
    implementation: str = "auto",
) -> PeriodicImages:
    """Return every queried image at distance <= cutoff, with no truncation.

 For x = f @ L, |f_i| <= cutoff * ||column_i(L^-1)||. Cancel the
 query's nearest integer only while constructing search descriptors; its
 residual is in [-.5,.5], so a complete shared integer box has radii
 floor(cutoff * reciprocal_column_norm + .5). Candidates are evaluated in
 bounded pair/image tiles and filtered by their actual Cartesian distance.

 max_image_candidates limits the search-box size per query/graph, not the
 total number of physical edges returned. An oversized box raises; it is
 never clipped. All nonzero self images and parallel images are retained.
 batched_v1 packs candidate work across graphs and queries; auto selects it
 on CUDA while retaining the reference execution path on CPU.
 """
    if frac.ndim != 3 or frac.shape[-1] != 3:
        raise ValueError("frac must have shape [B,N,3]")
    if lattice.shape != (frac.shape[0], 3, 3):
        raise ValueError("lattice must have shape [B,3,3]")
    if pair_batch.ndim != 1 or pair_src.shape != pair_batch.shape or pair_dst.shape != pair_batch.shape:
        raise ValueError("pair query indices must have equal one-dimensional shapes")
    if any(value.dtype != torch.long for value in (pair_batch, pair_src, pair_dst)):
        raise ValueError("pair query indices must be int64")
    if any(value.device != frac.device for value in (lattice, pair_batch, pair_src, pair_dst)):
        raise ValueError("periodic geometry and query indices must share a device")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be finite and positive")
    if min(max_image_candidates, pair_chunk_size, image_chunk_size) <= 0:
        raise ValueError("image budget and chunk sizes must be positive")
    if implementation == "auto":
        implementation = "batched_v1" if frac.device.type == "cuda" else "reference"
    if implementation == "batched_v1":
        return _enumerate_batched(
            frac, lattice, pair_batch, pair_src, pair_dst, cutoff,
            max_image_candidates=max_image_candidates, pair_chunk_size=pair_chunk_size,
            image_chunk_size=image_chunk_size, exclude_zero_self=exclude_zero_self,
        )
    if implementation != "reference":
        raise ValueError(f"unsupported periodic image implementation: {implementation}")
    live_frac, live_lattice = frac.float(), lattice.float()
    pair_ids, images = [], []
    if pair_batch.numel():
        with torch.no_grad():
            if not bool(torch.isfinite(live_frac).all()) or not bool(torch.isfinite(live_lattice).all()):
                raise ValueError("periodic geometry requires finite coordinates and lattices")
            if bool(((pair_batch < 0) | (pair_batch >= frac.shape[0])).any()):
                raise ValueError("pair batch index is out of range")
            if bool(((pair_src < 0) | (pair_src >= frac.shape[1]) | (pair_dst < 0) | (pair_dst >= frac.shape[1])).any()):
                raise ValueError("pair atom index is out of range")
            for graph in torch.unique(pair_batch).tolist():
                query_ids = torch.nonzero(pair_batch == graph, as_tuple=False).flatten()
                matrix = live_lattice[graph].detach()
                try:
                    inverse = torch.linalg.inv(matrix.double())
                except RuntimeError as exc:
                    raise ValueError("periodic image enumeration requires an invertible lattice") from exc
                extent = float(cutoff) * inverse.norm(dim=0)
 # Small outward bound guard; final cutoff below is exact in FP32.
                radii_tensor = torch.floor(extent + .5 + 1e-10 * (1 + extent))
                if not bool(torch.isfinite(radii_tensor).all()) or bool((radii_tensor > max_image_candidates).any()):
                    raise ValueError("periodic image search exceeds max_image_candidates")
                radii = tuple(int(value) for value in radii_tensor.tolist())
                candidates = math.prod(2 * radius + 1 for radius in radii)
                if candidates > max_image_candidates:
                    raise ValueError(
                        f"periodic image search needs {candidates} candidates per pair "
                        f"for radii={radii}, exceeding max_image_candidates={max_image_candidates}"
                    )
                axes = [torch.arange(-radius, radius + 1, device=frac.device, dtype=torch.long) for radius in radii]
                offsets = torch.cartesian_prod(*axes).reshape(-1, 3)
                for first in range(0, query_ids.numel(), pair_chunk_size):
                    ids = query_ids[first:first + pair_chunk_size]
                    src, dst = pair_src[ids], pair_dst[ids]
                    raw = live_frac[graph, dst].detach() - live_frac[graph, src].detach()
                    if bool((raw.abs() >= 2**60).any()):
                        raise ValueError("unwrapped fractional displacement exceeds supported integer-image range")
                    center = -torch.round(raw).to(torch.long)
                    residual = raw + center.to(raw.dtype)
                    for start in range(0, candidates, image_chunk_size):
                        shifts = offsets[start:start + image_chunk_size]
                        descriptor = residual[:, None] + shifts.to(raw.dtype)[None]
                        distances = (descriptor @ matrix).norm(dim=-1)
                        selected = distances <= float(cutoff) + 1e-6 * max(1., float(cutoff))
                        absolute = center[:, None] + shifts[None]
                        if exclude_zero_self:
                            selected &= ~((src == dst)[:, None] & (absolute == 0).all(-1))
                        rows, columns = torch.nonzero(selected, as_tuple=True)
                        pair_ids.append(ids[rows])
                        images.append(absolute[rows, columns])
    if pair_ids:
        pair_index, image = torch.cat(pair_ids), torch.cat(images)
    else:
        pair_index = torch.empty(0, device=frac.device, dtype=torch.long)
        image = torch.empty((0, 3), device=frac.device, dtype=torch.long)
    return materialize_pair_images(frac, lattice, pair_batch, pair_src, pair_dst, pair_index, image, cutoff)


@fp32
def materialize_pair_images(frac, lattice, pair_batch, pair_src, pair_dst, pair_index, image, cutoff):
    """Rebuild live FP32 geometry from complete same-state cached topology.

 Reuse requires unchanged coordinates, lattice, queries, cutoff and zero-self
 policy. Cached integer topology never replaces the live geometry graph.
 """
    live_frac, live_lattice = frac.float(), lattice.float()
    graph, src, dst = pair_batch[pair_index], pair_src[pair_index], pair_dst[pair_index]
    raw = live_frac[graph, dst] - live_frac[graph, src]
    origin = -raw.detach().round().long()
    delta = raw + origin.to(raw.dtype) + (image - origin).to(raw.dtype)
    cart = (delta[:, None] @ live_lattice[graph]).squeeze(1)
    distance = cart.norm(dim=-1)
    within = distance.detach() <= float(cutoff)
    return PeriodicImages(pair_index[within], image[within], cart[within], distance[within])


def _enumerate_batched(frac, lattice, pair_batch, pair_src, pair_dst, cutoff, *,
                       max_image_candidates, pair_chunk_size, image_chunk_size, exclude_zero_self):
    """Pack complete candidate work across graphs/queries into bounded GPU tiles."""
    if not pair_batch.numel():
        empty = torch.empty(0, device=frac.device, dtype=torch.long)
        return materialize_pair_images(frac, lattice, pair_batch, pair_src, pair_dst, empty,
                                       torch.empty((0, 3), device=frac.device, dtype=torch.long), cutoff)
    if not frac.shape[0] or not frac.shape[1]:
        raise ValueError("pair atom index is out of range")
    live_frac, live_lattice = frac.float(), lattice.float()
    pair_ids, selected_images = [], []
    with torch.no_grad():
 # Safe temporary lookup indices let all guards share one host read.
 # An invalid request is rejected before candidate enumeration.
        graph = pair_batch.clamp(0, frac.shape[0] - 1)
        src, dst = pair_src.clamp(0, frac.shape[1] - 1), pair_dst.clamp(0, frac.shape[1] - 1)
        active = torch.bincount(graph, minlength=frac.shape[0]) > 0
        eye = torch.eye(3, dtype=live_lattice.dtype, device=frac.device)
        inverse, info = torch.linalg.inv_ex(
            torch.where(active[:, None, None], live_lattice, eye).double(), check_errors=False)
        extent = float(cutoff) * inverse.norm(dim=-2)
        radii_float = torch.floor(extent + .5 + 1e-10 * (1 + extent))
        invalid_radii = (~torch.isfinite(radii_float) | (radii_float > max_image_candidates)).any(-1)
        radii = torch.nan_to_num(
            radii_float, nan=float(max_image_candidates + 1),
            posinf=float(max_image_candidates + 1), neginf=float(max_image_candidates + 1),
        ).clamp(0, max_image_candidates + 1).long()
        dimensions = 2 * radii + 1
        candidates = dimensions.prod(-1)
 # Temporary bounded counts avoid overflow on invalid requests; the
 # guard rejects such a request, never returning truncated neighbors.
        counts = candidates.clamp_max(max_image_candidates)[graph]
        ends = counts.cumsum(0)
        starts = ends - counts
        raw = live_frac[graph, dst] - live_frac[graph, src]
        status = torch.stack((
            (~torch.isfinite(live_frac).all() | ~torch.isfinite(live_lattice).all()).long(),
            ((pair_batch < 0) | (pair_batch >= frac.shape[0])).any().long(),
            ((pair_src < 0) | (pair_src >= frac.shape[1]) | (pair_dst < 0) | (pair_dst >= frac.shape[1])).any().long(),
            ((info != 0) & active).any().long(),
            ((invalid_radii | (candidates > max_image_candidates)) & active).any().long(),
            (raw.abs() >= 2**60).any().long(), ends[-1],
        )).cpu().tolist()
        messages = (
            "periodic geometry requires finite coordinates and lattices",
            "pair batch index is out of range",
            "pair atom index is out of range",
            "periodic image enumeration requires an invertible lattice",
            f"periodic image search exceeds max_image_candidates={max_image_candidates}",
            "unwrapped fractional displacement exceeds supported integer-image range",
        )
        for failed, message in zip(status[:6], messages):
            if failed:
                raise ValueError(message)
        total = status[6]
        center = -raw.round().long()
        residual = raw + center.to(raw.dtype)
        points_per_tile = pair_chunk_size * image_chunk_size
        for first in range(0, total, points_per_tile):
            point = torch.arange(first, min(first + points_per_tile, total), device=frac.device)
            pair = torch.searchsorted(ends, point, right=True)
            local = point - starts[pair]
            g = graph[pair]
            dims, radius = dimensions[g], radii[g]
            offsets = torch.stack((
                torch.div(local, dims[:, 1] * dims[:, 2], rounding_mode="floor"),
                torch.div(local, dims[:, 2], rounding_mode="floor") % dims[:, 1],
                local % dims[:, 2],
            ), -1) - radius
            delta = residual[pair] + offsets.to(residual.dtype)
            cart = (delta[:, None] @ live_lattice[g]).squeeze(1)
            selected = cart.norm(dim=-1) <= float(cutoff) + 1e-6 * max(1., float(cutoff))
            image = center[pair] + offsets
            if exclude_zero_self:
                selected &= ~((src[pair] == dst[pair]) & (image == 0).all(-1))
            rows = torch.nonzero(selected, as_tuple=False).flatten()
            pair_ids.append(pair[rows])
            selected_images.append(image[rows])
    return materialize_pair_images(frac, lattice, pair_batch, pair_src, pair_dst,
                                   torch.cat(pair_ids), torch.cat(selected_images), cutoff)

__all__ = ["PeriodicImages", "directed_pair_queries", "enumerate_pair_images", "materialize_pair_images"]
