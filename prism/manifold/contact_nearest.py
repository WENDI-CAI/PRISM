"""Exact nearest allowed periodic image without materializing every contact edge.

Attention retains the full all-image enumerator. Contacts need only a minimum:
the CUDA path fuses complete bounded integer-box search and exclusion checks,
with explicit geometric adjoints. Potential FP32 winner/tie or cutoff changes
fall back per query to the complete reference search and its autograd. Large
boxes and CPU also use that reference. No candidate is truncated.
"""
from __future__ import annotations

import math

import torch
from torch.autograd.function import once_differentiable

from prism.manifold.orbit import fp32


def _reference(frac, lattice, graph, left, right, excluded, valid, cutoff, budget):
    from prism.manifold.periodic_images import enumerate_pair_images
    images = enumerate_pair_images(frac, lattice, graph, left, right,
                                   cutoff, max_image_candidates=budget)
    pair = images.pair_index
    allowed = torch.ones_like(pair, dtype=torch.bool)
    for index in range(excluded.shape[1]):
        allowed &= ~(valid[pair, index] & (images.image == excluded[pair, index]).all(-1))
    distances = images.distance.masked_fill(~allowed, torch.inf)
    return distances.new_full((graph.numel(),), torch.inf).scatter_reduce(
        0, pair, distances, reduce="amin", include_self=True)


def _prepare(frac, lattice, graph, left, right, cutoff, budget):
    """One bounded guard/shape read for the entire query batch."""
    live_frac, live_lattice = frac.float(), lattice.float()
    safe_graph = graph.clamp(0, frac.shape[0] - 1)
    safe_left, safe_right = left.clamp(0, frac.shape[1] - 1), right.clamp(0, frac.shape[1] - 1)
    active = torch.bincount(safe_graph, minlength=frac.shape[0]) > 0
    eye = torch.eye(3, device=frac.device, dtype=torch.float32)
    inverse, info = torch.linalg.inv_ex(
        torch.where(active[:, None, None], live_lattice, eye).double(), check_errors=False)
    extent = float(cutoff) * inverse.norm(dim=-2)
    radii_float = torch.floor(extent + .5 + 1e-10 * (1 + extent))
    invalid = (~torch.isfinite(radii_float) | (radii_float > budget)).any(-1)
    radii = torch.nan_to_num(radii_float, nan=float(budget + 1),
                            posinf=float(budget + 1), neginf=float(budget + 1)).clamp(0, budget + 1).long()
    candidates = (2 * radii + 1).prod(-1)
    raw = live_frac[safe_graph, safe_right] - live_frac[safe_graph, safe_left]
    status = torch.stack((
        (~torch.isfinite(live_frac).all() | ~torch.isfinite(live_lattice).all()).long(),
        ((graph < 0) | (graph >= frac.shape[0])).any().long(),
        ((left < 0) | (left >= frac.shape[1]) | (right < 0) | (right >= frac.shape[1])).any().long(),
        ((info != 0) & active).any().long(),
        ((invalid | (candidates > budget)) & active).any().long(),
        (raw.abs() >= 2**60).any().long(),
        candidates[safe_graph].max(),
    )).cpu().tolist()
    messages = ("periodic geometry requires finite coordinates and lattices",
                "pair batch index is out of range", "pair atom index is out of range",
                "periodic image enumeration requires an invertible lattice",
                f"periodic image search exceeds max_image_candidates={budget}",
                "unwrapped fractional displacement exceeds supported integer-image range")
    for failed, message in zip(status[:6], messages):
        if failed:
            raise ValueError(message)
    center = -raw.round().long()
    residual = raw + center.to(raw.dtype)
    return live_lattice.contiguous(), radii.contiguous(), center.contiguous(), residual.contiguous(), status[6]


class _Nearest(torch.autograd.Function):
    @staticmethod
    def forward(ctx, frac, lattice, graph, left, right, excluded, valid, cutoff, prepared):
        from prism.manifold.contact_nearest_triton import nearest
        matrix, radii, center, residual, maximum = prepared
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        distance, adjoint, ambiguous = nearest(matrix, radii, center, residual, graph, left, right,
                                   excluded, valid, cutoff, maximum, need_grad=need_grad)
        ctx.save_for_backward(graph, left, right, adjoint)
        ctx.frac_shape, ctx.lattice_shape = frac.shape, lattice.shape
        ctx.frac_dtype, ctx.lattice_dtype = frac.dtype, lattice.dtype
        ctx.mark_non_differentiable(ambiguous)
        return distance, ambiguous

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _grad_ambiguous):
        graph, left, right, adjoint = ctx.saved_tensors
        frac_grad = lattice_grad = None
        if ctx.needs_input_grad[0]:
            values = grad[:, None] * adjoint[:, :3]
            frac_grad = values.new_zeros((ctx.frac_shape[0] * ctx.frac_shape[1], 3))
            frac_grad.index_add_(0, graph * ctx.frac_shape[1] + right, values)
            frac_grad.index_add_(0, graph * ctx.frac_shape[1] + left, -values)
            frac_grad = frac_grad.reshape(ctx.frac_shape).to(ctx.frac_dtype)
        if ctx.needs_input_grad[1]:
            values = grad[:, None] * adjoint[:, 3:]
            lattice_grad = values.new_zeros((ctx.lattice_shape[0], 9)).index_add_(0, graph, values)
            lattice_grad = lattice_grad.reshape(ctx.lattice_shape).to(ctx.lattice_dtype)
        return frac_grad, lattice_grad, None, None, None, None, None, None, None


@fp32
def nearest_allowed_images(frac, lattice, graph, left, right, excluded, valid, *,
                           cutoff, budget=65536, implementation="auto"):
    """Return [P] minimum distance, inf if no allowed image is inside cutoff.

 Potential rounding-sensitive minima use the reference exact tie decision
 and gradient. The fast fused adjoint supports first derivatives used in
 training, not higher derivatives.
 implementation=reference remains an independent paired-test oracle.
 """
    if implementation not in {"auto", "reference", "fused"}:
        raise ValueError("nearest image implementation must be auto, reference or fused")
    if frac.ndim != 3 or frac.shape[-1] != 3 or lattice.shape != (frac.shape[0], 3, 3):
        raise ValueError("periodic geometry expects frac[B,N,3] and lattice[B,3,3]")
    if graph.ndim != 1 or left.shape != graph.shape or right.shape != graph.shape:
        raise ValueError("pair query indices must have equal one-dimensional shapes")
    if excluded.ndim != 3 or excluded.shape[0] != graph.numel() or excluded.shape[-1] != 3 or valid.shape != excluded.shape[:2]:
        raise ValueError("contact exclusions must have shapes [P,K,3] and [P,K]")
    if any(item.dtype != torch.long for item in (graph, left, right, excluded)) or valid.dtype != torch.bool:
        raise ValueError("contact query/images must be int64 and validity Boolean")
    if any(item.device != frac.device for item in (lattice, graph, left, right, excluded, valid)):
        raise ValueError("contact geometry and query indices must share a device")
    if not math.isfinite(cutoff) or cutoff <= 0 or budget <= 0:
        raise ValueError("contact cutoff and image budget must be positive")
    if implementation == "reference" or not frac.is_cuda or not graph.numel():
        return _reference(frac, lattice, graph, left, right, excluded, valid, cutoff, budget)
    if not frac.shape[0] or not frac.shape[1]:
        raise ValueError("pair atom index is out of range")
    with torch.no_grad():
        prepared = _prepare(frac, lattice, graph, left, right, cutoff, budget)
 # Very large complete boxes use the existing bounded tiled search. This is
 # an execution dispatch, never a cap on valid neighbors or physical range.
    if prepared[-1] > 4096:
        return _reference(frac, lattice, graph, left, right, excluded, valid, cutoff, budget)
    distance, ambiguous = _Nearest.apply(
        frac, lattice, graph.contiguous(), left.contiguous(), right.contiguous(),
        excluded.contiguous(), valid.contiguous(), float(cutoff), prepared)
    selected = torch.nonzero(ambiguous, as_tuple=True)[0]
    if selected.numel():
 # Keep the exact reference tie/cutoff decision and its complete
 # autograd graph. A near tie is never converted into an averaged tie.
        reference = _reference(frac, lattice, graph[selected], left[selected], right[selected],
                               excluded[selected], valid[selected], cutoff, budget)
        distance = distance.index_copy(0, selected, reference)
    return distance
