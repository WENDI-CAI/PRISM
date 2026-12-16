"""Fused complete contact-image minimum and tie-averaged geometric adjoint."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["CUTOFF"])
def _nearest(LATTICE, RADII, CENTER, RESIDUAL, GRAPH, LEFT, RIGHT,
             EXCLUDED, VALID, OUT, ADJOINT, AMBIGUOUS, CUTOFF,
             EXCLUSIONS: tl.constexpr, BLOCK: tl.constexpr, NEED_GRAD: tl.constexpr):
    pair = tl.program_id(0)
    graph = tl.load(GRAPH + pair)
    r0 = tl.load(RADII + graph * 3).to(tl.int32)
    r1 = tl.load(RADII + graph * 3 + 1).to(tl.int32)
    r2 = tl.load(RADII + graph * 3 + 2).to(tl.int32)
    d0, d1, d2 = 2 * r0 + 1, 2 * r1 + 1, 2 * r2 + 1
    k = tl.arange(0, BLOCK)
    o0, o1, o2 = k // (d1 * d2) - r0, (k // d2) % d1 - r1, k % d2 - r2
    i0 = tl.load(CENTER + pair * 3) + o0
    i1 = tl.load(CENTER + pair * 3 + 1) + o1
    i2 = tl.load(CENTER + pair * 3 + 2) + o2
    x = tl.load(RESIDUAL + pair * 3) + o0.to(tl.float32)
    y = tl.load(RESIDUAL + pair * 3 + 1) + o1.to(tl.float32)
    z = tl.load(RESIDUAL + pair * 3 + 2) + o2.to(tl.float32)
    l00, l01, l02 = tl.load(LATTICE + graph * 9), tl.load(LATTICE + graph * 9 + 1), tl.load(LATTICE + graph * 9 + 2)
    l10, l11, l12 = tl.load(LATTICE + graph * 9 + 3), tl.load(LATTICE + graph * 9 + 4), tl.load(LATTICE + graph * 9 + 5)
    l20, l21, l22 = tl.load(LATTICE + graph * 9 + 6), tl.load(LATTICE + graph * 9 + 7), tl.load(LATTICE + graph * 9 + 8)
    cx = (x * l00 + y * l10) + z * l20
    cy = (x * l01 + y * l11) + z * l21
    cz = (x * l02 + y * l12) + z * l22
    distance = tl.sqrt((cx * cx + cy * cy) + cz * cz)
    permitted = k < d0 * d1 * d2
    self_pair = tl.load(LEFT + pair) == tl.load(RIGHT + pair)
    permitted &= ~(self_pair & (i0 == 0) & (i1 == 0) & (i2 == 0))
    for index in range(EXCLUSIONS):
        excluded = pair * EXCLUSIONS + index
        matches = ((i0 == tl.load(EXCLUDED + excluded * 3)) &
                   (i1 == tl.load(EXCLUDED + excluded * 3 + 1)) &
                   (i2 == tl.load(EXCLUDED + excluded * 3 + 2)))
        permitted &= ~(tl.load(VALID + excluded) & matches)
    allowed = permitted & (distance <= CUTOFF)
    minimum = tl.min(tl.where(allowed, distance, float("inf")), 0)

 # The reference uses torch GEMV + norm; tiny FP32 rounding differences can
 # create/destroy exact ties or cross its strict cutoff. Bound the distance
 # error by the magnitude BEFORE cancellation, not by the final distance.
 # 64*eps conservatively covers the two 3-term dot products/norm evaluation
 # orders and rounding in this positive-magnitude bound. Non-finite bounds
 # fail closed to the complete reference search.
    sx = (tl.abs(x * l00) + tl.abs(y * l10)) + tl.abs(z * l20)
    sy = (tl.abs(x * l01) + tl.abs(y * l11)) + tl.abs(z * l21)
    sz = (tl.abs(x * l02) + tl.abs(y * l12)) + tl.abs(z * l22)
    magnitude = tl.sqrt((sx * sx + sy * sy) + sz * sz)
    error = 0.00000762939453125 * magnitude
    finite = (distance < float("inf")) & (error < float("inf"))
 # Relative-error bounds do not cover underflow in squared norms. Keep
 # exact zero vectors fast, but use the reference for tiny nonzero scales.
    magnitude_component = tl.maximum(tl.maximum(sx, sy), sz)
    finite &= ~((magnitude_component > 0.) & (magnitude < 1e-18))
    lower, upper = distance - error, distance + error
    best_upper = tl.min(tl.where(permitted & finite, upper, float("inf")), 0)
    contenders = permitted & finite & (lower <= best_upper)
    tied_or_uncertain = (minimum < float("inf")) & (tl.sum(contenders.to(tl.int32), 0) > 1)
    cutoff_uncertain = tl.sum((permitted & finite & (lower <= CUTOFF) & (upper >= CUTOFF)).to(tl.int32), 0) > 0
    invalid_bound = tl.sum((permitted & ~finite).to(tl.int32), 0) > 0
    tl.store(AMBIGUOUS + pair, tied_or_uncertain | cutoff_uncertain | invalid_bound)
    tl.store(OUT + pair, minimum)
    if NEED_GRAD:
 # Scatter-reduce amin divides adjoints among all exactly tied minima.
        winner = allowed & (distance == minimum)
        count = tl.maximum(tl.sum(winner.to(tl.float32), 0), 1.)
        weight = tl.where(winner & (distance > 0), 1. / tl.maximum(distance, 1e-30) / count, 0.)
 # Discarded/padded Cartesian products can overflow for finite, very
 # large lattices. Mask after multiplication so inf*0 cannot pollute
 # the sum, matching the reference's pre-autograd candidate filtering.
        differentiable = winner & (distance > 0)
        ax = tl.where(differentiable, cx * weight, 0.)
        ay = tl.where(differentiable, cy * weight, 0.)
        az = tl.where(differentiable, cz * weight, 0.)
        gx, gy, gz = tl.sum(ax, 0), tl.sum(ay, 0), tl.sum(az, 0)
        tl.store(ADJOINT + pair * 12, (gx * l00 + gy * l01) + gz * l02)
        tl.store(ADJOINT + pair * 12 + 1, (gx * l10 + gy * l11) + gz * l12)
        tl.store(ADJOINT + pair * 12 + 2, (gx * l20 + gy * l21) + gz * l22)
        tl.store(ADJOINT + pair * 12 + 3, tl.sum(x * ax, 0))
        tl.store(ADJOINT + pair * 12 + 4, tl.sum(x * ay, 0))
        tl.store(ADJOINT + pair * 12 + 5, tl.sum(x * az, 0))
        tl.store(ADJOINT + pair * 12 + 6, tl.sum(y * ax, 0))
        tl.store(ADJOINT + pair * 12 + 7, tl.sum(y * ay, 0))
        tl.store(ADJOINT + pair * 12 + 8, tl.sum(y * az, 0))
        tl.store(ADJOINT + pair * 12 + 9, tl.sum(z * ax, 0))
        tl.store(ADJOINT + pair * 12 + 10, tl.sum(z * ay, 0))
        tl.store(ADJOINT + pair * 12 + 11, tl.sum(z * az, 0))


def nearest(lattice, radii, center, residual, graph, left, right, excluded, valid,
            cutoff, maximum, *, need_grad):
    output = torch.empty(graph.numel(), device=lattice.device, dtype=torch.float32)
    adjoint = torch.empty((graph.numel(), 12 if need_grad else 0), device=lattice.device, dtype=torch.float32)
    ambiguous = torch.empty(graph.numel(), device=lattice.device, dtype=torch.bool)
    block = max(32, triton.next_power_of_2(maximum))
    _nearest[(graph.numel(),)](
        lattice, radii, center, residual, graph, left, right, excluded, valid, output, adjoint, ambiguous,
        CUTOFF=cutoff, EXCLUSIONS=excluded.shape[1], BLOCK=block, NEED_GRAD=need_grad,
        num_warps=4 if block <= 1024 else 8, enable_fp_fusion=False,
    )
    return output, adjoint, ambiguous
