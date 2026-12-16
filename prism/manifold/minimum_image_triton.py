"""Fused CUDA pair search for the existing reduced-cell MIC convention.

The caller owns the FP64 basis transform and int64 overflow checks. One program
handles a bounded vector of pairs in one cell. Candidate distances are reduced
in their established order, without allocating a [pairs,27] distance tensor.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pair_search(
    FRAC, BASIS, IMAGES, VALID, OPERATIONS, DISTANCE, SHIFT,
    N, VALID_B, VALID_N, INVALID: tl.constexpr,
    RETURN_SHIFTS: tl.constexpr, BLOCK: tl.constexpr,
):
    graph = tl.program_id(1).to(tl.int64)
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = pair < N * N
    source, destination = pair // N, pair % N
    is_valid = inside & tl.load(VALID + graph * VALID_B + source * VALID_N, inside, other=0)
    is_valid &= tl.load(VALID + graph * VALID_B + destination * VALID_N, inside, other=0)
    base = graph * N * 3
    dx = tl.load(FRAC + base + destination * 3, inside, other=0) - tl.load(FRAC + base + source * 3, inside, other=0)
    dy = tl.load(FRAC + base + destination * 3 + 1, inside, other=0) - tl.load(FRAC + base + source * 3 + 1, inside, other=0)
    dz = tl.load(FRAC + base + destination * 3 + 2, inside, other=0) - tl.load(FRAC + base + source * 3 + 2, inside, other=0)
    ox, oy, oz = libdevice.floor(dx), libdevice.floor(dy), libdevice.floor(dz)
    dx, dy, dz = (dx - ox).to(tl.float32), (dy - oy).to(tl.float32), (dz - oz).to(tl.float32)
    b = graph * 9
    cx = (dx * tl.load(BASIS + b) + dy * tl.load(BASIS + b + 3)) + dz * tl.load(BASIS + b + 6)
    cy = (dx * tl.load(BASIS + b + 1) + dy * tl.load(BASIS + b + 4)) + dz * tl.load(BASIS + b + 7)
    cz = (dx * tl.load(BASIS + b + 2) + dy * tl.load(BASIS + b + 5)) + dz * tl.load(BASIS + b + 8)
    best = tl.full((BLOCK,), float("inf"), tl.float32)
    chosen = tl.full((BLOCK,), 0, tl.int32)
    for candidate in tl.static_range(27):
        image = graph * 81 + candidate * 3
        x = cx + tl.load(IMAGES + image)
        y = cy + tl.load(IMAGES + image + 1)
        z = cz + tl.load(IMAGES + image + 2)
 # CUDA cdist's three-coordinate block reduction adds x and z before y.
 # Compare rounded distances, rather than squares, to retain sqrt ties.
        distance = libdevice.sqrt_rn((x * x + z * z) + y * y)
        better = (distance < best) | ((distance != distance) & (best == best))
        best = tl.where(better, distance, best)
        chosen = tl.where(better, candidate, chosen)
    out = graph * N * N + pair
    tl.store(DISTANCE + out, tl.where(is_valid, best, INVALID), inside)
    if RETURN_SHIFTS:
 # Candidate zero is first, followed by lexicographic {-1,0,1}^3
 # without its centre. Convert to that original 27-position enumeration.
        ordinal = tl.where(chosen == 0, 13, tl.where(chosen <= 13, chosen - 1, chosen))
        sx = (ordinal // 9 - 1).to(tl.int64) - ox.to(tl.int64)
        sy = ((ordinal // 3) % 3 - 1).to(tl.int64) - oy.to(tl.int64)
        sz = (ordinal % 3 - 1).to(tl.int64) - oz.to(tl.int64)
        for axis in tl.static_range(3):
            raw = (sx * tl.load(OPERATIONS + b + axis)
                   + sy * tl.load(OPERATIONS + b + 3 + axis)
                   + sz * tl.load(OPERATIONS + b + 6 + axis))
            tl.store(SHIFT + out * 3 + axis, tl.where(is_valid, raw, 0), inside)


def pair_search(reduced_frac, reduced_basis, image_cart, valid, operation,
                output, shifts_output, *, pair_chunk, invalid_distance):
    """Write contiguous outputs; the public no-grad wrapper validates inputs."""
    if reduced_frac.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("Triton MIC requires an NVIDIA CUDA device")
 # Respect even deliberately tiny test tile budgets. Normal calls use 256
 # pairs per program and require only register/local compiler workspace.
    block = 1 << min(8, pair_chunk.bit_length() - 1)
    n = reduced_frac.shape[1]
    _pair_search[(triton.cdiv(n * n, block), reduced_frac.shape[0])](
        reduced_frac, reduced_basis, image_cart, valid,
        operation if operation is not None else reduced_basis,
        output, shifts_output if shifts_output is not None else output,
        n, valid.stride(0), valid.stride(1),
        INVALID=invalid_distance, RETURN_SHIFTS=shifts_output is not None, BLOCK=block,
        num_warps=4 if block >= 128 else 1, enable_fp_fusion=False,
    )
