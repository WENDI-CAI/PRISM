"""Minimum-image pair distances for unwrapped full-cell atom states.

The lattice is reduced with ASE's Minkowski algorithm, so all 27 adjacent
reduced-cell images suffice for arbitrary nonsingular triclinic cells. Only the
small [B,3,3] lattice reduction runs on the CPU; pair search stays on the input
device and has a bounded temporary workspace. This replaces a multi-image field
with its nearest-image distance, rather than approximating that field.

Coordinates passed by the caller are never wrapped or changed. Fractional
differences are recentered only inside this periodic-distance calculation.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from ase.geometry import minkowski_reduce
from torch import Tensor


def _reduced_basis(
    lattice: Tensor, *, return_operation: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Return the reduced row basis and its integer coordinate transformation."""
    matrices = lattice.detach().to(device="cpu", dtype=torch.float64).numpy()
    reduced = np.empty_like(matrices)
    inverse_operations = np.empty_like(matrices)
    operations = np.empty(matrices.shape, dtype=np.int64) if return_operation else None
    for index, matrix in enumerate(matrices):
        if not np.isfinite(matrix).all() or np.linalg.det(matrix) == 0:
            raise ValueError("minimum-image search requires finite nonsingular lattices")
        basis, operation = minkowski_reduce(matrix)
 # A Minkowski change of lattice basis is unimodular. Rounding removes
 # floating-point inversion noise, not any coordinate information.
        inverse = np.rint(np.linalg.inv(operation))
        if not np.array_equal(operation @ inverse, np.eye(3)):
            raise RuntimeError("invalid unimodular Minkowski transformation")
        reduced[index] = basis
        inverse_operations[index] = inverse
        if return_operation:
            if np.any(operation == -(2**63)):
                raise ValueError("Minkowski operation exceeds safe signed int64 range")
            operations[index] = operation
    result = (
        torch.as_tensor(reduced, device=lattice.device, dtype=torch.float32),
        torch.as_tensor(inverse_operations, device=lattice.device, dtype=torch.float64),
    )
    if return_operation:
        return (*result, torch.as_tensor(operations, device=lattice.device, dtype=torch.long))
    return result


@torch.no_grad()
def minimum_image_distances(
    frac: Tensor,
    lattice: Tensor,
    valid: Tensor,
    *,
    pair_chunk: int = 262144,
    invalid_distance: float = 1e4,
    return_shifts: bool = False,
    backend: str = "torch",
) -> Tensor | tuple[Tensor, Tensor]:
    """Return FP32 nearest periodic distances [B,N,N], with zero self distance.

 frac is [B,N,3] unwrapped fractional state, lattice is [B,3,3]
 in row-vector convention, and valid is a Boolean [B,N] padding mask.
 Invalid pairs receive invalid_distance. No gradients through geometry
 are retained, matching the existing model's geometry feature construction.

 pair_chunk bounds the number of pairs in a temporary tile; each tile
 checks 27 reduced-basis images without any lattice-dependent search cap.
 Tiny basis transfer/reduction and device pair search have separate profiler
 scopes. Floating-point distances are computed in FP32 even under autocast.

 With return_shifts=True also return int64 shifts [B,N,N,3] in the original
 lattice basis: norm((frac[j] + shift[i,j] - frac[i]) @ lattice) equals the
 returned distance. Padding and zero self pairs have shift zero. A tie uses
 the first reduced-basis candidate; reverse orientations can choose different
 tied images while retaining the same distance. This optional path reuses
 the existing search, adding argmin, integer basis conversion, and 24 bytes
 per pair. It rejects conservative int64 shift bounds that could overflow.
 ``backend="torch"`` preserves the reference implementation. ``"triton"``
 selects the fused NVIDIA CUDA pair search; ``"auto"`` uses it when available
 on CUDA and otherwise retains Torch. CPU execution remains Torch.
 """
    if backend not in {"torch", "triton", "auto"}:
        raise ValueError("minimum-image backend must be torch, triton, or auto")
    fused_search = None
    if backend != "torch":
        if frac.device.type == "cuda" and torch.version.hip is None:
            try:
                from prism.manifold.minimum_image_triton import pair_search as fused_search
            except ImportError as exc:
                if backend == "triton":
                    raise RuntimeError("Triton MIC backend is unavailable") from exc
        elif backend == "triton":
            raise ValueError("Triton MIC requires an NVIDIA CUDA device")
    if frac.ndim != 3 or frac.shape[-1] != 3:
        raise ValueError("frac must have shape [B,N,3]")
    batch, atoms, _ = frac.shape
    if lattice.shape != (batch, 3, 3) or valid.shape != (batch, atoms):
        raise ValueError("lattice or valid shape does not match frac")
    if valid.dtype != torch.bool:
        raise TypeError("valid must be a Boolean mask")
    if frac.device != lattice.device or frac.device != valid.device:
        raise ValueError("frac, lattice, and valid must share a device")
    if not isinstance(pair_chunk, int) or pair_chunk < 1:
        raise ValueError("pair_chunk must be a positive integer")
    if not math.isfinite(invalid_distance) or invalid_distance < 0:
        raise ValueError("invalid_distance must be finite and nonnegative")
    output = torch.empty((batch, atoms, atoms), device=frac.device, dtype=torch.float32)
    shifts_out = torch.empty((batch, atoms, atoms, 3), device=frac.device, dtype=torch.long) if return_shifts else None
    if batch == 0 or atoms == 0:
        return (output, shifts_out) if return_shifts else output
    with torch.autocast(device_type=frac.device.type, enabled=False):
        with torch.profiler.record_function("minimum_image/basis_reduction"):
            if return_shifts:
                reduced, inverse_operation, operation = _reduced_basis(lattice, return_operation=True)
            else:
                reduced, inverse_operation = _reduced_basis(lattice)
        with torch.profiler.record_function("minimum_image/pair_search"):
 # This linear change of basis preserves each atom's unwrap branch.
 # Padding is set locally to zero, without mutating the caller's state.
            coordinates = torch.where(valid[..., None], frac.float(), 0.0)
 # Tiny coordinate transforms use FP64 to preserve unwrap differences
 # when a skew cell has a large integer change of basis.
            reduced_frac = torch.bmm(coordinates.double(), inverse_operation)
            if return_shifts:
 # Validate one conservative per-lattice bound, never transfer
 # dense pair geometry to the CPU or synchronize each pair tile.
                extent = reduced_frac.amax(1) - reduced_frac.amin(1) + 2
                bound = (extent[..., None] * operation.abs().double()).sum(1)
                if bool((~torch.isfinite(bound) | (bound >= 2**63)).any()):
                    raise ValueError("minimum-image shift bound cannot fit int64")
            offsets = [(0, 0, 0)] + [
                offset for offset in itertools.product((-1, 0, 1), repeat=3)
                if offset != (0, 0, 0)
            ]
            offsets = frac.new_tensor(offsets, dtype=torch.float32)
            offsets_int = offsets.long() if return_shifts else None
 # Explicit three-coordinate products avoid TF32 rounding when the
 # surrounding model enables tensor-core matmul globally.
            image_cart = sum(
                offsets[None, :, axis, None] * reduced[:, None, axis, :]
                for axis in range(3)
            )
            if fused_search is not None:
                fused_search(
                    reduced_frac, reduced, image_cart, valid,
                    operation if return_shifts else None, output, shifts_out,
                    pair_chunk=pair_chunk, invalid_distance=invalid_distance,
                )
                return (output, shifts_out) if return_shifts else output
            key_chunk = min(atoms, max(1, math.isqrt(pair_chunk)))
            batch_chunk = max(1, pair_chunk // key_chunk)
            for b0 in range(0, batch, batch_chunk):
                b1 = min(batch, b0 + batch_chunk)
                size = b1 - b0
                query_chunk = max(1, pair_chunk // (size * key_chunk))
                for q0 in range(0, atoms, query_chunk):
                    q1 = min(atoms, q0 + query_chunk)
                    for k0 in range(0, atoms, key_chunk):
                        k1 = min(atoms, k0 + key_chunk)
                        delta = (
                            reduced_frac[b0:b1, None, k0:k1]
                            - reduced_frac[b0:b1, q0:q1, None]
                        )
 # Recenter pair differences only. In a reduced lattice
 # all nearest images are among the 27 checked below.
                        if return_shifts:
                            origin = delta.floor().long()
                            delta = (delta - origin.double()).float()
                        else:
                            delta = (delta - delta.floor()).float()
                        delta = delta.reshape(size, -1, 3)
                        cart = sum(
                            delta[..., axis, None] * reduced[b0:b1, None, axis, :]
                            for axis in range(3)
                        )
 # The direct CUDA distance kernel performs all 27
 # candidates without TF32 or squared-norm cancellation.
                        if return_shifts:
                            candidates = torch.cdist(
                                cart, -image_cart[b0:b1], p=2,
                                compute_mode="donot_use_mm_for_euclid_dist",
                            )
                            distances, closest = candidates.min(-1)
                            del candidates
                            chosen = offsets_int[closest]
                            reduced_shift = chosen - origin.reshape(size, -1, 3)
                            raw_shift = sum(
                                reduced_shift[..., axis, None] * operation[b0:b1, None, axis, :]
                                for axis in range(3)
                            ).reshape(size, q1 - q0, k1 - k0, 3)
                        else:
                            distances = torch.cdist(
                                cart, -image_cart[b0:b1], p=2,
                                compute_mode="donot_use_mm_for_euclid_dist",
                            ).amin(-1)
                        distances = distances.reshape(size, q1 - q0, k1 - k0)
                        pair_valid = (
                            valid[b0:b1, q0:q1, None]
                            & valid[b0:b1, None, k0:k1]
                        )
                        output[b0:b1, q0:q1, k0:k1] = distances.masked_fill(
                            ~pair_valid, invalid_distance
                        )
                        if return_shifts:
                            shifts_out[b0:b1, q0:q1, k0:k1] = raw_shift.masked_fill(
                                ~pair_valid[..., None], 0
                            )
    return (output, shifts_out) if return_shifts else output
