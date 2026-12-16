"""Complete-support streaming fallback for the model's candidate physics.

This module is intentionally separate from the observation simulator. The
frozen observation bank and its simulation implementation remain unchanged.
"""
from __future__ import annotations

import math

import numpy as np

from .scene import _numpy
from .scattering import _reflection_multiplicities


# Every accepted Miller integer must be exact in downstream float64 geometry.
# This is a machine-representation limit, not a scientific support truncation.
_MAX_EXACT_HKL = 1 << 53
_INT64_MAX = np.iinfo(np.int64).max


def _validate_symmetry_image_range(hmax, rotations):
    """Prove every int64 image multiply/add and Friedel negation is safe."""
    for operation in rotations:
        for column in range(3):
 # Python integers avoid overflowing the guard itself. This bound
 # includes intermediate products, even when large terms cancel.
            bound = sum(int(hmax[k]) * abs(int(operation[k, column])) for k in range(3))
            if bound > _INT64_MAX:
                raise ValueError("candidate symmetry images exceed the exact int64 numerical range")


def _translation_integrality_mod24(hkl, translations_mod24):
    """Exact rational-translation phase test with bounded integer products."""
    return ((np.remainder(hkl, 24) @ translations_mod24.T) % 24) == 0


def _iter_hkl_slabs(hmax, *, first=0, chunk_size=4096):
    """Yield mixed-radix hkl slabs, including offsets beyond int64.

 Ordinary boxes retain the original NumPy flat-index arithmetic exactly.
 For larger boxes, Python integer offsets fill bounded slabs one last-axis
 row at a time. The complete lexicographic traversal remains potentially
 expensive; this is bounded-memory execution, not a reduced support model.
 """
    hmax = tuple(int(h) for h in hmax)
    if len(hmax) != 3 or any(h < 0 or h > _MAX_EXACT_HKL for h in hmax):
        raise ValueError("candidate Miller indices exceed the exact float64 numerical range")
    if chunk_size < 1:
        raise ValueError("reflection chunk size must be positive")
    axes_size = tuple(2 * h + 1 for h in hmax)
    box_size = math.prod(axes_size)
    if not isinstance(first, int) or not 0 <= first <= box_size:
        raise ValueError("invalid candidate slab starting offset")
    stride0, stride1 = axes_size[1] * axes_size[2], axes_size[2]
    if box_size <= _INT64_MAX:
        for start in range(first, box_size, chunk_size):
            flat = np.arange(start, min(start + chunk_size, box_size), dtype=np.int64)
            yield np.stack((flat // stride0 - hmax[0],
                            (flat // stride1) % axes_size[1] - hmax[1],
                            flat % axes_size[2] - hmax[2]), axis=1)
        return
 # Box products and offsets are Python integers. Only bounded physical hkl
 # coordinates enter int64 arrays; no overflowing flat index is cast.
    for start in range(first, box_size, chunk_size):
        size = min(chunk_size, box_size - start)
        h = np.empty((size, 3), dtype=np.int64)
        written, position = 0, start
        while written < size:
            plane, remainder = divmod(position, stride0)
            row, column = divmod(remainder, stride1)
            take = min(size - written, stride1 - column)
            stop = written + take
            h[written:stop, 0] = plane - hmax[0]
            h[written:stop, 1] = row - hmax[1]
            lower = column - hmax[2]
            h[written:stop, 2] = np.arange(lower, lower + take, dtype=np.int64)
            written, position = stop, position + take
        yield h


def iter_candidate_reflections(
    lattice, rotations=None, translations24=None, q_max=4.8, *,
    q_min=0.0, max_candidates=2_000_000, max_reflections=200_000, chunk_size=4096,
):
    """Yield all candidate-owned support in bounded, lexicographic chunks.

 Each item is (hkl int64[R,3], multiplicity int64[R]) with R <= chunk_size.
 Membership, absences, multiplicity and row order match the original
 scattering.enumerate_candidate_reflections with sufficiently large
 materialization budgets. No whole candidate box or support list is built.

 max_candidates and max_reflections retain the caller's ordinary-path
 materialization thresholds for API clarity and validation; this streaming
 fallback deliberately traverses beyond both, without dropping reflections.
 Cell length and Miller-index execution thresholds do not truncate support.
 Indices outside exact float64 representation are explicit numerical errors.
 Torch geometry is detached only to enumerate discrete integer support;
 recompute continuous scattering from yielded hkl with Torch for gradients.
 """
    a = _numpy(lattice, np.float64)
    if a.shape != (3, 3) or not np.isfinite(a).all() or np.linalg.det(a) <= 0:
        raise ValueError("candidate lattice must be a finite positive-volume 3x3 matrix")
    if not (0 <= q_min < q_max) or not np.isfinite([q_min, q_max]).all():
        raise ValueError("invalid candidate Q support")
    if min(max_candidates, max_reflections, chunk_size) < 1:
        raise ValueError("reflection budgets must be positive")
    rot = np.eye(3, dtype=np.int64)[None] if rotations is None else _numpy(rotations)
    if rot.ndim != 3 or rot.shape[1:] != (3, 3) or len(rot) < 1 or len(rot) > 384:
        raise ValueError("invalid or oversized public symmetry operations")
    if not np.isfinite(rot).all() or not np.equal(rot, np.round(rot)).all():
        raise ValueError("rotations must be exact integers")
    rotation_values = [int(value) for value in rot.flat]
    if any(value < -_INT64_MAX - 1 or value > _INT64_MAX for value in rotation_values):
        raise ValueError("public symmetry rotations exceed the exact int64 numerical range")
    rot = np.asarray(rotation_values, dtype=np.int64).reshape(rot.shape)
    if not np.allclose(np.abs(np.linalg.det(rot)), 1., atol=1e-8, rtol=0):
        raise ValueError("symmetry rotations must be unimodular")
    raw_trans = np.zeros((len(rot), 3)) if translations24 is None else _numpy(translations24)
    trans = np.asarray(raw_trans, dtype=np.float64) / 24
    if trans.shape != (len(rot), 3) or not np.isfinite(trans).all():
        raise ValueError("translations24 must have shape [G,3]")
    metric = a @ a.T
 # Scale each Gram entry by its two vector lengths. An absolute tolerance
 # near a zero dot product spuriously rejects valid float32 chart decodes;
 # global max(G) would instead hide errors on short anisotropic axes.
    scale = np.sqrt(np.diag(metric)[:, None] * np.diag(metric)[None, :])
    residual = np.abs(np.einsum("gji,jk,gkl->gil", rot, metric, rot) - metric[None]) / scale[None]
    if not np.isfinite(residual).all() or float(residual.max()) > 1.e-6:
        raise ValueError("candidate lattice is incompatible with the supplied symmetry setting")
    with np.errstate(over="ignore", invalid="ignore"):
        raw_hmax = np.floor(q_max / (2 * np.pi) * np.linalg.norm(a, axis=1))
    if not np.isfinite(raw_hmax).all() or bool((raw_hmax > _MAX_EXACT_HKL).any()):
        raise ValueError("candidate Miller indices exceed the exact float64 numerical range")
 # Convert only validated finite values. astype(int64) can silently overflow.
    hmax = tuple(int(h) for h in raw_hmax)
    _validate_symmetry_image_range(hmax, rot)
    translation_mod24 = None
    if any(h > 2**24 for h in hmax):
 # At very large h, float64 h @ (translation/24) can round away the
 # fractional phase and hide a systematic absence. Public operations
 # are exact /24 rationals, so reduce both integer factors before the
 # multiplication. Keep the ordinary float64 path unchanged.
        if not np.equal(raw_trans, np.round(raw_trans)).all():
            raise ValueError("nonintegral public translations24 exceed safe large-index phase arithmetic")
        translation_mod24 = np.asarray(
            [int(value) % 24 for value in raw_trans.flat], dtype=np.int64,
        ).reshape(raw_trans.shape)
    box_size = math.prod(2 * h + 1 for h in hmax)
    reciprocal = np.linalg.inv(a).T
    p1 = len(rot) == 1 and np.array_equal(rot[0], np.eye(3, dtype=np.int64))
    integral_translation = p1 and np.array_equal(trans[0], np.round(trans[0]))
    if translation_mod24 is not None:
        integral_translation = p1 and not bool(translation_mod24[0].any())
 # Mixed-radix slabs have exactly meshgrid(indexing="ij") row order. The
 # complete bounding box is traversed; chunking never truncates reciprocal
 # support. P1/Friedel representatives are precisely the positive
 # lexicographic half after the central zero row.
    first = box_size // 2 + 1 if p1 else 0
    for h in _iter_hkl_slabs(hmax, first=first, chunk_size=chunk_size):
        q = 2 * np.pi * np.linalg.norm(h @ reciprocal, axis=1)
        h = h[(q > 1e-12) & (q >= q_min - 1e-12) & (q <= q_max + 1e-12)]
        if not len(h):
            continue
        if p1:
 # The singleton identity orbit plus Friedel inversion always has
 # multiplicity two away from h=0. Avoid a Python np.unique call for
 # every reflection without changing its membership or ordering.
            if not integral_translation:
                if translation_mod24 is None:
                    phase = h @ trans[0]
                    h = h[np.abs(phase - np.round(phase)) <= 1e-7]
                else:
                    h = h[_translation_integrality_mod24(h, translation_mod24)[:, 0]]
            mult = np.full(len(h), 2, dtype=np.int64)
        else:
            images = np.einsum("nk,gkj->ngj", h, rot)
            all_images = np.concatenate([images, -images], axis=1)
            greater = ((all_images[..., 0] > h[:, None, 0])
                       | ((all_images[..., 0] == h[:, None, 0]) & (all_images[..., 1] > h[:, None, 1]))
                       | ((all_images[..., 0] == h[:, None, 0]) & (all_images[..., 1] == h[:, None, 1])
                          & (all_images[..., 2] > h[:, None, 2])))
            canonical = ~greater.any(axis=1)
            fixed = (images == h[:, None]).all(axis=2)
            if translation_mod24 is None:
                phase = h @ trans.T
                absent = (fixed & (np.abs(phase - np.round(phase)) > 1e-7)).any(axis=1)
            else:
                absent = (fixed & ~_translation_integrality_mod24(h, translation_mod24)).any(axis=1)
            selected = canonical & ~absent
            h = h[selected]
            mult = _reflection_multiplicities(all_images[selected])
        if len(h):
            yield h, mult
