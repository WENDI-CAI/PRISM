"""Diffraction physics shared by precompute, augmentation and in-loop rendering.

Conventions follow SALA: row-vector fractional coordinates ``x = f @ A`` and
operations ``f -> f R^T + t``. For a reflection ``h`` (row vector) the
structure factor is ``F(h) = sum_j f_j(s) exp(2 pi i h . f_j)``; an operation
maps ``F(h)`` to ``F(h R) exp(2 pi i h . t)``, so ``h ~ h R`` (and ``-h`` by
Friedel's law) are equivalent and ``h`` is systematically absent when some
operation has ``h R = h`` and ``h . t`` non-integer.

Reciprocal vectors: ``g = h @ inv(A).T``, ``|g| = 1/d``, ``Q = 2 pi / d``,
``s = sin(theta)/lambda = 1/(2d) = Q / (4 pi)``.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

DEN = 24


# ---------------------------------------------------------------------------
# Form factors (International Tables Vol. C, 4-Gaussian IT92 fit)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def it92_table() -> np.ndarray:
    """``[120, 9]`` = a1..a4, b1..b4, c; row 0 is a zero scatterer."""

    import gemmi

    table = np.zeros((120, 9), dtype=np.float64)
    for z in range(1, 120):
        try:
            coeffs = gemmi.Element(z).it92
        except Exception:
            coeffs = None
        if coeffs is None or not coeffs.a:
 # fall back to a point scatterer with Z electrons
            table[z, 0] = float(z)
            continue
        table[z, 0:4] = coeffs.a
        table[z, 4:8] = coeffs.b
        table[z, 8] = coeffs.c
    return table


def form_factor(z: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """f(z, s^2) broadcast over ``z [..., N]`` and ``s2 [R, 1]`` style shapes."""

    t = it92_table()[z]  # [..., 9]
    a, b, c = t[..., 0:4], t[..., 4:8], t[..., 8]
    return (a * np.exp(-b * s2[..., None])).sum(-1) + c


# ---------------------------------------------------------------------------
# Reflection lists
# ---------------------------------------------------------------------------


def reciprocal(lattice: np.ndarray) -> np.ndarray:
    return np.linalg.inv(lattice).T


def allowed_reflections(rot: np.ndarray, trans24: np.ndarray, lattice: np.ndarray, q_max: float):
    """Symmetry-unique, non-absent reflections with ``0 < Q <= q_max``.

 Returns ``(hkl [R,3] int, mult [R] int)``; ``mult`` counts every
 symmetry- and Friedel-equivalent ``h`` (the powder multiplicity).
 """

    rot = rot.astype(np.int64)
    trans = trans24.astype(np.float64) / DEN
    recip = reciprocal(lattice)
    g_max = q_max / (2 * math.pi)
 # |h_k| <= g_max * |a_k| bounds the box exactly
    hmax = np.floor(g_max * np.linalg.norm(lattice, axis=1)).astype(int)
    grids = [np.arange(-m, m + 1) for m in hmax]
    hkl = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, 3)
    g = np.linalg.norm(hkl @ recip, axis=1)
    keep = (g > 0) & (g <= g_max + 1e-12)
    hkl = hkl[keep]
    if len(hkl) == 0:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
 # images under the Laue group: h R for all ops, and their negatives
    images = np.einsum("mk,gkj->gmj", hkl, rot)  # [G, M, 3]
    images = np.concatenate([images, -images], axis=0)
    key = lambda v: ((v[..., 0] + 512) * 1024 + (v[..., 1] + 512)) * 1024 + (v[..., 2] + 512)  # noqa: E731
    keys = key(images)  # [2G, M]
    canon = keys.max(axis=0)
    own = key(hkl)
    rep = own == canon
 # systematic absences: h R == h with non-integer phase h.t
    fixed = (images[: len(rot)] == hkl[None]).all(-1)  # [G, M]
    phase = hkl @ trans.T  # [M, G]
    frac_phase = np.abs(phase - np.round(phase)) > 1e-6
    absent = (fixed & frac_phase.T).any(axis=0)
    sel = rep & ~absent
 # multiplicity = number of distinct images
    sorted_keys = np.sort(keys[:, sel], axis=0)
    mult = 1 + (np.diff(sorted_keys, axis=0) != 0).sum(axis=0)
    return hkl[sel].astype(np.int64), mult.astype(np.int64)


def structure_factor_sq(hkl: np.ndarray, frac: np.ndarray, z: np.ndarray, lattice: np.ndarray, extra_h: np.ndarray | None = None, chunk: int = 2048) -> np.ndarray:
    """``|F(h)|^2`` at B = 0 for a P1 list of atoms.

 ``extra_h [N]`` adds that many hydrogen electrons' worth of H form factor
 at each atom's position (implicit / missing hydrogens).
 """

    recip = reciprocal(lattice)
    s2 = (np.linalg.norm(hkl @ recip, axis=1) / 2.0) ** 2  # (1/2d)^2
    out = np.zeros(len(hkl))
    zz = z.astype(np.int64)
    for start in range(0, len(hkl), chunk):
        h = hkl[start : start + chunk]
        s = s2[start : start + chunk, None]
        f = form_factor(zz[None, :], s)  # [r, N]
        if extra_h is not None:
            f = f + extra_h[None, :] * form_factor(np.ones(1, dtype=np.int64)[None, :], s)
        phase = 2 * math.pi * (h @ frac.T)
        re = (f * np.cos(phase)).sum(1)
        im = (f * np.sin(phase)).sum(1)
        out[start : start + chunk] = re * re + im * im
    return out


def q_of(hkl: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    return 2 * math.pi * np.linalg.norm(hkl @ reciprocal(lattice), axis=1)


# ---------------------------------------------------------------------------
# Torch versions (training / rendering / guidance)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _cuda_it92_table(device, dtype):
 # Private constant storage: callers must not mutate the returned table.
 # Cache entries are bounded and belong to this process/device/dtype.
    import torch

    return torch.as_tensor(it92_table(), device=device, dtype=dtype)


def torch_it92(device, dtype):
    """Return the IT92 constant table; CUDA storage is shared and read-only."""
    import torch

    resolved = torch.device(device) if device is not None else torch.device("cpu")
    if resolved.type == "cuda":
        if resolved.index is None:
            resolved = torch.device("cuda", torch.cuda.current_device())
        return _cuda_it92_table(resolved, dtype)
    return torch.as_tensor(it92_table(), device=device, dtype=dtype)


def torch_form_factor(table, z, s2):
    """``table [120,9]``, ``z [...]`` long, ``s2`` broadcastable to ``z`` -> f."""

    t = table[z]
    a, b, c = t[..., 0:4], t[..., 4:8], t[..., 8]
    import torch

    return (a * torch.exp(-b * s2.unsqueeze(-1))).sum(-1) + c
