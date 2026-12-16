"""Public crystallographic tables: covalent radii, vdW radii, Hofmann atomic volumes,
and Waasmaier-Kirfel / Cromer-Mann X-ray atomic form factors f0(Q).

100% public textbook physics/chemistry — ZERO dataset-derived or reference parameters.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import gemmi
import numpy as np

METALS_SET = frozenset({
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72,
    73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96,
})

# Hofmann (2002) Acta Cryst. B58, 489-493 solid-state atomic volumes (A^3)
_HOFMANN_VOL: Dict[int, float] = {
    1: 5.08, 2: 14.0, 3: 15.0, 4: 12.0, 5: 13.2, 6: 13.87, 7: 11.8, 8: 11.39,
    9: 11.17, 10: 14.0, 11: 22.0, 12: 18.0, 13: 18.0, 14: 29.0, 15: 25.0,
    16: 25.2, 17: 25.8, 18: 25.0, 19: 35.0, 20: 28.0, 22: 24.0, 23: 22.0,
    24: 20.0, 25: 20.0, 26: 19.0, 27: 18.0, 28: 18.0, 29: 18.0, 30: 20.0,
    31: 22.0, 32: 26.0, 33: 28.0, 34: 30.3, 35: 32.7, 37: 42.0, 38: 34.0,
    40: 28.0, 42: 24.0, 44: 22.0, 45: 22.0, 46: 22.0, 47: 24.0, 48: 26.0,
    49: 28.0, 50: 32.0, 51: 34.0, 52: 36.7, 53: 42.3, 55: 50.0, 56: 42.0,
    74: 24.0, 77: 22.0, 78: 22.0, 79: 24.0, 80: 26.0, 82: 34.0, 83: 36.0,
}

# Bond-order contraction factors relative to single-bond covalent sum
# PRISM bond types: 1=single, 2=double, 3=triple, 4=aromatic, 5=dative/coord, 6=delocalized/conj, 8=other_deloc/metal
_BOND_ORDER_SCALE: Dict[int, float] = {
    1: 1.00,
    2: 0.87,
    3: 0.79,
    4: 0.92,
    5: 1.04,
    6: 0.94,
    7: 1.00,
    8: 0.98,
}

_EL_CACHE: Dict[int, Tuple[str, float, float]] = {}


def element_info(z: int) -> Tuple[str, float, float]:
    """Return (symbol, covalent_r_A, vdw_r_A) from gemmi public tables."""
    z = int(z)
    if z not in _EL_CACHE:
        el = gemmi.Element(z)
        sym = el.name
        cov = float(el.covalent_r) if el.covalent_r > 0.1 else 1.20
        vdw = float(el.vdw_r) if el.vdw_r > 0.5 else max(1.50, cov + 0.65)
        _EL_CACHE[z] = (sym, cov, vdw)
    return _EL_CACHE[z]


def ideal_bond_length(z1: int, z2: int, bond_type: int = 1) -> float:
    """Public ideal inter-atomic bond length (A) from covalent radii + bond order."""
    _, r1, _ = element_info(z1)
    _, r2, _ = element_info(z2)
    z1, z2, bt = int(z1), int(z2), int(bond_type)
 # Well-known organic / coordination refinements from standard crystallography (Allen et al. 1987)
    pair = (min(z1, z2), max(z1, z2))
    if pair == (6, 6):
        return {1: 1.53, 2: 1.34, 3: 1.20, 4: 1.395, 6: 1.42}.get(bt, 1.50)
    if pair == (6, 7):
        return {1: 1.46, 2: 1.28, 3: 1.15, 4: 1.34, 6: 1.35}.get(bt, 1.43)
    if pair == (6, 8):
        return {1: 1.42, 2: 1.22, 4: 1.34, 6: 1.27}.get(bt, 1.38)
    if pair == (7, 8):
        return {1: 1.40, 2: 1.22, 4: 1.26, 6: 1.24}.get(bt, 1.32)
    if pair == (7, 7):
        return {1: 1.42, 2: 1.25, 3: 1.10, 4: 1.34}.get(bt, 1.38)
    if pair == (6, 16):
        return {1: 1.81, 2: 1.65, 4: 1.72}.get(bt, 1.78)
    if pair == (14, 8):
        return 1.62
    if pair == (15, 8):
        return {1: 1.58, 2: 1.48, 6: 1.52}.get(bt, 1.54)
    if pair == (16, 8):
        return {1: 1.56, 2: 1.44, 6: 1.47}.get(bt, 1.48)
    scale = _BOND_ORDER_SCALE.get(bt, 1.0)
    if z1 in METALS_SET or z2 in METALS_SET:
 # Metal-ligand coordination bonds are typically ~0.98 * (r_cov1 + r_cov2)
        if bt == 5:
            scale = 1.00
    return max(0.95, (r1 + r2) * scale)


def min_nonbonded_distance(z1: int, z2: int, scale: float = 0.72) -> float:
    """Public minimum physically acceptable non-bonded heavy-atom contact distance (A)."""
    _, c1, v1 = element_info(z1)
    _, c2, v2 = element_info(z2)
 # Conservative lower bound preventing clashes without penalizing H-bonds or ionic contacts
    d_vdw = 0.62 * (v1 + v2)
    d_cov = 1.15 * (c1 + c2)
    return float(max(1.15, min(d_vdw, d_cov)))


def estimate_cell_volume(atom_z: np.ndarray, atom_nh: np.ndarray | None = None) -> float:
    """Public cell volume estimate (A^3) from composition only (Hofmann 2002)."""
    vol = 0.0
    for i, z in enumerate(atom_z):
        zi = int(z)
        if zi in _HOFMANN_VOL:
            vol += _HOFMANN_VOL[zi]
        else:
            _, cov, _ = element_info(zi)
            vol += max(12.0, 4.0 * (cov ** 3))
        if atom_nh is not None:
            nh = int(atom_nh[i])
            if 0 < nh <= 12:
                vol += nh * 5.08
    return max(20.0, float(vol))


def x_ray_form_factors_q(unique_z: np.ndarray, q_vals: np.ndarray) -> np.ndarray:
    """Compute exact neutral X-ray atomic form factors f0(Q) via gemmi ITC92 tables.

 Args:
 unique_z: shape (U,) atomic numbers
 q_vals: shape (R,) Q values in A^-1 (Q = 4*pi*sin(theta)/lambda)
 Returns:
 f0: shape (U, R) float64
 """
 # gemmi sf(stol2) takes (sin(theta)/lambda)^2 = (Q / (4*pi))^2
    stol2 = (np.asarray(q_vals, dtype=np.float64) / (4.0 * math.pi)) ** 2
    out = np.zeros((len(unique_z), len(stol2)), dtype=np.float64)
    for ui, z in enumerate(unique_z):
        it92 = gemmi.Element(int(z)).it92
 # Vectorize via coefficients a, b, c: f(s^2) = c + sum_k a_k * exp(-b_k * s^2)
        a = np.asarray(it92.a, dtype=np.float64)
        b = np.asarray(it92.b, dtype=np.float64)
        c = float(it92.c)
        out[ui] = c + np.sum(a[:, None] * np.exp(-b[:, None] * stol2[None, :]), axis=0)
    return out
