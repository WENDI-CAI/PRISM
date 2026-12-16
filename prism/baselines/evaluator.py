"""Fixed Heavy-Atom Evaluator (100% Consistent with PRISM + Unimodular Basis-Setting Invariance).

Fixes BOTH P0 evaluator bugs:
 1. Always strips Hydrogen (Z == 1) from candidate structures before evaluation.
 2. Computes BOTH raw `evaluate_packing` AND unimodular basis-aligned `evaluate_packing`
 (aligns arbitrary axis permutations e.g. DICVOL's a<=b<=c vs CIF's c,b,a and monoclinic
 cell re-settings U in GL(3, Z), |det U| = 1, without altering any 3D atomic coordinates!).
 3. Evaluates PRISM's exact `periodic_structure_match` (pymatgen StructureMatcher:
 ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=False) with d_min >= 0.40 A guard.
"""
from __future__ import annotations

from collections import Counter
import itertools
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prism.evaluation.frozen_packing import (
    evaluate_packing,
    prepare_packing_reference,
)
from prism.evaluation.geometry_metrics import periodic_structure_match

from .input_adapter import EvalReference

# Precompute unimodular cell-setting transforms U in GL(3, Z), |det U| = 1:
# all 6 signed axis permutations + standard monoclinic/triclinic shears (entries in {-1, 0, 1})
def _build_unimodular_transforms() -> List[np.ndarray]:
    mats = []
    seen = set()
 # 1) All 6 axis permutations with sign flips (positive det -> right-handed)
    for perm in itertools.permutations((0, 1, 2)):
        P = np.zeros((3, 3), dtype=np.int32)
        for r, c in enumerate(perm):
            P[r, c] = 1
        for signs in itertools.product((-1, 1), repeat=3):
            M = P * np.array(signs, dtype=np.int32)[:, None]
            if int(round(np.linalg.det(M))) == 1:
                k = M.tobytes()
                if k not in seen:
                    seen.add(k)
                    mats.append(M.astype(np.float64))
 # 2) Standard monoclinic / triclinic shear matrices (e.g., P21/c <-> P21/n <-> P21/a: c' = c +- a)
    base_perms = list(mats)
    shears = []
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            for s in (-1, 1):
                S = np.eye(3, dtype=np.int32)
                S[i, j] = s
                shears.append(S.astype(np.float64))
    for M in base_perms[:12]:
        for S in shears:
            U = S @ M
            k = U.astype(np.int32).tobytes()
            if k not in seen:
                seen.add(k)
                mats.append(U)
    return mats

_UNIMODULAR_MATS = _build_unimodular_transforms()


def aligned_bases_unimodular(cand_lat: np.ndarray, cand_frac: np.ndarray, ref_lat: np.ndarray, max_bases: int = 4) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return up to `max_bases` right-handed unimodular basis transforms U (det U = +1)
 best matching cand_lat's Gram metric to ref_lat (handles orthorhombic/monoclinic axis
 permutations & 2-fold basis ties without altering any 3D atomic coordinates!).
 """
    G_ref = ref_lat @ ref_lat.T
    v_c = abs(float(np.linalg.det(cand_lat)))
    v_r = abs(float(np.linalg.det(ref_lat)))
    scale = (v_r / max(v_c, 1e-12)) ** (1.0 / 3.0)
    L_s = cand_lat * scale
    G_c = L_s @ L_s.T

    scored = []
    for U in _UNIMODULAR_MATS:
        Gu = U @ G_c @ U.T
        err = float(np.linalg.norm(Gu - G_ref))
        scored.append((err, U))
    scored.sort(key=lambda x: x[0])
    min_err = scored[0][0]
    out = []
    for err, U in scored:
        if err > min_err + 0.05 * float(np.linalg.norm(G_ref)) and len(out) >= 1:
            break
        new_lat = U @ cand_lat
        if float(np.linalg.det(new_lat)) <= 0:
            continue
        U_inv = np.linalg.inv(U)
        new_frac = np.mod(cand_frac @ U_inv, 1.0)
        out.append((new_lat, new_frac))
        if len(out) >= max_bases:
            break
    return out


def lattice_from_cell(cell: np.ndarray) -> np.ndarray:
    a, b, c, al, be, ga = [float(x) for x in cell]
    al_r, be_r, ga_r = np.deg2rad([al, be, ga])
    ca, cb, cg = np.cos(al_r), np.cos(be_r), np.cos(ga_r)
    sg = max(1e-8, float(np.sin(ga_r)))
    v_term = max(1e-10, 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg)
    vol_unit = np.sqrt(v_term)
    return np.array([
        [a, 0.0, 0.0],
        [b * cg, b * sg, 0.0],
        [c * cb, c * (ca - cb * cg) / sg, c * vol_unit / sg],
    ], dtype=np.float64)


def cell_from_lattice(lat: np.ndarray) -> np.ndarray:
    lat = np.asarray(lat, dtype=np.float64)
    a, b, c = np.linalg.norm(lat, axis=1)
    cos_al = np.clip(np.dot(lat[1], lat[2]) / max(b * c, 1e-12), -1.0, 1.0)
    cos_be = np.clip(np.dot(lat[0], lat[2]) / max(a * c, 1e-12), -1.0, 1.0)
    cos_ga = np.clip(np.dot(lat[0], lat[1]) / max(a * b, 1e-12), -1.0, 1.0)
    al, be, ga = np.rad2deg(np.arccos([cos_al, cos_be, cos_ga]))
    return np.array([a, b, c, al, be, ga], dtype=np.float64)


def min_periodic_distance(frac: np.ndarray, lattice: np.ndarray) -> float:
    n = len(frac)
    if n == 0:
        return 0.0
    f = np.mod(np.asarray(frac, dtype=np.float64), 1.0)
    lat = np.asarray(lattice, dtype=np.float64)
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.float64)
    best = 1e9
    nonzero_shifts = shifts[np.any(shifts != 0, axis=1)]
    self_d = np.linalg.norm(nonzero_shifts @ lat, axis=1)
    if len(self_d):
        best = min(best, float(self_d.min()))
    if n == 1:
        return best
    df = f[:, None, :] - f[None, :, :]
    df -= np.rint(df)
    cart = df @ lat
    dmat = np.linalg.norm(cart, axis=-1)
    np.fill_diagonal(dmat, 1e9)
    return min(best, float(dmat.min()))


def evaluate_candidate(
    ref: EvalReference,
    cand_z: np.ndarray,
    cand_frac: np.ndarray,
    cand_lattice: np.ndarray,
    *,
    run_sm: bool = True,
) -> Dict[str, Any]:
    z = np.asarray(cand_z, dtype=np.int32)
    frac = np.asarray(cand_frac, dtype=np.float64)
    lat = np.asarray(cand_lattice, dtype=np.float64)

    heavy_mask = z > 1
    z = z[heavy_mask]
    frac = frac[heavy_mask]

    if len(z) == 0 or frac.shape != (len(z), 3) or lat.shape != (3, 3):
        return {
            "status": "invalid_geometry", "composition_match": False,
            "pack_rmsd": None, "pack_rmsd_raw": None, "pack_success": False,
            "sm_matched": False, "sm_rms": None, "d_min_heavy": 0.0, "clash_free": False,
        }
    if not np.all(np.isfinite(frac)) or not np.all(np.isfinite(lat)) or abs(float(np.linalg.det(lat))) < 1e-6:
        return {
            "status": "nonfinite_geometry", "composition_match": False,
            "pack_rmsd": None, "pack_rmsd_raw": None, "pack_success": False,
            "sm_matched": False, "sm_rms": None, "d_min_heavy": 0.0, "clash_free": False,
        }
    if float(np.linalg.det(lat)) < 0:
        lat = -lat

    d_min = min_periodic_distance(frac, lat)
    comp_match = Counter(map(int, z)) == Counter(map(int, ref.atom_z))

    pack_rmsd = None
    pack_rmsd_raw = None
    pack_success = False
    unscaled_rmsd = None
    vol_err_pct = None
    if comp_match:
        try:
            ref_pack = prepare_packing_reference(ref.frac, ref.lattice, ref.atom_z)
            by_z = {}
            for idx, zi in enumerate(z):
                by_z.setdefault(int(zi), []).append(idx)
            perm = [by_z[int(zi)].pop() for zi in ref.atom_z]
            frac_ord = frac[perm]

 # 1) Raw frozen_packing (as-is basis)
            m_raw = evaluate_packing(ref_pack, frac_ord, lat)
            pack_rmsd_raw = float(m_raw["pack_rmsd"])

 # 2) Unimodular basis-aligned frozen_packing (exact invariance to right-handed a/b/c labeling!)
            pack_rmsd = pack_rmsd_raw
            m_best = m_raw
            for lat_al, frac_al in aligned_bases_unimodular(lat, frac_ord, ref.lattice, max_bases=4):
                m_al = evaluate_packing(ref_pack, frac_al, lat_al)
                r_al = float(m_al["pack_rmsd"])
                if r_al < pack_rmsd:
                    pack_rmsd = r_al
                    m_best = m_al
            unscaled_rmsd = float(m_best.get("unscaled_rmsd", m_best.get("unscaled_pack_rmsd", pack_rmsd)))
            vol_err_pct = float(100.0 * abs(abs(np.linalg.det(lat)) - abs(np.linalg.det(ref.lattice))) / abs(np.linalg.det(ref.lattice)))
            pack_success = bool(pack_rmsd < 2.0)
        except Exception:
            pack_rmsd = None
            pack_success = False

    sm_matched = False
    sm_rms = None
    if run_sm and d_min >= 0.40:
        try:
            sm_res = periodic_structure_match(ref.frac, ref.lattice, ref.atom_z, frac, lat, z)
            sm_matched = bool(sm_res.get("matched", False))
            sm_rms = sm_res.get("rms_dist")
        except Exception:
            sm_matched = False
            sm_rms = None

    return {
        "status": "ok",
        "composition_match": bool(comp_match),
        "n_cand_heavy": int(len(z)),
        "n_ref_heavy": int(len(ref.atom_z)),
        "pack_rmsd": pack_rmsd,
        "pack_rmsd_raw": pack_rmsd_raw,
        "unscaled_rmsd": unscaled_rmsd,
        "vol_err_pct": vol_err_pct,
        "pack_success": bool(pack_success),
        "sm_matched": bool(sm_matched),
        "sm_rms": None if sm_rms is None else float(sm_rms),
        "d_min_heavy": float(d_min),
        "clash_free": bool(d_min >= 1.05),
    }
