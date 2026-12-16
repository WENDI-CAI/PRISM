"""Frozen Exp1 public Top1 selection and bounded equal-volume packing audit.

The primary matcher is the legacy Exp1 fast priority path with the same budget
for every candidate of a given atom count. It compares a fixed Hall basis, uses
componentwise fractional rounding, and is not a globally optimal cell-equivalence
or molecular-shell matcher. Exact prefix evaluation means exact application of
this fixed matcher to the actual public-score winner of each nested prefix.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Callable, Mapping, Sequence
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 248)
ODE_STEPS = (12, 16, 20, 24, 36, 48)
REGIMES = ("common", "single_tail", "joint_tails", "near_no_information")
SELECTOR_VERSION = "physics_hybrid_v1"
PACKING_VERSION = "exp1-fixed-budget-equal-volume-pack-v1"
SCHEMA = "pxrd.exp1.prefix-top1.v1"
TRANSLATIONS = np.asarray(list(product((0.0, 1.0), repeat=3)))
MIN_DETERMINANT = 1e-12


def evaluation_protocol() -> dict:
    return {
        "schema": SCHEMA, "selector": SELECTOR_VERSION, "budgets": list(BUDGETS),
        "score": "obs_rwp - 0.15 * obs_cos + 2 * abn_cov_rate",
        "score_precision": "float64; no decimal rounding before ranking",
        "tie_break": "smallest candidate_id; arrays in increasing attempt order",
        "invalid_policy": "exclude invalid attempts; do not refill or substitute",
        "no_observed_signal": "zero spectral terms; chemistry then candidate_id",
        "abnormal_bond": {
            "types": [1, 2, 3, 7], "minimum_A": 0.30,
            "maximum_A": "max(1.65*(r_cov_i+r_cov_j), r_cov_i+r_cov_j+0.80)",
            "denominator": "max(1, number of public undirected covalent bonds)",
            "radii": "gemmi.Element atomic-number covalent_r",
            "reference_geometry_used": False,
        },
        "packing": {
            "version": PACKING_VERSION, "cell": "fixed conditioned Hall basis",
            "supercell": "2x2x2 translations {0,1}^3",
            "volume": "generated cell scaled to reference volume; legacy 1e-6 floor",
            "rotation": "proper Kabsch; inversion excluded",
            "assignment": "same-element unit-cell permutation; squared-distance Hungarian",
            "wrapped_route": "identity alignment plus one Hungarian refinement",
            "periodic_route": "componentwise fractional rounding and rarest-element anchors",
            "max_origins": "4 for n_atoms<=180; 3 otherwise; includes zero origin",
            "origin_deduplication": "6 decimal places",
            "basis_equivalence_search": False,
            "globally_optimal": False,
        },
    }


def candidate_geometry_valid_mask(frac: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    frac = np.asarray(frac)
    lattice = np.asarray(lattice)
    if frac.ndim != 3 or frac.shape[2] != 3 or frac.shape[1] == 0:
        raise ValueError("frac must have shape [B,N>0,3]")
    if lattice.shape != (len(frac), 3, 3):
        raise ValueError("lattice must have shape [B,3,3]")
    finite = np.isfinite(frac).all(axis=(1, 2)) & np.isfinite(lattice).all(axis=(1, 2))
    determinant = np.zeros(len(frac), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        determinant[finite] = np.linalg.det(lattice[finite].astype(np.float64))
    return finite & np.isfinite(determinant) & (np.abs(determinant) > MIN_DETERMINANT)


def prepare_public_bonds(
    atom_z: np.ndarray, edge_index: np.ndarray, edge_shift: np.ndarray,
    edge_bond_type: np.ndarray | None = None,
) -> dict:
    """Use only public composition/graph; never reference coordinates or lengths."""
    import gemmi

    z = np.asarray(atom_z, dtype=np.int64)
    edges = np.asarray(edge_index, dtype=np.int64)
    shifts = np.asarray(edge_shift, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2 or shifts.shape != (edges.shape[1], 3):
        raise ValueError("public edges must be [2,E] and shifts [E,3]")
    types = np.ones(edges.shape[1], dtype=np.int64) if edge_bond_type is None else np.asarray(edge_bond_type, dtype=np.int64)
    if types.shape != (edges.shape[1],):
        raise ValueError("edge_bond_type must have shape [E]")
    if edges.size and (edges.min() < 0 or edges.max() >= len(z)):
        raise ValueError("public edge index out of range")
 # Same canonical edge identity and first-type policy as the legacy evaluator.
    seen = {}
    for k in range(edges.shape[1]):
        i, j = map(int, edges[:, k])
        shift = tuple(map(int, shifts[k]))
        key = (i, j, shift) if i < j or (i == j and shift > (0, 0, 0)) else (j, i, tuple(-x for x in shift))
        if key not in seen:
            seen[key] = int(types[k])
    ordered = sorted(seen)
    bi = np.asarray([b[0] for b in ordered], dtype=np.int64)
    bj = np.asarray([b[1] for b in ordered], dtype=np.int64)
    bs = np.asarray([b[2] for b in ordered], dtype=np.float64).reshape(-1, 3)
    bt = np.asarray([seen[b] for b in ordered], dtype=np.int64)
    rcov = np.asarray([float(gemmi.Element(int(x)).covalent_r) for x in z])
    return {"n_atoms": len(z), "i": bi, "j": bj, "shift": bs,
            "radius_sum": rcov[bi] + rcov[bj], "is_cov": np.isin(bt, (1, 2, 3, 7))}


def abnormal_covalent_bond_rate(topology: Mapping, frac: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Legacy public covalent-length penalty in float64, for every raw attempt."""
    f, a = np.asarray(frac, dtype=np.float64), np.asarray(lattice, dtype=np.float64)
    valid = candidate_geometry_valid_mask(f, a)
    if f.shape[1] != topology["n_atoms"]:
        raise ValueError("candidate atom count does not match public graph")
    i, j, shifts = topology["i"], topology["j"], topology["shift"]
    if len(i):
        with np.errstate(over="ignore", invalid="ignore"):
            delta = f[:, j] + shifts[None] - f[:, i]
            lengths = np.linalg.norm(delta @ a, axis=-1)
            limit = np.maximum(1.65 * topology["radius_sum"], topology["radius_sum"] + 0.80)
            abnormal = topology["is_cov"][None] & ((lengths > limit[None]) | (lengths < 0.30))
        result = abnormal.sum(axis=1) / max(1, int(np.sum(topology["is_cov"])))
    else:
        result = np.zeros(len(f), dtype=np.float64)
    return np.where(valid, result, np.nan)


def public_selection_score(
    obs_rwp: np.ndarray, obs_cos: np.ndarray, abn_cov_rate: np.ndarray, *,
    valid: np.ndarray | None = None, observed_signal_present: bool = True,
) -> np.ndarray:
    rwp, cos, abn = (np.asarray(x, dtype=np.float64) for x in (obs_rwp, obs_cos, abn_cov_rate))
    if rwp.ndim != 1 or cos.shape != rwp.shape or abn.shape != rwp.shape:
        raise ValueError("public metric arrays must share shape [B]")
    eligible = np.isfinite(abn) & (abn >= 0) & (abn <= 1)
    if observed_signal_present:
        eligible &= np.isfinite(rwp) & np.isfinite(cos)
        score = rwp - 0.15 * cos + 2.0 * abn
    else:
        score = 2.0 * abn
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != rwp.shape:
            raise ValueError("valid must have shape [B]")
        eligible &= mask
    return np.where(eligible & np.isfinite(score), score, np.inf)


@dataclass(frozen=True)
class PrefixSelection:
    budgets: tuple[int, ...]
    winner_positions: tuple[int, ...]
    winner_candidate_ids: tuple[int | None, ...]
    winner_scores: tuple[float | None, ...]
    valid_counts: tuple[int, ...]
    unique_winner_positions: tuple[int, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def select_prefix_top1(
    public_scores: np.ndarray, valid: np.ndarray | None = None,
    candidate_ids: np.ndarray | None = None, budgets: Sequence[int] = BUDGETS,
) -> PrefixSelection:
    scores = np.asarray(public_scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores):
        raise ValueError("public_scores must have nonempty shape [B]")
    ids = np.arange(len(scores), dtype=np.int64) if candidate_ids is None else np.asarray(candidate_ids)
    if ids.shape != scores.shape or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("candidate_ids must be integer [B]")
    if np.any(ids < 0) or np.any(np.diff(ids) <= 0):
        raise ValueError("candidate_ids must be nonnegative and strictly increasing in attempt order")
    ks = tuple(int(k) for k in budgets)
    if not ks or any(k != raw for k, raw in zip(ks, budgets)) or ks != tuple(sorted(set(ks))) or ks[0] < 1 or ks[-1] > len(scores):
        raise ValueError("budgets must be unique increasing integer prefixes within B")
    eligible = np.isfinite(scores)
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != scores.shape:
            raise ValueError("valid must have shape [B]")
        eligible &= mask
    winners, counts = [], []
    best, count, stop = -1, 0, set(ks)
    for pos in range(ks[-1]):
        if eligible[pos]:
            count += 1
            if best < 0 or scores[pos] < scores[best]:
                best = pos
        if pos + 1 in stop:
            winners.append(best)
            counts.append(count)
    return PrefixSelection(
        ks, tuple(winners), tuple(int(ids[p]) if p >= 0 else None for p in winners),
        tuple(float(scores[p]) if p >= 0 else None for p in winners), tuple(counts),
        tuple(sorted({p for p in winners if p >= 0})),
    )


def _reference_cloud(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = points.mean(axis=0)
    return points - mean, mean


def prepare_packing_reference(frac: np.ndarray, lattice: np.ndarray, atom_z: np.ndarray) -> dict:
    f, a, z = np.asarray(frac, dtype=np.float64), np.asarray(lattice, dtype=np.float64), np.asarray(atom_z, dtype=np.int64)
    if f.ndim != 2 or f.shape[1] != 3 or z.shape != (len(f),) or len(f) == 0:
        raise ValueError("reference frac and atom_z must be [N>0,3] and [N]")
    if not candidate_geometry_valid_mask(f[None], a[None])[0]:
        raise ValueError("reference geometry is nonfinite or singular")
    if np.any(z <= 0):
        raise ValueError("reference atomic numbers must be positive")
    groups = [np.flatnonzero(z == elem) for elem in np.unique(z)]
    anchor = min(groups, key=lambda idx: (len(idx), int(z[idx[0]])))
    raw8 = (f[None] + TRANSLATIONS[:, None]) @ a
    wrap8 = (np.mod(f, 1.0)[None] + TRANSLATIONS[:, None]) @ a
    raw_c, raw_mean = _reference_cloud(raw8.reshape(-1, 3))
    wrap_c, wrap_mean = _reference_cloud(wrap8.reshape(-1, 3))
    return {
        "n_atoms": len(f), "ref_f": f.copy(), "ref_lat": a.copy(), "atom_z": z.copy(),
        "ref_sc_c": raw_c, "ref_sc_mean": raw_mean, "ref_sc_nsq": float(np.sum(raw_c**2)),
        "ref_wrap_c": wrap_c, "ref_wrap_mean": wrap_mean, "ref_wrap_nsq": float(np.sum(wrap_c**2)),
        "ref_anchor_idx": int(anchor[0]), "anchor_indices": anchor, "elem_groups": groups,
        "ref_flat_wrap": [wrap8[:, idx].transpose(1, 0, 2).reshape(len(idx), 24) for idx in groups],
    }


def _kabsch(points: np.ndarray, reference_c: np.ndarray, reference_mean: np.ndarray, scale: float):
    """Same proper rotation as legacy; residual form avoids cancellation near zero."""
    mean = points.mean(axis=0)
    centered = points - mean
    u, _, vt = np.linalg.svd(centered.T @ reference_c)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rotation = u @ vt
    aligned = centered @ rotation
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - reference_c)**2, axis=1))))
    scaled = float(np.sqrt(np.mean(np.sum((scale * aligned - reference_c)**2, axis=1))))
    return rmsd, scaled, rotation, reference_mean - mean @ rotation


def _shape_hencky(reference: np.ndarray, generated: np.ndarray) -> float:
 # Correct row-vector fixed-Hall Gram convention, matching prism.evaluation.lattice.
    ref = (reference @ reference.T) / abs(np.linalg.det(reference))**(2.0/3.0)
    pred = (generated @ generated.T) / abs(np.linalg.det(generated))**(2.0/3.0)
    val, vec = np.linalg.eigh(ref)
    inv_sqrt = (vec * val**-0.5) @ vec.T
    relative = inv_sqrt @ pred @ inv_sqrt
    ev = np.linalg.eigvalsh((relative + relative.T) / 2)
    if np.any(ev <= 0):
        raise ValueError("lattice metric is not positive definite")
    strain = 0.5 * np.log(ev)
    return float(np.sqrt(np.mean((strain - strain.mean())**2)))


def evaluate_packing(reference: Mapping, frac: np.ndarray, lattice: np.ndarray) -> dict:
    """Evaluate one candidate using the fixed old-priority-path search budget."""
    start = time.perf_counter()
    f, a = np.asarray(frac, dtype=np.float64), np.asarray(lattice, dtype=np.float64)
    n, ref_f, ref_a = reference["n_atoms"], reference["ref_f"], reference["ref_lat"]
    if f.shape != (n, 3):
        raise ValueError("candidate coordinates do not match reference atom count")
    if not candidate_geometry_valid_mask(f[None], a[None])[0]:
        raise ValueError("candidate geometry is nonfinite or singular")
    vref, vpred = abs(float(np.linalg.det(ref_a))), abs(float(np.linalg.det(a)))
    scale = (max(vref, 1e-6) / max(vpred, 1e-6))**(1.0/3.0)
    wrap8 = (np.mod(f, 1.0)[None] + TRANSLATIONS[:, None]) @ a
    wrap_rmsd, wrap_scaled, rot, trans = _kabsch(
        wrap8.reshape(-1, 3), reference["ref_wrap_c"], reference["ref_wrap_mean"], scale)
    rotated = wrap8 @ rot + trans
    perm = np.empty(n, dtype=np.int64)
    for idx, fixed in zip(reference["elem_groups"], reference["ref_flat_wrap"]):
        if len(idx) == 1:
            perm[idx[0]] = idx[0]
        else:
            moving = rotated[:, idx].transpose(1, 0, 2).reshape(len(idx), 24)
            ri, ci = linear_sum_assignment(cdist(moving, fixed, metric="sqeuclidean"))
            perm[idx[ci]] = idx[ri]
    rr, rs, _, _ = _kabsch(wrap8[:, perm].reshape(-1, 3), reference["ref_wrap_c"], reference["ref_wrap_mean"], scale)
    wrap_rmsd, wrap_scaled = min(wrap_rmsd, rr), min(wrap_scaled, rs)
    max_origins = 3 if n > 180 else 4
    origins, seen = [np.zeros(3)], {(0.0, 0.0, 0.0)}
    for anchor in reference["anchor_indices"]:
        delta = ref_f[reference["ref_anchor_idx"]] - f[int(anchor)]
        delta -= np.floor(delta + 0.5)
        key = tuple(round(float(x), 6) for x in delta)
        if key not in seen:
            seen.add(key)
            origins.append(delta)
            if len(origins) >= max_origins:
                break
    per_rmsd, pack_rmsd = float("inf"), wrap_scaled
    for origin in origins:
        shifted, mapping = f + origin, np.empty(n, dtype=np.int64)
        for idx in reference["elem_groups"]:
            if len(idx) == 1:
                mapping[idx[0]] = idx[0]
            else:
                delta = shifted[idx][None] - ref_f[idx][:, None]
                delta -= np.round(delta)
                cost = np.sum((delta @ ref_a)**2, axis=-1)
                ri, ci = linear_sum_assignment(cost)
                mapping[idx[ri]] = idx[ci]
        ordered = shifted[mapping] - np.round(shifted[mapping] - ref_f)
        generated = (ordered[None] + TRANSLATIONS[:, None]).reshape(-1, 3) @ a
        rr, rs, _, _ = _kabsch(generated, reference["ref_sc_c"], reference["ref_sc_mean"], scale)
        per_rmsd, pack_rmsd = min(per_rmsd, rr), min(pack_rmsd, rs)
    if not np.isfinite([pack_rmsd, per_rmsd, wrap_rmsd]).all():
        raise FloatingPointError("packing alignment returned a nonfinite RMSD")
    diagnostic_errors = []
    try:
        shape_hencky = _shape_hencky(ref_a, a)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        shape_hencky = None
        diagnostic_errors.append(f"shape_hencky: {type(exc).__name__}: {exc}")
    return {
        "algorithm_version": PACKING_VERSION, "pack_rmsd": pack_rmsd,
        "per_rmsd": per_rmsd, "sc_wrap_rmsd": wrap_rmsd,
        "unscaled_pack_rmsd": min(per_rmsd, wrap_rmsd),
        "vol_err": 100.0 * abs(vpred - vref) / vref,
        "signed_log_volume_error": float(np.log(vpred/vref)),
        "lat_frob": float(np.linalg.norm(a-ref_a)/np.linalg.norm(ref_a)),
        "shape_hencky": shape_hencky, "diagnostic_errors": diagnostic_errors,
        "generated_negative_determinant": bool(np.linalg.det(a) < 0),
        "legacy_volume_floor_applied": bool(min(vref, vpred) < 1e-6),
        "max_origins": max_origins, "origins_evaluated": len(origins),
        "wrapped_hungarian_refinements": 1, "seconds": time.perf_counter()-start,
    }


def evaluate_selected_top1(
    reference: Mapping, selection: PrefixSelection,
    candidate_provider: Callable[[int], tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Load/evaluate only distinct winners; raw candidate retention is caller-owned."""
    matches = {}
    for pos in selection.unique_winner_positions:
        try:
            frac, lattice = candidate_provider(pos)
            metrics = evaluate_packing(reference, frac, lattice)
            matches[pos] = {"status": "ok", "reason": None, "metrics": metrics}
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            matches[pos] = {"status": "match_failed", "reason": f"{type(exc).__name__}: {exc}", "metrics": None}
    prefixes = []
    for k, pos, cid, score, count in zip(selection.budgets, selection.winner_positions, selection.winner_candidate_ids, selection.winner_scores, selection.valid_counts):
        result = matches[pos] if pos >= 0 else {"status": "no_valid_candidate", "reason": "all attempts in this prefix invalid or nonfinite", "metrics": None}
        prefixes.append({"budget": k, "winner_position": pos if pos >= 0 else None,
                         "candidate_id": cid, "public_score": score, "valid_count": count, **result})
    return {"schema": SCHEMA, "selector_version": SELECTOR_VERSION,
            "packing_version": PACKING_VERSION, "selection": selection.to_dict(),
            "unique_candidates": [{"winner_position": pos, **matches[pos]} for pos in selection.unique_winner_positions],
            "prefixes": prefixes, "packing_evaluations": len(matches)}


def evaluate_pool(
    entry: Mapping, sample: Mapping, pool: Mapping, *,
    budgets: Sequence[int] = BUDGETS, observed_signal_present: bool = True,
    reference: Mapping | None = None,
) -> dict:
    """Runner adapter for the frozen pool.npz schema; no raw arrays are discarded."""
    frac, lattice = np.asarray(pool["frac"]), np.asarray(pool["lattice"])
    geometric_valid = candidate_geometry_valid_mask(frac, lattice)
    count = len(frac)
    for key in ("public_score", "obs_rwp", "obs_cos", "abn_cov_rate", "valid", "candidate_id"):
        if np.asarray(pool[key]).shape != (count,):
            raise ValueError(f"{key} must have shape [B]")
    if not np.array_equal(np.asarray(pool["candidate_id"]), np.arange(count)):
        raise ValueError("pool candidate_id must be every attempt 0..B-1, including invalid attempts")
    valid = np.asarray(pool["valid"], dtype=bool) & geometric_valid
    expected = public_selection_score(pool["obs_rwp"], pool["obs_cos"], pool["abn_cov_rate"],
                                      valid=valid, observed_signal_present=observed_signal_present)
    supplied = np.asarray(pool["public_score"], dtype=np.float64)
    check = valid & np.isfinite(expected)
    if not np.all(np.isfinite(supplied[check])) or not np.allclose(supplied[check], expected[check], rtol=1e-12, atol=1e-12):
        raise ValueError("stored public_score does not match frozen float64 selector")
    selection = select_prefix_top1(supplied, valid & np.isfinite(expected), pool["candidate_id"], budgets)
    if reference is None:
        reference = prepare_packing_reference(sample["raw_frac"], sample["lattice"], sample["atom_z"])
    if int(entry.get("n_atoms", reference["n_atoms"])) != reference["n_atoms"]:
        raise ValueError("entry n_atoms does not match reference")
    result = evaluate_selected_top1(reference, selection, lambda pos: (frac[pos], lattice[pos]))
    result.update({"target_id": str(entry.get("target_id", entry.get("id", ""))),
                   "attempt_count": count, "valid_attempt_count": int(np.sum(valid & np.isfinite(expected))),
                   "observed_signal_present": bool(observed_signal_present)})
    return result
