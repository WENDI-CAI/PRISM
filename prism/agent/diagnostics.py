"""Structured Crystallographic & Diffraction Diagnostics for the PXRD Agent.

Extracts physically interpretable diffraction and structural signals from
generated/refined candidates to guide both LLM crystallographic reasoning
and the built-in deterministic expert policy:
 - Unexplained low-angle observed peaks Q (missing Bragg reflections -> reduce
 symmetry to maximal subgroup, remove centering/extinction, or increase Z),
 - Spurious predicted Bragg peaks Q in silent observed windows (missing screw/
 glide extinction -> test extinction variant or minimal supergroup),
 - Gap between Stage-1 Pawley peak-position misfit `r_pos` and Stage-2 full
 intensity misfit `rwp` (low `r_pos` + high `rwp` -> unit cell is locked;
 anchor lattice and resample conformation or switch Wyckoff site symmetry),
 - Stereochemical validity guard (`bond_strain`, `clash_score`) preventing
 false-minimum early stopping,
 - Marginal Rwp improvement rate and stagnation detection across closed-loop rounds,
 - Exact 230-space-group crystallographic group-subgroup & extinction-variant graph
 built from `gemmi` space-group symmetry operations (never SG integer distance).
"""
from __future__ import annotations

from functools import lru_cache
import itertools
import numpy as np

from prism.simulation.contracts import GridSpec

# 11 chiral enantiomorphic space-group pairs with identical 1D powder profiles
ENANTIOMORPH_PAIRS: tuple[tuple[int, int], ...] = (
    (76, 78),
    (91, 95),
    (92, 96),
    (144, 145),
    (151, 153),
    (152, 154),
    (169, 170),
    (171, 172),
    (178, 179),
    (180, 181),
    (212, 213),
)
_ENANT_SET: set[tuple[int, int]] = {
    pair for a, b in ENANTIOMORPH_PAIRS for pair in ((a, b), (b, a))
}

# Verified origin-shifted maximal Bärnighausen group-subgroup transitions
# (complementing standard-setting affine & S_3-permuted point-group inclusion)
_VERIFIED_BARNIGHAUSEN_EDGES: dict[int, dict[str, list[int]]] = {
    1: {"subgroup": [], "supergroup": [2, 4, 3], "extinction_variant": [2]},
    2: {"subgroup": [1], "supergroup": [14, 15, 12, 11], "extinction_variant": [1]},
    4: {"subgroup": [1], "supergroup": [14, 19, 11, 5], "extinction_variant": [3, 5, 7, 14]},
    5: {"subgroup": [1, 4, 3], "supergroup": [15, 12, 20], "extinction_variant": [4, 8, 9, 15]},
    7: {"subgroup": [1], "supergroup": [14, 15, 29, 33], "extinction_variant": [6, 9, 13, 14]},
    9: {"subgroup": [1, 7], "supergroup": [15, 41, 43], "extinction_variant": [7, 8, 15]},
    11: {"subgroup": [4, 2, 6], "supergroup": [62, 59], "extinction_variant": [10, 14, 12]},
    12: {"subgroup": [5, 2, 8], "supergroup": [15, 63, 65], "extinction_variant": [15, 10, 11]},
    13: {"subgroup": [2, 7, 3], "supergroup": [60, 54], "extinction_variant": [14, 10, 15]},
    14: {"subgroup": [2, 4, 7], "supergroup": [61, 62, 60], "extinction_variant": [13, 11, 15, 4, 7]},
    15: {"subgroup": [9, 5, 2, 13, 14], "supergroup": [60, 63, 64], "extinction_variant": [12, 14, 13, 9]},
    19: {"subgroup": [4, 18, 16], "supergroup": [61, 62, 92, 96], "extinction_variant": [18, 17, 16, 29, 33]},
    29: {"subgroup": [4, 7], "supergroup": [61, 62, 36], "extinction_variant": [33, 26, 30, 19]},
    33: {"subgroup": [4, 7], "supergroup": [62, 61], "extinction_variant": [29, 30, 31, 19]},
    60: {"subgroup": [14, 15, 13], "supergroup": [64], "extinction_variant": [61, 62, 56, 57]},
    61: {"subgroup": [14, 19, 29], "supergroup": [205], "extinction_variant": [62, 60, 56, 57]},
    62: {"subgroup": [14, 11, 19, 33], "supergroup": [139, 74], "extinction_variant": [61, 60, 57, 58]},
}

_CRYSTAL_SYSTEM_BOUNDS: tuple[tuple[int, int, str], ...] = (
    (1, 2, "triclinic"),
    (3, 15, "monoclinic"),
    (16, 74, "orthorhombic"),
    (75, 142, "tetragonal"),
    (143, 167, "trigonal"),
    (168, 194, "hexagonal"),
    (195, 230, "cubic"),
)


def crystal_system_name_for_sg(sg: int) -> str:
    sg_i = int(sg)
    for sg_min, sg_max, name in _CRYSTAL_SYSTEM_BOUNDS:
        if sg_min <= sg_i <= sg_max:
            return name
    return "unknown"


def _dedup_sg_list(seq: list[int], self_sg: int, limit: int = 8) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for item in seq:
        val = int(item)
        if val != self_sg and 1 <= val <= 230 and val not in seen:
            seen.add(val)
            out.append(val)
            if len(out) >= limit:
                break
    return out


@lru_cache(maxsize=1)
def _build_full_spacegroup_transitions() -> dict[int, dict[str, list[int]]]:
    """Construct exact algebraic 230-space-group transitions from `gemmi` symmetry operations.

 Strictly avoids SG integer-number distance (`sg +- 1`) and frequency-hub shortcuts:
 - `extinction_variant`: same-Laue space groups differing in screw/glide extinction
 symbols, enantiomorphic chirality, or index-2 Bravais centering;
 - `subgroup`: maximal subgroups of index in {2, 3, 4} verified by affine or
 axis-permuted point-group operation inclusion plus verified Bärnighausen edges;
 - `supergroup`: minimal supergroups of index in {2, 3, 4}.
 """
    import gemmi

    perms = list(itertools.permutations(range(3)))

    def _perm_rot(rot, p):
        return tuple(tuple(rot[p[i]][p[j]] for j in range(3)) for i in range(3))

    meta: dict[int, dict] = {}
    for n in range(1, 231):
        sg_obj = gemmi.find_spacegroup_by_number(n)
        ops = sg_obj.operations()
        aff = {(tuple(tuple(r) for r in op.rot), tuple(op.tran)) for op in ops}
        rots = {tuple(tuple(r) for r in op.rot) for op in ops.sym_ops}
        perm_rots = [{_perm_rot(r, p) for r in rots} for p in perms]
        meta[n] = {
            "laue": sg_obj.laue_str(),
            "pg": sg_obj.point_group_hm(),
            "cen": sg_obj.centring_type(),
            "sys": sg_obj.crystal_system_str(),
            "order": len(ops),
            "aff": aff,
            "rots": rots,
            "perm_rots": perm_rots,
        }

    ext_map: dict[int, list[int]] = {}
    sub_map: dict[int, list[int]] = {}

    for g in range(1, 231):
        mg = meta[g]
        ext_cands: list[tuple[tuple, int]] = []
        for h in range(1, 231):
            if h == g or meta[h]["laue"] != mg["laue"]:
                continue
            mh = meta[h]
            is_enant = (g, h) in _ENANT_SET
            same_pg = mh["pg"] == mg["pg"]
            same_cen = mh["cen"] == mg["cen"]
            ratio_ok = mh["order"] in (mg["order"], mg["order"] // 2, mg["order"] * 2)
            if is_enant or same_pg or ratio_ok:
                sym_diff = len(mg["aff"] ^ mh["aff"])
                tier = (
                    0
                    if is_enant
                    else (1 if (same_pg and same_cen) else (2 if same_pg else 3))
                )
                ext_cands.append(((tier, sym_diff, abs(mh["order"] - mg["order"])), h))
        ext_cands.sort()
        ext_map[g] = [h for _, h in ext_cands]

        sub_cands: list[tuple[tuple, int]] = []
        for h in range(1, 231):
            if h == g:
                continue
            mh = meta[h]
            if mg["order"] <= mh["order"] or mg["order"] % mh["order"] != 0:
                continue
            idx = mg["order"] // mh["order"]
            if idx not in (2, 3, 4):
                continue
            aff_in = mh["aff"].issubset(mg["aff"])
            rot_in = mh["rots"].issubset(mg["rots"]) or any(
                pr.issubset(mg["rots"]) for pr in mh["perm_rots"]
            )
            if aff_in or rot_in:
                prio = (0 if aff_in else 1, idx, 0 if mh["sys"] == mg["sys"] else 1, -mh["order"])
                sub_cands.append((prio, h))
        sub_cands.sort()
        sub_map[g] = [h for _, h in sub_cands]

    table: dict[int, dict[str, list[int]]] = {}
    for g in range(1, 231):
        mg = meta[g]
        sup_cands: list[tuple[tuple, int]] = []
        for s in range(1, 231):
            if s == g:
                continue
            ms = meta[s]
            if g in sub_map[s][:12] or (
                ms["order"] > mg["order"]
                and ms["order"] % mg["order"] == 0
                and (ms["order"] // mg["order"]) in (2, 3, 4)
                and mg["aff"].issubset(ms["aff"])
            ):
                idx = ms["order"] // max(1, mg["order"])
                aff_in = mg["aff"].issubset(ms["aff"])
                sup_cands.append(((0 if aff_in else 1, idx, 0 if ms["sys"] == mg["sys"] else 1), s))
        sup_cands.sort()

        cur = _VERIFIED_BARNIGHAUSEN_EDGES.get(g, {})
        table[g] = {
            "extinction_variant": _dedup_sg_list(
                list(cur.get("extinction_variant", [])) + ext_map[g], g, limit=6
            ),
            "subgroup": _dedup_sg_list(
                list(cur.get("subgroup", [])) + sub_map[g], g, limit=6
            ),
            "supergroup": _dedup_sg_list(
                list(cur.get("supergroup", [])) + [s for _, s in sup_cands], g, limit=6
            ),
        }
    return table


SPACEGROUP_TRANSITIONS: dict[int, dict[str, list[int]]] = _build_full_spacegroup_transitions()


@lru_cache(maxsize=1)
def build_exact_1hop_sg_neighborhood() -> dict[int, set[int]]:
    """Return symmetric 1-hop crystallographic correction neighborhood for all 230 SGs.

 Contains only: self, enantiomorphic twin, and exact algebraic `SPACEGROUP_TRANSITIONS`
 neighbors (extinction variants + index<=4 maximal subgroups/supergroups).
 Never uses SG integer distance or frequency-hub symmetrization.
 """
    reach: dict[int, set[int]] = {sg: {sg} for sg in range(1, 231)}
    for a, b in ENANTIOMORPH_PAIRS:
        reach[a].add(b)
        reach[b].add(a)
    for sg, tr in SPACEGROUP_TRANSITIONS.items():
        for kind in ("extinction_variant", "subgroup", "supergroup"):
            for nb in tr.get(kind, []):
                nb_i = int(nb)
                if 1 <= nb_i <= 230:
                    reach[sg].add(nb_i)
                    reach[nb_i].add(sg)
    return reach


def suggest_spacegroup_mutations(
    sg: int,
    *,
    regime: str,
    enantiopure: bool = False,
    has_spurious_peaks: bool = False,
) -> list[tuple[int, str]]:
    """Return [(candidate_sg, crystallographic_reason)] ordered by diagnostic relevance."""
    from prism.agent.hypotheses import SOHNCKE

    sg_i = int(sg)
    entry = SPACEGROUP_TRANSITIONS.get(sg_i, {})
    sys_name = crystal_system_name_for_sg(sg_i)
    out: list[tuple[int, str]] = []
    if regime == "extinction_or_centering_conflict":
        for target in entry.get("extinction_variant", []):
            out.append((target, f"switch {sys_name} extinction/centering symbol from SG {sg_i} to SG {target}"))
        for target in entry.get("subgroup", []):
            out.append((target, f"reduce symmetry from SG {sg_i} to maximal subgroup SG {target} to allow extra low-Q peaks"))
    elif has_spurious_peaks:
        for target in entry.get("extinction_variant", []):
            out.append((target, f"add screw/glide extinction in {sys_name} from SG {sg_i} to SG {target} to silence spurious peaks"))
        for target in entry.get("supergroup", []):
            out.append((target, f"test higher-symmetry supergroup SG {target} to enforce missing systematic extinctions"))
        for target in entry.get("subgroup", []):
            out.append((target, f"relax symmetry constraints from SG {sg_i} to subgroup SG {target}"))
    else:
        for target in entry.get("subgroup", []):
            out.append((target, f"relax symmetry constraints from SG {sg_i} to subgroup SG {target}"))
        for target in entry.get("extinction_variant", []):
            out.append((target, f"test alternative {sys_name} glide/screw extinction SG {target}"))
        for target in entry.get("supergroup", []):
            out.append((target, f"test higher-symmetry supergroup SG {target}"))

    if enantiopure:
        out = [(g, r) for g, r in out if g in SOHNCKE]
        if not out:
 # Algebraic Sohncke subgroups/variants in same or lower crystal system
            for kind in ("extinction_variant", "subgroup", "supergroup"):
                for g2 in entry.get(kind, []):
                    for g3 in SPACEGROUP_TRANSITIONS.get(g2, {}).get("subgroup", []):
                        if g3 in SOHNCKE and g3 != sg_i:
                            out.append((g3, f"enantiopure 2-step Sohncke subgroup SG {g3} from SG {sg_i}"))
            if not out:
                for s_sg in (4, 19, 1, 5, 18, 76, 92, 96, 144, 152, 169, 195):
                    if s_sg != sg_i:
                        out.append((s_sg, f"enantiopure Sohncke fallback from SG {sg_i} to SG {s_sg}"))
    elif not out:
        if sg_i != 1:
            out.append((1, f"triclinic P1 subgroup fallback from SG {sg_i}"))
        else:
            out.append((2, "centrosymmetric P-1 supergroup check from SG 1"))

    seen: set[int] = set()
    dedup: list[tuple[int, str]] = []
    for g, r in out:
        if g not in seen and 1 <= g <= 230 and g != sg_i:
            seen.add(g)
            dedup.append((g, r))
    return dedup[:5]


def compute_hypothesis_progress(rwp_history: list[float] | tuple[float, ...]) -> dict[str, float | int]:
    """Compute marginal Rwp improvement and stagnation rounds from a hypothesis history."""
    vals = [float(x) for x in rwp_history if x is not None and np.isfinite(x)]
    if len(vals) <= 1:
        return {"marginal_gain": 0.0, "total_gain": 0.0, "stagnation_rounds": 0}
    total_gain = max(0.0, vals[0] - min(vals))
    marginal_gain = max(0.0, vals[-2] - vals[-1])
    stagnation = 0
    best_so_far = vals[0]
    for v in vals[1:]:
        if v < best_so_far - 0.005:
            best_so_far = v
            stagnation = 0
        else:
            stagnation += 1
    return {
        "marginal_gain": round(float(marginal_gain), 4),
        "total_gain": round(float(total_gain), 4),
        "stagnation_rounds": int(stagnation),
    }


def find_prominent_peaks_1d(
    q_grid: np.ndarray,
    intensity: np.ndarray,
    *,
    q_max: float = 3.60,
    min_rel_height: float = 0.08,
    min_sep_q: float = 0.025,
    max_peaks: int = 16,
) -> list[tuple[float, float]]:
    """Find local maxima [(Q_Ainv, normalized_height)] in a 1D powder pattern."""
    mask = q_grid <= q_max
    q = q_grid[mask]
    y = np.clip(intensity[mask], 0.0, None)
    if len(y) < 5 or float(y.max()) <= 1.0e-12:
        return []
    y_norm = y / float(y.max())
    left = np.roll(y_norm, 1)
    right = np.roll(y_norm, -1)
    is_peak = (y_norm >= left) & (y_norm > right) & (y_norm >= min_rel_height)
    is_peak[0] = is_peak[-1] = False
    peak_indices = np.flatnonzero(is_peak)
    order = peak_indices[np.argsort(-y_norm[peak_indices])]
    selected: list[tuple[float, float]] = []
    for idx in order:
        q_val = float(q[idx])
        h_val = float(y_norm[idx])
        if all(abs(q_val - pq) >= min_sep_q for pq, _ in selected):
            selected.append((round(q_val, 4), round(h_val, 4)))
            if len(selected) >= max_peaks:
                break
    selected.sort(key=lambda item: item[0])
    return selected


def analyze_spectrum_match(
    obs_intensity: np.ndarray,
    pred_intensity: np.ndarray,
    bragg_comb: np.ndarray | None = None,
    *,
    q_max: float = 3.60,
    match_tol_q: float = 0.028,
    q_shift: float = 0.0,
) -> dict:
    """Compare observed vs candidate spectrum and extract peak-level diagnostic signals."""
    grid = GridSpec()
    q_grid = np.linspace(grid.q_min, grid.q_max, grid.n_bins, dtype=np.float32)
 # Apply q_shift so predicted peaks at Q - q_shift align with observed Q
    q_grid_pred = q_grid + float(q_shift)
    obs_peaks = find_prominent_peaks_1d(q_grid, obs_intensity, q_max=q_max, min_rel_height=0.08, max_peaks=15)
    pred_peaks = find_prominent_peaks_1d(q_grid_pred, pred_intensity, q_max=q_max, min_rel_height=0.06, max_peaks=22)
    comb_peaks = (
        find_prominent_peaks_1d(q_grid_pred, bragg_comb, q_max=q_max, min_rel_height=0.03, max_peaks=36)
        if bragg_comb is not None
        else find_prominent_peaks_1d(q_grid_pred, pred_intensity, q_max=q_max, min_rel_height=0.03, max_peaks=32)
    )

    unexplained_obs_q: list[float] = []
    matched_shifts: list[float] = []
    for oq, _ in obs_peaks:
        if comb_peaks:
            dists = [abs(oq - cq) for cq, _ in comb_peaks]
            min_d = min(dists)
            if min_d <= match_tol_q:
                matched_shifts.append(min_d)
            else:
                unexplained_obs_q.append(oq)
        else:
            unexplained_obs_q.append(oq)

    spurious_pred_q: list[float] = []
    for pq, ph in pred_peaks:
        if ph < 0.15:
            continue
        if not obs_peaks or min(abs(pq - oq) for oq, _ in obs_peaks) > match_tol_q * 1.25:
            spurious_pred_q.append(pq)

    peak_recall = (
        float(len(obs_peaks) - len(unexplained_obs_q)) / float(len(obs_peaks))
        if obs_peaks
        else 0.0
    )
 # Dedicated low-Q prominent peak recall (first 8 observed peaks in Q <= 2.2 A^-1):
 # directly catches wrong Z (cell too small -> misses lowest-Q reflections) and centering errors.
    low_q_obs = [oq for oq, _ in obs_peaks if oq <= 2.20][:8]
    if not low_q_obs:
        low_q_obs = [oq for oq, _ in obs_peaks[:5]]
    unexplained_set = set(unexplained_obs_q)
    low_q_matched = sum(1 for oq in low_q_obs if oq not in unexplained_set)
    low_q_peak_recall = float(low_q_matched) / float(len(low_q_obs)) if low_q_obs else 0.0
    low_q_shift_mae = float(np.mean(matched_shifts[:5])) if matched_shifts else 0.10

    return {
        "n_obs_peaks": len(obs_peaks),
        "peak_recall": round(peak_recall, 4),
        "low_q_peak_recall": round(low_q_peak_recall, 4),
        "low_q_shift_mae": round(low_q_shift_mae, 4),
        "unexplained_obs_peaks_Q": unexplained_obs_q[:6],
        "spurious_pred_peaks_Q": spurious_pred_q[:6],
    }


def classify_hypothesis_regime(
    *,
    n_candidates: int,
    best_rwp: float | None,
    best_cosine: float | None,
    best_r_pos: float | None,
    extinction_violation: float | None,
    unexplained_peaks: list[float],
    spurious_peaks: list[float] | None = None,
    best_bond_strain: float | None = None,
    best_clash_score: float | None = None,
    warmstart_stage: int = 0,
    stagnation_rounds: int = 0,
) -> tuple[str, str]:
    """Classify a hypothesis into an actionable crystallographic regime + recommendation."""
    if n_candidates == 0 or best_rwp is None:
        return "unexplored", "generate initial structure ensemble"
    cos_v = best_cosine if best_cosine is not None else 0.0
    r_pos_v = best_r_pos if best_r_pos is not None else best_rwp
    ext_v = extinction_violation if extinction_violation is not None else 0.0
    spurious_v = spurious_peaks or []
    stereochem_ok = (best_bond_strain is None or best_bond_strain <= 0.035) and (
        best_clash_score is None or best_clash_score <= 0.080
    )

    if stereochem_ok and (
        (best_rwp <= 0.36 and cos_v >= 0.80)
        or (r_pos_v <= 0.065 and cos_v >= 0.75 and ext_v < 0.08 and best_rwp <= 0.42)
    ):
        return (
            "converged_high_confidence",
            "diffraction pattern & stereochemistry strongly aligned; perform final Rietveld refinement or finish",
        )
    if ext_v >= 0.22 or (ext_v >= 0.14 and len(unexplained_peaks) >= 4):
        return (
            "extinction_or_centering_conflict",
            "observed low-Q peaks violate current space-group extinctions or unit-cell volume; mutate SG (subgroup / extinction variant) or adjust Z",
        )
    if r_pos_v <= 0.20 and best_rwp >= 0.28:
        if len(spurious_v) >= 3 and (warmstart_stage >= 1 or stagnation_rounds >= 1):
            return (
                "lattice_locked_conformation_mismatch",
                "unit cell matches peak positions but candidate predicts extra reflections in silent windows; test higher-extinction SG/supergroup or special Wyckoff site",
            )
        if warmstart_stage >= 2 or stagnation_rounds >= 2:
            return (
                "lattice_locked_conformation_mismatch",
                "unit cell is locked (low r_pos) but conformation resampling plateaued; toggle Wyckoff site symmetry, run fine torsional basin hopping, or test extinction-variant SG",
            )
        return (
            "lattice_locked_conformation_mismatch",
            "Bragg peak positions match well (low r_pos) but relative intensities disagree; use anchor_lattice warm-start resampling, torsional basin hopping, or toggle Wyckoff site",
        )
    if n_candidates < 8:
        return (
            "under_sampled",
            "promising hypothesis with limited sample coverage; run Pawley stage-1 and anchored generation",
        )
    return (
        "moderate_misfit",
        "refine top candidates with Stage-2 Rietveld or explore adjacent Wyckoff/SG hypothesis",
    )
