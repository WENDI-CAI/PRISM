"""Unique full-cell expansion with exact Wyckoff orbits.

Given cleaned asymmetric sites, the explicit operations and the lattice, this
module

* merges symmetry-generated duplicates (CSD exports list generated atoms with
 suffixed labels to display polymeric connectivity),
* detects special positions, snaps them onto the exact site-symmetry element
 and records the stabilizer, multiplicity and free-parameter basis, and
* returns every unique full-cell atom as ``(orbit, coset operation, shift)`` so
 later stages can map CIF bond labels/symmetry codes onto periodic edges.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from prism.periodic.symops import (
    coset_representatives,
    fixed_subspace,
    ops_as_float,
    project_to_site,
    site_stabilizer,
    wrap_delta,
)


@dataclass
class Orbit:
    element: str
    mass: int
    rep_frac: np.ndarray  # snapped representative coordinate
    stabilizer: np.ndarray  # op indices fixing rep
    coset_ops: list[int]  # op index per orbit image (first is identity)
    basis: np.ndarray  # [dof, 3] fractional free directions (orthonormal, Euclidean)
    labels: list[str] = field(default_factory=list)  # primary label first
    occupancy: float | None = None
    snapped_distance: float = 0.0
    source_index: int = -1

    @property
    def multiplicity(self) -> int:
        return len(self.coset_ops)

    @property
    def dof(self) -> int:
        return int(self.basis.shape[0])


@dataclass
class FullCell:
    orbits: list[Orbit]
    atom_orbit: np.ndarray  # [N]
    atom_op: np.ndarray  # [N] operation index
    atom_frac: np.ndarray  # [N,3] unwrapped operation images
    atom_shift: np.ndarray  # [N,3] int: frac = op(rep) + shift
    label_to_atom: dict[str, tuple[int, np.ndarray]]  # label -> (atom, shift of the listed position)
    conflicts: list[tuple[int, int, float]]  # unresolved close pairs (atom_i, atom_j, distance)
    duplicate_count: int = 0
    near_duplicate_count: int = 0
    substitutional: int = 0


def periodic_min_distance(query: np.ndarray, frac: np.ndarray, lattice: np.ndarray):
    """Closest-image distances from one fractional point to many."""

    delta = wrap_delta(frac - query[None, :])
 # check neighbouring images to be exact for oblique cells
    best = np.full(len(frac), np.inf)
    best_shift = np.zeros((len(frac), 3))
    for shift in _NEIGHBOR_SHIFTS:
        d = np.linalg.norm((delta + shift) @ lattice, axis=-1)
        better = d < best
        best = np.where(better, d, best)
        best_shift[better] = shift
    return best, delta + best_shift


_NEIGHBOR_SHIFTS = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.float64)


def expand_sites(
    elements: list[str],
    masses: list[int],
    fracs: list[np.ndarray],
    labels: list[str],
    occupancies: list[float | None],
    rotations: np.ndarray,
    translations: np.ndarray,
    lattice: np.ndarray,
    *,
    special_tol: float = 0.20,
    snap_tol: float = 0.45,
    duplicate_tol: float = 0.10,
    conflict_tol: float = 0.70,
) -> FullCell:
    """Build exact orbits and the unique full cell.

 special_tol: images of a site closer than this (Å) are the same position
 (rounding of special coordinates, e.g. 0.6667).
 snap_tol: images closer than this are snapped onto the special position
 but the snap is flagged (half-occupied atoms straddling an element).
 duplicate_tol: a site this close to an existing image with the same
 element is a listed duplicate (CSD-generated atom).
 conflict_tol: closer pairs that are not duplicates are unresolved
 disorder conflicts reported to the caller.
 """

    rf, tf = ops_as_float(rotations, translations)
    orbits: list[Orbit] = []
    atom_orbit: list[int] = []
    atom_op: list[int] = []
    atom_frac: list[np.ndarray] = []
    atom_shift: list[np.ndarray] = []
    label_to_atom: dict[str, tuple[int, np.ndarray]] = {}
    conflicts: list[tuple[int, int, float]] = []
    dup = near = subst = 0

 # one toroidal KD-tree over every operation image of every listed site:
 # a site is a duplicate of an earlier orbit iff it lies near one of that
 # orbit's images (verified exactly against the orbit's atoms below)
    from scipy.spatial import cKDTree

    n_sites = len(fracs)
    n_ops = len(rf)
    site_frac = np.stack([np.asarray(f, dtype=np.float64) for f in fracs]) if n_sites else np.zeros((0, 3))
    images = np.einsum("sk,gjk->sgj", site_frac, rf) + tf[None]
    images = np.mod(images, 1.0).reshape(-1, 3)
    images[images >= 1.0] = 0.0
    tree = cKDTree(images, boxsize=1.0) if n_sites else None
    spectral = float(np.linalg.norm(np.linalg.inv(lattice), 2))
    search = spectral * (duplicate_tol * 2.5 + snap_tol)
    orbit_of_site = -np.ones(n_sites, dtype=np.int64)
    first_atom_of_orbit: list[int] = []

    for idx, (el, mass, f, lab, occ) in enumerate(zip(elements, masses, fracs, labels, occupancies)):
        f = np.asarray(f, dtype=np.float64)
        if orbits:
            query = np.mod(f, 1.0)
            query[query >= 1.0] = 0.0
            hits = tree.query_ball_point(query, r=min(search, 0.49))
            earlier = sorted({int(orbit_of_site[h // n_ops]) for h in hits if h // n_ops < idx and orbit_of_site[h // n_ops] >= 0})
            best = (np.inf, -1)
            for o in earlier:
                start = first_atom_of_orbit[o]
                members = np.arange(start, start + orbits[o].multiplicity)
                dist, _ = periodic_min_distance(f, np.stack([atom_frac[m] for m in members]), lattice)
                k = int(np.argmin(dist))
                if dist[k] < best[0]:
                    best = (float(dist[k]), int(members[k]))
            dmin, j = best
            if j >= 0 and (dmin <= duplicate_tol or (dmin <= duplicate_tol * 2.5 and orbits[atom_orbit[j]].element == el)):
                o = atom_orbit[j]
                if dmin <= duplicate_tol:
                    if orbits[o].element == el:
                        dup += 1
                    else:
                        subst += 1
                else:
                    near += 1
                orbits[o].labels.append(lab)
                shift = np.round(f - atom_frac[j]).astype(np.int64)
                label_to_atom.setdefault(lab, (j, shift))
                orbit_of_site[idx] = o
                continue

        stab = site_stabilizer(f, rotations, translations, lattice, special_tol)
        snapped = 0.0
        if len(stab) > 1:
            g = project_to_site(f, stab, rotations, translations)
            snapped = float(np.linalg.norm(wrap_delta(g - f) @ lattice))
            f = g
        else:
            wide = site_stabilizer(f, rotations, translations, lattice, snap_tol)
            if len(wide) > 1:
 # straddling a symmetry element: snap and report the shift
                g = project_to_site(f, wide, rotations, translations)
                snapped = float(np.linalg.norm(wrap_delta(g - f) @ lattice))
                f = g
                stab = site_stabilizer(f, rotations, translations, lattice, 1e-3 + special_tol / 4)
 # the subgroup must be exact after snapping
        stab = site_stabilizer(f, rotations, translations, lattice, 1e-3)
        if len(stab) == 0:
            stab = np.array([0])
        cosets = coset_representatives(stab, rotations, translations)
        basis = fixed_subspace(rotations[stab])
        orbit_id = len(orbits)
        orbit_of_site[idx] = orbit_id
        first_atom_of_orbit.append(len(atom_frac))
        orbits.append(
            Orbit(
                element=el,
                mass=mass,
                rep_frac=f.copy(),
                stabilizer=stab,
                coset_ops=cosets,
                basis=basis,
                labels=[lab],
                occupancy=occ,
                snapped_distance=snapped,
                source_index=idx,
            )
        )
        first_atom = len(atom_frac)
        for g in cosets:
            image = f @ rf[g].T + tf[g]
 # Keep the exact operation image as the atom state. Periodic
 # lookup keys above are canonicalized only inside the KD-tree.
            atom_orbit.append(orbit_id)
            atom_op.append(g)
            atom_frac.append(image)
            atom_shift.append(np.zeros(3, dtype=np.int64))
        label_to_atom.setdefault(lab, (first_atom, -atom_shift[first_atom]))

    frac_arr = np.asarray(atom_frac, dtype=np.float64).reshape(-1, 3)
    if len(frac_arr) > 1:
        from prism.periodic.graph import periodic_pairs

        for i, j, _, d in periodic_pairs(frac_arr, lattice, conflict_tol):
            conflicts.append((i, j, d))
    return FullCell(
        orbits=orbits,
        atom_orbit=np.asarray(atom_orbit, dtype=np.int64),
        atom_op=np.asarray(atom_op, dtype=np.int64),
        atom_frac=frac_arr,
        atom_shift=np.asarray(atom_shift, dtype=np.int64).reshape(-1, 3),
        label_to_atom=label_to_atom,
        conflicts=conflicts,
        duplicate_count=dup,
        near_duplicate_count=near,
        substitutional=subst,
    )


class CellIndex:
    """Toroidal KD-tree over wrapped fractional positions for exact matching.

 A matching position has ~zero fractional distance, so the toroidal
 nearest neighbour is the true match even in oblique cells; the Cartesian
 distance is verified afterwards.
 """

    def __init__(self, cell_frac: np.ndarray, lattice: np.ndarray):
        from scipy.spatial import cKDTree

        self.frac = np.asarray(cell_frac, dtype=np.float64)
        wrapped = np.mod(self.frac, 1.0)
        wrapped[wrapped >= 1.0] = 0.0
        self.lattice = lattice
        self.tree = cKDTree(wrapped, boxsize=1.0) if len(wrapped) else None

    def match(self, positions: np.ndarray, tol: float = 0.25):
        """Vectorized: returns ``(index[M], shift[M,3])``; index -1 if unmatched."""

        positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))
        if self.tree is None:
            return -np.ones(len(positions), dtype=np.int64), np.zeros((len(positions), 3), dtype=np.int64)
        wrapped = np.mod(positions, 1.0)
        wrapped[wrapped >= 1.0] = 0.0
        _, idx = self.tree.query(wrapped, k=1)
        idx = np.asarray(idx, dtype=np.int64)
        delta = positions - self.frac[idx]
        shift = np.round(delta)
        dist = np.linalg.norm((delta - shift) @ self.lattice, axis=-1)
        idx = np.where(dist <= tol, idx, -1)
        return idx, shift.astype(np.int64)


def match_position(frac: np.ndarray, cell_frac: np.ndarray, lattice: np.ndarray, tol: float = 0.25):
    """Return ``(atom index, integer shift)`` with ``frac ≈ cell_frac[i] + shift``."""

    dist, _ = periodic_min_distance(frac, cell_frac, lattice)
    j = int(np.argmin(dist))
    if dist[j] > tol:
        return None, None
    return j, np.round(frac - cell_frac[j]).astype(np.int64)
