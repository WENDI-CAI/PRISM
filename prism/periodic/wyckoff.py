"""Wyckoff bookkeeping: site point groups, letters and connected ASU charts."""

from __future__ import annotations

from collections import deque

import numpy as np

from prism.periodic.orbits import CellIndex, FullCell, Orbit
from prism.periodic.symops import (
    coset_representatives,
    fixed_subspace,
    ops_as_float,
    site_stabilizer,
)

# 32 crystallographic point groups keyed by (order, sorted rotation-type counts)
# rotation type = (det, trace): identity (1,3), 2-fold (1,-1), 3 (1,0), 4 (1,1),
# 6 (1,2), inversion (-1,-3), mirror (-1,1), -3 (-1,0), -4 (-1,-1), -6 (-1,-2).
_POINT_GROUPS = [
    "1", "-1", "2", "m", "2/m", "222", "mm2", "mmm", "4", "-4", "4/m", "422",
    "4mm", "-42m", "4/mmm", "3", "-3", "32", "3m", "-3m", "6", "-6", "6/m",
    "622", "6mm", "-6m2", "6/mmm", "23", "m-3", "432", "-43m", "m-3m",
]
POINT_GROUP_INDEX = {name: i for i, name in enumerate(_POINT_GROUPS)}

_SIGNATURES = {
 # (n1,n-1,n2,nm,n3,n-3,n4,n-4,n6,n-6) -> symbol
    (1, 0, 0, 0, 0, 0, 0, 0, 0, 0): "1",
    (1, 1, 0, 0, 0, 0, 0, 0, 0, 0): "-1",
    (1, 0, 1, 0, 0, 0, 0, 0, 0, 0): "2",
    (1, 0, 0, 1, 0, 0, 0, 0, 0, 0): "m",
    (1, 1, 1, 1, 0, 0, 0, 0, 0, 0): "2/m",
    (1, 0, 3, 0, 0, 0, 0, 0, 0, 0): "222",
    (1, 0, 1, 2, 0, 0, 0, 0, 0, 0): "mm2",
    (1, 1, 3, 3, 0, 0, 0, 0, 0, 0): "mmm",
    (1, 0, 1, 0, 0, 0, 2, 0, 0, 0): "4",
    (1, 0, 1, 0, 0, 0, 0, 2, 0, 0): "-4",
    (1, 1, 1, 1, 0, 0, 2, 2, 0, 0): "4/m",
    (1, 0, 5, 0, 0, 0, 2, 0, 0, 0): "422",
    (1, 0, 1, 4, 0, 0, 2, 0, 0, 0): "4mm",
    (1, 0, 3, 2, 0, 0, 0, 2, 0, 0): "-42m",
    (1, 1, 5, 5, 0, 0, 2, 2, 0, 0): "4/mmm",
    (1, 0, 0, 0, 2, 0, 0, 0, 0, 0): "3",
    (1, 1, 0, 0, 2, 2, 0, 0, 0, 0): "-3",
    (1, 0, 3, 0, 2, 0, 0, 0, 0, 0): "32",
    (1, 0, 0, 3, 2, 0, 0, 0, 0, 0): "3m",
    (1, 1, 3, 3, 2, 2, 0, 0, 0, 0): "-3m",
    (1, 0, 1, 0, 2, 0, 0, 0, 2, 0): "6",
    (1, 0, 0, 1, 2, 0, 0, 0, 0, 2): "-6",
    (1, 1, 1, 1, 2, 2, 0, 0, 2, 2): "6/m",
    (1, 0, 7, 0, 2, 0, 0, 0, 2, 0): "622",
    (1, 0, 1, 6, 2, 0, 0, 0, 2, 0): "6mm",
    (1, 0, 3, 4, 2, 0, 0, 0, 0, 2): "-6m2",
    (1, 1, 7, 7, 2, 2, 0, 0, 2, 2): "6/mmm",
    (1, 0, 3, 0, 8, 0, 0, 0, 0, 0): "23",
    (1, 1, 3, 3, 8, 8, 0, 0, 0, 0): "m-3",
    (1, 0, 9, 0, 8, 0, 6, 0, 0, 0): "432",
    (1, 0, 3, 6, 8, 0, 0, 6, 0, 0): "-43m",
    (1, 1, 9, 9, 8, 8, 6, 6, 0, 0): "m-3m",
}

_TYPE_INDEX = {(1, 3): 0, (-1, -3): 1, (1, -1): 2, (-1, 1): 3, (1, 0): 4, (-1, 0): 5, (1, 1): 6, (-1, -1): 7, (1, 2): 8, (-1, -2): 9}


def site_point_group(rotations: np.ndarray) -> str:
    counts = [0] * 10
    for r in {r.astype(np.int64).tobytes(): r for r in rotations}.values():
        key = (int(round(np.linalg.det(r))), int(np.trace(r)))
        counts[_TYPE_INDEX[key]] += 1
    return _SIGNATURES.get(tuple(counts), "?")


def rebuild_orbit(rep: np.ndarray, element: str, template: Orbit, rotations, translations, lattice) -> Orbit:
    stab = site_stabilizer(rep, rotations, translations, lattice, 1e-3)
    if len(stab) == 0:
        stab = np.array([0])
    return Orbit(
        element=element,
        mass=template.mass,
        rep_frac=rep.copy(),
        stabilizer=stab,
        coset_ops=coset_representatives(stab, rotations, translations),
        basis=fixed_subspace(rotations[stab]),
        labels=list(template.labels),
        occupancy=template.occupancy,
        snapped_distance=template.snapped_distance,
        source_index=template.source_index,
    )


def assign_images(cell: FullCell, rotations, translations, lattice) -> tuple[np.ndarray, np.ndarray]:
    """Recompute ``(atom_op, atom_shift)`` so that frac = op(rep) + shift."""

    rf, tf = ops_as_float(rotations, translations)
    index = CellIndex(cell.atom_frac, lattice)
    atom_op = -np.ones(len(cell.atom_frac), dtype=np.int64)
    atom_shift = np.zeros((len(cell.atom_frac), 3), dtype=np.int64)
    for o, orbit in enumerate(cell.orbits):
        for g in orbit.coset_ops:
            image = orbit.rep_frac @ rf[g].T + tf[g]
            idx, shift = index.match(image[None], tol=0.05)
            a = int(idx[0])
            if a < 0 or cell.atom_orbit[a] != o:
                raise ValueError("orbit image does not match a full-cell atom")
            atom_op[a] = g
            atom_shift[a] = -shift[0]  # frac[a] = image + (-shift)
    if (atom_op < 0).any():
        raise ValueError("full-cell atom without orbit image")
    return atom_op, atom_shift


def choose_connected_representatives(cell: FullCell, heavy: np.ndarray, edge_index, edge_shift, rotations, translations, lattice):
    """Pick orbit representatives forming bond-connected ASU fragments.

 BFS over the periodic graph: whenever a chosen representative bonds to an
 atom of a not-yet-represented orbit, that atom (at its unwrapped position
 next to the representative) becomes the new representative. Returns new
 orbits and the per-atom (op, shift) tables; H atoms are ignored.
 """

    n = len(cell.atom_frac)
    adjacency: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n)]
    for (i, j), s in zip(edge_index.T, edge_shift):
        if heavy[i] and heavy[j]:
            adjacency[int(i)].append((int(j), s))
    n_orbits = len(cell.orbits)
    new_rep: list[np.ndarray | None] = [None] * n_orbits
    first_atom = {}
    for a in range(n):
        first_atom.setdefault(int(cell.atom_orbit[a]), a)
    for start_orbit in range(n_orbits):
        if new_rep[start_orbit] is not None or not heavy[first_atom[start_orbit]]:
            continue
        a0 = first_atom[start_orbit]
 # keep the listed representative position of the starting orbit
        new_rep[start_orbit] = cell.orbits[start_orbit].rep_frac.copy()
        offset0 = new_rep[start_orbit] - cell.atom_frac[a0]
        queue = deque([(a0, offset0)])
        visited = {a0}
        while queue:
            a, off = queue.popleft()
            pos_a = cell.atom_frac[a] + off
            for b, s in adjacency[a]:
                if b in visited:
                    continue
                ob = int(cell.atom_orbit[b])
                if new_rep[ob] is not None:
                    continue
                pos_b = cell.atom_frac[b] + s + np.round(off)
 # make it contiguous with a exactly
                pos_b = cell.atom_frac[b] + s + (pos_a - cell.atom_frac[a])
                new_rep[ob] = pos_b
                visited.add(b)
                queue.append((b, pos_b - cell.atom_frac[b]))
    orbits = []
    for o, orbit in enumerate(cell.orbits):
        rep = new_rep[o] if new_rep[o] is not None else orbit.rep_frac
        orbits.append(rebuild_orbit(np.asarray(rep, dtype=np.float64), orbit.element, orbit, rotations, translations, lattice))
    rebuilt = FullCell(
        orbits=orbits,
        atom_orbit=cell.atom_orbit,
        atom_op=cell.atom_op,
        atom_frac=cell.atom_frac,
        atom_shift=cell.atom_shift,
        label_to_atom=cell.label_to_atom,
        conflicts=[],
    )
    atom_op, atom_shift = assign_images(rebuilt, rotations, translations, lattice)
    rebuilt.atom_op = atom_op
    rebuilt.atom_shift = atom_shift
    return rebuilt


def wyckoff_letters(cell: FullCell, lattice: np.ndarray, sg_number: int, heavy: np.ndarray):
    """Wyckoff letters per orbit from spglib (None when its group differs)."""

    try:
        import spglib

        z = np.array([hash(o.element) % 1000 + 1 for o in cell.orbits])[cell.atom_orbit]
        mask = heavy if heavy.any() else np.ones(len(z), dtype=bool)
        dataset = spglib.get_symmetry_dataset((lattice, np.mod(cell.atom_frac[mask], 1.0), z[mask]), symprec=1e-3)
        if dataset is None or int(dataset.number) != int(sg_number):
            return None
        letters = [None] * len(cell.orbits)
        atoms = np.flatnonzero(mask)
        for k, a in enumerate(atoms):
            o = int(cell.atom_orbit[a])
            if letters[o] is None:
                letters[o] = f"{len(cell.orbits[o].coset_ops)}{dataset.wyckoffs[k]}"
        return letters
    except Exception:
        return None
