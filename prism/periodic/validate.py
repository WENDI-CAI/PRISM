"""Hard invariants every stored SALA 2.0 record must satisfy."""

from __future__ import annotations

import numpy as np

from prism.periodic.symops import DEN


class InvariantError(ValueError):
    pass


def validate_record(rec: dict, tol: float = 1e-4) -> None:
    """Raise :class:`InvariantError` when a record is internally inconsistent.

 * every full-cell atom equals ``op(rep) + shift`` of its orbit exactly,
 * orbit multiplicities sum to the number of atoms and divide |G|,
 * representatives are fixed by |G|/mult operations (their stabilizer),
 and the free basis spans the stabilizer's common +1 eigenspace,
 * no two atoms coincide, bonded pairs have physical lengths.
 """

    rot = rec["ops_rot"].astype(np.float64)
    trans = rec["ops_trans"].astype(np.float64) / DEN
    lattice = rec["lattice"]
    rep = rec["orbit_rep_frac"][rec["atom_orbit"]]
    op = rec["atom_op"].astype(np.int64)
    image = np.einsum("nj,nij->ni", rep, rot[op]) + trans[op] + rec["atom_shift"]
    err = np.abs(image - rec["atom_frac"]).max() if len(image) else 0.0
    if err > tol:
        raise InvariantError(f"orbit reconstruction error {err:.2e}")
    n_orbit = len(rec["orbit_z"])
    counts = np.bincount(rec["atom_orbit"], minlength=n_orbit)
    if not np.array_equal(counts, rec["orbit_mult"]):
        raise InvariantError("orbit multiplicities do not match atom counts")
    g = len(rot)
    if np.any(g % rec["orbit_mult"] != 0):
        raise InvariantError("multiplicity does not divide the group order")
    if not np.array_equal(rec["orbit_z"][rec["atom_orbit"]], rec["atom_z"]):
        raise InvariantError("atom element differs from its orbit")
    for o in range(n_orbit):
        r = rec["orbit_rep_frac"][o]
        imgs = r @ np.transpose(rot, (0, 2, 1)) + trans
        delta = imgs - r
        delta -= np.round(delta)
        fixed = np.flatnonzero(np.abs(delta).max(axis=-1) < 1e-6)
        if len(fixed) * int(rec["orbit_mult"][o]) != g:
            raise InvariantError(f"orbit {o}: stabilizer order {len(fixed)} inconsistent with multiplicity")
        dof = int(rec["orbit_dof"][o])
        basis = rec["orbit_basis"][o, :dof].astype(np.float64)
        for k in fixed:
            if dof and np.abs(basis @ rot[k].T - basis).max() > 1e-5:
                raise InvariantError(f"orbit {o}: basis not invariant under stabilizer")
        expect = 3 - np.linalg.matrix_rank(np.concatenate([rot[k].T - np.eye(3) for k in fixed], axis=1).T, tol=1e-6) if len(fixed) > 1 else 3
        if expect != dof:
            raise InvariantError(f"orbit {o}: dof {dof} != {expect}")
    if len(rec["atom_frac"]) > 1:
        from prism.periodic.graph import periodic_pairs

        pairs = periodic_pairs(rec["atom_frac"], lattice, 0.5)
        if pairs:
            raise InvariantError(f"{len(pairs)} atom pairs closer than 0.5 Å")
    if rec["edge_index"].size:
        i, j = rec["edge_index"].astype(np.int64)
        vec = (rec["atom_frac"][j] + rec["edge_shift"] - rec["atom_frac"][i]) @ lattice
        d = np.linalg.norm(vec, axis=-1)
        if d.min() < 0.5 or d.max() > 4.5:
            raise InvariantError(f"bond length out of range [{d.min():.2f}, {d.max():.2f}]")
 # undirected storage: every edge has its reverse
        fwd = {(a, b, *s) for a, b, s in zip(i, j, rec["edge_shift"].astype(np.int64).tolist())}
        for a, b, s in zip(i, j, rec["edge_shift"].astype(np.int64).tolist()):
            if (b, a, -s[0], -s[1], -s[2]) not in fwd:
                raise InvariantError("edge without reverse")
