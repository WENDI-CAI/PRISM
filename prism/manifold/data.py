"""SALA 2.0 data contract: periodic-crystal records -> padded training batches.

Conventions
-----------
* Row-vector fractional coordinates, ``x = f @ A``, operations ``f -> f R^T + t``.
* Each heavy-atom *orbit* r has a representative ``rep_r``, an anchor ``a_r``
 on its site-symmetry element and an orthonormal fractional basis ``B_r``
 (``dof_r`` rows) of the free directions. General positions use
 ``a = 0, B = I`` so the state reduces exactly to SALA 1.0's Cartesian ASU.
* Full-cell atoms use the *raw* convention ``f_i = op_i(rep_{orbit_i})`` (no
 wrapping) and periodic bonds ``(i, j, s)`` carry shifts in that convention:
 the bond vector is ``(f_j + s - f_i) @ A``.

Symmetry augmentation picks, per bond-connected ASU fragment, another
symmetry-equivalent representative set; anchors, bases, operation indices and
bond shifts are re-derived exactly, so special positions are handled too.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache
import bisect
import hashlib
import os
import pickle
import random
from collections import OrderedDict

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

DEN = 24
CATEGORIES = [
    "molecular_organic",
    "molecular_salt",
    "molecular_metal",
    "coordination_polymer_1d",
    "coordination_polymer_2d",
    "mof",
    "covalent_polymer_1d",
    "cof_2d",
    "cof_3d",
    "inorganic_chain",
    "inorganic_layer",
    "inorganic_framework",
    "perovskite",
    "hybrid_perovskite",
]
CATEGORY_INDEX = {c: i for i, c in enumerate(CATEGORIES)}
NH_UNKNOWN = 5
MAX_HOPS = 8  # hop ids 0..MAX_HOPS, MAX_HOPS+1 = farther / disconnected


# ---------------------------------------------------------------------------
# Lattice template from explicit operations (works for any setting)
# ---------------------------------------------------------------------------


def _rotation_key(rot: np.ndarray) -> bytes:
    value = np.asarray(rot)
    if value.ndim != 3 or value.shape[1:] != (3, 3) or not len(value):
        raise ValueError("symmetry rotations must have shape [G,3,3] with G>0")
    if not np.isfinite(value).all() or not np.equal(value, np.rint(value)).all():
        raise ValueError("symmetry rotations must contain finite integers")
    return value.astype(np.int64).tobytes()


@lru_cache(maxsize=2048)
def _validate_template_metric_cached(sg_number: int, template: int, rotation_key: bytes) -> int:
    """Exact R^T G R = G on a basis spanning every allowed template metric.

 Checking one measured cell is insufficient: accidental extra symmetry can
 hide an incompatible operation setting. Integer Gram bases also avoid a
 tolerance decision or dependence on noisy atom/lattice coordinates.
 """
    from prism.core.lattice_manifold import LatticeTemplate as T, resolve_lattice_template

    resolve_lattice_template(torch.tensor([sg_number]), torch.tensor([template]))
    rotations = np.frombuffer(rotation_key, dtype=np.int64).reshape(-1, 3, 3)
    diagonal = np.zeros((3, 3, 3), dtype=np.int64)
    diagonal[np.arange(3), np.arange(3), np.arange(3)] = 1
    if template in (T.TRICLINIC, T.MONOCLINIC_A, T.MONOCLINIC_B, T.MONOCLINIC_C):
        axes = {T.TRICLINIC: [(0, 1), (0, 2), (1, 2)],
                T.MONOCLINIC_A: [(1, 2)], T.MONOCLINIC_B: [(0, 2)],
                T.MONOCLINIC_C: [(0, 1)]}[template]
        extra = np.zeros((len(axes), 3, 3), dtype=np.int64)
        for k, (i, j) in enumerate(axes):
            extra[k, i, j] = extra[k, j, i] = 1
        bases = np.concatenate((diagonal, extra))
    elif template == T.ORTHORHOMBIC:
        bases = diagonal
    elif template == T.TETRAGONAL:
        bases = np.stack((diagonal[0] + diagonal[1], diagonal[2]))
    elif template in (T.TRIGONAL_HEX, T.HEXAGONAL):
        bases = np.stack((np.array([[2, -1, 0], [-1, 2, 0], [0, 0, 0]]), diagonal[2]))
    elif template == T.RHOMBOHEDRAL:
        bases = np.stack((np.eye(3, dtype=np.int64), np.ones((3, 3), dtype=np.int64) - np.eye(3, dtype=np.int64)))
    else:  # cubic; template/space-group compatibility was validated above
        bases = np.eye(3, dtype=np.int64)[None]
    transformed = rotations[:, None].swapaxes(-1, -2) @ bases[None] @ rotations[:, None]
    if not np.array_equal(transformed, np.broadcast_to(bases, transformed.shape)):
        raise ValueError(
            f"nonstandard operation setting is incompatible with lattice template {template} "
            f"for space group {sg_number}; a complete crystallographic basis change is required"
        )
    return template


def validate_template_operations(rot: np.ndarray, sg_number: int, template: int) -> int:
    """Validate an explicit index/template assignment; cache immutable metadata."""
    return _validate_template_metric_cached(int(sg_number), int(template), _rotation_key(rot))


def template_from_ops(rot: np.ndarray, sg_number: int, trans: np.ndarray | None = None) -> int:
    """Find a template whose entire metric family respects the supplied setting.

 Translations do not constrain the lattice metric. Unsupported nonstandard
 settings are rejected without modifying coordinates, symmetry or bonds.
 """
    return _template_from_ops_cached(_rotation_key(rot), int(sg_number))


@lru_cache(maxsize=2048)
def _template_from_ops_cached(rotation_key: bytes, sg_number: int) -> int:
    from prism.core.lattice_manifold import LatticeTemplate as T

    rot = np.frombuffer(rotation_key, dtype=np.int64).reshape(-1, 3, 3)

    def accept(template):
        return _validate_template_metric_cached(sg_number, int(template), rotation_key)

    if sg_number <= 2:
        return accept(T.TRICLINIC)
    axes = []
    for r in rot.astype(np.int64):
        proper = r * int(round(np.linalg.det(r)))
        if np.array_equal(proper, np.eye(3, dtype=np.int64)):
            continue
        w, v = np.linalg.eig(proper.astype(np.float64))
        k = int(np.argmin(np.abs(w - 1.0)))
        axis = np.real(v[:, k])
        axis = axis / np.abs(axis).max()
        axes.append((int(np.trace(proper)), np.round(axis, 6)))
    if sg_number <= 15:
        for _, axis in axes:
            hits = np.flatnonzero(np.abs(axis) > 1e-6)
            if len(hits) == 1:
                return accept({0: T.MONOCLINIC_A, 1: T.MONOCLINIC_B, 2: T.MONOCLINIC_C}[int(hits[0])])
        raise ValueError("monoclinic setting with a non-axial unique direction")
    if sg_number <= 74:
        ok = all(len(np.flatnonzero(np.abs(a) > 1e-6)) == 1 for _, a in axes)
        if ok:
            return accept(T.ORTHORHOMBIC)
        raise ValueError("orthorhombic setting with non-axial 2-folds")
    if sg_number <= 142:
        fours = [a for tr, a in axes if tr == 1]
        if fours and all(abs(f[2]) > 0.5 and abs(f[0]) < 1e-6 and abs(f[1]) < 1e-6 for f in fours):
            return accept(T.TETRAGONAL)
        raise ValueError("tetragonal 4-fold not along c")
    if sg_number <= 167:
        threes = [a for tr, a in axes if tr == 0]
        if threes and all(abs(t[0]) < 1e-6 and abs(t[1]) < 1e-6 for t in threes):
            return accept(T.TRIGONAL_HEX)
        if threes and all(np.allclose(np.abs(t), 1.0) for t in threes):
            return accept(T.RHOMBOHEDRAL)
        raise ValueError("unsupported trigonal setting")
    if sg_number <= 194:
        return accept(T.HEXAGONAL)
    return accept(T.CUBIC)


# ---------------------------------------------------------------------------
# Exact operation algebra on integer (R, 24 t) pairs
# ---------------------------------------------------------------------------


class OpTable:
    def __init__(self, rot: np.ndarray, trans24: np.ndarray):
        self.rot = rot.astype(np.int64)
        self.trans = np.mod(trans24.astype(np.int64), DEN)
        self.index = {r.tobytes() + t.tobytes(): k for k, (r, t) in enumerate(zip(self.rot, self.trans))}
        self.inv_rot = np.stack([np.round(np.linalg.inv(r)).astype(np.int64) for r in self.rot])

    def compose_affine(self, r1, t1, r2, t2):
        """(r1,t1) o (r2,t2) with unreduced integer translations (/24)."""

        return r1 @ r2, t2 @ r1.T + t1

    def lookup(self, r: np.ndarray, t24: np.ndarray) -> tuple[int, np.ndarray]:
        """Return (op index k, integer lattice vector m) with (r,t) = op_k + m."""

        reduced = np.mod(t24, DEN)
        k = self.index[r.astype(np.int64).tobytes() + reduced.astype(np.int64).tobytes()]
        m = (t24 - reduced) // DEN
        return k, m.astype(np.int64)

    def apply(self, k: int, frac: np.ndarray) -> np.ndarray:
        return frac @ self.rot[k].T + self.trans[k] / DEN

    @staticmethod
    def keys(rot: np.ndarray, trans24: np.ndarray) -> np.ndarray:
        """Integer key per operation (rotation entries in [-2, 2], t mod 24)."""

        r = rot.reshape(-1, 9).astype(np.int64) + 2
        key = np.zeros(len(r), dtype=np.int64)
        for c in range(9):
            key = key * 5 + r[:, c]
        t = np.mod(trans24.reshape(-1, 3).astype(np.int64), DEN)
        for c in range(3):
            key = key * DEN + t[:, c]
        return key

    def lookup_many(self, r: np.ndarray, t24: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized :meth:`lookup` for ``[M,3,3]`` / ``[M,3]`` affine parts."""

        if not hasattr(self, "_sorted"):
            k = self.keys(self.rot, self.trans)
            order = np.argsort(k)
            self._sorted = (k[order], order)
        sorted_keys, order = self._sorted
        query = self.keys(r, t24)
        pos = np.searchsorted(sorted_keys, query)
        if np.any(pos >= len(sorted_keys)) or np.any(sorted_keys[np.minimum(pos, len(sorted_keys) - 1)] != query):
            raise KeyError("composed operation not in the group")
        k = order[pos]
        m = (t24 - self.trans[k]) // DEN
        return k, m.astype(np.int64)


def _orthonormal_rows(basis: np.ndarray) -> np.ndarray:
    if len(basis) == 0:
        return basis
    q, _ = np.linalg.qr(basis.T)
    return q.T[: len(basis)]


# ---------------------------------------------------------------------------
# Record -> sample
# ---------------------------------------------------------------------------


def _best_unit_cell_fragment_dn(coords: np.ndarray) -> np.ndarray:
    """Return integer lattice shift dn so coords - dn maximizes atoms in [0, 1)^3 without wrapping."""
    if coords.size == 0:
        return np.zeros(3, dtype=np.int64)
    dn = np.zeros(3, dtype=np.int64)
    for axis in range(3):
        x = coords[:, axis]
        xm = float(x.mean())
        cands = np.unique(np.append(np.floor(x).astype(np.int64), int(np.floor(xm))))
        best_d = 0
        best_key = (-1, -1e18)
        for d in cands:
            d_int = int(d)
            xn = x - d_int
            cnt = int(np.sum((xn >= 0.0) & (xn < 1.0)))
            key = (cnt, -abs((xm - d_int) - 0.5))
            if key > best_key:
                best_key = key
                best_d = d_int
        dn[axis] = best_d
    return dn


def asu_fragments(rec: dict) -> np.ndarray:
    """Group orbits whose representatives are directly bonded (raw convention)."""

    n_orbit = len(rec["orbit_z"])
    parent = list(range(n_orbit))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    atom_orbit = rec["atom_orbit"]
    rep_atom = rec["atom_op"] == 0
    if rec["edge_index"].size:
        i, j = rec["edge_index"].astype(np.int64)
        shift = rec["edge_shift"].astype(np.int64)
        raw_shift = shift + rec["atom_shift"][j] - rec["atom_shift"][i]
        direct = rep_atom[i] & rep_atom[j] & ~np.any(raw_shift, axis=1)
        for a, b in zip(i[direct], j[direct]):
            ra, rb = find(int(atom_orbit[a])), find(int(atom_orbit[b]))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(o) for o in range(n_orbit)], dtype=np.int64)


def angle_pairs_from_edges(edge_index: np.ndarray, edge_shift: np.ndarray):
    """1-3 pairs (i, j, s) through a common neighbour k: i-k-j, bond vector
 from i to the j image is (f_j + s - f_i) with s = s_kj - s_ki. Pairs that
 are themselves bonded through the same image are dropped; i < j or, for
 i == j, a nonzero shift (an atom and its own image) once per +-s."""

    if edge_index.size == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 3), dtype=np.int64)
    src, dst = edge_index
    order = np.argsort(src, kind="stable")
    src, dst, shift = src[order], dst[order], edge_shift[order]
    starts = np.searchsorted(src, np.arange(src.max() + 2))
    rows_i, rows_j, rows_s = [], [], []
    for k in range(len(starts) - 1):
        a, b = starts[k], starts[k + 1]
        if b - a < 2:
            continue
        nbr, sh = dst[a:b], shift[a:b]
        ii, jj = np.triu_indices(b - a, 1)
        rows_i.append(nbr[ii])
        rows_j.append(nbr[jj])
        rows_s.append(sh[jj] - sh[ii])
    if not rows_i:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 3), dtype=np.int64)
    i = np.concatenate(rows_i)
    j = np.concatenate(rows_j)
    s = np.concatenate(rows_s)
    negative = (s[:, 0] < 0) | ((s[:, 0] == 0) & ((s[:, 1] < 0) | ((s[:, 1] == 0) & (s[:, 2] < 0))))
    swap = (i > j) | ((i == j) & negative)
    i, j, s = np.where(swap, j, i), np.where(swap, i, j), np.where(swap[:, None], -s, s)
    keep = ~((i == j) & ~np.any(s, axis=1))
    i, j, s = i[keep], j[keep], s[keep]
    bonded = {(int(a), int(b), *map(int, c)) for (a, b), c in zip(edge_index.T, edge_shift)}
    key = np.array([(int(a), int(b), *map(int, c)) not in bonded for a, b, c in zip(i, j, s)], dtype=bool) if len(i) else np.zeros(0, dtype=bool)
    i, j, s = i[key], j[key], s[key]
 # unique (i, j, s)
    if len(i):
        packed = np.unique(np.concatenate([i[:, None], j[:, None], s], axis=1), axis=0)
        return packed[:, :2].T.copy(), packed[:, 2:].copy()
    return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 3), dtype=np.int64)


# Worker-local cache stores only small type arrays, never source records.
_REPAIRED_COMPONENT_TYPE_CACHE: OrderedDict[bytes, np.ndarray] = OrderedDict()


def _component_types_for_sample(rec: dict) -> np.ndarray:
    """Refresh NH-dependent component identity after a verified H overlay.

 The original record/hash remains immutable. Unrepaired records retain their
 stored partition so historical evaluations keep the same conditioning.
 """

    if not (rec.get("chemical_feature_provenance") or {}).get("hydrogen_repaired", False):
        return rec["component_type"].astype(np.int64)

    from prism.periodic.chemistry import component_types
    from prism.periodic.chemical_features import hydrogen_identity_labels

    known = np.asarray(rec["atom_nh_known"], dtype=bool)
    digest = hashlib.sha256()
    for key in ("atom_component", "atom_z", "atom_nh", "atom_nh_known", "edge_index", "component_dim"):
 # Masked legacy numbers are provenance, not model identity.
        value = np.where(known, rec[key], 0) if key == "atom_nh" else rec[key]
        array = np.asarray(value, dtype=np.int64)
        digest.update(key.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    key = digest.digest()
    cached = _REPAIRED_COMPONENT_TYPE_CACHE.get(key)
    if cached is not None:
        _REPAIRED_COMPONENT_TYPE_CACHE.move_to_end(key)
        return cached

 # Full-known labels match the original pipeline before NH is clipped.
    labels = hydrogen_identity_labels(rec["atom_z"], rec["atom_nh"], known)
    types, _ = component_types(rec["atom_component"], labels, rec["edge_index"], rec["component_dim"])
    types.setflags(write=False)
    _REPAIRED_COMPONENT_TYPE_CACHE[key] = types
    if len(_REPAIRED_COMPONENT_TYPE_CACHE) > 16384:
        _REPAIRED_COMPONENT_TYPE_CACHE.popitem(last=False)
    return types


def record_to_sample(rec: dict, *, augment: bool = False, rng: random.Random | None = None, include_angles: bool = True) -> dict:
    """Convert a stored record into numpy arrays for :func:`collate`.

 Applies the raw-convention conversion and optional ASU-fragment symmetry
 augmentation. Optimized collation computes sparse graph metadata on CPU;
 reference contacts are searched in bounded GPU tiles when first needed.
 """

    from prism.periodic.chemical_features import with_unknown_features

    rec = with_unknown_features(rec)
    rng = rng or random
    rot = rec["ops_rot"].astype(np.int64)
    trans24 = rec["ops_trans"].astype(np.int64)
    table = OpTable(rot, trans24)
    sg = int(rec["sg_number"])
    template = rec.get("lattice_template")
    if template is None:
        template = template_from_ops(rot, sg)
    else:
 # A stored index assignment must not bypass the same setting contract.
        template = validate_template_operations(rot, sg, int(template))

    rep = rec["orbit_rep_frac"].astype(np.float64).copy()
    dof = rec["orbit_dof"].astype(np.int64)
    basis = rec["orbit_basis"].astype(np.float64).copy()
    anchor = np.zeros_like(rep)
    for o in range(len(rep)):
        if dof[o] < 3:
            b = basis[o, : dof[o]]
            anchor[o] = rep[o] - (rep[o] @ b.T) @ b if dof[o] else rep[o]
        else:
            basis[o] = np.eye(3)

    atom_orbit = rec["atom_orbit"].astype(np.int64)
    atom_op = rec["atom_op"].astype(np.int64).copy()
 # raw convention: f_raw = op(rep); stored atom_frac = f_raw + atom_shift
    edge_index = rec["edge_index"].astype(np.int64)
    edge_shift = rec["edge_shift"].astype(np.int64)
    if edge_index.size:
        edge_shift = edge_shift + rec["atom_shift"][edge_index[1]].astype(np.int64) - rec["atom_shift"][edge_index[0]].astype(np.int64)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_shift = np.zeros((0, 3), dtype=np.int64)

    if augment and len(rot) > 1:
        frags = asu_fragments(rec)
        atom_m = np.zeros((len(atom_orbit), 3), dtype=np.int64)
        for frag in np.unique(frags):
            orbits = np.flatnonzero(frags == frag)
            g = rng.randrange(len(rot))
            if g == 0:
                continue
            new_rep = rep[orbits] @ rot[g].T + trans24[g] / DEN
 # Keep the exact, unwrapped symmetry image. Integer reduction is
 # applied only to operation-table keys, never to atom coordinates.
            ginv_r = table.inv_rot[g]
            ginv_t = -trans24[g] @ ginv_r.T
            for k, o in enumerate(orbits):
                if dof[o] < 3:
                    anchor[o] = anchor[o] @ rot[g].T + trans24[g] / DEN
                    basis[o, : dof[o]] = _orthonormal_rows(basis[o, : dof[o]] @ rot[g].T.astype(np.float64))
                rep[o] = new_rep[k]
            members = np.flatnonzero(np.isin(atom_orbit, orbits))
            gi = atom_op[members]
            r_h = rot[gi] @ ginv_r  # [M,3,3]
            t_h = np.einsum("j,mij->mi", ginv_t, rot[gi]) + trans24[gi]
            op_k, m = table.lookup_many(r_h, t_h)
            atom_op[members] = op_k
            atom_m[members] = m
        if edge_index.size:
            edge_shift = edge_shift + atom_m[edge_index[1]] - atom_m[edge_index[0]]
    elif not augment and len(rep) > 0:
 # Canonicalize 0D general-position ASU fragments into [0, 1)^3 (maximizing atom count
 # inside [0, 1)^3 without wrapping individual atoms) when and only when the rigid-fragment
 # integer translation leaves edge_shift, anchor, and basis 100% invariant.
        frags = asu_fragments(rec)
        for frag in np.unique(frags):
            orbits = np.flatnonzero(frags == frag)
            if not np.all(dof[orbits] == 3):
                continue
            dn = _best_unit_cell_fragment_dn(rep[orbits])
            if not np.any(dn != 0):
                continue
            members = np.isin(atom_orbit, orbits)
            if edge_index.size:
                atom_dn = np.zeros((len(atom_orbit), 3), dtype=np.int64)
                idx_m = np.flatnonzero(members)
                atom_dn[idx_m] = np.einsum("j,mij->mi", dn, rot[atom_op[idx_m]])
                if np.any(atom_dn[edge_index[1]] != atom_dn[edge_index[0]]):
                    continue
            rep[orbits] = rep[orbits] - dn

    raw_frac = np.einsum("nj,nij->ni", rep[atom_orbit], rot[atom_op].astype(np.float64)) + trans24[atom_op] / DEN
    n = len(atom_orbit)

    lattice = rec["lattice"].astype(np.float64)
    if include_angles:
        angle_pairs, angle_shift = angle_pairs_from_edges(edge_index, edge_shift)
    else:
        angle_pairs, angle_shift = np.zeros((2, 0), dtype=np.int64), np.zeros((0, 3), dtype=np.int64)
 # Keep the historical six-category model embedding: 0,1,2,3,>=4,unknown.
 # Public physical counts remain exact in separate batch fields for PXRD.
    nh_count = np.asarray(rec["atom_nh"], dtype=np.int64)
    nh_known = np.asarray(rec["atom_nh_known"], dtype=bool)
    nh = nh_count.clip(0, 4)
    nh = np.where(rec["atom_nh_known"], nh, NH_UNKNOWN)
    degree = np.bincount(edge_index[0], minlength=n) if edge_index.size else np.zeros(n, dtype=np.int64)
    comp = rec["atom_component"].astype(np.int64)
    comp_type = _component_types_for_sample(rec)
    return {
        "id": rec["id"],
        "sg": sg,
        "template": int(template),
        "category": CATEGORY_INDEX.get(rec.get("category", "molecular_organic"), 0),
        "rot": rot.astype(np.float32),
        "trans": (trans24 / DEN).astype(np.float32),
        "lattice": lattice,
        "orbit_z": rec["orbit_z"].astype(np.int64),
        "orbit_dof": dof,
        "orbit_basis": basis.astype(np.float64),
        "orbit_anchor": anchor,
        "orbit_rep": rep,
        "orbit_mult": rec["orbit_mult"].astype(np.int64),
        "orbit_site_pg": rec["orbit_site_pg"].astype(np.int64).clip(min=0),
        "atom_orbit": atom_orbit,
        "atom_op": atom_op,
        "atom_z": rec["atom_z"].astype(np.int64),
        "atom_nh": nh,
        "atom_nh_count": nh_count.copy(),
        "atom_nh_count_known": nh_known.copy(),
 # Exact complete-identity labels; legacy atom_nh retains clip4/sentinel5.
        "atom_attached_h": np.where(rec["atom_nh_known"], rec["atom_nh"], -1).astype(np.int64),
        "orbit_site_pg_exact": rec["orbit_site_pg"].astype(np.int64),
        "atom_hyb": rec["atom_hyb"].astype(np.int64).clip(0, 4),
        "atom_formal_charge": rec["atom_formal_charge"],
        "atom_formal_charge_known": rec["atom_formal_charge_known"],
        "atom_formal_charge_source": rec["atom_formal_charge_source"],
        "atom_degree": degree.clip(0, 12),
        "atom_component": comp,
        "atom_comp_dim": rec["component_dim"].astype(np.int64)[comp] if n else np.zeros(0, dtype=np.int64),
        "atom_comp_type": comp_type[comp] if n else np.zeros(0, dtype=np.int64),
        "raw_frac": raw_frac,
        "edge_index": edge_index,
        "edge_shift": edge_shift,
 # Augmentation changes image shifts, never the edge ordering.
        "edge_bond_type": rec["edge_bond_type"],
        "edge_bond_type_known": rec["edge_bond_type_known"],
        "edge_bond_type_source": rec["edge_bond_type_source"],
        "angle_pairs": angle_pairs,
        "angle_shift": angle_shift,
    }


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------


@dataclass
class PeriodicBatch:
 # graph level [B]
    sg: Tensor
    template: Tensor
    category: Tensor
    n_atoms: Tensor
    n_orbits: Tensor
    n_ops: Tensor
    lattice: Tensor  # [B,3,3] reference lattice (training) or zeros
    rot: Tensor  # [B,G,3,3]
    trans: Tensor  # [B,G,3]
    op_valid: Tensor  # [B,G]
    polar_basis: Tensor  # [B,3,3] fractional rows spanning directions fixed by all rotations (gauge)
    polar_dof: Tensor  # [B] 3 for P1, 0 for centred groups
 # orbit level (flat) [O]
    orbit_batch: Tensor
    orbit_z: Tensor
    orbit_dof: Tensor
    orbit_basis: Tensor  # [O,3,3] fractional rows (zero rows beyond dof)
    orbit_anchor: Tensor  # [O,3]
    orbit_rep: Tensor  # [O,3] reference representative (training)
    orbit_mult: Tensor
    orbit_site_pg: Tensor
    orbit_slot: Tensor  # [O] position of the orbit within its graph
    orbit_atom: Tensor  # [O] representative atom (identity image) within its graph
 # atom level (padded) [B,N]
    atom_valid: Tensor
    atom_orbit: Tensor  # global orbit index
    atom_op: Tensor
    atom_z: Tensor
    atom_nh: Tensor
    atom_hyb: Tensor
    atom_degree: Tensor
    atom_component: Tensor
    atom_comp_dim: Tensor
    atom_comp_type: Tensor
    ref_frac: Tensor  # [B,N,3] reference raw fractional coordinates (training)
 # edges (flat) [E]
    edge_batch: Tensor
    edge_src: Tensor  # atom index within graph
    edge_dst: Tensor
    edge_shift: Tensor  # [E,3]
 # 1-3 pairs (flat) [A]
    angle_batch: Tensor
    angle_src: Tensor
    angle_dst: Tensor
    angle_shift: Tensor
    ids: list
    cache: dict = None  # per-state GPU caches (hops, contacts, pair features)
    static_cache: dict = None  # source-bound CPU-prepared topology; no geometry
 # Versioned identity inputs preserve legacy clipped/sentinel fields above.
    atom_attached_h: Tensor | None = None  # exact count; -1 means unavailable
    orbit_site_pg_exact: Tensor | None = None  # raw ID, never unknown -> group 1
 # Optional optimized topology, computed by CPU collation after augmentation.
 # CSR stays on CPU; only O*N uint8 rows and sparse <=2-hop pairs are moved.
    graph_csr: tuple | None = None
    graph_rep_atoms: Tensor | None = None  # [B,O], includes rep=0 padding
    graph_rep_hops: Tensor | None = None  # [B,O,N] uint8
    graph_near_pairs: Tensor | None = None  # [3,P]: graph/src/dst, <=2 hops
    atom_formal_charge: Tensor | None = None
    atom_formal_charge_known: Tensor | None = None
    atom_formal_charge_source: Tensor | None = None  # provenance; not embedded
    edge_bond_type: Tensor | None = None
    edge_bond_type_known: Tensor | None = None
    edge_bond_type_source: Tensor | None = None  # provenance; not embedded
 # Exact public NH values and assignment masks; atom_nh retains legacy bins.
 # Unknown raw values remain provenance and must be masked before scattering.
    atom_nh_count: Tensor | None = None
    atom_nh_count_known: Tensor | None = None
 # Optional typed entity metadata, CPU-precomputed after raw augmentation.
    entity_component: Tensor | None = None  # [B,N], global component pool IDs
    entity_instance: Tensor | None = None  # [B,N], physical raw-token instance IDs
    entity_species: Tensor | None = None  # [B,N], typed topochemical equality IDs
    entity_lift: Tensor | None = None  # [B,N,3], raw integer tree lifts
    entity_hnf: Tensor | None = None  # [C,3,3], exact cycle subgroup basis
    entity_rank: Tensor | None = None  # [C], periodic dimension
    entity_component_batch: Tensor | None = None  # [C]
    entity_stats: Tensor | None = None  # [C,124], entities.ENTITY_STAT_NAMES
    entity_component_sizes: Tensor | None = None  # [C]
    entity_instance_sizes: Tensor | None = None  # [I]
 # Optional public lattice charts, prepared on CPU by PXRD collation.
 # These are transport fields rather than cache entries: to/pin_memory
 # intentionally clear transient caches but must retain the public chart.
    lattice_chart: Tensor | None = None  # [B,3,3] float64, public rotations/template only
    lattice_chart_nonstandard_indices: Tensor | None = None  # [K] long
    lattice_chart_rhombohedral_indices: Tensor | None = None  # [J] long

    @property
    def batch_size(self) -> int:
        return int(self.sg.shape[0])

    @property
    def max_atoms(self) -> int:
        return int(self.atom_valid.shape[1])

    @property
    def max_orbits(self) -> int:
        return int(self.n_orbits.max()) if self.n_orbits.numel() else 0

    def __post_init__(self):
        if self.cache is None:
            self.cache = {}
        if self.static_cache is None:
            self.static_cache = {}
        if self.atom_nh_count is None and self.atom_nh_count_known is None:
 # Legacy manually built batches have only 0..4/unknown categories.
            self.atom_nh_count_known = (self.atom_nh >= 0) & (self.atom_nh <= 4) & self.atom_valid
            self.atom_nh_count = torch.where(self.atom_nh_count_known, self.atom_nh,
                                            torch.zeros_like(self.atom_nh))
        elif self.atom_nh_count is None or self.atom_nh_count_known is None:
            raise ValueError("exact NH counts and known mask must be supplied together")
        if self.atom_nh_count.shape != self.atom_nh.shape or self.atom_nh_count_known.shape != self.atom_nh.shape:
            raise ValueError("exact NH fields must match atom_nh shape")
        if self.atom_nh_count_known.dtype != torch.bool:
            raise ValueError("exact NH known mask must be boolean")
        chart_fields = (self.lattice_chart, self.lattice_chart_nonstandard_indices,
                        self.lattice_chart_rhombohedral_indices)
        if any(value is not None for value in chart_fields):
            if any(value is None for value in chart_fields):
                raise ValueError("public lattice chart and both index tensors must be supplied together")
            if (not isinstance(self.lattice_chart, Tensor)
                    or self.lattice_chart.shape != (self.batch_size, 3, 3)
                    or self.lattice_chart.dtype != torch.float64):
                raise ValueError("public lattice chart must be float64 [B,3,3]")
            for indices in chart_fields[1:]:
                if (not isinstance(indices, Tensor) or indices.dtype != torch.long
                        or indices.ndim != 1 or indices.numel() > self.batch_size):
                    raise ValueError("public lattice chart indices must be long [K], K<=B")
            if any(value.device != self.sg.device for value in chart_fields):
                raise ValueError("public lattice chart fields must share the batch device")
 # CPU construction validates values. CUDA transport only inspects
 # shape/dtype/device metadata, never extracts a device scalar.
            if self.lattice_chart.device.type == "cpu":
                if not bool(torch.isfinite(self.lattice_chart).all()):
                    raise ValueError("public lattice chart must be finite")
                for indices in chart_fields[1:]:
                    values = indices.tolist()
                    if values != sorted(set(values)) or any(i < 0 or i >= self.batch_size for i in values):
                        raise ValueError("public lattice chart indices must be sorted unique batch rows")
                expected_changed = torch.nonzero(
                    (self.lattice_chart != torch.eye(3, dtype=torch.float64)).any(-1).any(-1)
                ).flatten().tolist()
                if self.lattice_chart_nonstandard_indices.tolist() != expected_changed:
                    raise ValueError("public lattice chart nonstandard indices disagree with chart values")
                if self.template.device.type != "cpu":
                    raise ValueError("public lattice chart CPU construction requires CPU template metadata")
                expected_rhombohedral = torch.nonzero(self.template == 9).flatten().tolist()
                if self.lattice_chart_rhombohedral_indices.tolist() != expected_rhombohedral:
                    raise ValueError("public lattice chart rhombohedral indices disagree with templates")

    def __getstate__(self):
        from prism.manifold.static_topology import serialized_batch_state

        return serialized_batch_state(self)

    def __setstate__(self, state):
        from prism.manifold.static_topology import restore_batch_state

        restore_batch_state(self, state)

    def to(self, device, non_blocking: bool = True) -> "PeriodicBatch":
        values = {}
        for f in fields(self):
            v = getattr(self, f.name)
            values[f.name] = v.to(device, non_blocking=non_blocking) if isinstance(v, Tensor) else v
        values["cache"] = {}
        values["static_cache"] = {}
        result = PeriodicBatch(**values)
        from prism.manifold.static_topology import transfer_static_topology

        transfer_static_topology(self, result, lambda v: v.to(device, non_blocking=non_blocking))
        return result

    def pin_memory(self) -> "PeriodicBatch":
        values = {}
        for f in fields(self):
            v = getattr(self, f.name)
            values[f.name] = v.pin_memory() if isinstance(v, Tensor) else v
        values["cache"] = {}
        values["static_cache"] = {}
        result = PeriodicBatch(**values)
        from prism.manifold.static_topology import transfer_static_topology

        transfer_static_topology(self, result, lambda v: v.pin_memory())
        return result


def collate(samples: list[dict], compute_graph_mode: str = "legacy", *, entity_features: bool = False,
            periodic_port_features: bool = False, prepare_quotient_graph: bool = True) -> PeriodicBatch:
    """Collate crystal fields and the topology required by the consuming model.

 Quotient-hop metadata is optional for models/losses that use partner-port
 topology exclusively. Disabling it does not disable entity or port metadata;
 callers are responsible for selecting a compatible model/loss path. The
 default retains the historical collation and fallback behavior.
 """
    if compute_graph_mode not in {"legacy", "optimized"}:
        raise ValueError("compute_graph_mode must be legacy or optimized")
    if not isinstance(prepare_quotient_graph, bool):
        raise TypeError("prepare_quotient_graph must be boolean")
    from prism.periodic.chemical_features import with_unknown_features

    samples = [with_unknown_features(sample) for sample in samples]
    for sample in samples:
        if "atom_nh_count" not in sample and "atom_nh_count_known" not in sample:
            encoded = np.asarray(sample["atom_nh"])
            known = (encoded >= 0) & (encoded <= 4)
            sample["atom_nh_count"] = np.where(known, encoded, 0)
            sample["atom_nh_count_known"] = known
        elif "atom_nh_count" not in sample or "atom_nh_count_known" not in sample:
            raise ValueError("exact NH counts and known mask must be supplied together")
    b = len(samples)
    n_max = max(1, max(len(s["atom_z"]) for s in samples))
    g_max = max(len(s["rot"]) for s in samples)
    rot = torch.eye(3).repeat(b, g_max, 1, 1)
    trans = torch.zeros(b, g_max, 3)
    op_valid = torch.zeros(b, g_max, dtype=torch.bool)
    polar_basis = torch.zeros(b, 3, 3)
    polar_dof = torch.zeros(b, dtype=torch.long)
    pad = lambda value: torch.zeros(b, n_max, dtype=torch.long) + value  # noqa: E731
    atom = {k: pad(0) for k in ("atom_orbit", "atom_op", "atom_z", "atom_nh", "atom_hyb", "atom_degree", "atom_component", "atom_comp_dim", "atom_comp_type")}
    for key in ("atom_formal_charge", "atom_formal_charge_source", "atom_nh_count"):
        atom[key] = pad(0)
    atom["atom_formal_charge_known"] = torch.zeros(b, n_max, dtype=torch.bool)
    atom["atom_nh_count_known"] = torch.zeros(b, n_max, dtype=torch.bool)
    atom_valid = torch.zeros(b, n_max, dtype=torch.bool)
    ref_frac = torch.zeros(b, n_max, 3)
    orbit_keys = ("orbit_z", "orbit_dof", "orbit_mult", "orbit_site_pg")
    orbit_lists = {k: [] for k in orbit_keys}
    basis, anchor, orbit_rep, orbit_batch = [], [], [], []
    e_batch, e_src, e_dst, e_shift = [], [], [], []
    e_type, e_known, e_source = [], [], []
    a_batch, a_src, a_dst, a_shift = [], [], [], []
    orbit_slot, orbit_atom = [], []
    orbit_offset = 0
    exact_h = pad(-1)
    exact_site_pg = []
    for k, s in enumerate(samples):
        g = len(s["rot"])
        rot[k, :g] = torch.from_numpy(s["rot"])
        trans[k, :g] = torch.from_numpy(s["trans"])
        op_valid[k, :g] = True
        from prism.periodic.symops import fixed_subspace

        polar = fixed_subspace(np.round(s["rot"]).astype(np.int64))
        polar_basis[k, : len(polar)] = torch.from_numpy(polar).float()
        polar_dof[k] = len(polar)
        n = len(s["atom_z"])
        atom_valid[k, :n] = True
        if "atom_attached_h" in s:
            exact_h[k, :n] = torch.from_numpy(np.asarray(s["atom_attached_h"], dtype=np.int64))
        for key in atom:
            value = torch.from_numpy(np.asarray(s[key], dtype=np.int64))
            atom[key][k, :n] = value + (orbit_offset if key == "atom_orbit" else 0)
        ref_frac[k, :n] = torch.from_numpy(s["raw_frac"]).float()
        o = len(s["orbit_z"])
        exact_site_pg.append(torch.from_numpy(np.asarray(
            s.get("orbit_site_pg_exact", np.full(o, -1)), dtype=np.int64)))
        for key in orbit_keys:
            orbit_lists[key].append(torch.from_numpy(s[key]))
        basis.append(torch.from_numpy(s["orbit_basis"]))
        anchor.append(torch.from_numpy(s["orbit_anchor"]))
        orbit_rep.append(torch.from_numpy(s["orbit_rep"]))
        orbit_batch.append(torch.full((o,), k, dtype=torch.long))
        orbit_slot.append(torch.arange(o))
        rep_atom = np.full(o, -1, dtype=np.int64)
        for a in np.flatnonzero(np.asarray(s["atom_op"]) == 0)[::-1]:
            rep_atom[s["atom_orbit"][a]] = a
        missing = rep_atom < 0
        if missing.any():  # cannot happen for valid records; first atom of the orbit
            for orb in np.flatnonzero(missing):
                rep_atom[orb] = int(np.flatnonzero(np.asarray(s["atom_orbit"]) == orb)[0])
        orbit_atom.append(torch.from_numpy(rep_atom))
        ap = s.get("angle_pairs", np.zeros((2, 0), dtype=np.int64))
        a_batch.append(torch.full((ap.shape[1],), k, dtype=torch.long))
        a_src.append(torch.from_numpy(ap[0]))
        a_dst.append(torch.from_numpy(ap[1]))
        a_shift.append(torch.from_numpy(s.get("angle_shift", np.zeros((0, 3), dtype=np.int64))).float())
        orbit_offset += o
        e = s["edge_index"].shape[1]
        e_batch.append(torch.full((e,), k, dtype=torch.long))
        e_src.append(torch.from_numpy(s["edge_index"][0]))
        e_dst.append(torch.from_numpy(s["edge_index"][1]))
        e_shift.append(torch.from_numpy(s["edge_shift"]).float())
        e_type.append(torch.from_numpy(s["edge_bond_type"]))
        e_known.append(torch.from_numpy(s["edge_bond_type_known"]))
        e_source.append(torch.from_numpy(s["edge_bond_type_source"]))
    cat = lambda xs, dtype=None: torch.cat(xs).to(dtype) if dtype else torch.cat(xs)  # noqa: E731
    graph_metadata = {}
    if compute_graph_mode == "optimized" and prepare_quotient_graph:
        from prism.manifold.graph import collate_graph_metadata

        graph_metadata = collate_graph_metadata(samples, orbit_atom)
    if entity_features or periodic_port_features:
        from prism.manifold.entities import collate_entity_metadata

        graph_metadata.update(collate_entity_metadata(samples, n_max))
    batch = PeriodicBatch(
        sg=torch.tensor([s["sg"] for s in samples], dtype=torch.long),
        template=torch.tensor([s["template"] for s in samples], dtype=torch.long),
        category=torch.tensor([s["category"] for s in samples], dtype=torch.long),
        n_atoms=torch.tensor([len(s["atom_z"]) for s in samples], dtype=torch.long),
        n_orbits=torch.tensor([len(s["orbit_z"]) for s in samples], dtype=torch.long),
        n_ops=torch.tensor([len(s["rot"]) for s in samples], dtype=torch.long),
        lattice=torch.tensor(np.stack([s["lattice"] for s in samples]), dtype=torch.float32),
        rot=rot,
        trans=trans,
        op_valid=op_valid,
        polar_basis=polar_basis,
        polar_dof=polar_dof,
        orbit_batch=cat(orbit_batch),
        orbit_z=cat(orbit_lists["orbit_z"], torch.long),
        orbit_dof=cat(orbit_lists["orbit_dof"], torch.long),
        orbit_basis=cat(basis, torch.float32),
        orbit_anchor=cat(anchor, torch.float32),
        orbit_rep=cat(orbit_rep, torch.float32),
        orbit_mult=cat(orbit_lists["orbit_mult"], torch.long),
        orbit_site_pg=cat(orbit_lists["orbit_site_pg"], torch.long),
        orbit_slot=cat(orbit_slot, torch.long),
        orbit_atom=cat(orbit_atom, torch.long),
        atom_valid=atom_valid,
        atom_attached_h=exact_h,
        orbit_site_pg_exact=cat(exact_site_pg, torch.long),
        ref_frac=ref_frac,
        edge_batch=cat(e_batch),
        edge_src=cat(e_src, torch.long),
        edge_dst=cat(e_dst, torch.long),
        edge_shift=cat(e_shift),
        edge_bond_type=cat(e_type, torch.long),
        edge_bond_type_known=cat(e_known, torch.bool),
        edge_bond_type_source=cat(e_source, torch.long),
        angle_batch=cat(a_batch),
        angle_src=cat(a_src, torch.long),
        angle_dst=cat(a_dst, torch.long),
        angle_shift=cat(a_shift).reshape(-1, 3),
        ids=[s["id"] for s in samples],
        **graph_metadata,
        **atom,
    )
    if entity_features or periodic_port_features:
        from prism.manifold.static_topology import bind_collated_entities

        bind_collated_entities(batch)
    if periodic_port_features:
        from prism.manifold.static_topology import prepare_static_topology

        prepare_static_topology(batch)
    return batch


# ---------------------------------------------------------------------------
# Dataset and token-budget sampler
# ---------------------------------------------------------------------------


class ShardCache:
    def __init__(self, capacity: int = 4):
        self.capacity = capacity
        self.items: OrderedDict[str, list] = OrderedDict()

    def get(self, path: str) -> list:
        if path in self.items:
            self.items.move_to_end(path)
            return self.items[path]
        with open(path, "rb") as handle:
            records = pickle.load(handle)
        self.items[path] = records
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)
        return records


class PeriodicCrystalDataset(Dataset):
    """Records addressed by ``(shard path, index in shard)`` entries.

 ``entries`` is a list of dicts with ``shard``, ``item`` and ``n_atoms``
 (full-cell heavy atoms, used for batching).
 """

    def __init__(
        self, entries: list[dict], *, augment: bool = False, seed: int = 0,
        cache_capacity: int = 24, chemistry_features_manifest: str = "",
        chemistry_features_sha256: str = "",
        kekule_features_manifest: str = "", kekule_features_sha256: str = "",
        include_angles: bool = True,
    ):
        self.entries = entries
        self.augment = augment
        self.seed = seed
        if cache_capacity < 1:
            raise ValueError("cache_capacity must be positive")
        self.cache = ShardCache(capacity=cache_capacity)
        self.chemistry_features = None
        if chemistry_features_manifest:
            from prism.periodic.chemical_features import ChemistryFeatureStore

            self.chemistry_features = ChemistryFeatureStore(
                chemistry_features_manifest, chemistry_features_sha256,
            )
        elif chemistry_features_sha256:
            raise ValueError("chemistry feature checksum requires a manifest")
        self.kekule_features = None
        if kekule_features_manifest:
            from prism.crystal_data.chemistry_kekule import KekuleFeatureStore

            self.kekule_features = KekuleFeatureStore(
                kekule_features_manifest, kekule_features_sha256,
                chemistry_manifest_sha256=chemistry_features_sha256,
            )
        elif kekule_features_sha256:
            raise ValueError("Kekule feature checksum requires a manifest")
        self.include_angles = bool(include_angles)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int | tuple[int, int]) -> dict:
 # The structure sampler carries epoch with each index. Persistent
 # workers therefore do not depend on a stale copy of self.epoch, and
 # replay after a checkpoint is independent of worker prefetch depth.
        epoch = self.epoch
        if isinstance(idx, tuple):
            epoch, idx = idx
        entry = self.entries[idx]
        rec = self.cache.get(entry["shard"])[entry["item"]]
        if self.chemistry_features is not None:
 # Enrich before index overrides; the sidecar binds the raw record.
            rec = self.chemistry_features.enrich(rec, entry["shard"], entry["item"])
        if self.kekule_features is not None:
            rec = self.kekule_features.enrich(rec, entry["shard"], entry["item"])
        rng = random.Random((self.seed, epoch, idx).__hash__()) if self.augment else None
        rec = dict(rec, category=entry.get("category", rec.get("category")), lattice_template=entry.get("template"))
        return record_to_sample(rec, augment=self.augment, rng=rng, include_angles=self.include_angles)


class TokenBudgetBatchSampler(Sampler):
    """Shard-local, size-bucketed batches under a dense-attention budget.

 A batch satisfies ``B * (max_N + 3)^2 <= budget`` and ``B <= max_batch``.
 Batches are formed within groups of shards (I/O locality), shuffled, and
 split across DDP ranks with equal counts.
 """

    def __init__(
        self,
        entries: list[dict],
        *,
        budget: int = 4_000_000,
        max_batch: int = 32,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        shards_per_group: int = 8,
    ):
        self.entries = entries
        self.budget = budget
        self.max_batch = max_batch
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.shards_per_group = shards_per_group
        self.epoch = 0
        self._batches = self._build(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self._batches = self._build(epoch)

    def _build(self, epoch: int) -> list[list[int]]:
        rng = random.Random(self.seed + 7919 * epoch)
        by_shard: dict[str, list[int]] = {}
        for i, e in enumerate(self.entries):
            by_shard.setdefault(e["shard"], []).append(i)
        shards = sorted(by_shard)
        if self.shuffle:
            rng.shuffle(shards)
        w = self.world_size
        steps: list[list[list[int]]] = []
        leftover: list[list[int]] = []
        for g in range(0, len(shards), self.shards_per_group):
            batches: list[list[int]] = []
            idx = [i for s in shards[g : g + self.shards_per_group] for i in by_shard[s]]
            if self.shuffle:
                rng.shuffle(idx)
            idx.sort(key=lambda i: self.entries[i]["n_atoms"])
            current: list[int] = []
            for i in idx:
                n = self.entries[i]["n_atoms"] + 3
                if current and ((len(current) + 1) * n * n > self.budget or len(current) >= self.max_batch):
                    batches.append(current)
                    current = []
                current.append(i)
            if current:
                batches.append(current)
 # DDP steps wait for the slowest rank: the ranks of one step get
 # consecutive (similar-size) batches. Steps are shuffled only within
 # the shard group so every loader worker keeps reading few shards.
            cut = len(batches) - len(batches) % w
            group_steps = [batches[i : i + w] for i in range(0, cut, w)]
            leftover += batches[cut:]
            if self.shuffle:
                rng.shuffle(group_steps)
            steps += group_steps
        leftover.sort(key=lambda b: max(self.entries[i]["n_atoms"] for i in b))
        steps += [leftover[i : i + w] for i in range(0, len(leftover) - len(leftover) % w, w)]
        return [step[self.rank] for step in steps]

    def __iter__(self):
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


class StructureBatchSampler(Sampler):
    """Exact structure-count updates, with token-budgeted rank-local microbatches.

 Each complete optimizer update contains global_batch_size distinct
 structures across all ranks; the last update contains the actual remainder.
 No record is padded, duplicated or dropped. Rank-local microbatch counts
 may differ, so the trainer synchronizes gradients only at update boundaries.
 A loader index carries the epoch for deterministic worker augmentation.
 """

    VERSION = "structure_equal_v1"

    def __init__(
        self,
        entries: list[dict],
        *,
        global_batch_size: int,
        budget: int = 4_000_000,
        max_batch: int = 32,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        shards_per_group: int = 8,
    ):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("invalid rank or world_size")
        if global_batch_size < world_size:
            raise ValueError("global_batch_size must be at least world_size")
        if budget < 1 or max_batch < 1 or shards_per_group < 1:
            raise ValueError("budget, max_batch and shards_per_group must be positive")
        self.entries = entries
        self.global_batch_size = global_batch_size
        self.budget = budget
        self.max_batch = max_batch
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.shards_per_group = shards_per_group
        self.by_shard: dict[str, list[int]] = {}
        for i, entry in enumerate(entries):
            n = int(entry["n_atoms"])
            if n < 1 or (n + 3) ** 2 > budget:
                raise ValueError(f"record {entry.get('id', i)} cannot fit the token budget")
            self.by_shard.setdefault(entry["shard"], []).append(i)
        self.set_epoch(0)

    def _pack(self, indices: list[int]) -> list[list[int]]:
        batches: list[list[int]] = []
        current: list[int] = []
        for i in indices:  # already ordered by atom count
            n = int(self.entries[i]["n_atoms"]) + 3
            if current and (len(current) >= self.max_batch or (len(current) + 1) * n * n > self.budget):
                batches.append(current)
                current = []
            current.append(i)
        if current:
            batches.append(current)
        return batches

    def set_epoch(self, epoch: int, start_update: int = 0) -> None:
        self.epoch = epoch
        rng = random.Random(self.seed + 7919 * epoch)
        shards = sorted(self.by_shard)
        if self.shuffle:
            rng.shuffle(shards)
        self.updates: list[list[list[int]]] = []
        self.update_sizes: list[int] = []
        pending: list[int] = []

        def add_update(indices: list[int]) -> None:
 # Give each rank interleaved size ranks, balancing both structure
 # count and attention cost without modifying any sample weight.
            ordered = sorted(indices, key=lambda i: int(self.entries[i]["n_atoms"]))
            offset = (epoch + len(self.updates)) % self.world_size
            local = ordered[(self.rank - offset) % self.world_size :: self.world_size]
            self.updates.append(self._pack(local))
            self.update_sizes.append(len(indices))

        for g in range(0, len(shards), self.shards_per_group):
            group = [i for shard in shards[g : g + self.shards_per_group] for i in self.by_shard[shard]]
            if self.shuffle:
                rng.shuffle(group)
            pending.extend(group)
            stop = len(pending) - len(pending) % self.global_batch_size
            for start in range(0, stop, self.global_batch_size):
                add_update(pending[start : start + self.global_batch_size])
            pending = pending[stop:]
        if pending:
            add_update(pending)
        if not 0 <= start_update <= len(self.updates):
            raise ValueError("checkpoint update cursor is outside the epoch")
        self.start_update = start_update

    def __iter__(self):
        for update in self.updates[self.start_update :]:
            for batch in update:
                yield [(self.epoch, i) for i in batch]

    def __len__(self) -> int:
        return sum(len(update) for update in self.updates[self.start_update :])
