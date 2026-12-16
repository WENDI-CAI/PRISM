"""Exact space-group operations, setting identification and site symmetry.

Conventions (shared with SALA 1.0): fractional coordinates are row vectors and
an operation ``(R, t)`` acts as ``f -> f @ R.T + t``. Rotations are stored as
integer matrices and translations as integer multiples of ``1/24`` so group
closure, stabilizers and coset decompositions are evaluated exactly; noisy
coordinates are only compared after the exact algebra has been fixed.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re

import numpy as np

DEN = 24  # all crystallographic translations are multiples of 1/24


class SymmetryError(ValueError):
    """Raised when operations cannot form a valid crystallographic group."""


@dataclass(frozen=True)
class SpaceGroupInfo:
    number: int
    hall: str
    hm: str
    crystal_system: str
    hall_number: int | None  # spglib Hall number (1..530) when resolvable
    source: str  # "ops", "hall", "hm", "number", "detected", "p1-fallback"


# ---------------------------------------------------------------------------
# Operation parsing and normalization
# ---------------------------------------------------------------------------

_TERM = re.compile(r"([+-]?)([^+-]+)")


def _parse_component(expr: str) -> tuple[np.ndarray, Fraction]:
    expr = expr.replace(" ", "").lower()
    if not expr:
        raise SymmetryError("empty operation component")
    row = np.zeros(3, dtype=np.int64)
    shift = Fraction(0)
    for sign, body in _TERM.findall(expr):
        s = -1 if sign == "-" else 1
        coefficient = Fraction(1)
 # forms: x, 2x, 1/2, 0.5, x/2 (rare), 1/2x
        match = re.fullmatch(r"([0-9./]*)\*?([xyz])(?:/([0-9]+))?", body)
        if match:
            num, axis, div = match.groups()
            if num:
                coefficient = Fraction(num) if "/" in num else Fraction(num)
            if div:
                coefficient /= int(div)
            if coefficient.denominator != 1:
                raise SymmetryError(f"non-integer rotation coefficient in {expr!r}")
            row["xyz".index(axis)] += s * int(coefficient)
            continue
        try:
            value = Fraction(body).limit_denominator(48)
        except (ValueError, ZeroDivisionError) as exc:
            raise SymmetryError(f"cannot parse operation component {expr!r}") from exc
        shift += s * value
    return row, shift


def parse_xyz_operation(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``'-x,1/2+y,1/2-z'`` into ``(R[3,3] int, t[3] int /24)``."""

    text = text.strip().strip("'\"")
    parts = [p for p in re.split(r"[,;]", text) if p.strip()]
    if len(parts) != 3:
        raise SymmetryError(f"operation must have three components: {text!r}")
    rotation = np.zeros((3, 3), dtype=np.int64)
    translation = np.zeros(3, dtype=np.int64)
    for k, part in enumerate(parts):
        row, shift = _parse_component(part)
        rotation[k] = row
        scaled = shift * DEN
        if scaled.denominator != 1:
            raise SymmetryError(f"translation not a multiple of 1/{DEN}: {text!r}")
        translation[k] = int(scaled)
    if abs(round(np.linalg.det(rotation))) != 1:
        raise SymmetryError(f"rotation is not unimodular: {text!r}")
    return rotation, np.mod(translation, DEN)


def normalize_ops(rotations: np.ndarray, translations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate operations (translations mod 1) and put identity first."""

    seen: dict[bytes, int] = {}
    rots, trans = [], []
    for r, t in zip(rotations.astype(np.int64), np.mod(translations.astype(np.int64), DEN)):
        key = r.tobytes() + t.tobytes()
        if key not in seen:
            seen[key] = len(rots)
            rots.append(r)
            trans.append(t)
    rots_a, trans_a = np.stack(rots), np.stack(trans)
    identity = [i for i, (r, t) in enumerate(zip(rots_a, trans_a)) if (r == np.eye(3)).all() and not t.any()]
    if not identity:
        raise SymmetryError("operation list lacks the identity")
    order = [identity[0]] + [i for i in range(len(rots_a)) if i != identity[0]]
    return rots_a[order], trans_a[order]


def _compose(r1, t1, r2, t2):
    """(r1,t1) o (r2,t2): f -> (f R2^T + t2) R1^T + t1."""

    return r1 @ r2, np.mod(t2 @ r1.T + t1, DEN)


def close_group(rotations: np.ndarray, translations: np.ndarray, max_order: int = 192) -> tuple[np.ndarray, np.ndarray]:
    """Return the closure of the operations modulo lattice translations.

 CIFs occasionally list only generators or omit centring vectors; closure
 repairs them. Groups above ``max_order`` signal an invalid list.
 """

    rots, trans = normalize_ops(rotations, translations)
    keys = {r.tobytes() + t.tobytes() for r, t in zip(rots, trans)}
    elements = list(zip(rots, trans))
    frontier = list(elements)
    while frontier:
        new = []
        for r1, t1 in frontier:
            for r2, t2 in list(elements):
                for a, b in (((r1, t1), (r2, t2)), ((r2, t2), (r1, t1))):
                    r, t = _compose(*a, *b)
                    key = r.tobytes() + t.tobytes()
                    if key not in keys:
                        keys.add(key)
                        elements.append((r, t))
                        new.append((r, t))
                        if len(elements) > max_order:
                            raise SymmetryError("operation closure exceeds a crystallographic group")
        frontier = new
    return normalize_ops(np.stack([e[0] for e in elements]), np.stack([e[1] for e in elements]))


def is_closed(rotations: np.ndarray, translations: np.ndarray) -> bool:
    rots, trans = normalize_ops(rotations, translations)
    keys = {r.tobytes() + t.tobytes() for r, t in zip(rots, trans)}
    for r1, t1 in zip(rots, trans):
        for r2, t2 in zip(rots, trans):
            r, t = _compose(r1, t1, r2, t2)
            if r.tobytes() + t.tobytes() not in keys:
                return False
    return True


def ops_to_xyz(rotation: np.ndarray, translation: np.ndarray) -> str:
    parts = []
    for k in range(3):
        terms = []
        for axis, c in zip("xyz", rotation[k]):
            if c:
                terms.append(("-" if c < 0 else "+") + (f"{abs(c)}" if abs(c) != 1 else "") + axis)
        shift = Fraction(int(translation[k]), DEN)
        if shift:
            terms.insert(0, f"{shift}")
        expr = "".join(terms).lstrip("+") or "0"
        parts.append(expr)
    return ",".join(parts)


def ops_as_float(rotations: np.ndarray, translations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return rotations.astype(np.float64), translations.astype(np.float64) / DEN


# ---------------------------------------------------------------------------
# Space-group identification
# ---------------------------------------------------------------------------

_SYSTEM_BY_NUMBER = (
    (2, "triclinic"),
    (15, "monoclinic"),
    (74, "orthorhombic"),
    (142, "tetragonal"),
    (167, "trigonal"),
    (194, "hexagonal"),
    (230, "cubic"),
)


def crystal_system_of(number: int) -> str:
    for upper, name in _SYSTEM_BY_NUMBER:
        if number <= upper:
            return name
    raise SymmetryError(f"invalid space-group number {number}")


def _ops_key(rotations: np.ndarray, translations: np.ndarray) -> frozenset:
    return frozenset(
        r.astype(np.int64).tobytes() + np.mod(t.astype(np.int64), DEN).tobytes() for r, t in zip(rotations, translations)
    )


_HALL_TABLE: dict[frozenset, int] | None = None


def _hall_table() -> dict[frozenset, int]:
    """Map exact operation sets of all 530 spglib Hall settings to their number."""

    global _HALL_TABLE
    if _HALL_TABLE is None:
        import spglib

        table: dict[frozenset, int] = {}
        for hall_number in range(1, 531):
            sym = spglib.get_symmetry_from_database(hall_number)
            trans = np.round(np.asarray(sym["translations"]) * DEN).astype(np.int64)
            key = _ops_key(np.asarray(sym["rotations"]), trans)
            table.setdefault(key, hall_number)
        _HALL_TABLE = table
    return _HALL_TABLE


def _spglib_hall_number(rotations, translations) -> int | None:
    """spglib Hall number of *this* setting (exact op-set match), else None.

 ``get_spacegroup_type_from_symmetry`` reports the standard setting of the
 type, which is not the setting the coordinates are expressed in.
 """

    try:
        return _hall_table().get(_ops_key(rotations, translations))
    except Exception:  # pragma: no cover - spglib optional or failed
        return None


def identify_space_group(rotations: np.ndarray, translations: np.ndarray, source: str = "ops") -> SpaceGroupInfo:
    """Identify number/Hall/H-M of an explicit operation set (any setting)."""

    import gemmi

    ops = gemmi.GroupOps([gemmi.Op(ops_to_xyz(r, t)) for r, t in zip(rotations, translations)])
    hall_number = _spglib_hall_number(rotations, translations)
    sg = gemmi.find_spacegroup_by_ops(ops)
    if sg is not None:
        return SpaceGroupInfo(
            number=int(sg.number),
            hall=sg.hall,
            hm=sg.xhm(),
            crystal_system=crystal_system_of(int(sg.number)),
            hall_number=hall_number,
            source=source,
        )
    if hall_number is not None:
        import spglib

        sgt = spglib.get_spacegroup_type(hall_number)
        return SpaceGroupInfo(
            number=int(sgt.number),
            hall=str(sgt.hall_symbol),
            hm=str(sgt.international_full),
            crystal_system=crystal_system_of(int(sgt.number)),
            hall_number=hall_number,
            source=source + "+spglib",
        )
    try:
 # unconventional setting (e.g. non-standard origin/centring): identify
 # the type only; the explicit operations remain authoritative.
        import spglib

        rf, tf = ops_as_float(rotations, translations)
        sgt = spglib.get_spacegroup_type_from_symmetry(rf.astype(np.int32), tf, symprec=1e-5)
    except Exception:  # pragma: no cover
        sgt = None
    if sgt is not None:
        return SpaceGroupInfo(
            number=int(sgt.number),
            hall="",
            hm=str(sgt.international_full),
            crystal_system=crystal_system_of(int(sgt.number)),
            hall_number=None,
            source=source + "+nonstandard",
        )
    raise SymmetryError("operations do not match any tabulated space-group setting")


def ops_from_symbol(hall: str | None = None, hm: str | None = None, number: int | None = None):
    """Generate operations from a Hall symbol, an H-M symbol or an IT number."""

    import gemmi

    sg = None
    used = None
    if hall:
        try:
            sg = gemmi.find_spacegroup_by_ops(gemmi.symops_from_hall(hall))
            used = "hall"
        except Exception:
            sg = None
    if sg is None and hm:
        cleaned = hm.strip().strip("'\"").replace("_", "")
        sg = gemmi.find_spacegroup_by_name(cleaned)
        used = "hm"
    if sg is None and number:
        sg = gemmi.find_spacegroup_by_number(int(number))
        used = "number"
    if sg is None:
        raise SymmetryError("no usable space-group symbol")
    rotations, translations = [], []
    for op in sg.operations():
        rotations.append(np.array(op.rot, dtype=np.int64) // gemmi.Op.DEN)
        translations.append((np.array(op.tran, dtype=np.int64) * DEN // gemmi.Op.DEN) % DEN)
    rots, trans = normalize_ops(np.stack(rotations), np.stack(translations))
    return rots, trans, used


def metric_compatible(rotations: np.ndarray, lattice: np.ndarray, tol: float = 2e-3) -> float:
    """Max relative violation of ``R^T G R = G`` for row-vector lattices."""

 # x = f A and f -> f R^T give x -> x A^-1 R^T A, an isometry iff
 # R^T G R = G with G = A A^T.
    metric = lattice @ lattice.T
    scale = np.abs(metric).max()
    worst = 0.0
    for r in rotations.astype(np.float64):
        worst = max(worst, float(np.abs(r.T @ metric @ r - metric).max() / scale))
    return worst


# ---------------------------------------------------------------------------
# Site symmetry (stabilizers) and Wyckoff free bases
# ---------------------------------------------------------------------------


def wrap_delta(delta: np.ndarray) -> np.ndarray:
    return delta - np.round(delta)


def site_stabilizer(frac: np.ndarray, rotations, translations, lattice: np.ndarray, tol: float) -> np.ndarray:
    """Indices of operations mapping ``frac`` onto itself (mod 1) within ``tol`` Å."""

    rf, tf = ops_as_float(rotations, translations)
    images = frac[None, :] @ np.transpose(rf, (0, 2, 1))
    images = images[:, 0, :] + tf
    delta = wrap_delta(images - frac[None, :]) @ lattice
    return np.flatnonzero(np.linalg.norm(delta, axis=-1) <= tol)


def fixed_subspace(rotations_subset: np.ndarray) -> np.ndarray:
    """Orthonormal (Euclidean, fractional) basis rows of ``{v : v R^T = v}``.

 Returned as ``[dof, 3]``; the free-parameter space of a Wyckoff orbit is
 the common +1 eigenspace of its stabilizer's rotational parts.
 """

    if len(rotations_subset) == 0:
        return np.eye(3)
    blocks = [r.astype(np.float64).T - np.eye(3) for r in rotations_subset]
    a = np.concatenate(blocks, axis=1)  # v @ a = 0
    u, s, vh = np.linalg.svd(a.T)
    rank = int((s > 1e-8).sum())
    null = vh[rank:]
    return null


def project_to_site(frac: np.ndarray, stab: np.ndarray, rotations, translations) -> np.ndarray:
    """Project a near-special coordinate onto the exact special position.

 Uses the Reynolds operator: the average of ``g(f)`` over the stabilizer,
 after unwrapping each image next to ``f``. The result is exactly fixed by
 every stabilizer operation.
 """

    rf, tf = ops_as_float(rotations, translations)
    images = []
    for k in stab:
        image = frac @ rf[k].T + tf[k]
        images.append(frac + wrap_delta(image - frac))
    return np.mean(images, axis=0)


def coset_representatives(stab: np.ndarray, rotations, translations) -> list[int]:
    """Left-coset representatives ``g`` of ``G / H`` (one per orbit image)."""

    n = len(rotations)
    stab_set = set(int(s) for s in stab)
    keys = {r.tobytes() + t.tobytes(): i for i, (r, t) in enumerate(zip(rotations, translations))}
    covered: set[int] = set()
    reps: list[int] = []
    for g in range(n):
        if g in covered:
            continue
        reps.append(g)
        for h in stab_set:
            r, t = _compose(rotations[g], translations[g], rotations[h], translations[h])
            covered.add(keys[r.tobytes() + t.tobytes()])
    return reps


def point_group_order(rotations: np.ndarray) -> int:
    return len({r.tobytes() for r in rotations})
