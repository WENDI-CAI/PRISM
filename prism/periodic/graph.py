"""Periodic chemical graphs over unique full-cell atoms.

An edge ``(i, j, s)`` means atom ``i`` in the home cell is bonded to the image
of atom ``j`` translated by the integer vector ``s``: the bond vector is
``(f_j + s - f_i) @ A``. Undirected bonds are stored in both directions with
opposite shifts. Components and their periodic dimension (0 molecule,
1 chain, 2 layer, 3 framework) follow from the cycle-shift lattice.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import re

import numpy as np

from prism.periodic.orbits import CellIndex, FullCell
from prism.periodic.symops import ops_as_float

_SYMCODE = re.compile(r"^(\d+)(?:_(\d)(\d)(\d))?$")
_SYMCODE_LONG = re.compile(r"^(\d+)_(-?\d+)_(-?\d+)_(-?\d+)$")


def parse_symcode(code: str) -> tuple[int, np.ndarray]:
    """``'3_655'`` -> (op index 2, shift [1,0,0]); ``'.'`` -> identity."""

    code = (code or "").strip()
    if code in ("", ".", "?"):
        return 0, np.zeros(3, dtype=np.int64)
    m = _SYMCODE.match(code)
    if m:
        op = int(m.group(1)) - 1
        if m.group(2) is None:
            return op, np.zeros(3, dtype=np.int64)
        return op, np.array([int(m.group(k)) - 5 for k in (2, 3, 4)], dtype=np.int64)
    m = _SYMCODE_LONG.match(code)
    if m:
        return int(m.group(1)) - 1, np.array([int(m.group(k)) for k in (2, 3, 4)], dtype=np.int64)
    raise ValueError(f"unparseable symmetry code {code!r}")


@dataclass
class PeriodicGraph:
    edge_index: np.ndarray  # [2, E] directed
    edge_shift: np.ndarray  # [E, 3] int
    edge_source: np.ndarray  # [E] 0 = CIF, 1 = symmetry closure, 2 = perceived

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


def _edge_key(i, j, s):
    return (int(i), int(j), int(s[0]), int(s[1]), int(s[2]))


class EdgeSet:
    def __init__(self):
        self.edges: dict[tuple, int] = {}

    def add(self, i, j, s, source):
        if i == j and not np.any(s):
            return False
        key = _edge_key(i, j, s)
        if key in self.edges:
            return False
        self.edges[key] = source
        self.edges[_edge_key(j, i, -np.asarray(s))] = source
        return True

    def to_graph(self) -> PeriodicGraph:
        if not self.edges:
            return PeriodicGraph(
                np.zeros((2, 0), dtype=np.int64), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
            )
        keys = sorted(self.edges)
        arr = np.array(keys, dtype=np.int64)
        return PeriodicGraph(arr[:, :2].T.copy(), arr[:, 2:].copy(), np.array([self.edges[k] for k in keys]))


def cif_bonds_to_edges(raw_bonds, cell: FullCell, index: CellIndex, rotations, translations, tol: float = 0.3):
    """Map CIF bond labels + symmetry codes onto full-cell edges.

 Returns ``(edges, n_unmapped)``; positions are matched numerically so
 duplicate labels, generated atoms and arbitrary codes all resolve.
 """

    rf, tf = ops_as_float(rotations, translations)
    positions = []
    keep = []
    unmapped = 0
    for b_idx, bond in enumerate(raw_bonds):
        ends = []
        for label, code in ((bond.label1, bond.symm1), (bond.label2, bond.symm2)):
            entry = cell.label_to_atom.get(label)
            if entry is None:
                ends = None
                break
            atom, shift = entry
            listed = cell.atom_frac[atom] + shift
            try:
                op, t = parse_symcode(code)
            except ValueError:
                ends = None
                break
            if op >= len(rf):
                ends = None
                break
            ends.append(listed @ rf[op].T + tf[op] + t)
        if ends is None:
            unmapped += 1
            continue
        positions.extend(ends)
        keep.append(b_idx)
    if not keep:
        return [], unmapped
    idx, shift = index.match(np.stack(positions), tol)
    out = []
    for k in range(len(keep)):
        i, j = idx[2 * k], idx[2 * k + 1]
        if i < 0 or j < 0:
            unmapped += 1
            continue
        out.append((int(i), int(j), shift[2 * k + 1] - shift[2 * k]))
    return out, unmapped


def symmetrize_edges(edges, cell: FullCell, index: CellIndex, rotations, translations, tol: float = 0.3, source: int = 0):
    """Close an edge list under all operations (exact orbit of each bond).

 Returns ``(EdgeSet, n_unmatched_images)``; unmatched images indicate a
 bond endpoint whose symmetry image is not an atom (inconsistent data).
 """

    rf, tf = ops_as_float(rotations, translations)
    result = EdgeSet()
    if not edges:
        return result, 0
    i_arr = np.array([e[0] for e in edges])
    j_arr = np.array([e[1] for e in edges])
    s_arr = np.stack([np.asarray(e[2]) for e in edges])
    fi = cell.atom_frac[i_arr]
    fj = cell.atom_frac[j_arr] + s_arr
    bad = 0
    for g in range(len(rf)):
        pi = fi @ rf[g].T + tf[g]
        pj = fj @ rf[g].T + tf[g]
        a, sa = index.match(pi, tol)
        b, sb = index.match(pj, tol)
        for k in range(len(edges)):
            if a[k] < 0 or b[k] < 0:
                bad += 1
                continue
            result.add(int(a[k]), int(b[k]), sb[k] - sa[k], source if g == 0 else max(source, 1))
    return result, bad


def perceive_bonds(
    elements: list[str],
    frac: np.ndarray,
    lattice: np.ndarray,
    radii: np.ndarray,
    *,
    tolerance: float = 0.4,
    min_distance: float = 0.5,
    metal_metal: bool = False,
    is_metal: np.ndarray | None = None,
) -> list[tuple[int, int, np.ndarray]]:
    """CSD-style distance bonds: ``d < r_i + r_j + tolerance`` over images."""

    ionic_tolerance = tolerance + 0.15
    i, j, shift, dist = periodic_pairs_array(frac, lattice, 2.0 * float(radii.max()) + ionic_tolerance)
    limit = radii[i] + radii[j] + tolerance
    if is_metal is not None:
 # metal-anion coordination bonds (halides, chalcogenides, N/O donors)
 # are longer in DFT-relaxed and ionic structures than the CSD rule
        anion = np.array([e in _ANION_ELEMENTS for e in elements])
        ionic = (is_metal[i] & anion[j]) | (is_metal[j] & anion[i])
        limit = np.where(ionic, radii[i] + radii[j] + ionic_tolerance, limit)
    keep = (dist > min_distance) & (dist < limit)
    if is_metal is not None and not metal_metal:
        keep &= ~(is_metal[i] & is_metal[j])
    return [(int(a), int(b), s) for a, b, s in zip(i[keep], j[keep], shift[keep])]


_ANION_ELEMENTS = {"F", "Cl", "Br", "I", "O", "S", "Se", "Te", "N"}


def periodic_pairs(frac: np.ndarray, lattice: np.ndarray, cutoff: float):
    """All pairs ``(i, j, shift, distance)`` with ``i <= j`` within ``cutoff``.

 Images are enumerated from reciprocal-row bounds, so oblique and very
 small cells are exact (several images of one atom may be returned).
 """

    i, j, shift, dist = periodic_pairs_array(frac, lattice, cutoff)
    return [(int(a), int(b), s, float(d)) for a, b, s, d in zip(i, j, shift, dist)]


def periodic_pairs_array(frac: np.ndarray, lattice: np.ndarray, cutoff: float):
    """Vectorized :func:`periodic_pairs`: ``(i[P], j[P], shift[P,3], dist[P])``."""

    from scipy.spatial import cKDTree

    n = len(frac)
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.int64), np.zeros(0))
    if n == 0:
        return empty
    inv = np.linalg.inv(lattice)
    reach = np.ceil(cutoff * np.linalg.norm(inv, axis=0)).astype(int) + 1
    grid = np.arange(-reach[0], reach[0] + 1), np.arange(-reach[1], reach[1] + 1), np.arange(-reach[2], reach[2] + 1)
    shifts = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)
    wrapped = np.mod(frac, 1.0)
    base_shift = np.round(wrapped - frac).astype(np.int64)  # frac + base_shift = wrapped
    cart = wrapped @ lattice
    tree = cKDTree(cart)
    images = (cart[None, :, :] + (shifts @ lattice)[:, None, :]).reshape(-1, 3)
    image_tree = cKDTree(images)
 # ndarray output keeps exact zero distances (coincident atoms), which the
 # sparse-matrix outputs would drop
    found = tree.sparse_distance_matrix(image_tree, cutoff, output_type="ndarray")
    i = found["i"].astype(np.int64)
    flat = found["j"].astype(np.int64)
    dist = found["v"].astype(np.float64)
    s_idx, j = np.divmod(flat, n)
    shift = shifts[s_idx]
 # i == j: drop the zero image and keep one of each +/- shift pair
    pos = (shift[:, 0] > 0) | ((shift[:, 0] == 0) & ((shift[:, 1] > 0) | ((shift[:, 1] == 0) & (shift[:, 2] > 0))))
    keep = (i < j) | ((i == j) & pos)
    i, j, shift, dist = i[keep], j[keep], shift[keep], dist[keep]
    true_shift = shift + base_shift[j] - base_shift[i]
    return i, j, true_shift, dist


def components_and_dims(n: int, graph: PeriodicGraph):
    """Connected components, per-atom lift offsets and periodic dimension.

 Returns ``(component[N], offset[N,3], dims[C])``: following edge
 ``i->j,s`` from a tree root gives ``offset_j = offset_i + s``; the rank of
 the non-tree cycle vectors is the component's periodic dimension.
 """

    comp = -np.ones(n, dtype=np.int64)
    offset = np.zeros((n, 3), dtype=np.int64)
    adjacency: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n)]
    for (i, j), s in zip(graph.edge_index.T, graph.edge_shift):
        adjacency[int(i)].append((int(j), s))
    cycles: list[list[np.ndarray]] = []
    for root in range(n):
        if comp[root] >= 0:
            continue
        cid = len(cycles)
        cycles.append([])
        comp[root] = cid
        queue = deque([root])
        while queue:
            i = queue.popleft()
            for j, s in adjacency[i]:
                target = offset[i] + s
                if comp[j] < 0:
                    comp[j] = cid
                    offset[j] = target
                    queue.append(j)
                else:
                    cycle = target - offset[j]
                    if np.any(cycle):
                        cycles[cid].append(cycle)
    dims = np.zeros(len(cycles), dtype=np.int64)
    for c, vecs in enumerate(cycles):
        if vecs:
            dims[c] = int(np.linalg.matrix_rank(np.stack(vecs).astype(np.float64)))
    return comp, offset, dims


def hop_distances(n: int, graph: PeriodicGraph, max_hops: int = 8) -> np.ndarray:
    """Minimum bond-path length between home-cell atoms over all images (capped)."""

    hops = np.full((n, n), max_hops + 1, dtype=np.int16)
    adjacency: list[list[int]] = [[] for _ in range(n)]
    for i, j in graph.edge_index.T:
        adjacency[int(i)].append(int(j))
    for src in range(n):
        hops[src, src] = 0
        frontier = [src]
        depth = 0
        seen = {src}
        while frontier and depth < max_hops:
            depth += 1
            nxt = []
            for i in frontier:
                for j in adjacency[i]:
                    if j not in seen:
                        seen.add(j)
                        hops[src, j] = depth
                        nxt.append(j)
            frontier = nxt
    return hops
