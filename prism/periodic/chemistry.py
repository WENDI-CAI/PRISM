"""Chemistry-level repair: hydrogen counts, hybridization and categories."""

from __future__ import annotations

from collections import Counter
import hashlib

import numpy as np

from prism.periodic import elements as el


def neighbour_lists(n: int, edge_index: np.ndarray, edge_shift: np.ndarray):
    nbrs: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n)]
    for (i, j), s in zip(edge_index.T, edge_shift):
        nbrs[int(i)].append((int(j), s))
    return nbrs


def _vectors(i, nbrs_i, frac, lattice):
    return [((frac[j] + s - frac[i]) @ lattice) for j, s in nbrs_i]


def _angle_sum(vectors) -> float:
    total = 0.0
    for a in range(len(vectors)):
        for b in range(a + 1, len(vectors)):
            va, vb = vectors[a], vectors[b]
            c = np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12)
            total += np.degrees(np.arccos(np.clip(c, -1, 1)))
    return total


def estimate_hydrogens(symbol: str, heavy: list[tuple[str, np.ndarray]], metal_count: int) -> tuple[int, int, int, float]:
    """Geometry/valence estimate of attached H for one atom.

 ``heavy`` lists (element, bond vector) of non-metal heavy neighbours.
 Returns ``(n_h, hybridization, alternative_n_h, margin)``: the second
 most plausible count and how far the deciding quantity was from its
 threshold (Å or degrees/100), used to reconcile with the formula total.
 Hybridization: 1=sp, 2=sp2, 3=sp3, 0=unknown. Rules follow standard
 bond-length/angle criteria (cf. Open Babel / CSD H-addition heuristics).
 """

    d = len(heavy)
    vecs = [v for _, v in heavy]
    lengths = [float(np.linalg.norm(v)) for v in vecs]
    big = 9.0
    if symbol == "C":
        if d >= 4:
            return 0, 3, 0, big
        if d == 3:
            angle = _angle_sum(vecs)
            return ((0, 2, 1, (angle - 350.0) / 100) if angle > 350.0 else (1, 3, 0, (350.0 - angle) / 100))
        if d == 2:
            angle = _angle_sum(vecs)
            if angle > 160.0:
                return 0, 1, 1, (angle - 160.0) / 100
            mean = float(np.mean(lengths))
            return (1, 2, 2, 1.45 - mean) if mean < 1.45 else (2, 3, 1, mean - 1.45)
        if d == 1:
            other = heavy[0][0]
            length = lengths[0]
            if length < 1.25:
                return ((0, 1, 1, 1.25 - length) if other in ("N", "O") or metal_count else (1, 1, 0, 1.25 - length))
            if length < 1.42:
                return 2, 2, 3, 1.42 - length
            return 3, 3, 2, length - 1.42
        return (0, 0, 0, big) if metal_count else (4, 3, 4, big)
    if symbol == "N":
        if d >= 3:
            angle = _angle_sum(vecs)
            planar = angle > 350.0
 # protonated tertiary amines (R3NH+) are the ambiguity
            return 0, (2 if planar else 3), (0 if planar else 1), (big if planar else (350.0 - angle) / 100)
        if d == 2:
            angle = _angle_sum(vecs)
            if angle > 160.0:
                return 0, 1, 0, big
            mean = float(np.mean(lengths))
            return (0, 2, 1, 1.36 - mean) if mean < 1.36 else (1, 3, 2, mean - 1.36)
        if d == 1:
            if lengths[0] < 1.20:
                return 0, 1, 0, big
            if lengths[0] < 1.40:
                return 2, 2, 1, 1.40 - lengths[0]
            return 2, 3, 3, 0.05  # NH2 vs NH3+: decided by the formula
        return (3, 3, 3, big) if metal_count else (4, 3, 3, 0.05)
    if symbol == "O":
        if d >= 2:
            return 0, 3, 0, big
        if d == 1:
            other = heavy[0][0]
            limit = {"C": 1.30, "P": 1.55, "S": 1.50, "N": 1.30, "B": 1.40, "Si": 1.70, "As": 1.70, "Se": 1.70}.get(other, 0.0)
            length = lengths[0]
            if limit == 0.0:
                return 0, 0, 1, 0.5
            return (1, 3, 0, length - limit) if length >= limit else (0, 2, 1, limit - length)
        if metal_count >= 2:
            return 0, 0, 1, 0.1  # oxo vs hydroxo bridge
        if metal_count == 1:
            return 2, 3, 0, 0.2  # aqua vs oxo/hydroxo
        return 2, 3, 2, big  # lattice water
    if symbol == "S":
        if d == 1 and heavy[0][0] == "C":
            return (1, 3, 0, lengths[0] - 1.75) if lengths[0] > 1.75 else (0, 2, 1, 1.75 - lengths[0])
        return 0, 0, 0, big
    if symbol == "B":
        return (0, 2, 0, big) if d >= 3 else (max(0, 3 - d), 2, max(0, 4 - d), 0.3)
    if symbol == "P" and d < 3:
        return 0, 0, 1, 0.5
    return 0, 0, 0, big


def hydrogen_counts(
    elements: list[str],
    frac: np.ndarray,
    lattice: np.ndarray,
    edge_index: np.ndarray,
    edge_shift: np.ndarray,
    expected_cell_h: float | None,
    atom_orbit: np.ndarray | None = None,
):
    """Per-heavy-atom H counts, inferring them when H coordinates are absent.

 Explicit H (bonded in the periodic graph) are always counted. When the
 formula implies missing H, heavy atoms without explicit H receive a
 geometric estimate; estimates are then reconciled with the exact formula
 deficit by flipping the least confident *orbits* (symmetry-consistent)
 to their alternative count. Returns ``(n_h, known, hybridization,
 status)`` over all atoms.
 """

    n = len(elements)
    is_h = np.array([e == "H" for e in elements])
    nbrs = neighbour_lists(n, edge_index, edge_shift)
    n_h = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if not is_h[i]:
            n_h[i] = sum(1 for j, _ in nbrs[i] if is_h[j])
    explicit_total = int(is_h.sum())
    hyb = np.zeros(n, dtype=np.int64)
    estimate = np.zeros(n, dtype=np.int64)
    alternative = np.zeros(n, dtype=np.int64)
    margin = np.full(n, 9.0)
    for i in range(n):
        if is_h[i] or el.is_metal(elements[i]):
            continue
        heavy = [(elements[j], (frac[j] + s - frac[i]) @ lattice) for j, s in nbrs[i] if not is_h[j] and not el.is_metal(elements[j])]
        metals = sum(1 for j, _ in nbrs[i] if el.is_metal(elements[j]))
        estimate[i], hyb[i], alternative[i], margin[i] = estimate_hydrogens(elements[i], heavy, metals)
    known = ~is_h
    if expected_cell_h is None:
        if explicit_total:
            return n_h, known, hyb, "explicit"
        known[:] = False
        return np.where(is_h, 0, estimate), known, hyb, "unknown"
    deficit = expected_cell_h - explicit_total
    if deficit < 0.5:
        return n_h, known, hyb, ("explicit" if explicit_total else "none_expected")
    candidates = (~is_h) & (n_h == 0)
    inferred = np.where(candidates, estimate, 0)
    orbit = atom_orbit if atom_orbit is not None else np.arange(n)
    status = "inferred" if explicit_total == 0 else "partial_inferred"
    total = int(inferred.sum())
    adjusted = False
    if total != round(deficit):
 # reconcile with the formula, orbit by orbit, least confident first
        reps: dict[int, list[int]] = {}
        for i in np.flatnonzero(candidates):
            reps.setdefault(int(orbit[i]), []).append(int(i))
        order = sorted(reps, key=lambda o: margin[reps[o][0]])
        target = int(round(deficit))
        for o in order:
            members = reps[o]
            i0 = members[0]
            delta = (alternative[i0] - inferred[i0]) * len(members)
            if delta == 0:
                continue
            if abs(total + delta - target) < abs(total - target):
                inferred[members] = alternative[i0]
                total += delta
                adjusted = True
            if total == target:
                break
    n_h = n_h + inferred
    if adjusted:
        status += "_adjusted"
    if total != int(round(deficit)):
        status += "_mismatch"
        known = known & ~candidates
    return n_h, known, hyb, status


def wl_hash(labels: list[str], edges: list[tuple[int, int]], iterations: int = 3) -> str:
    """Weisfeiler-Lehman hash of a labelled (quotient) graph."""

    n = len(labels)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
    current = list(labels)
    history = [sorted(current)]
    for _ in range(iterations):
        nxt = []
        for i in range(n):
            nxt.append(hashlib.sha1((current[i] + "|" + ",".join(sorted(current[j] for j in adj[i]))).encode()).hexdigest()[:16])
        current = nxt
        history.append(sorted(current))
    return hashlib.sha1(repr(history).encode()).hexdigest()


def component_types(component: np.ndarray, labels: list[str], edge_index: np.ndarray, dims: np.ndarray):
    """Hash each component's quotient graph and assign local type ids."""

    hashes = []
    n_comp = int(component.max()) + 1 if len(component) else 0
    members = [np.flatnonzero(component == c) for c in range(n_comp)]
    for c in range(n_comp):
        local = {int(a): k for k, a in enumerate(members[c])}
        edges = [(local[int(i)], local[int(j)]) for i, j in edge_index.T if int(i) in local and int(j) in local]
        hashes.append(wl_hash([labels[a] for a in members[c]], edges) + f":d{int(dims[c])}")
    type_ids: dict[str, int] = {}
    local_type = np.array([type_ids.setdefault(h, len(type_ids)) for h in hashes], dtype=np.int64)
    return local_type, hashes


_HALIDE_CHALCO = {"F", "Cl", "Br", "I", "O", "S", "Se", "Te"}


def detect_perovskite(elements, edge_index, edge_shift, frac, lattice, component, dims) -> bool:
    """Corner-sharing BX6 octahedral network (3D or layered 2D), geometric.

 Uses an extended coordination sphere (r_B + r_X + 0.9 Å) so that
 lone-pair-distorted octahedra (3 short + 3 long B-X, e.g. Sn(II), Ge(II))
 and DFT-expanded cells are still recognised; bonds in the graph keep the
 stricter CSD rule.
 """

    from prism.periodic.graph import periodic_pairs_array

    n = len(elements)
    if n == 0:
        return False
 # B-site candidates: metals plus the metalloids that form perovskites
    metal = np.array([el.is_metal(e) or e in ("Ge", "Sb", "As") for e in elements])
    anion = np.array([e in _HALIDE_CHALCO for e in elements])
    if not metal.any() or not anion.any():
        return False
    radii = np.array([el.bond_radius(e) for e in elements])
    i, j, shift, dist = periodic_pairs_array(frac, lattice, 2 * float(radii.max()) + 0.9)
    pair = (metal[i] & anion[j]) | (metal[j] & anion[i])
    close = pair & (dist < radii[i] + radii[j] + 0.9)
    i, j, shift = i[close], j[close], shift[close]
    centre = np.where(metal[i], i, j)
    ligand = np.where(metal[i], j, i)
    lig_shift = np.where(metal[i][:, None], shift, -shift)
    centres, counts = np.unique(centre, return_counts=True)
    octa = set(int(c) for c, k in zip(centres, counts) if k == 6)
    if not octa:
        return False
 # corner sharing: every bridging anion links exactly two octahedra
 # (rock salt shares an anion between six, rutile between three)
    by_ligand: dict[int, list] = {}
    for c, x, s in zip(centre, ligand, lig_shift):
        if int(c) in octa:
            by_ligand.setdefault(int(x), []).append((int(c), s))
    if any(len(m) > 2 for m in by_ligand.values()):
        return False
    bridging = sum(len(m) for m in by_ligand.values() if len(m) == 2)
    if bridging < 4 * len(octa):  # >= 4 of the 6 corners shared (3D or layered)
        return False
    from prism.periodic.graph import EdgeSet, components_and_dims

    edges = EdgeSet()
    for members in by_ligand.values():
        if len(members) == 2:
            (ca, sa), (cb, sb) = members
            edges.add(ca, cb, sa - sb, 2)
    graph = edges.to_graph()
    if graph.num_edges == 0:
        return False
    _, _, net_dims = components_and_dims(n, graph)
    return bool((net_dims >= 2).any())


def classify(elements, component, dims, edge_index, edge_shift, frac, lattice, moiety: str | None):
    heavy = [e for e in elements if e != "H"]
    has_metal = any(el.is_metal(e) for e in heavy)
    max_dim = int(dims.max()) if len(dims) else 0
    periodic = [c for c in range(len(dims)) if dims[c] > 0]
    framework_elements = Counter(elements[i] for i in range(len(elements)) if component[i] in set(periodic))
    framework_has_c = framework_elements.get("C", 0) > 0
    framework_has_metal = any(el.is_metal(e) for e in framework_elements)
    ionic = bool(moiety) and any(ch in moiety for ch in "+-")
    if (has_metal or any(e in ("Ge", "Sb", "As") for e in heavy)) and detect_perovskite(elements, edge_index, edge_shift, frac, lattice, component, dims):
        organic = any(e == "C" for e in elements)
        return "hybrid_perovskite" if organic else "perovskite"
    if max_dim == 0:
        if has_metal:
            return "molecular_metal"
        if ionic:
            return "molecular_salt"
        return "molecular_organic"
    if framework_has_metal and framework_has_c:
        return {1: "coordination_polymer_1d", 2: "coordination_polymer_2d", 3: "mof"}[max_dim]
    if framework_has_c and not framework_has_metal:
        return {1: "covalent_polymer_1d", 2: "cof_2d", 3: "cof_3d"}[max_dim]
    return {1: "inorganic_chain", 2: "inorganic_layer", 3: "inorganic_framework"}[max_dim]
