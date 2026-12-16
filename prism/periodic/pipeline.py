"""End-to-end CIF repair pipeline: RawCrystal -> PeriodicCrystal record.

Every decision is recorded as a flag so that the resulting training corpus is
auditable: which records were repaired, how, and why others were rejected.
The pipeline keeps as many structures as can be repaired without inventing
heavy-atom positions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import re

import numpy as np

from prism.periodic import elements as el
from prism.periodic.cif_source import RawCrystal
from prism.periodic.graph import (
    EdgeSet,
    cif_bonds_to_edges,
    components_and_dims,
    perceive_bonds,
    symmetrize_edges,
)
from prism.periodic.chemistry import classify, component_types, hydrogen_counts
from prism.periodic.disorder import resolve_conflicts
from prism.periodic.graph import PeriodicGraph, periodic_pairs
from prism.periodic.orbits import CellIndex, FullCell, expand_sites
from prism.periodic.validate import InvariantError, validate_record
from prism.periodic.wyckoff import (
    POINT_GROUP_INDEX,
    choose_connected_representatives,
    site_point_group,
    wyckoff_letters,
)
from prism.periodic.symops import (
    SymmetryError,
    close_group,
    identify_space_group,
    is_closed,
    metric_compatible,
    normalize_ops,
    ops_from_symbol,
    parse_xyz_operation,
)


class Reject(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclass
class PipelineConfig:
    bond_tolerance: float = 0.40  # CSD connectivity tolerance (Å)
    conflict_tol: float = 0.70
    h_conflict_tol: float = 0.50
    max_metric_violation: float = 0.02
    drop_csd_minor_disorder: bool = True
    allow_desymmetrize: bool = True
    detect_symmetry_for_p1: bool = False  # enabled for computational P1 sources
    symprec_max: float = 0.1
    max_full_cell_atoms: int = 20000
    keep_h_coords: bool = False  # preserve full-cell H for PXRD precomputation


@dataclass
class Result:
    record: dict | None
    flags: list[str] = field(default_factory=list)
    reject: str | None = None
    detail: str = ""
    stats: dict = field(default_factory=dict)


def lattice_from_cell(cell: np.ndarray) -> np.ndarray:
    """Row-vector lattice in the standard CIF orthogonalization (a ∥ x)."""

    a, b, c, alpha, beta, gamma = cell
    ca, cb, cg = np.cos(np.radians([alpha, beta, gamma]))
    sg = np.sin(np.radians(gamma))
    v = np.sqrt(max(1.0 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg, 0.0))
    if v <= 1e-6:
        raise Reject("degenerate_cell", str(cell))
    return np.array(
        [
            [a, 0.0, 0.0],
            [b * cg, b * sg, 0.0],
            [c * cb, c * (ca - cb * cg) / sg, c * v / sg],
        ]
    )


_FORMULA_TERM = re.compile(r"([A-Z][a-z]?)\s*([0-9]*\.?[0-9]*)")


def parse_formula(text: str | None) -> Counter | None:
    if not text:
        return None
    counts: Counter = Counter()
    for symbol, number in _FORMULA_TERM.findall(text.replace("'", " ")):
        if symbol in ("D", "T"):
            symbol = "H"
        try:
            counts[symbol] += float(number) if number else 1.0
        except ValueError:
            return None
    return counts or None


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def resolve_symmetry(raw: RawCrystal, flags: list[str]):
    """Return closed ``(rotations, translations)`` from the best available source."""

    rotations = translations = None
    if raw.xyz_ops:
        try:
            parsed = [parse_xyz_operation(op) for op in raw.xyz_ops]
            rotations = np.stack([p[0] for p in parsed])
            translations = np.stack([p[1] for p in parsed])
            rotations, translations = normalize_ops(rotations, translations)
            if not is_closed(rotations, translations):
                rotations, translations = close_group(rotations, translations)
                flags.append("symops_closed")
        except SymmetryError as exc:
            flags.append("symops_unparseable")
            rotations = translations = None
            last = str(exc)
        else:
            last = ""
    if rotations is None:
        try:
            rotations, translations, used = ops_from_symbol(raw.hall, raw.hm, raw.sg_number)
            flags.append(f"symops_from_{used}")
        except SymmetryError:
            rotations = np.eye(3, dtype=np.int64)[None]
            translations = np.zeros((1, 3), dtype=np.int64)
            flags.append("symmetry_missing_p1")
    return rotations, translations


def clean_sites(raw: RawCrystal, lattice: np.ndarray, cfg: PipelineConfig, flags: list[str]):
    """Element normalization, coordinates, CSD minor disorder and occupancy groups."""

    sites = []
    n_missing = n_missing_h = 0
    inv = np.linalg.inv(lattice)
    for site in raw.sites:
        element, mass, status = el.normalize_symbol(site.type_symbol, site.label)
        if status == "dummy" or (site.calc_flag or "").lower() == "dum":
            flags.append("dummy_atom_removed")
            continue
        if status == "unknown":
            raise Reject("unknown_element", f"{site.type_symbol}/{site.label}")
        if status == "isotope":
            flags.append("isotope_" + {2: "D", 3: "T"}.get(mass, "other"))
        if site.frac is None:
            if element == "H":
                n_missing_h += 1
                continue
            n_missing += 1
            continue
        frac = site.frac
        if raw.has_cartesian_only:
            frac = frac @ inv
        if cfg.drop_csd_minor_disorder and site.label.endswith("?"):
            flags.append("csd_minor_disorder_removed")
            continue
        sites.append(
            {
                "label": site.label,
                "element": element,
                "mass": mass,
                "frac": np.asarray(frac, dtype=np.float64),
                "occupancy": site.occupancy,
                "assembly": site.disorder_assembly,
                "group": site.disorder_group,
            }
        )
    if n_missing_h:
        flags.append("h_coordinates_missing")
    if n_missing:
        if n_missing == len(raw.sites) or not sites:
            raise Reject("no_coordinates")
        flags.append("heavy_coordinates_missing")
        raise Reject("partial_coordinates", f"{n_missing} heavy sites without coordinates")
    if not sites:
        raise Reject("no_coordinates")
    if raw.has_cartesian_only:
        flags.append("cartesian_converted")
    sites = select_disorder_groups(sites, flags)
    return sites


def select_disorder_groups(sites: list[dict], flags: list[str]) -> list[dict]:
    """Keep the most occupied alternative of every disorder assembly.

 Group '.'/None is always kept. Negative SHELX groups (disorder about a
 special position) are kept; their symmetry overlap is resolved later.
 """

    groups: dict[tuple, list[int]] = {}
    for i, s in enumerate(sites):
        if s["group"] is None:
            continue
        try:
            g = int(s["group"])
        except ValueError:
            g = s["group"]
        if isinstance(g, int) and g < 0:
            flags.append("disorder_special_position_group")
            continue
        groups.setdefault((s["assembly"], g), []).append(i)
    if not groups:
        return sites
    by_assembly: dict = {}
    for (assembly, g), idx in groups.items():
        occ = [sites[i]["occupancy"] for i in idx if sites[i]["occupancy"] is not None]
        mean = float(np.mean(occ)) if occ else 0.0
        by_assembly.setdefault(assembly, []).append((mean, -len(idx), str(g), idx))
    drop: set[int] = set()
    for assembly, options in by_assembly.items():
        if len(options) < 2:
            continue
        options.sort(key=lambda o: (-o[0], o[1], o[2]))
        for _, _, _, idx in options[1:]:
            drop.update(idx)
    if drop:
        flags.append("disorder_minor_group_removed")
    return [s for i, s in enumerate(sites) if i not in drop]


SYMPREC_LADDER = (1e-3, 1e-2, 5e-2, 1e-1)


def recover_symmetry(sites: list[dict], lattice: np.ndarray, cfg: "PipelineConfig"):
    """Detect the space group of a P1 structure and standardize it.

 Computational datasets (CoRE MOF, QMOF, ARC-MOF, COF and DFT sets) are
 distributed in P1. The highest-order group found on a tolerance ladder
 (ties go to the tighter tolerance) is used; the structure is rewritten in
 spglib's conventional standard setting so the Hall number, lattice
 template and Wyckoff letters are well defined. Returns ``None`` when the
 structure is genuinely P1.
 """

    import spglib

    from prism.periodic.symops import normalize_ops

    elements = [s["element"] for s in sites]
    kinds = {e: k + 1 for k, e in enumerate(sorted(set(elements)))}
    numbers = np.array([kinds[e] + (1000 if s["mass"] == 2 else 0) for e, s in zip(elements, sites)])
 # spglib accepts periodic positions directly. Its conventional-setting
 # standardization below is an explicit basis/space-group conversion, not
 # a modulo operation on the coordinates used by the model.
    frac = np.stack([s["frac"] for s in sites])
    best = None
    for symprec in SYMPREC_LADDER:
        if symprec > cfg.symprec_max:
            break
        try:
            dataset = spglib.get_symmetry_dataset((lattice, frac, numbers), symprec=symprec)
        except Exception:
            dataset = None
        if dataset is None:
            continue
        order = len(dataset.rotations)
        if best is None or order > best[0]:
            best = (order, symprec, dataset)
    if best is None or best[2].number == 1:
        return None
    _, symprec, dataset = best
    std_lattice = np.asarray(dataset.std_lattice, dtype=np.float64)
    a, b, c = np.linalg.norm(std_lattice, axis=1)
    alpha = np.degrees(np.arccos(np.dot(std_lattice[1], std_lattice[2]) / (b * c)))
    beta = np.degrees(np.arccos(np.dot(std_lattice[0], std_lattice[2]) / (a * c)))
    gamma = np.degrees(np.arccos(np.dot(std_lattice[0], std_lattice[1]) / (a * b)))
    new_lattice = lattice_from_cell(np.array([a, b, c, alpha, beta, gamma]))
    sym = spglib.get_symmetry_from_database(int(dataset.hall_number))
    rotations = np.asarray(sym["rotations"], dtype=np.int64)
    translations = np.round(np.asarray(sym["translations"]) * 24).astype(np.int64) % 24
    rotations, translations = normalize_ops(rotations, translations)
    inverse = {v: k for k, v in kinds.items()}
    new_sites = []
    for k, (pos, num) in enumerate(zip(dataset.std_positions, dataset.std_types)):
        num = int(num)
        mass = 2 if num > 1000 else 0
        element = inverse[num - 1000 if num > 1000 else num]
        new_sites.append({"label": f"{element}{k + 1}", "element": element, "mass": mass, "frac": np.asarray(pos, dtype=np.float64), "occupancy": None, "assembly": None, "group": None})
    tag = f"sg{int(dataset.number)}_tol{symprec:g}"
    return new_lattice, rotations, translations, new_sites, tag


def _with_cell(raw: RawCrystal, lattice: np.ndarray) -> RawCrystal:
    import copy

    a, b, c = np.linalg.norm(lattice, axis=1)
    alpha = np.degrees(np.arccos(np.dot(lattice[1], lattice[2]) / (b * c)))
    beta = np.degrees(np.arccos(np.dot(lattice[0], lattice[2]) / (a * c)))
    gamma = np.degrees(np.arccos(np.dot(lattice[0], lattice[1]) / (a * b)))
    out = copy.copy(raw)
    out.cell = np.array([a, b, c, alpha, beta, gamma])
    out.bonds = []  # CIF labels no longer apply to the standardized cell
    out.z = None
    return out


def resolve_partial_occupancy(sites: list[dict], flags: list[str]) -> list[dict]:
    """Order sites so that the most occupied alternative is expanded first."""

    if not any(s["occupancy"] is not None and s["occupancy"] < 0.99 for s in sites):
        return sites
    flags.append("partial_occupancy")
    order = sorted(range(len(sites)), key=lambda i: (-(sites[i]["occupancy"] or 1.0), i))
    return [sites[i] for i in order]


def build_full_cell(sites, rotations, translations, lattice, cfg: PipelineConfig, flags: list[str]) -> FullCell:
    cell = expand_sites(
        [s["element"] for s in sites],
        [s["mass"] for s in sites],
        [s["frac"] for s in sites],
        [s["label"] for s in sites],
        [s["occupancy"] for s in sites],
        rotations,
        translations,
        lattice,
        conflict_tol=0.01,
    )
    if cell.duplicate_count or cell.near_duplicate_count:
        flags.append("generated_atoms_merged")
    if cell.substitutional:
        flags.append("substitutional_site_merged")
    if any(o.dof < 3 for o in cell.orbits):
        flags.append("special_positions")
    if any(o.snapped_distance > 0.2 for o in cell.orbits):
        flags.append("snapped_near_special")
    return cell


HEAVY_CONFLICT = 0.85  # Å; shortest real heavy-atom bonds are ~1.1 Å
H_CONFLICT = 0.60  # Å; H-heavy / H-H alternatives


def find_conflicts(cell: FullCell, is_heavy: np.ndarray, lattice: np.ndarray):
    out = []
    for i, j, _, d in periodic_pairs(cell.atom_frac, lattice, HEAVY_CONFLICT):
        if i == j:
 # an atom overlapping its own translate means a broken cell
            out.append((i, j, d))
            continue
        limit = HEAVY_CONFLICT if (is_heavy[i] and is_heavy[j]) else H_CONFLICT
        if d < limit:
            out.append((i, j, d))
    return out


def cif_graph(raw: RawCrystal, cell: FullCell, rotations, translations, lattice, flags):
    """Periodic edges from the CIF bond loop (None when no usable bonds)."""

    if not raw.bonds:
        return None
    index = CellIndex(cell.atom_frac, lattice)
    mapped, unmapped = cif_bonds_to_edges(raw.bonds, cell, index, rotations, translations)
    if unmapped:
        flags.append("cif_bonds_unmapped")
    if not mapped:
        return None
    edges, bad = symmetrize_edges(mapped, cell, index, rotations, translations, source=0)
    if bad:
        flags.append("bond_symmetry_inconsistent")
    return edges.to_graph()


def perceived_graph(raw: RawCrystal, cell: FullCell, lattice, cfg) -> PeriodicGraph:
    elements = [cell.orbits[o].element for o in cell.atom_orbit]
    radii = np.array([el.bond_radius(e, raw.bond_radii) for e in elements])
    metals = np.array([el.is_metal(e) for e in elements])
    edges = EdgeSet()
    for i, j, s in perceive_bonds(elements, cell.atom_frac, lattice, radii, tolerance=cfg.bond_tolerance, is_metal=metals):
        edges.add(i, j, s, 2)
    return edges.to_graph()


def remap_graph(graph: PeriodicGraph, old: FullCell, new: FullCell, keep: np.ndarray, lattice) -> PeriodicGraph:
    index = CellIndex(new.atom_frac, lattice)
    idx, shift = index.match(old.atom_frac, tol=0.05)
    edges = EdgeSet()
    for (i, j), s, src in zip(graph.edge_index.T, graph.edge_shift, graph.edge_source):
        if not (keep[i] and keep[j]) or idx[i] < 0 or idx[j] < 0:
            continue
        edges.add(int(idx[i]), int(idx[j]), s + shift[j] - shift[i], int(src))
    return edges.to_graph()


def drop_bad_bonds(graph: PeriodicGraph, cell: FullCell, lattice, raw, flags) -> PeriodicGraph:
    """Remove CIF bonds that are geometrically impossible (< 0.5 Å or > r+r+1 Å)."""

    if graph.num_edges == 0:
        return graph
    elements = [cell.orbits[o].element for o in cell.atom_orbit]
    radii = np.array([el.bond_radius(e, raw.bond_radii) for e in elements])
    i, j = graph.edge_index
    vec = (cell.atom_frac[j] + graph.edge_shift - cell.atom_frac[i]) @ lattice
    d = np.linalg.norm(vec, axis=-1)
    ok = (d > 0.5) & (d < np.minimum(radii[i] + radii[j] + 1.0, 4.4))
    if not ok.all():
        flags.append("implausible_bonds_removed")
        return PeriodicGraph(graph.edge_index[:, ok], graph.edge_shift[ok], graph.edge_source[ok])
    return graph


def subset_cell(cell: FullCell, keep: np.ndarray, rotations, translations, lattice, cfg) -> FullCell:
    """Re-expand the kept atoms under (possibly lowered) operations."""

    atoms = np.flatnonzero(keep)
    orbits = cell.orbits
 # representatives first so that orbit order and labels stay stable
    order = sorted(atoms, key=lambda a: (cell.atom_op[a] != 0, orbits[cell.atom_orbit[a]].source_index, a))
    return expand_sites(
        [orbits[cell.atom_orbit[a]].element for a in order],
        [orbits[cell.atom_orbit[a]].mass for a in order],
        [cell.atom_frac[a] for a in order],
        [orbits[cell.atom_orbit[a]].labels[0] if cell.atom_op[a] == 0 else f"{orbits[cell.atom_orbit[a]].labels[0]}_{a}" for a in order],
        [orbits[cell.atom_orbit[a]].occupancy for a in order],
        rotations,
        translations,
        lattice,
        conflict_tol=0.01,
    )


def expected_cell_hydrogens(raw: RawCrystal, n_ops: int, flags) -> float | None:
    formula = parse_formula(raw.formula_sum)
    if formula is None or raw.z is None or raw.z <= 0:
        return None
    return float(formula.get("H", 0.0) * raw.z)


def formula_consistency(raw: RawCrystal, elements: list[str], flags) -> float | None:
    formula = parse_formula(raw.formula_sum)
    if formula is None or not raw.z:
        return None
    expected = {k: v * raw.z for k, v in formula.items() if k != "H"}
    found = Counter(e for e in elements if e != "H")
    total = sum(expected.values())
    if total <= 0:
        return None
    diff = sum(abs(expected.get(k, 0) - found.get(k, 0)) for k in set(expected) | set(found))
    ratio = diff / total
    if ratio > 0.02:
        flags.append("formula_mismatch")
        if sum(found.values()) < 0.8 * total:
            flags.append("heavy_atoms_missing_vs_formula")
    return ratio


def build_record(raw, sg, lattice, rotations, translations, cell: FullCell, graph: PeriodicGraph, flags, cfg):
    elements_all = [cell.orbits[o].element for o in cell.atom_orbit]
    is_heavy_all = np.array([e != "H" for e in elements_all])
    exp_h = expected_cell_hydrogens(raw, len(rotations), flags)
    n_h, h_known, hyb, h_status = hydrogen_counts(elements_all, cell.atom_frac, lattice, graph.edge_index, graph.edge_shift, exp_h, cell.atom_orbit)
    flags.append("h_" + h_status)
    deuterium = np.zeros(len(elements_all), dtype=np.int64)
    if any(o.mass == 2 for o in cell.orbits if o.element == "H"):
        is_d = np.array([cell.orbits[o].mass == 2 for o in cell.atom_orbit])
        for (i, j) in graph.edge_index.T:
            if is_d[j] and is_heavy_all[i]:
                deuterium[i] += 1

 # ---- heavy-atom sub-crystal (the generative object) -----------------
    heavy_orbits = [o for o in range(len(cell.orbits)) if cell.orbits[o].element != "H"]
    if not heavy_orbits:
        raise Reject("no_heavy_atoms")
    orbit_map = -np.ones(len(cell.orbits), dtype=np.int64)
    orbit_map[heavy_orbits] = np.arange(len(heavy_orbits))
    atoms = np.flatnonzero(is_heavy_all)
    atom_map = -np.ones(len(elements_all), dtype=np.int64)
    atom_map[atoms] = np.arange(len(atoms))
    keep_edges = is_heavy_all[graph.edge_index[0]] & is_heavy_all[graph.edge_index[1]]
    edge_index = atom_map[graph.edge_index[:, keep_edges]]
    edge_shift = graph.edge_shift[keep_edges]
    edge_source = graph.edge_source[keep_edges]
    heavy_graph = PeriodicGraph(edge_index, edge_shift, edge_source)
    comp, _, dims = components_and_dims(len(atoms), heavy_graph)
    elements = [elements_all[a] for a in atoms]
    labels = [f"{elements[k]}:{int(n_h[a])}" for k, a in enumerate(atoms)]
    local_type, hashes = component_types(comp, labels, edge_index, dims)
    category = classify(elements, comp, dims, edge_index, edge_shift, cell.atom_frac[atoms], lattice, raw.formula_moiety)
    formula_ratio = formula_consistency(raw, elements_all, flags)

 # ---- close non-bonded contacts (QC) ---------------------------------
    bonded = {(int(i), int(j), tuple(int(x) for x in s)) for (i, j), s in zip(edge_index.T, edge_shift)}
    close = 0
    for i, j, s, d in periodic_pairs(cell.atom_frac[atoms], lattice, 1.6):
        if (i, j, tuple(int(x) for x in s)) not in bonded and d < 1.6:
            if not (el.is_metal(elements[i]) or el.is_metal(elements[j])):
                close += 1
    if close:
        flags.append("short_nonbonded_contacts")

    letters = wyckoff_letters(cell, lattice, sg.number, is_heavy_all)
    if letters is None:
        flags.append("wyckoff_letters_unavailable")
    orbits = [cell.orbits[o] for o in heavy_orbits]
    basis = np.zeros((len(orbits), 3, 3), dtype=np.float32)
    for k, o in enumerate(orbits):
        basis[k, : o.dof] = o.basis
    composition = Counter(elements)
 # Representative reselection can change the integer image gauge of the
 # intermediate FullCell. Persist the exact unwrapped operation images and
 # transform every periodic bond by the same vertex offsets. Older records
 # remain valid: record_to_sample already performs this lossless conversion.
    atom_shift = cell.atom_shift[atoms].astype(np.int64)
    raw_atom_frac = cell.atom_frac[atoms] - atom_shift
    raw_edge_shift = edge_shift.astype(np.int64)
    if edge_index.size:
        raw_edge_shift = raw_edge_shift + atom_shift[edge_index[1]] - atom_shift[edge_index[0]]
    record = {
        "schema": "prism.periodic_crystal.v1",
        "id": f"{raw.source}:{raw.source_id}",
        "source": raw.source,
        "source_id": raw.source_id,
        "sg_number": int(sg.number),
        "hall": sg.hall,
        "hall_number": int(sg.hall_number) if sg.hall_number else 0,
        "hm": sg.hm,
        "crystal_system": sg.crystal_system,
        "cell": np.asarray(raw.cell, dtype=np.float64) if not any(f.startswith("desymmetrized") for f in flags) else np.asarray(raw.cell),
        "lattice": lattice.astype(np.float64),
        "ops_rot": rotations.astype(np.int8),
        "ops_trans": translations.astype(np.int8),
        "orbit_z": np.array([el.atomic_number(o.element) for o in orbits], dtype=np.int16),
        "orbit_rep_frac": np.stack([o.rep_frac for o in orbits]).astype(np.float64),
        "orbit_mult": np.array([o.multiplicity for o in orbits], dtype=np.int16),
        "orbit_dof": np.array([o.dof for o in orbits], dtype=np.int8),
        "orbit_basis": basis,
        "orbit_site_pg": np.array([POINT_GROUP_INDEX.get(site_point_group(rotations[o.stabilizer]), -1) for o in orbits], dtype=np.int8),
        "orbit_wyckoff": [letters[o] if letters else "" for o in heavy_orbits],
        "orbit_snap": np.array([o.snapped_distance for o in orbits], dtype=np.float32),
        "orbit_label": [o.labels[0] for o in orbits],
        "atom_orbit": orbit_map[cell.atom_orbit[atoms]].astype(np.int32),
        "atom_op": cell.atom_op[atoms].astype(np.int16),
        "atom_shift": np.zeros((len(atoms), 3), dtype=np.int64),
        "atom_frac": raw_atom_frac.astype(np.float64),
        "atom_z": np.array([el.atomic_number(e) for e in elements], dtype=np.int16),
        "atom_nh": n_h[atoms].astype(np.int8),
        "atom_nh_known": h_known[atoms],
        "atom_nd": deuterium[atoms].astype(np.int8),
        "atom_hyb": hyb[atoms].astype(np.int8),
        "atom_component": comp.astype(np.int32),
        "edge_index": edge_index.astype(np.int32),
        "edge_shift": raw_edge_shift,
        "edge_source": edge_source.astype(np.int8),
        "component_dim": dims.astype(np.int8),
        "component_type": local_type.astype(np.int32),
        "component_hash": hashes,
        "category": category,
        "flags": sorted(set(flags)),
        "meta": {
            "formula_sum": raw.formula_sum,
            "formula_moiety": raw.formula_moiety,
            "z": raw.z,
            "name": raw.name,
            "temperature": raw.temperature,
            "r_factor": raw.r_factor,
            "n_cell_h_explicit": int((~is_heavy_all).sum()),
            "n_cell_h_expected": exp_h,
            "formula_mismatch_ratio": formula_ratio,
            "composition": dict(composition),
            "n_close_contacts": close,
            "declared_sg_number": raw.sg_number,
        },
    }
    if cfg.keep_h_coords:
        h_atoms = np.flatnonzero(~is_heavy_all)
        record["h_frac"] = cell.atom_frac[h_atoms].astype(np.float64)
        record["h_mass"] = np.array([cell.orbits[o].mass for o in cell.atom_orbit[h_atoms]], dtype=np.int8)
    record["chemistry_key"] = hashlib.sha1("|".join(sorted(set(hashes))).encode()).hexdigest()
    try:
        validate_record(record)
    except InvariantError as exc:
        raise Reject("invariant_violation", str(exc)) from exc
    return record


def process(raw: RawCrystal, cfg: PipelineConfig | None = None) -> Result:
    cfg = cfg or PipelineConfig()
    chemical_source_raw = raw
    flags: list[str] = []
    try:
        if raw.cell is None:
            raise Reject("no_cell")
        if not raw.sites:
            raise Reject("no_coordinates")
        lattice = lattice_from_cell(raw.cell)
        volume = abs(np.linalg.det(lattice))
        if volume < 5.0:
            raise Reject("degenerate_cell", f"V={volume:.2f}")
        rotations, translations = resolve_symmetry(raw, flags)
        violation = metric_compatible(rotations, lattice)
        if violation > cfg.max_metric_violation:
            raise Reject("cell_symmetry_incompatible", f"{violation:.3g}")
        sites = clean_sites(raw, lattice, cfg, flags)
        sites = resolve_partial_occupancy(sites, flags)
        if raw.meta.get("parser") == "pymatgen":
            flags.append("parsed_with_pymatgen_fallback")
        if (cfg.detect_symmetry_for_p1 or raw.meta.get("parser") == "pymatgen") and len(rotations) == 1 and len(sites) > 1:
            found = recover_symmetry(sites, lattice, cfg)
            if found is not None:
                lattice, rotations, translations, sites, detected = found
                raw = _with_cell(raw, lattice)
                flags.append(f"symmetry_recovered_{detected}")
        cell = build_full_cell(sites, rotations, translations, lattice, cfg, flags)
        if len(cell.atom_frac) > cfg.max_full_cell_atoms:
            raise Reject("too_many_atoms", str(len(cell.atom_frac)))
        graph = cif_graph(raw, cell, rotations, translations, lattice, flags)

 # ---- disorder conflicts -> minimal symmetry lowering ------------
        elements = [cell.orbits[o].element for o in cell.atom_orbit]
        is_heavy = np.array([e != "H" for e in elements])
        conflicts = find_conflicts(cell, is_heavy, lattice)
        if conflicts:
            occupancy = np.array([cell.orbits[o].occupancy if cell.orbits[o].occupancy is not None else 1.0 for o in cell.atom_orbit])
            listing = np.array([cell.orbits[o].source_index for o in cell.atom_orbit], dtype=np.float64)
 # H last, then most occupied, then the listed ASU (identity image)
 # as one coherent alternative, then listing order
            priority = 1e7 * (~is_heavy) + 1e6 * (1.0 - occupancy) + 1e4 * (cell.atom_op != 0) + listing / (listing.max() + 1.0) * 1e3
            res = resolve_conflicts(cell, conflicts, is_heavy, priority, rotations, translations, lattice)
            flags.append("disorder_overlap_resolved")
            if res.removed_heavy:
                flags.append("disorder_overlap_heavy_removed")
            if res.lowered:
                flags.append("desymmetrized")
            rotations, translations = res.rotations, res.translations
            new_cell = subset_cell(cell, res.keep, rotations, translations, lattice, cfg)
            if graph is not None:
                graph = remap_graph(graph, cell, new_cell, res.keep, lattice)
            cell = new_cell
            elements = [cell.orbits[o].element for o in cell.atom_orbit]
            is_heavy = np.array([e != "H" for e in elements])
            if find_conflicts(cell, is_heavy, lattice):
                raise Reject("unresolved_disorder")
        try:
            sg = identify_space_group(rotations, translations)
        except SymmetryError as exc:
            raise Reject("unidentified_space_group", str(exc)) from exc
        if raw.sg_number and sg.number != raw.sg_number and "desymmetrized" not in flags:
            flags.append("sg_number_mismatch")
        if sg.hall_number is None:
            flags.append("nonstandard_setting")

        if graph is None or graph.num_edges == 0:
            graph = perceived_graph(raw, cell, lattice, cfg)
            flags.append("bonds_perceived")
        graph = drop_bad_bonds(graph, cell, lattice, raw, flags)

 # ---- connected ASU representatives -------------------------------
        try:
            cell = choose_connected_representatives(cell, is_heavy, graph.edge_index, graph.edge_shift, rotations, translations, lattice)
        except ValueError:
            flags.append("representative_reselection_failed")
        record = build_record(raw, sg, lattice, rotations, translations, cell, graph, flags, cfg)
        from prism.periodic.chemical_features import extract_explicit_features, add_monatomic_moiety_charges
        record, chemical_diagnostics = extract_explicit_features(chemical_source_raw, record)
        record, moiety_diagnostics = add_monatomic_moiety_charges(record)
        record["chemical_feature_provenance"] = {"explicit":chemical_diagnostics,"moiety":moiety_diagnostics}
        stats = {
            "sg": sg.number,
            "n_ops": int(len(rotations)),
            "n_orbits": int(len(record["orbit_z"])),
            "n_cell_heavy": int(len(record["atom_z"])),
            "n_special_orbits": int((record["orbit_dof"] < 3).sum()),
            "max_dim": int(record["component_dim"].max()) if len(record["component_dim"]) else 0,
            "category": record["category"],
        }
        return Result(record=record, flags=record["flags"], stats=stats)
    except Reject as exc:
        return Result(record=None, flags=sorted(set(flags)), reject=exc.reason, detail=exc.detail)
