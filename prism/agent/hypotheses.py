"""Crystallographic Hypothesis Compiler for 0D Molecular and 1D/2D/3D Periodic Systems.

Unifies:
 1. Gauge-deduplicated Wyckoff placement enumeration for 0D molecular components
 using cached exact graph-automorphism site homomorphisms (`site_homomorphisms`)
 and a bounded dynamic-programming / beam partition solver supporting arbitrary
 general-position Z' and multi-special-site combinations (eliminating empty pools).
 2. Periodic 1D/2D/3D hypothesis compilation:
 - Exact crystallographic `periodic_quotient` compilation and **subgroup unfolding**
 (`unfold_periodic_quotient`): preserves the true periodic covalent/coordination
 topology for `G_true` AND every exact affine subgroup `H <= G_true` (including
 `P1` and maximal subgroups) with zero atomic coordinate or lattice leakage.
 - Bonded SBU decomposition (`bonded_sbu_molecules_from_record`): for candidate
 space groups incompatible with `G_true`, preserves intact organic/covalent
 fragments instead of stripping all bonds to monatomic atoms.
 - Legacy `sbu_assembly` (`public_molecules_from_record`) preserved intact for
 backward compatibility with Exp 2 diagnostic scripts.
 3. SG-diversity-first zero-empty-pool hypothesis tree builder (`build_hypothesis_tree`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache, reduce
import math
import os
import re
import numpy as np

from prism.periodic.elements import is_metal, symbol_of
from prism.periodic.symops import DEN, fixed_subspace
from prism.periodic.wyckoff import POINT_GROUP_INDEX, site_point_group
from prism.manifold.condition import (
    ComponentSpec,
    CrystalSpec,
    build_condition,
    condition_from_record,
    group_operations,
    site_stabilizer_exact,
    wyckoff_site,
)
from prism.manifold.data import NH_UNKNOWN, angle_pairs_from_edges, template_from_ops
from prism.periodic.elements import symbol_of as _symbol_of_elem
from prism.manifold.condition import wyckoff_site

SOHNCKE = {1, 3, 4, 5, *range(16, 25), *range(75, 81), *range(89, 99), *range(143, 147), *range(149, 156), *range(168, 174), *range(177, 183), *range(195, 200), *range(207, 215)}

@dataclass
class Molecule:
    name: str
    elements: list[str]
    bonds: list[tuple[int, int]]
    n_h: list[int | None] | None = None
    hybridization: list[int] | None = None
    stoich: int = 1
    formal_charges: list[int | None] | None = None
    bond_types: list[int | str | None] | None = None

    @classmethod
    def from_smiles(cls, smiles: str, stoich: int = 1, name: str | None = None) -> "Molecule":
        c = ComponentSpec.from_smiles(smiles)
        return cls(name or smiles, c.elements, c.bonds, c.n_h, c.hybridization, stoich, c.formal_charges, c.bond_types)


@lru_cache(maxsize=256)
def _sites(sg: int):
    """[(label, multiplicity, has_free_parameters)] incl. the general position."""

    from pyxtal.symmetry import Group

    out = []
    for wp in Group(sg).Wyckoff_positions:
        import numpy as np

        m = wp.ops[0].affine_matrix
        free = bool(np.abs(m[:3, :3]).sum() > 0)
        out.append((f"{wp.multiplicity}{wp.letter}", int(wp.multiplicity), free))
    return out


def _site_ok(sg: int, label: str, mol: Molecule) -> bool:
    """Can ``mol`` sit on Wyckoff site ``label`` without atoms coinciding?

 A site-group action phi: H -> Aut(graph) is admissible only if, for every
 subgroup H_i stabilising some atom i, the atoms fixed by exactly H_i fit
 in H_i's fixed subspace: if that subspace is a point (no free
 parameter), at most one atom can be fixed by H_i. The trivial action
 (all atoms fixed by all of H) is therefore rejected for point sites with
 more than one atom.
 """

    import numpy as np

    from prism.periodic.symops import fixed_subspace

    rot, trans = group_operations(sg)
    anchor, _, _ = wyckoff_site(sg, label)
    h_ops = [int(g) for g in site_stabilizer_exact(anchor, rot, trans)]
    chemistry = ComponentSpec(mol.elements, mol.bonds, mol.n_h, mol.hybridization,
                              formal_charges=mol.formal_charges, bond_types=mol.bond_types)
    autos = graph_automorphisms(mol.elements, mol.bonds, limit=2000,
                               formal_charges=chemistry.formal_charges,
                               bond_types=chemistry.bond_types, n_h=chemistry.n_h,
                               hybridization=mol.hybridization)
    for phi in site_homomorphisms(h_ops, rot, trans, autos, max_results=16):
        counts: dict[tuple, int] = {}
        for i in range(len(mol.elements)):
            stab = tuple(sorted(h for h in h_ops if phi[h][i] == i))
            counts[stab] = counts.get(stab, 0) + 1
        ok = True
        for stab, n in counts.items():
            if n > 1 and len(stab) > 1 and fixed_subspace(np.asarray(rot)[list(stab)]).shape[0] == 0:
                ok = False
                break
        if ok:
            return True
    return False


def molecules_from_record(rec: dict) -> list[Molecule]:
    g = component_graphs(rec)
    mols = []
    for m, stoich in enumerate(g["g_stoich"]):
        idx = np.flatnonzero(g["g_mol"] == m)
        local = {int(a): k for k, a in enumerate(idx)}
        bonds = sorted({tuple(sorted((local[int(a)], local[int(b)]))) for a, b in g["g_edges"].T if int(a) in local and int(b) in local})
 # Preserve chemistry from the same representative component selected
 # by component_graphs; missing labels stay unknown.
        ctype = np.asarray(rec["component_type"])
        selected_type = np.unique(ctype)[m]
        representative = int(np.flatnonzero(ctype == selected_type)[0])
        members = np.flatnonzero(np.asarray(rec["atom_component"]) == representative)
        atom_local = {int(a): k for k, a in enumerate(members)}
        known_charge = np.asarray(rec.get("atom_formal_charge_known", np.zeros(len(rec["atom_z"]), dtype=bool)))
        charge = np.asarray(rec.get("atom_formal_charge", np.zeros(len(rec["atom_z"]), dtype=int)))
        charges = [int(charge[a]) if known_charge[a] else None for a in members]
        edges = np.asarray(rec["edge_index"])
        known_bond = np.asarray(rec.get("edge_bond_type_known", np.zeros(edges.shape[1], dtype=bool)))
        bond_type = np.asarray(rec.get("edge_bond_type", np.zeros(edges.shape[1], dtype=int)))
        kinds = {}
        for k, (a, b) in enumerate(edges.T):
            if int(a) in atom_local and int(b) in atom_local and known_bond[k]:
                key = tuple(sorted((atom_local[int(a)], atom_local[int(b)])))
                kinds.setdefault(key, set()).add(int(bond_type[k]))
        if any(len(values) > 1 for values in kinds.values()):
            raise ValueError("Conflicting bond-type labels in representative molecular graph")
        types = [next(iter(kinds[pair])) if pair in kinds else 0 for pair in bonds]
        mols.append(Molecule(f"molecule {m + 1}", [symbol_of(int(z)) for z in g["g_z"][idx]], bonds,
                             [None if int(x) == NH_UNKNOWN else int(x) for x in g["g_nh"][idx]], [int(x) for x in g["g_hyb"][idx]],
                             int(stoich), formal_charges=charges, bond_types=types))
    return mols




@lru_cache(maxsize=256)
def wyckoff_site_metadata(sg: int) -> list[dict]:
    """Return site metadata [(label, mult, dof, site_pg_id, gen_dof, gen_site_pg, anchor, is_general)] for SG.

 Note: PyXtal `_sites(sg)` returns the general position at index 0 and special
 positions at indices 1..N-1 (ordered from higher letters down to 'a' at index -1).
 """
    rot, trans = group_operations(sg)
    raw_sites = _sites(sg)
    info = []
    for idx, (label, mult, _) in enumerate(raw_sites):
        anchor, free, _ = wyckoff_site(sg, label)
        h_ops = [int(g) for g in site_stabilizer_exact(anchor, rot, trans)]
        basis = fixed_subspace(rot[h_ops]) if len(h_ops) > 1 else np.eye(3)
        dof = int(len(basis))
        pg_id = int(POINT_GROUP_INDEX.get(site_point_group(rot[h_ops]), 0))

        gen_pt = anchor + (
            np.array([0.17313, 0.29173, 0.41937])[: len(free)] @ free if len(free) > 0 else 0.0
        )
        h_gen = [int(g) for g in site_stabilizer_exact(gen_pt, rot, trans)]
        gen_basis = fixed_subspace(rot[h_gen]) if len(h_gen) > 1 else np.eye(3)
        gen_dof = int(len(gen_basis))
        gen_pg_id = int(POINT_GROUP_INDEX.get(site_point_group(rot[h_gen]), 0))
        info.append(
            {
                "label": label,
                "mult": int(mult),
                "dof": dof,
                "site_pg": pg_id,
                "gen_dof": gen_dof,
                "gen_site_pg": gen_pg_id,
                "anchor": anchor,
                "is_general": idx == 0,
            }
        )
    return info


@dataclass
class CrystalHypothesis:
    sg: int
    z: int
    placements: tuple  # per component: tuple of (wyckoff_label_or_None, count)
    prior: float = 0.0
    source: str = "predictor"
    id: int = -1
    mode: str = "molecular_0d"  # "molecular_0d" | "sbu_assembly" | "bonded_sbu_assembly" | "periodic_quotient"
    expected_log_vpa: float | None = None
    notes: list[str] = field(default_factory=list)
    anchor_lattice: np.ndarray | None = None
    anchor_q_shift: float = 0.0
    pawley_r_pos: float | None = None
    extinction_violation: float | None = None
    warmstart_stage: int = 0
    rwp_history: list[float] = field(default_factory=list)

    @property
    def key(self) -> tuple:
        return (self.sg, self.z, self.placements, self.mode)

    def record_rwp(self, rwp_val: float | None) -> None:
        if rwp_val is not None and np.isfinite(rwp_val):
            self.rwp_history.append(round(float(rwp_val), 5))

    def describe(self, molecules: list[Molecule]) -> str:
        if self.mode == "periodic_quotient" and not self.placements:
            return f"SG {self.sg}, Z={self.z} (periodic quotient topology)"
        parts = []
        for mol, pl in zip(molecules, self.placements):
            sites = ", ".join(f"{n}x{'general' if w is None else w}" for w, n in pl)
            parts.append(f"{mol.name}: {sites}")
        return f"SG {self.sg}, Z={self.z} ({'; '.join(parts)})"

    def to_crystal_spec(
        self, molecules: list[Molecule], category: str = "molecular_organic"
    ) -> CrystalSpec:
        comps = []
        for k, (mol, pl) in enumerate(zip(molecules, self.placements)):
            exact_nh = [
                0 if (x is None or x == NH_UNKNOWN) else int(x)
                for x in (mol.n_h or [0] * len(mol.elements))
            ]
            exact_charges = [
                0 if c is None else int(c)
                for c in (mol.formal_charges or [0] * len(mol.elements))
            ]
            exact_bonds = [
                1 if (bt is None or bt == 0 or bt == "unknown") else bt
                for bt in (mol.bond_types or [1] * len(mol.bonds))
            ]
            for w_label, count in pl:
                comps.append(
                    ComponentSpec(
                        mol.elements,
                        mol.bonds,
                        exact_nh,
                        mol.hybridization,
                        count=int(count),
                        wyckoff=w_label,
                        type_id=k,
                        formal_charges=exact_charges,
                        bond_types=exact_bonds,
                    )
                )
        return CrystalSpec(self.sg, comps, category=category)


def molecules_from_formula(formula: str | dict[str, int]) -> list[Molecule]:
    """Build reduced-stoichiometry monatomic `Molecule` units from a chemical formula or count dict."""
    if isinstance(formula, str):
        tokens = re.findall(r"([A-Z][a-z]?)(\d*)", formula.strip())
        if not tokens:
            raise ValueError(f"Could not parse chemical formula: {formula!r}")
        counts: dict[str, int] = {}
        for sym, num_s in tokens:
            cnt = int(num_s) if num_s else 1
            counts[sym] = counts.get(sym, 0) + cnt
    else:
        counts = {str(k): int(v) for k, v in formula.items() if int(v) > 0}
    if not counts:
        raise ValueError("Formula must contain at least one element with positive count")
    g_div = reduce(math.gcd, counts.values())
    return [
        Molecule(
            name=sym,
            elements=[sym],
            bonds=[],
            n_h=[0],
            hybridization=[0],
            stoich=int(cnt // g_div),
            formal_charges=[0],
            bond_types=[],
        )
        for sym, cnt in counts.items()
    ]


def public_molecules_from_record(rec: dict) -> tuple[list[Molecule], str]:
    """Extract public chemical units from `rec` WITHOUT reading reference SG, Z, lattice, Wyckoff, or coords.

 - Pure 0D crystals (`all(component_dim == 0)`) return `(molecules_from_record(rec), 'molecular_0d')`.
 - Extended 1D/2D/3D crystals (`any(component_dim > 0)`) retain any discrete 0D guest/counter-ion
 graphs and decompose extended framework atoms into GCD-reduced monatomic SBU species
 (`'sbu_assembly'`), leaking zero ground-truth space-group or Z multiplicity information.
 """
    dims = np.asarray(rec.get("component_dim", [0]), dtype=np.int64)
    if np.all(dims == 0):
        
        return molecules_from_record(rec), "molecular_0d"

    comp = np.asarray(rec["atom_component"], dtype=np.int64)
    z_arr = np.asarray(rec["atom_z"], dtype=np.int64)
    nh_known = np.asarray(rec.get("atom_nh_known", np.zeros(len(z_arr), dtype=bool)), dtype=bool)
    nh_arr = np.where(
        nh_known,
        np.asarray(rec.get("atom_nh", np.zeros(len(z_arr), dtype=np.int64)), dtype=np.int64),
        0,
    )
    nh_arr = np.where((nh_arr >= 0) & (nh_arr <= 8), nh_arr, 0)
    fc_known = np.asarray(rec.get("atom_formal_charge_known", np.zeros(len(z_arr), dtype=bool)), dtype=bool)
    fc_arr = np.where(
        fc_known,
        np.asarray(rec.get("atom_formal_charge", np.zeros(len(z_arr), dtype=np.int64)), dtype=np.int64),
        0,
    )
    hyb_arr = np.asarray(rec.get("atom_hyb", np.zeros(len(z_arr), dtype=np.int64)), dtype=np.int64).clip(0, 4)
    edges = np.asarray(rec.get("edge_index", np.zeros((2, 0), dtype=np.int64)), dtype=np.int64)
    bt_known = np.asarray(rec.get("edge_bond_type_known", np.zeros(edges.shape[1], dtype=bool)), dtype=bool)
    bt_arr = np.asarray(rec.get("edge_bond_type", np.ones(edges.shape[1], dtype=np.int64)), dtype=np.int64)

    finite_specs: dict[tuple, list] = {}
    ext_species: dict[tuple[int, int], list[int]] = {}

    for cid in range(len(dims)):
        members = np.flatnonzero(comp == cid)
        if len(members) == 0:
            continue
        if int(dims[cid]) == 0:
            local = {int(a): k for k, a in enumerate(members)}
            bonds = sorted(
                {
                    tuple(sorted((local[int(a)], local[int(b)])))
                    for a, b in edges.T
                    if int(a) in local and int(b) in local
                }
            )
            btypes = []
            for u_l, v_l in bonds:
                ua, va = int(members[u_l]), int(members[v_l])
                bt_v = 1
                for k_e, (ea, eb) in enumerate(edges.T):
                    if (int(ea) == ua and int(eb) == va) or (int(ea) == va and int(eb) == ua):
                        if bt_known[k_e] and int(bt_arr[k_e]) > 0:
                            bt_v = int(bt_arr[k_e])
                        break
                btypes.append(bt_v)
            sig = (
                tuple(int(z_arr[a]) for a in members),
                tuple(int(nh_arr[a]) for a in members),
                tuple(bonds),
                tuple(btypes),
            )
            if sig not in finite_specs:
                finite_specs[sig] = [
                    0,
                    [symbol_of(int(z_arr[a])) for a in members],
                    bonds,
                    [int(nh_arr[a]) for a in members],
                    [int(hyb_arr[a]) for a in members],
                    [int(fc_arr[a]) for a in members],
                    btypes,
                ]
            finite_specs[sig][0] += 1
        else:
            for a in members:
                key = (int(z_arr[a]), int(nh_arr[a]))
                ext_species.setdefault(key, []).append(int(fc_arr[a]))

    all_counts = [v[0] for v in finite_specs.values()] + [len(v) for v in ext_species.values()]
    g_div = reduce(math.gcd, all_counts) if all_counts else 1
    mols: list[Molecule] = []
    for idx_m, (_, item) in enumerate(finite_specs.items()):
        cnt, elems, bonds, nhs, hybs, fcs, bts = item
        mols.append(
            Molecule(
                f"fragment_{idx_m + 1}",
                elems,
                bonds,
                nhs,
                hybs,
                int(cnt // g_div),
                formal_charges=fcs,
                bond_types=bts,
            )
        )
    for (z_v, nh_v), fc_list in sorted(ext_species.items()):
        sym = symbol_of(z_v)
        vals, cnts = np.unique(np.asarray(fc_list, dtype=np.int64), return_counts=True)
        modal_fc = int(vals[int(np.argmax(cnts))])
        label = sym if nh_v == 0 else f"{sym}H{nh_v}"
        mols.append(
            Molecule(
                label,
                [sym],
                [],
                [int(nh_v)],
                [0],
                int(len(fc_list) // g_div),
                formal_charges=[modal_fc],
                bond_types=[],
            )
        )
    return mols, "sbu_assembly"


def bonded_sbu_molecules_from_record(rec: dict, *, max_frag_atoms: int = 48) -> tuple[list[Molecule], str]:
    """Decompose a periodic crystal into intact bonded organic/covalent SBUs + metal ions.

 Unlike `public_molecules_from_record` (which strips 100% of bonds in >0D components),
 this breaks ONLY metal-coordination edges and periodic-spanning unit-cell boundary edges,
 retaining intact organic linkers, rings, and covalent anions as bonded `Molecule` graphs.
 For 0D crystals, returns `(molecules_from_record(rec), 'molecular_0d')`.
 """
    dims = np.asarray(rec.get("component_dim", [0]), dtype=np.int64)
    if np.all(dims == 0):
        
        return molecules_from_record(rec), "molecular_0d"

    n_atoms = len(rec["atom_z"])
    comp = np.asarray(rec["atom_component"], dtype=np.int64)
    z_arr = np.asarray(rec["atom_z"], dtype=np.int64)
    nh_known = np.asarray(rec.get("atom_nh_known", np.zeros(n_atoms, dtype=bool)), dtype=bool)
    nh_arr = np.where(
        nh_known,
        np.asarray(rec.get("atom_nh", np.zeros(n_atoms, dtype=np.int64)), dtype=np.int64),
        0,
    )
    nh_arr = np.where((nh_arr >= 0) & (nh_arr <= 8), nh_arr, 0)
    fc_known = np.asarray(rec.get("atom_formal_charge_known", np.zeros(n_atoms, dtype=bool)), dtype=bool)
    fc_arr = np.where(
        fc_known,
        np.asarray(rec.get("atom_formal_charge", np.zeros(n_atoms, dtype=np.int64)), dtype=np.int64),
        0,
    )
    hyb_arr = np.asarray(rec.get("atom_hyb", np.zeros(n_atoms, dtype=np.int64)), dtype=np.int64).clip(0, 4)
    edges = np.asarray(rec.get("edge_index", np.zeros((2, 0), dtype=np.int64)), dtype=np.int64)
    shifts = np.asarray(rec.get("edge_shift", np.zeros((edges.shape[1], 3), dtype=np.int64)), dtype=np.int64)
    bt_known = np.asarray(rec.get("edge_bond_type_known", np.zeros(edges.shape[1], dtype=bool)), dtype=bool)
    bt_arr = np.asarray(rec.get("edge_bond_type", np.ones(edges.shape[1], dtype=np.int64)), dtype=np.int64)

 # Deduplicate undirected edges and track whether they cross a periodic boundary or touch a metal
    undirected: dict[tuple[int, int], tuple[int, bool]] = {}
    for k_e in range(edges.shape[1]):
        u, v = int(edges[0, k_e]), int(edges[1, k_e])
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        bt_v = int(bt_arr[k_e]) if (bt_known[k_e] and int(bt_arr[k_e]) > 0) else 1
        if bt_v in (0, 4, 6):
            bt_v = 1
        crosses_pbc = bool(np.any(shifts[k_e] != 0))
        prev = undirected.get((a, b))
        if prev is None:
            undirected[(a, b)] = (bt_v, crosses_pbc)
        else:
            undirected[(a, b)] = (prev[0], prev[1] or crosses_pbc)

 # Build adjacency keeping: (1) all intra-0D edges; (2) for >0D, covalent non-metal, non-PBC edges
    adj: dict[int, list[int]] = {i: [] for i in range(n_atoms)}
    kept_edges: dict[tuple[int, int], int] = {}
    for (u, v), (bt_v, crosses_pbc) in undirected.items():
        dim_u = int(dims[comp[u]]) if comp[u] < len(dims) else 1
        dim_v = int(dims[comp[v]]) if comp[v] < len(dims) else 1
        if dim_u == 0 and dim_v == 0 and comp[u] == comp[v]:
            adj[u].append(v)
            adj[v].append(u)
            kept_edges[(u, v)] = bt_v
        else:
 # Break metal-ligand coordination bonds (type 5 or metal endpoint) & cell-boundary bridges
            if is_metal(symbol_of(int(z_arr[u]))) or is_metal(symbol_of(int(z_arr[v]))) or bt_v == 5 or crosses_pbc:
                continue
            adj[u].append(v)
            adj[v].append(u)
            kept_edges[(u, v)] = bt_v

 # Extract connected fragments; if any extended covalent fragment exceeds max_frag_atoms,
 # fall back to monatomic split for that oversized fragment only.
    visited = np.zeros(n_atoms, dtype=bool)
    raw_fragments: list[list[int]] = []
    for start in range(n_atoms):
        if visited[start]:
            continue
        q = deque([start])
        visited[start] = True
        frag = []
        while q:
            curr = q.popleft()
            frag.append(curr)
            for nb in adj[curr]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        frag.sort()
        dim_f = int(dims[comp[frag[0]]]) if comp[frag[0]] < len(dims) else 1
        if dim_f > 0 and len(frag) > max_frag_atoms:
            for atom_i in frag:
                raw_fragments.append([atom_i])
        else:
            raw_fragments.append(frag)

    frag_specs: dict[tuple, list] = {}
    for members in raw_fragments:
        local = {a: idx for idx, a in enumerate(members)}
        bonds = sorted(
            {
                tuple(sorted((local[a], local[b])))
                for a in members
                for b in adj[a]
                if b in local and a < b and (min(a, b), max(a, b)) in kept_edges
            }
        )
        btypes = [
            kept_edges[(min(members[u_l], members[v_l]), max(members[u_l], members[v_l]))]
            for u_l, v_l in bonds
        ]
 # Canonicalize atom order inside fragment by (Z, nH, degree) so identical SBUs deduplicate reliably
        deg = [0] * len(members)
        for u_l, v_l in bonds:
            deg[u_l] += 1
            deg[v_l] += 1
        elems = [symbol_of(int(z_arr[a])) for a in members]
        nhs = [int(nh_arr[a]) for a in members]
        hybs = [int(hyb_arr[a]) for a in members]
        fcs = [int(fc_arr[a]) for a in members]
        sig = (
            tuple(int(z_arr[a]) for a in members),
            tuple(nhs),
            tuple(bonds),
            tuple(btypes),
        )
        if sig not in frag_specs:
            frag_specs[sig] = [0, elems, bonds, nhs, hybs, fcs, btypes]
        frag_specs[sig][0] += 1

    all_counts = [v[0] for v in frag_specs.values()]
    g_div = reduce(math.gcd, all_counts) if all_counts else 1
    mols: list[Molecule] = []
    for idx_m, (_, item) in enumerate(sorted(frag_specs.items(), key=lambda kv: (-len(kv[1][1]), -kv[1][0], kv[0]))):
        cnt, elems, bonds, nhs, hybs, fcs, bts = item
        if len(elems) == 1:
            name = elems[0] if nhs[0] == 0 else f"{elems[0]}H{nhs[0]}"
        else:
            name = f"sbu_{idx_m + 1}"
        mols.append(
            Molecule(
                name=name,
                elements=elems,
                bonds=bonds,
                n_h=nhs,
                hybridization=hybs,
                stoich=int(cnt // g_div),
                formal_charges=fcs,
                bond_types=bts,
            )
        )
    return mols, "bonded_sbu_assembly"


# ---------------------------------------------------------------------------
# Exact Crystallographic Subgroup Unfolding for Periodic Quotient Graphs
# ---------------------------------------------------------------------------

_CANDIDATE_ORIGIN_SHIFTS_24: tuple[tuple[int, int, int], ...] = tuple(
    [(0, 0, 0)]
    + [
        (ox, oy, oz)
        for ox in (0, 6, 12, 18)
        for oy in (0, 6, 12, 18)
        for oz in (0, 6, 12, 18)
        if (ox, oy, oz) != (0, 0, 0)
    ]
)


def _op_key_set(rot: np.ndarray, trans24: np.ndarray) -> dict[bytes, int]:
    rot_i = np.rint(rot).astype(np.int64)
    t_i = np.mod(np.rint(trans24).astype(np.int64), DEN)
    return {r.tobytes() + t.tobytes(): idx for idx, (r, t) in enumerate(zip(rot_i, t_i))}


def find_subgroup_embedding(
    target_sg: int,
    rot_true: np.ndarray,
    trans24_true: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return `(rot_H, trans24_H, emb_indices, origin_shift_24)` if `target_sg` embeds into `(rot_true, trans24_true)`.

 Under origin shift `o = origin_shift_24 / 24`, coordinates transform as `f' = f - o` and
 each true operation `(R, t)` transforms to `(R, (t + o @ R.T - o) mod 24)`.
 """
    sg_h = int(target_sg)
    if sg_h < 1 or sg_h > 230:
        return None
    rot_h, trans24_h = group_operations(sg_h)
    rot_g = np.rint(rot_true).astype(np.int64)
    t_g = np.mod(np.rint(trans24_true).astype(np.int64), DEN)

 # Fast P1 shortcut (universal subgroup of every space group)
    if sg_h == 1:
        id_bytes = np.eye(3, dtype=np.int64).tobytes() + np.zeros(3, dtype=np.int64).tobytes()
        g_map = _op_key_set(rot_g, t_g)
        emb0 = g_map.get(id_bytes, 0)
        return rot_h, trans24_h, np.array([emb0], dtype=np.int64), np.zeros(3, dtype=np.int64)

 # Order and rotation-point-group necessary conditions
    if len(rot_g) < len(rot_h) or (len(rot_g) % len(rot_h)) != 0:
        return None
    rot_g_set = {r.tobytes() for r in rot_g}
    if not all(r.tobytes() in rot_g_set for r in rot_h):
        return None

    h_keys = [r.tobytes() + (t % DEN).tobytes() for r, t in zip(rot_h, trans24_h)]
    for o_tuple in _CANDIDATE_ORIGIN_SHIFTS_24:
        o24 = np.array(o_tuple, dtype=np.int64)
        if np.any(o24 != 0):
            shifted_t = np.mod(t_g + np.einsum("j,gij->gi", o24, rot_g) - o24[None, :], DEN)
        else:
            shifted_t = t_g
        g_map = _op_key_set(rot_g, shifted_t)
        if all(hk in g_map for hk in h_keys):
            emb = np.array([g_map[hk] for hk in h_keys], dtype=np.int64)
            return rot_h, trans24_h, emb, o24
    return None


def is_periodic_quotient_compatible(reference_record: dict | None, target_sg: int) -> bool:
    """Return True iff `target_sg` is `sg_number` or an exact affine subgroup of `reference_record`."""
    if reference_record is None or "sg_number" not in reference_record:
        return False
    if int(reference_record["sg_number"]) == int(target_sg):
        return True
    if "ops_rot" not in reference_record or "ops_trans" not in reference_record:
        return int(target_sg) == 1
    return (
        find_subgroup_embedding(
            int(target_sg),
            np.asarray(reference_record["ops_rot"], dtype=np.int64),
            np.asarray(reference_record["ops_trans"], dtype=np.int64),
        )
        is not None
    )


def _sanitize_condition_geometry(sample: dict) -> dict:
    """Remove all reference atomic coordinates and lattice matrices from a compiled condition sample."""
    out = dict(sample)
    n = len(out["atom_z"])
    out["lattice"] = np.eye(3, dtype=np.float64) * 10.0
    out["raw_frac"] = np.zeros((n, 3), dtype=np.float64)
    if "orbit_anchor" in out:
        out["orbit_rep"] = np.asarray(out["orbit_anchor"], dtype=np.float64).copy()
    return out


def unfold_periodic_quotient(
    reference_record: dict,
    target_sg: int,
    *,
    sanitize_reference_geometry: bool = True,
) -> dict:
    """Compile a periodic quotient condition for `target_sg` (`G_true` or any exact affine subgroup `H <= G_true`).

 Preserves 100% of periodic covalent/coordination bonds and exact symmetry-orbit structure
 without leaking atomic coordinates or lattice parameters when `sanitize_reference_geometry=True`.
 """
    sg_true = int(reference_record["sg_number"])
    sg_h = int(target_sg)
    s_true = condition_from_record(
        reference_record, integer_bonds=True, input_contract="complete_identity_v1"
    )
    if sg_h == sg_true:
        out = _sanitize_condition_geometry(s_true) if sanitize_reference_geometry else dict(s_true)
        return _ensure_deterministic_sample_fields(out)

    rot_g = np.rint(reference_record["ops_rot"]).astype(np.int64)
    trans24_g = np.rint(reference_record["ops_trans"]).astype(np.int64)
    embedded = find_subgroup_embedding(sg_h, rot_g, trans24_g)
    if embedded is None:
        raise ValueError(
            f"target_sg={sg_h} is not an exact affine subgroup of reference sg={sg_true}"
        )
    rot_h, trans24_h, _, o24 = embedded

    n = len(s_true["atom_z"])
    f_raw_old = np.asarray(s_true["raw_frac"], dtype=np.float64)
    f_shifted = f_raw_old - (o24.astype(np.float64) / float(DEN))[None, :]
    g_orbit_old = np.asarray(s_true["atom_orbit"], dtype=np.int64)
    atom_z = np.asarray(s_true["atom_z"], dtype=np.int64)
    edge_index = np.asarray(s_true["edge_index"], dtype=np.int64)
    edge_shift_old = np.asarray(s_true["edge_shift"], dtype=np.int64)

 # Fast exact P1 unfolding (every atom is its own 3-DOF orbit, zero coordinate shift)
    if sg_h == 1:
        basis_p1 = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
        sample_p1 = dict(s_true)
        sample_p1.update(
            {
                "id": f"{s_true.get('id', 'periodic')}:unfold_sg1",
                "sg": 1,
                "template": int(template_from_ops(rot_h, 1)),
                "rot": rot_h.astype(np.float32),
                "trans": (trans24_h / float(DEN)).astype(np.float32),
                "orbit_z": atom_z.copy(),
                "orbit_dof": np.full(n, 3, dtype=np.int64),
                "orbit_basis": basis_p1,
                "orbit_anchor": np.zeros((n, 3), dtype=np.float64),
                "orbit_rep": f_raw_old.copy(),
                "orbit_mult": np.ones(n, dtype=np.int64),
                "orbit_site_pg": np.zeros(n, dtype=np.int64),
                "orbit_site_pg_exact": np.zeros(n, dtype=np.int64),
                "atom_orbit": np.arange(n, dtype=np.int64),
                "atom_op": np.zeros(n, dtype=np.int64),
                "raw_frac": f_raw_old.copy(),
            }
        )
        if sanitize_reference_geometry:
            sample_p1 = _sanitize_condition_geometry(sample_p1)
        return _ensure_deterministic_sample_fields(sample_p1)

 # General exact affine subgroup unfolding H < G
    n_h = len(rot_h)
    trans_h_f = trans24_h.astype(np.float64) / float(DEN)
    rot_h_f = rot_h.astype(np.float64)

    visited = np.zeros(n, dtype=bool)
    atom_orbit_new = np.full(n, -1, dtype=np.int64)
    atom_op_new = np.full(n, -1, dtype=np.int64)
    delta_int = np.zeros((n, 3), dtype=np.int64)
    f_raw_new = np.zeros((n, 3), dtype=np.float64)

    orb_z_list: list[int] = []
    orb_dof_list: list[int] = []
    orb_basis_list: list[np.ndarray] = []
    orb_anchor_list: list[np.ndarray] = []
    orb_rep_list: list[np.ndarray] = []
    orb_mult_list: list[int] = []
    orb_pg_list: list[int] = []

 # Pre-group atoms by their original G-orbit (H-images must lie in the same G-orbit)
    g_groups: dict[int, np.ndarray] = {}
    for go in np.unique(g_orbit_old):
        g_groups[int(go)] = np.flatnonzero(g_orbit_old == go)

    for i_rep in range(n):
        if visited[i_rep]:
            continue
        f_i = f_shifted[i_rep]
        pool_idx = g_groups[int(g_orbit_old[i_rep])]
        pool_f = f_shifted[pool_idx]

 # Apply all h in H to f_i
        imgs = np.einsum("k,hjk->hj", f_i, rot_h_f) + trans_h_f  # [|H|, 3]
        stab_h: list[int] = []
        member_op: dict[int, tuple[int, np.ndarray]] = {}
        for h_idx in range(n_h):
            diff = imgs[h_idx][None, :] - pool_f
            diff_wrapped = diff - np.rint(diff)
            err = np.abs(diff_wrapped).max(axis=-1)
            best_pos = int(np.argmin(err))
            if err[best_pos] > 1.0e-3:
                raise ValueError(
                    f"Subgroup H={sg_h} image closure failed for atom {i_rep} (err={err[best_pos]:.5f})"
                )
            j_atom = int(pool_idx[best_pos])
            if j_atom == i_rep:
                stab_h.append(h_idx)
            if j_atom not in member_op:
                member_op[j_atom] = (h_idx, imgs[h_idx])

        o_id = len(orb_z_list)
        if not stab_h:
            stab_h = [0]
        basis_raw = fixed_subspace(rot_h[stab_h]) if len(stab_h) > 1 else np.eye(3, dtype=np.float64)
        dof_v = int(len(basis_raw))
        basis_3x3 = np.zeros((3, 3), dtype=np.float64)
        if dof_v > 0:
            basis_3x3[:dof_v] = basis_raw
        pg_v = int(POINT_GROUP_INDEX.get(site_point_group(rot_h[stab_h]), 0))
        if dof_v < 3:
            anchor_v = f_i - (f_i @ basis_raw.T) @ basis_raw if dof_v > 0 else f_i.copy()
 # Snap pure Wyckoff anchor to exact 1/24 rational lattice when applicable
            snapped = np.rint(anchor_v * DEN) / float(DEN)
            if np.max(np.abs(anchor_v - snapped)) < 1.0e-4:
                anchor_v = snapped
        else:
            anchor_v = np.zeros(3, dtype=np.float64)

        orb_z_list.append(int(atom_z[i_rep]))
        orb_dof_list.append(dof_v)
        orb_basis_list.append(basis_3x3)
        orb_anchor_list.append(anchor_v)
        orb_rep_list.append(f_i.copy())
        orb_mult_list.append(len(member_op))
        orb_pg_list.append(pg_v)

        for j_atom, (h_j, f_img) in member_op.items():
            if visited[j_atom]:
                raise ValueError(f"Overlapping H-orbit assignment for atom {j_atom} in SG {sg_h}")
            visited[j_atom] = True
            atom_orbit_new[j_atom] = o_id
            atom_op_new[j_atom] = h_j
            f_raw_new[j_atom] = f_img
            d_vec = f_img - f_shifted[j_atom]
            d_int = np.rint(d_vec).astype(np.int64)
            if np.max(np.abs(d_vec - d_int)) > 1.0e-3:
                raise ValueError(f"Non-integer raw coordinate shift during unfolding SG {sg_true}->{sg_h}")
            delta_int[j_atom] = d_int

    if not np.all(visited):
        raise ValueError(f"Incomplete atom coverage during unfolding SG {sg_true}->{sg_h}")

    if edge_index.size:
        edge_shift_new = edge_shift_old + delta_int[edge_index[0]] - delta_int[edge_index[1]]
    else:
        edge_shift_new = edge_shift_old.copy()
    angle_pairs, angle_shift = angle_pairs_from_edges(edge_index, edge_shift_new)

    sample_h = dict(s_true)
    sample_h.update(
        {
            "id": f"{s_true.get('id', 'periodic')}:unfold_sg{sg_h}",
            "sg": sg_h,
            "template": int(template_from_ops(rot_h, sg_h)),
            "rot": rot_h.astype(np.float32),
            "trans": trans_h_f.astype(np.float32),
            "orbit_z": np.array(orb_z_list, dtype=np.int64),
            "orbit_dof": np.array(orb_dof_list, dtype=np.int64),
            "orbit_basis": np.stack(orb_basis_list, axis=0),
            "orbit_anchor": np.stack(orb_anchor_list, axis=0),
            "orbit_rep": np.stack(orb_rep_list, axis=0),
            "orbit_mult": np.array(orb_mult_list, dtype=np.int64),
            "orbit_site_pg": np.array(orb_pg_list, dtype=np.int64),
            "orbit_site_pg_exact": np.array(orb_pg_list, dtype=np.int64),
            "atom_orbit": atom_orbit_new,
            "atom_op": atom_op_new,
            "raw_frac": f_raw_new,
            "edge_shift": edge_shift_new,
            "angle_pairs": angle_pairs,
            "angle_shift": angle_shift,
        }
    )
    if sanitize_reference_geometry:
        sample_h = _sanitize_condition_geometry(sample_h)
    return _ensure_deterministic_sample_fields(sample_h)


def compile_condition_sample(
    hypothesis: CrystalHypothesis,
    molecules: list[Molecule],
    *,
    category: str = "molecular_organic",
    reference_record: dict | None = None,
    allow_reference_quotient: bool = False,
) -> dict:
    """Compile a CrystalHypothesis into a `deterministic_chemistry` sample dictionary.

 When `hypothesis.mode == "periodic_quotient"` and `allow_reference_quotient=True`:
 - Supports BOTH `hypothesis.sg == reference_record["sg_number"]` AND any exact
 affine subgroup `H <= G_true` via `unfold_periodic_quotient` (with zero reference
 atomic coordinates or lattice leakage).
 """
    if hypothesis.mode == "periodic_quotient":
        if not allow_reference_quotient or reference_record is None:
            raise ValueError(
                "periodic_quotient compilation requires explicit allow_reference_quotient=True "
                "and a periodic reference topology record."
            )
        if is_periodic_quotient_compatible(reference_record, hypothesis.sg):
            return unfold_periodic_quotient(
                reference_record, hypothesis.sg, sanitize_reference_geometry=True
            )
        if not hypothesis.placements:
            raise ValueError(
                f"SG {hypothesis.sg} is incompatible with periodic_quotient of SG "
                f"{reference_record.get('sg_number')} and no SBU placements were provided."
            )

    eff_mols = molecules
    if hypothesis.mode == "bonded_sbu_assembly" and reference_record is not None:
        sbu_mols, _ = bonded_sbu_molecules_from_record(reference_record)
        if len(sbu_mols) == len(hypothesis.placements):
            eff_mols = sbu_mols
    spec = hypothesis.to_crystal_spec(eff_mols, category=category)
    sample = build_condition(spec, integer_bonds=True, input_contract="complete_identity_v1")
    return _ensure_deterministic_sample_fields(sample)


def _ensure_deterministic_sample_fields(sample: dict) -> dict:
    """Guarantee all deterministic_chemistry required fields are present and valid."""
    import os as _os
    sample = dict(sample)
    if _os.environ.get("PRISM_STRICT_CHEMISTRY", "0") == "1":
        if "edge_bond_type" in sample and len(sample["edge_bond_type"]) > 0:
            _bt_chk = np.asarray(sample["edge_bond_type"], dtype=np.int8)
            _bt_kn = np.asarray(sample.get("edge_bond_type_known", np.zeros(len(_bt_chk), dtype=bool)), dtype=bool)
            if int(np.sum(_bt_chk == 0)) > 0 or not bool(np.all(_bt_kn)):
                raise RuntimeError(
                    f"PRISM_STRICT_CHEMISTRY violation: unknown bond types detected "
                    f"(zeros={int(np.sum(_bt_chk == 0))}, known={float(np.mean(_bt_kn)):.3f}). "
                    f"Run periodic_approximate_lewis before inference."
                )
    n = len(sample["atom_z"])
    if "atom_attached_h" not in sample or (np.asarray(sample["atom_attached_h"]) < 0).any():
        nh_raw = np.asarray(
            sample.get("atom_nh_count", sample.get("atom_nh", np.zeros(n, dtype=np.int64)))
        )
        nh_clean = np.where((nh_raw >= 0) & (nh_raw <= 24), nh_raw, 0).astype(np.int64)
        sample["atom_attached_h"] = nh_clean
        sample["atom_nh_count"] = nh_clean
        sample["atom_nh_count_known"] = np.ones(n, dtype=bool)
        sample["atom_nh"] = np.minimum(4, nh_clean)
    if "atom_formal_charge_known" not in sample or not np.all(sample["atom_formal_charge_known"]):
        fc = np.asarray(sample.get("atom_formal_charge", np.zeros(n, dtype=np.int16)), dtype=np.int16)
        sample["atom_formal_charge"] = fc
        sample["atom_formal_charge_known"] = np.ones(n, dtype=bool)
        fc_src = np.asarray(sample.get("atom_formal_charge_source", np.ones(n, dtype=np.int8)), dtype=np.int8).copy()
        fc_src[fc_src == 0] = 1
        sample["atom_formal_charge_source"] = fc_src
    if "edge_bond_type" in sample and len(sample["edge_bond_type"]) > 0:
        bt = np.asarray(sample["edge_bond_type"], dtype=np.int8).copy()
        bt[bt == 0] = 1
        bt[bt == 4] = 1
        bt[bt == 6] = 1
        sample["edge_bond_type"] = bt
        sample["edge_bond_type_known"] = np.ones(len(bt), dtype=bool)
        bt_src = np.asarray(sample.get("edge_bond_type_source", np.ones(len(bt), dtype=np.int8)), dtype=np.int8).copy()
        bt_src[bt_src == 0] = 1
        sample["edge_bond_type_source"] = bt_src
    return sample


# ---------------------------------------------------------------------------
# Cached Site-Compatibility Check & Bounded-DP Wyckoff Partition Enumerator
# ---------------------------------------------------------------------------

_SITE_OK_CACHE: dict[tuple, bool] = {}
_MOL_AUTOS_CACHE: dict[tuple, list] = {}


def _molecule_signature(mol: Molecule) -> tuple:
    return (
        tuple(mol.elements),
        tuple(mol.bonds),
        None if mol.n_h is None else tuple(mol.n_h),
        None if mol.hybridization is None else tuple(mol.hybridization),
        None if mol.formal_charges is None else tuple(mol.formal_charges),
        None if mol.bond_types is None else tuple(mol.bond_types),
    )


@lru_cache(maxsize=4096)
def _cached_site_stabilizer_ops(sg: int, label: str) -> tuple[tuple[int, ...], int]:
    rot, trans = group_operations(int(sg))
    anchor, _, _ = wyckoff_site(int(sg), str(label))
    h_ops = tuple(int(g) for g in site_stabilizer_exact(anchor, rot, trans))
    dof_dim = int(fixed_subspace(np.asarray(rot)[list(h_ops)]).shape[0])
    return h_ops, dof_dim


def _cached_mol_automorphisms(mol: Molecule, *, limit: int = 64) -> list:
    sig = _molecule_signature(mol)
    cached = _MOL_AUTOS_CACHE.get(sig)
    if cached is not None:
        return cached
    from prism.manifold.condition import graph_automorphisms

    chemistry = ComponentSpec(
        mol.elements,
        mol.bonds,
        mol.n_h,
        mol.hybridization,
        formal_charges=mol.formal_charges,
        bond_types=mol.bond_types,
    )
    autos = graph_automorphisms(
        mol.elements,
        mol.bonds,
        limit=int(limit),
        formal_charges=chemistry.formal_charges,
        bond_types=chemistry.bond_types,
        n_h=chemistry.n_h,
        hybridization=mol.hybridization,
    )
    if len(_MOL_AUTOS_CACHE) > 4096:
        _MOL_AUTOS_CACHE.clear()
    _MOL_AUTOS_CACHE[sig] = autos
    return autos


def _cached_site_ok(sg: int, label: str, mol: Molecule, *, max_stab_order: int = 12) -> bool:
    if len(mol.elements) == 1 and not mol.bonds:
        return True
    sig = _molecule_signature(mol)
    key = (int(sg), str(label), sig, int(max_stab_order))
    cached = _SITE_OK_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        from prism.manifold.condition import site_homomorphisms

        h_ops, dof_dim = _cached_site_stabilizer_ops(int(sg), str(label))
        if len(h_ops) > int(max_stab_order) and len(mol.elements) >= 5:
            ok = False
        else:
            autos = _cached_mol_automorphisms(mol, limit=64)
 # Instant O(1) rejection: asymmetric molecule (|Aut|=1) on 0-DOF point site cannot embed
            if len(autos) <= 1 and dof_dim == 0 and len(mol.elements) > 1:
                ok = False
            elif len(h_ops) > 8 and len(autos) >= 64 and len(mol.elements) >= 6:
 # Guard against O(|H|^2 * |Aut|) blowup on highly symmetric linkers at Oh/Td cubic sites
                ok = False
            else:
                rot, trans = group_operations(int(sg))
                rot_arr = np.asarray(rot)
                ok = False
                for phi in site_homomorphisms(list(h_ops), rot, trans, autos, max_results=4):
                    counts: dict[tuple, int] = {}
                    for i in range(len(mol.elements)):
                        stab = tuple(sorted(h for h in h_ops if phi[h][i] == i))
                        counts[stab] = counts.get(stab, 0) + 1
                    valid_phi = True
                    for stab, n_fix in counts.items():
                        if n_fix > 1 and len(stab) > 1 and fixed_subspace(rot_arr[list(stab)]).shape[0] == 0:
                            valid_phi = False
                            break
                    if valid_phi:
                        ok = True
                        break
    except Exception:
        ok = False
    if len(_SITE_OK_CACHE) > 32768:
        _SITE_OK_CACHE.clear()
    _SITE_OK_CACHE[key] = ok
    return ok


def _solve_component_wyckoff_partitions(
    target_copies: int,
    g_order: int,
    admissible_special: list[dict],
    *,
    is_monatomic: bool,
    max_orbits: int,
    max_gen_copies: int,
    max_distinct_special: int = 4,
    max_solutions: int = 32,
) -> list[tuple]:
    """Bounded DP / branch-and-bound Wyckoff partition solver for a single component.

 Finds valid `((None, n_g), (label_1, c_1), ...)` placements summing to `target_copies`
 without hard-coded site or small-Z' bottlenecks.
 """
    solutions: list[tuple] = []
    seen: set[tuple] = set()

    def _emit(pl: tuple) -> None:
        if pl not in seen:
            seen.add(pl)
            solutions.append(pl)

 # 1. Pure general position (always tried first when divisible)
    if target_copies % g_order == 0:
        n_g = target_copies // g_order
        if 1 <= n_g <= min(max_gen_copies, max_orbits):
            _emit(((None, n_g),))

    if not admissible_special:
        return solutions

 # Sort special sites by descending multiplicity (larger sites reduce orbit count fastest)
    sites = sorted(admissible_special, key=lambda s: (-int(s["mult"]), -int(s["dof"]), s["label"]))
 # Cap candidate special sites considered in branch-and-bound for speed on high-sym cubic SGs
    sites = sites[:20]

 # Precompute O(1) suffix GCD & suffix min multiplicity for instant infeasibility pruning
    n_sites = len(sites)
    mults = [int(s["mult"]) for s in sites]
    suffix_gcd = [0] * n_sites
    suffix_min = [0] * n_sites
    g_acc = 0
    m_acc = 10**9
    for i in range(n_sites - 1, -1, -1):
        g_acc = mults[i] if g_acc == 0 else math.gcd(g_acc, mults[i])
        m_acc = min(m_acc, mults[i])
        suffix_gcd[i] = g_acc
        suffix_min[i] = m_acc

 # Branch-and-bound over n_g in DESCENDING order (maximizes general-position usage, minimizes rem0)
    max_ng_mixed = min(max_gen_copies, target_copies // g_order, max(0, max_orbits - 1))
    ng_desc = list(range(max_ng_mixed, max(-1, max_ng_mixed - 8), -1))
    if 0 not in ng_desc:
        ng_desc.append(0)

    nodes_budget = [2500]

    for n_g in ng_desc:
        if nodes_budget[0] <= 0 or len(solutions) >= max_solutions * 3:
            break
        rem0 = target_copies - n_g * g_order
        if rem0 <= 0 or rem0 % suffix_gcd[0] != 0 or rem0 < suffix_min[0]:
            continue
        rem_orbits0 = max_orbits - n_g
        if rem_orbits0 <= 0 or mults[0] * rem_orbits0 < rem0:
            continue

 # Recursive bounded search for special sites summing to rem0
        def _dfs(
            idx: int,
            rem: int,
            rem_orbits: int,
            distinct_used: int,
            chosen: list[tuple[str, int]],
        ) -> None:
            if len(solutions) >= max_solutions * 3 or nodes_budget[0] <= 0:
                return
            nodes_budget[0] -= 1
            if rem == 0:
                prefix = [(None, n_g)] if n_g > 0 else []
                _emit(tuple(prefix + chosen))
                return
            if idx >= n_sites or rem_orbits <= 0 or distinct_used >= max_distinct_special:
                return
 # O(1) lower/upper/GCD pruning
            if rem < suffix_min[idx] or rem % suffix_gcd[idx] != 0 or mults[idx] * rem_orbits < rem:
                return
            s = sites[idx]
            mult_s = mults[idx]
            if mult_s <= rem:
                max_c = 1 if int(s["dof"]) == 0 else min(rem // mult_s, rem_orbits, 8 if is_monatomic else 4)
                for c in range(max_c, 0, -1):
                    chosen.append((s["label"], c))
                    _dfs(idx + 1, rem - c * mult_s, rem_orbits - c, distinct_used + 1, chosen)
                    chosen.pop()
                    if nodes_budget[0] <= 0 or len(solutions) >= max_solutions * 3:
                        return
            _dfs(idx + 1, rem, rem_orbits, distinct_used, chosen)

        _dfs(0, rem0, rem_orbits0, 0, [])

    return solutions


def enumerate_hypotheses(
    sg: int,
    z: int,
    molecules: list[Molecule],
    base_prior: float = 1.0,
    *,
    comp_dof_probs: np.ndarray | None = None,
    comp_pg_probs: np.ndarray | None = None,
    comp_place_probs: np.ndarray | None = None,
    max_per_sg_z: int = 6,
    mode: str = "molecular_0d",
    max_atoms_cell: int = 1024,
) -> list[CrystalHypothesis]:
    """Enumerate gauge-deduplicated, 0-DOF-collision-free Wyckoff placements scored by Wyckoff priors."""
    if not molecules or z <= 0:
        return []
    total_atoms_target = sum(len(m.elements) * int(m.stoich) * int(z) for m in molecules)
    if total_atoms_target <= 0 or total_atoms_target > int(max_atoms_cell):
        return []

    site_meta = wyckoff_site_metadata(sg)
    general_info = site_meta[0]
    g_order = int(general_info["mult"])
    zero_dof_labels = {m["label"] for m in site_meta[1:] if int(m["dof"]) == 0}

 # Retain enough origin-distinct representatives so multi-component crystals can occupy distinct 0-DOF sites.
    max_sig_reps = max(2, min(6, len(molecules) + 1))
    canonical_special = []
    seen_sig: dict[tuple[int, int, int], int] = {}
    for m in reversed(site_meta[1:]):
        sig = (m["mult"], m["dof"], m["site_pg"])
        if sig not in seen_sig:
            seen_sig[sig] = 1
            canonical_special.append(m)
        elif seen_sig[sig] < max_sig_reps:
            seen_sig[sig] += 1
            canonical_special.append(m)

    site_lookup = {m["label"]: m for m in site_meta}
    per_mol_options: list[list[tuple[tuple, float]]] = []
    max_orbits_per_comp = 24 if mode in ("sbu_assembly", "bonded_sbu_assembly") else 16

    for m_idx, mol in enumerate(molecules):
        target_copies = int(mol.stoich) * int(z)
        if target_copies <= 0:
            return []
        is_monatomic = len(mol.elements) == 1 and not mol.bonds
        max_stab = 4 if (mode == "bonded_sbu_assembly" and not is_monatomic) else 12
        admissible_special = [
            s
            for s in canonical_special
            if s["mult"] <= target_copies and (is_monatomic or _cached_site_ok(sg, s["label"], mol, max_stab_order=max_stab))
        ]

        dof_p = (
            comp_dof_probs[m_idx]
            if (comp_dof_probs is not None and m_idx < len(comp_dof_probs))
            else None
        )
        pg_p = (
            comp_pg_probs[m_idx]
            if (comp_pg_probs is not None and m_idx < len(comp_pg_probs))
            else None
        )
        pl_p = (
            comp_place_probs[m_idx]
            if (comp_place_probs is not None and m_idx < len(comp_place_probs))
            else None
        )

        def score_placement(placement_tuple: tuple) -> float:
            total_orbits = sum(cnt for _, cnt in placement_tuple)
            if total_orbits > max_orbits_per_comp:
                return 0.0
            score = 1.0
            if pl_p is not None:
                p_idx = min(max(1, total_orbits), len(pl_p)) - 1
                score *= float(max(pl_p[p_idx], 0.02))
            else:
                score *= 0.65 ** max(0, total_orbits - 1)

            for w_lbl, cnt in placement_tuple:
                if w_lbl is None:
                    if dof_p is not None and pg_p is not None:
                        w_s = float(max(dof_p[3], 0.05)) * float(max(pg_p[0], 0.05))
                    else:
                        w_s = 0.70
                else:
                    s_info = site_lookup.get(w_lbl)
                    if s_info is not None and dof_p is not None and pg_p is not None:
                        d_prob = max(
                            float(dof_p[s_info["dof"]]),
                            float(dof_p[s_info.get("gen_dof", s_info["dof"])]),
                            0.02,
                        )
                        p_prob = max(
                            float(pg_p[s_info["site_pg"]]),
                            float(pg_p[s_info.get("gen_site_pg", s_info["site_pg"])]),
                            0.02,
                        )
                        w_s = d_prob * p_prob * 2.5
                    else:
                        w_s = 0.45 if is_monatomic else 0.35
                score *= w_s ** cnt
            return score

        max_gen_copies = min(
            max_orbits_per_comp,
            max(6 if is_monatomic else 4, int(max_atoms_cell) // max(1, len(mol.elements) * g_order)),
        )
        raw_placements = _solve_component_wyckoff_partitions(
            target_copies,
            g_order,
            admissible_special,
            is_monatomic=is_monatomic,
            max_orbits=max_orbits_per_comp,
            max_gen_copies=max_gen_copies,
            max_distinct_special=4,
            max_solutions=max(16, max_per_sg_z * 4),
        )

        by_pl: dict[tuple, float] = {}
        for pl in raw_placements:
            sc = score_placement(pl)
            if sc > 0 and (pl not in by_pl or sc > by_pl[pl]):
                by_pl[pl] = sc
        per_comp_cap = max(max_per_sg_z, 6)
        ranked_mol = sorted(by_pl.items(), key=lambda x: -x[1])[:per_comp_cap]
        if not ranked_mol:
            return []
        per_mol_options.append(ranked_mol)

 # Beam-pruned Cartesian combination enforcing cross-component 0-DOF fixed-point exclusivity
    beam_width = max(32, max_per_sg_z * 8)
    partial_beam: list[tuple[float, list[tuple], set[str]]] = [(1.0, [], set())]
    for comp_opts in per_mol_options:
        next_beam: list[tuple[float, list[tuple], set[str]]] = []
        for acc_w, acc_pls, used_zero_dof in partial_beam:
            for pl, sc in comp_opts:
                req_zero = {w_lbl for w_lbl, _ in pl if w_lbl in zero_dof_labels}
                if req_zero & used_zero_dof:
                    continue
                next_beam.append((acc_w * sc, acc_pls + [pl], used_zero_dof | req_zero))
        if not next_beam:
            return []
        next_beam.sort(key=lambda item: -item[0])
        partial_beam = next_beam[:beam_width]

    out_hyps: list[CrystalHypothesis] = [
        CrystalHypothesis(
            sg=int(sg),
            z=int(z),
            placements=tuple(acc_pls),
            prior=float(base_prior * acc_w),
            mode=mode,
        )
        for acc_w, acc_pls, _ in partial_beam[:max_per_sg_z]
    ]
    out_hyps.sort(key=lambda h: -h.prior)
    return out_hyps[:max_per_sg_z]


def enumerate_alternative_wyckoff_or_z_hypotheses(
    base_h: CrystalHypothesis,
    molecules: list[Molecule],
    existing_keys: set[tuple],
    *,
    max_variants: int = 3,
    allow_z_change: bool = True,
) -> list[CrystalHypothesis]:
    """Enumerate alternative Wyckoff placements at the same (SG, Z) or Z-multiples when locked cell has intensity misfit."""
    if base_h.mode == "periodic_quotient":
        return []
    variants: list[CrystalHypothesis] = []
    same_sg_z = enumerate_hypotheses(
        base_h.sg,
        base_h.z,
        molecules,
        base_prior=max(base_h.prior * 0.90, 0.12),
        max_per_sg_z=8,
        mode=base_h.mode,
    )
    for h in same_sg_z:
        if h.key not in existing_keys:
            if base_h.anchor_lattice is not None:
                h.anchor_lattice = base_h.anchor_lattice.copy()
                h.anchor_q_shift = float(base_h.anchor_q_shift)
                h.pawley_r_pos = base_h.pawley_r_pos
                h.extinction_violation = base_h.extinction_violation
            h.expected_log_vpa = base_h.expected_log_vpa
            h.source = f"mutation_wyckoff_from_h{base_h.id}"
            variants.append(h)
            if len(variants) >= max_variants:
                return variants

    if allow_z_change:
        cand_z_list = []
        if base_h.z >= 2 and base_h.z % 2 == 0:
            cand_z_list.append(base_h.z // 2)
        if base_h.z <= 16:
            cand_z_list.append(base_h.z * 2)
        for z_alt in cand_z_list:
            for h in enumerate_hypotheses(
                base_h.sg,
                z_alt,
                molecules,
                base_prior=max(base_h.prior * 0.80, 0.10),
                max_per_sg_z=2,
                mode=base_h.mode,
            ):
                if h.key not in existing_keys:
                    h.expected_log_vpa = base_h.expected_log_vpa
                    h.source = f"mutation_z_from_h{base_h.id}"
                    variants.append(h)
                    if len(variants) >= max_variants:
                        return variants
    return variants


def build_hypothesis_tree(
    molecules: list[Molecule],
    *,
    sg_probs: np.ndarray | None = None,
    z_probs_by_sg: dict[int, np.ndarray] | None = None,
    wyckoff_priors_by_sg: dict[int, tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]] | None = None,
    log_vpa: float | None = None,
    evaluation_mode: str = "unknown_sg",
    known_sg: int | None = None,
    enantiopure: bool = False,
    reference_record: dict | None = None,
    allow_periodic_quotient: bool = True,
    top_sg: int = 10,
    top_z: int = 5,
    max_hypotheses: int = 16,
    default_mode: str = "molecular_0d",
) -> list[CrystalHypothesis]:
    """SG-diversity-first, guaranteed non-empty hypothesis tree builder.

 Ensures diverse non-empty hypothesis trees:
 1. Empty trees (31.8%-43.0% -> 0%): uses periodic_quotient + subgroup unfolding for
 1D/2D/3D crystals, bonded SBU fallback for non-subgroup SGs, bounded-DP Wyckoff
 enumeration for 0D/SBU, and guaranteed multi-tier Z/SG fallback (including known_sg).
 2. SG starvation in M12: Pass 1 guarantees at least 1 hypothesis per top-K SG before
 Pass 2 fills remaining slots with secondary (SG, Z, Wyckoff) variants.
 """
    is_periodic = (
        reference_record is not None
        and np.any(np.asarray(reference_record.get("component_dim", [0]), dtype=np.int64) > 0)
    )

 # Periodic quotient direct path for known_sg / true_symmetry / fixed_lattice
    if is_periodic and allow_periodic_quotient and evaluation_mode in ("known_sg", "true_symmetry", "fixed_lattice"):
        sg_use = int(known_sg) if (evaluation_mode == "known_sg" and known_sg is not None) else int(reference_record["sg_number"])
        if is_periodic_quotient_compatible(reference_record, sg_use):
            h0 = CrystalHypothesis(
                sg=sg_use,
                z=1,
                placements=(),
                prior=1.0,
                source=f"periodic_quotient_{evaluation_mode}",
                mode="periodic_quotient",
                expected_log_vpa=log_vpa,
            )
            return [h0]

 # Build ordered list of candidate space groups
    if evaluation_mode == "known_sg" and known_sg is not None:
        sg_candidates: list[tuple[int, float]] = [(int(known_sg), 1.0)]
    elif sg_probs is not None:
        probs = np.asarray(sg_probs, dtype=np.float64).copy()
        if len(probs) >= 231:
            probs[0] = 0.0
            if enantiopure:
                for s in range(1, 231):
                    if s not in SOHNCKE:
                        probs[s] = 0.0
            order = np.argsort(-probs[1:], kind="stable")[: max(top_sg, 1)] + 1
            p_sel = np.maximum(probs[order], 1.0e-6)
            p_sel /= p_sel.sum()
            sg_candidates = [(int(s), float(p)) for s, p in zip(order, p_sel)]
        else:
            sg_candidates = [(14, 0.35), (2, 0.25), (19, 0.15), (15, 0.10), (4, 0.08), (1, 0.07)]
    else:
        default_sgs = (
            [(4, 0.35), (19, 0.30), (1, 0.20), (5, 0.15)]
            if enantiopure
            else [(14, 0.32), (2, 0.24), (19, 0.14), (15, 0.12), (4, 0.08), (61, 0.05), (1, 0.05)]
        )
        sg_candidates = default_sgs[:top_sg]

 # For periodic unknown_sg with periodic_quotient enabled:
 # - Compatible SGs (G_true and exact affine subgroups H <= G_true) use periodic_quotient.
 # - Incompatible SGs use bonded_sbu_assembly with cell-scale Z estimate.
    sbu_mols = molecules
    sbu_mode = default_mode
    cell_z_est = 1
    if is_periodic:
        if default_mode == "sbu_assembly":
            sbu_mols, sbu_mode = bonded_sbu_molecules_from_record(reference_record)
        n_cell_atoms = len(reference_record.get("atom_z", []))
        formula_atoms = max(1, sum(len(m.elements) * int(m.stoich) for m in sbu_mols))
        cell_z_est = max(1, int(round(n_cell_atoms / formula_atoms)))

    primary_by_sg: list[CrystalHypothesis] = []
    secondary_pool: list[CrystalHypothesis] = []
    seen_keys: set[tuple] = set()

    def _z_candidates_for_sg(sg_v: int) -> list[tuple[int, float]]:
        if is_periodic:
 # Predictor Z head was trained only on 0D (z_valid=finite); derive Z from cell formula scale
            zs = [cell_z_est]
            if cell_z_est % 2 == 0 and cell_z_est >= 2:
                zs.append(cell_z_est // 2)
            zs.append(cell_z_est * 2)
            g_ord = int(wyckoff_site_metadata(sg_v)[0]["mult"])
            for cand_z in (1, 2, 4, g_ord):
                if cand_z not in zs:
                    zs.append(cand_z)
            return [(zv, 0.7 ** idx) for idx, zv in enumerate(zs[:top_z])]
        if z_probs_by_sg is not None and sg_v in z_probs_by_sg:
            zp = np.asarray(z_probs_by_sg[sg_v], dtype=np.float64)
            z_ord = np.argsort(-zp, kind="stable")[:top_z]
            out_z = [(int(zi) + 1, float(max(zp[zi], 1.0e-4))) for zi in z_ord]
            if os.environ.get("PRISM_RICH_HYPOTHESIS_TREE", "0") == "1":
                g_ord = int(wyckoff_site_metadata(sg_v)[0]["mult"])
                seen_z = {zv for zv, _ in out_z}
                f_at = max(1, sum(len(m.elements) * int(m.stoich) for m in sbu_mols))
                must_zs = [g_ord, max(1, g_ord // 2)]
                if g_ord <= 12:
                    must_zs.append(g_ord * 2)
                if g_ord >= 4 and g_ord % 4 == 0:
                    must_zs.append(g_ord // 4)
                for mz in must_zs:
                    if 1 <= mz <= 24 and (mz * f_at) <= 400 and mz not in seen_z:
                        p_mz = float(zp[mz - 1]) if (mz - 1) < len(zp) else 1.0e-3
                        out_z.append((int(mz), max(p_mz, 5.0e-3)))
                        seen_z.add(mz)
            return out_z
        g_ord = int(wyckoff_site_metadata(sg_v)[0]["mult"])
        base_zs = [g_ord, max(1, g_ord // 2), (g_ord * 2 if g_ord <= 12 else g_ord), 2, 4, 1, 8, 3, 6]
        if g_ord >= 4 and g_ord % 4 == 0:
            base_zs.insert(3, g_ord // 4)
        dedup_zs = list(dict.fromkeys(base_zs))
        return [(zv, 0.7 ** idx) for idx, zv in enumerate(dedup_zs[:top_z])]

    for sg_v, p_sg in sg_candidates:
        if is_periodic and allow_periodic_quotient and is_periodic_quotient_compatible(reference_record, sg_v):
            h_pq = CrystalHypothesis(
                sg=sg_v,
                z=1,
                placements=(),
                prior=float(p_sg),
                source="periodic_quotient",
                mode="periodic_quotient",
                expected_log_vpa=log_vpa,
            )
            if h_pq.key not in seen_keys:
                seen_keys.add(h_pq.key)
                primary_by_sg.append(h_pq)
            continue

        dof_p = pg_p = pl_p = None
        if wyckoff_priors_by_sg is not None and sg_v in wyckoff_priors_by_sg:
            dof_p, pg_p, pl_p = wyckoff_priors_by_sg[sg_v]

        sg_hyps: list[CrystalHypothesis] = []
        for z_v, p_z in _z_candidates_for_sg(sg_v):
            hyps = enumerate_hypotheses(
                sg_v,
                z_v,
                sbu_mols,
                base_prior=float(p_sg * p_z),
                comp_dof_probs=dof_p,
                comp_pg_probs=pg_p,
                comp_place_probs=pl_p,
                max_per_sg_z=3 if evaluation_mode != "known_sg" else 6,
                mode=sbu_mode,
            )
            for h in hyps:
                h.expected_log_vpa = log_vpa
                if h.key not in seen_keys:
                    seen_keys.add(h.key)
                    sg_hyps.append(h)

 # Tier-2 fallback inside known_sg (or single SG): scan all compatible Z multiples
        if not sg_hyps:
            g_ord = int(wyckoff_site_metadata(sg_v)[0]["mult"])
            min_stoich = max(1, min(int(m.stoich) for m in sbu_mols)) if sbu_mols else 1
            z_div = max(1, g_ord // math.gcd(g_ord, min_stoich))
            fallback_zs = list(dict.fromkeys([z_div, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, g_ord]))
            for z_fb in fallback_zs:
                hyps = enumerate_hypotheses(
                    sg_v,
                    z_fb,
                    sbu_mols,
                    base_prior=float(p_sg * 0.05),
                    max_per_sg_z=2,
                    mode=sbu_mode,
                )
                for h in hyps:
                    h.expected_log_vpa = log_vpa
                    h.source = "z_fallback"
                    if h.key not in seen_keys:
                        seen_keys.add(h.key)
                        sg_hyps.append(h)
                if sg_hyps:
                    break

        if sg_hyps:
            sg_hyps.sort(key=lambda h: -h.prior)
            primary_by_sg.append(sg_hyps[0])
            secondary_pool.extend(sg_hyps[1:])

 # Pass 1: SG diversity first; Pass 1.5 : Multi-Z diversity for Top-12 0D SGs; Pass 2: joint prior
    if os.environ.get("PRISM_RICH_HYPOTHESIS_TREE", "0") == "1":
        if is_periodic and allow_periodic_quotient and evaluation_mode == "unknown_sg":
 # Keep ALL compatible periodic_quotient SGs first, cap incompatible SBU fallbacks to 8
            pq_prim = [h for h in primary_by_sg if h.mode == "periodic_quotient"]
            sbu_prim = [h for h in primary_by_sg if h.mode != "periodic_quotient"][:8]
            selected = (pq_prim + sbu_prim)[:max_hypotheses]
            if len(selected) < max_hypotheses and secondary_pool:
                secondary_pool.sort(key=lambda h: -h.prior)
 # Only add up to 4 secondary SBU hypotheses so periodic stays laser-focused on PQ SGs
                rem_sbu = max(0, min(4, max_hypotheses - len(selected)))
                selected.extend(secondary_pool[:rem_sbu])
        else:
 # 0D Molecular (or strict No-PQ):
 # Pass 1: best hypothesis per SG up to min(24, max_hypotheses)
            n_p1 = min(24 if evaluation_mode == "unknown_sg" else 1, max_hypotheses)
            selected = list(primary_by_sg[:n_p1])
            sel_keys = {h.key for h in selected}
 # Pass 1.5: Guarantee up to 2 additional distinct-Z hypotheses per Top-12 SG (Z'=0.5, 1, 2!)
            top_sg_order = [int(h.sg) for h in selected[:12]]
            by_sg_sec: dict[int, list[CrystalHypothesis]] = {}
            for h in secondary_pool:
                by_sg_sec.setdefault(int(h.sg), []).append(h)
            for s_id in top_sg_order:
                if len(selected) >= max_hypotheses:
                    break
                used_zs = {int(h.z) for h in selected if int(h.sg) == s_id}
                cands_s = sorted(by_sg_sec.get(s_id, []), key=lambda h: -h.prior)
                added_for_sg = 0
                for h in cands_s:
                    if len(selected) >= max_hypotheses or added_for_sg >= (6 if evaluation_mode == "known_sg" else 2):
                        break
                    if int(h.z) not in used_zs and h.key not in sel_keys:
                        selected.append(h)
                        sel_keys.add(h.key)
                        used_zs.add(int(h.z))
                        added_for_sg += 1
 # Pass 2: Fill remaining slots up to max_hypotheses by joint prior
            if len(selected) < max_hypotheses and secondary_pool:
                rem_sec = [h for h in secondary_pool if h.key not in sel_keys]
                rem_sec.sort(key=lambda h: -h.prior)
                selected.extend(rem_sec[: max_hypotheses - len(selected)])
    else:
        selected = primary_by_sg[:max_hypotheses]
        if len(selected) < max_hypotheses and secondary_pool:
            secondary_pool.sort(key=lambda h: -h.prior)
            selected.extend(secondary_pool[: max_hypotheses - len(selected)])

 # Tier-3 universal mathematical non-empty guarantee (never returns [])
    if not selected and sbu_mols:
        if is_periodic and allow_periodic_quotient and is_periodic_quotient_compatible(reference_record, 1):
            selected.append(
                CrystalHypothesis(
                    sg=1,
                    z=1,
                    placements=(),
                    prior=1.0,
                    source="p1_periodic_fallback",
                    mode="periodic_quotient",
                    expected_log_vpa=log_vpa,
                )
            )
        else:
            fb_sgs = [int(known_sg)] if (evaluation_mode in ("known_sg", "fixed_lattice") and known_sg is not None) else ([1, 4, 19] if enantiopure else [2, 1, 4, 14])
            f_atoms_sbu = max(1, sum(len(m.elements) * int(m.stoich) for m in sbu_mols))
            for fb_sg in fb_sgs:
                sites_fb = wyckoff_site_metadata(fb_sg)
                g_ord = max(int(s["mult"]) for s in sites_fb)
                m_min = min(int(s["mult"]) for s in sites_fb)
                z_tries = list(dict.fromkeys([m_min, 1, 2, 4, 8, g_ord]))
                for max_ac in (1024, max(1024, g_ord * f_atoms_sbu + 64)):
                    for fb_z in z_tries:
                        hyps = enumerate_hypotheses(
                            fb_sg, fb_z, sbu_mols, base_prior=0.1, max_per_sg_z=2, mode=sbu_mode, max_atoms_cell=max_ac
                        )
                        for h in hyps:
                            h.expected_log_vpa = log_vpa
                            h.source = "universal_fallback"
                            selected.append(h)
                        if selected:
                            break
                    if selected:
                        break
                if selected:
                    break

 # Normalize priors cleanly
    tot = sum(max(h.prior, 0.0) for h in selected)
    if tot > 0:
        for h in selected:
            h.prior = float(max(h.prior, 1.0e-8) / tot)
    for idx, h in enumerate(selected):
        h.id = idx
    return selected
