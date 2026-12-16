"""Generation conditions with explicitly specified Wyckoff configurations.

A user describes the asymmetric content as components (molecular graphs,
e.g. from SMILES) and, per component, either a general position or a
specific Wyckoff site of the space group::

 spec = CrystalSpec(spacegroup=14, components=[
 ComponentSpec.from_smiles("c1ccc2ccccc2c1", wyckoff="2a"), # on -1
 ComponentSpec.from_smiles("O", count=2), # 2 general waters
 ])
 sample = build_condition(spec) # -> dict accepted by data.collate

For a component on a site with site-symmetry group ``H`` a group
homomorphism ``phi: H -> Aut(graph)`` is found (atoms mapped by the site
symmetry), preferring the map with the fewest fixed atoms. Each orbit of
atoms under ``phi(H)`` becomes one Wyckoff orbit of the crystal whose
stabilizer is ``H_i = {h : phi(h)(i) = i}``; its free directions are the
common +1 eigenspace of ``H_i``. The symmetry copies of the molecule and
all intramolecular bonds between them (including bonds across the site
element) are produced with exact integer image shifts.

Periodic frameworks (MOFs/COFs/polymers) are conditioned from a reference
structure (``condition_from_record``), which carries its periodic quotient
graph and Wyckoff orbits; this is the CSP-style use where composition,
connectivity, space group and site assignment are fixed and geometry,
lattice and packing are generated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools

import numpy as np

from prism.periodic.symops import DEN, coset_representatives, fixed_subspace, normalize_ops
from prism.periodic.wyckoff import POINT_GROUP_INDEX, site_point_group
from prism.manifold.data import CATEGORY_INDEX, NH_UNKNOWN, template_from_ops
from prism.periodic.chemical_features import NUM_BOND_TYPES, parse_bond_type, parse_formal_charge


def hydrogen_count_code(value: int | None) -> int:
    """Preserve unknown H separately from the existing 0..4 count buckets."""
    return NH_UNKNOWN if value is None or value == NH_UNKNOWN else min(4, value)


@dataclass
class ComponentSpec:
    elements: list[str]  # heavy atoms only
    bonds: list[tuple[int, int]]
    n_h: list[int | None] | None = None
    hybridization: list[int] | None = None
    count: int = 1
    wyckoff: str | None = None  # e.g. "2a"; None = general position
    automorphism_index: int = 0  # pick among admissible site maps
    type_id: int | None = None  # shared chemical identity across Wyckoff placements
    formal_charges: list[int | None] | None = None
 # Integer entries use the versioned enum; strings name chemical bond types.
 # Missing entries are unknown, including bonds involving metals.
    bond_types: list[int | str | None] | None = None

    def __post_init__(self):
        if self.type_id is not None and (not isinstance(self.type_id, (int, np.integer)) or isinstance(self.type_id, bool) or self.type_id < 0):
            raise ValueError("type_id must be a nonnegative integer or None")
        n = len(self.elements)
        if n < 1:
            raise ValueError("a component must contain at least one heavy atom")
        for name in ("n_h", "hybridization", "formal_charges"):
            values = getattr(self, name)
            if values is not None and len(values) != n:
                raise ValueError(f"{name} must contain one value per heavy atom")
        self._exact_n_h_input = None if self.n_h is None else tuple(self.n_h)
        if self.n_h is not None:
 # The existing dataset/predictor sentinel is unknown, not five H.
 # Canonicalize it so site-automorphism checks also agree with None.
            self.n_h = [None if value is None or value == NH_UNKNOWN else value for value in self.n_h]
        if self.formal_charges is not None:
            charges = []
            for value in self.formal_charges:
                parsed = parse_formal_charge(value)
                if value is not None and parsed is None:
                    raise ValueError("formal charges must be integers or null for unknown")
                charges.append(parsed)
            self.formal_charges = charges
        for pair in self.bonds:
            if len(pair) != 2 or any(not 0 <= int(i) < n for i in pair):
                raise ValueError("bond indices must refer to component heavy atoms")
        if self.bond_types is not None:
            if len(self.bond_types) != len(self.bonds):
                raise ValueError("bond_types must contain one value per bond")
            types = []
            for value in self.bond_types:
                if isinstance(value, (int, np.integer)):
                    kind = int(value)
                    if not 0 <= kind < NUM_BOND_TYPES:
                        raise ValueError("bond type enum is out of range")
                else:
                    kind = parse_bond_type(value)
                    if value not in (None, "", ".", "?", "unknown") and kind == 0:
                        raise ValueError(f"unsupported explicit bond type: {value}")
                types.append(kind)
            self.bond_types = types

    @classmethod
    def from_smiles(cls, smiles: str, **kwargs) -> "ComponentSpec":
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"invalid SMILES {smiles!r}")
        hyb_map = {Chem.HybridizationType.SP: 1, Chem.HybridizationType.SP2: 2, Chem.HybridizationType.SP3: 3}
        heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        index = {a.GetIdx(): k for k, a in enumerate(heavy)}
        heavy_bonds = [b for b in mol.GetBonds() if b.GetBeginAtomIdx() in index and b.GetEndAtomIdx() in index]
        bonds = [(index[b.GetBeginAtomIdx()], index[b.GetEndAtomIdx()]) for b in heavy_bonds]
        types = []
        for bond in heavy_bonds:
            name = str(bond.GetBondType()).lower()
            types.append(parse_bond_type("coordination" if name.startswith("dative") else name))
        values = dict(
            elements=[a.GetSymbol() for a in heavy],
            bonds=bonds,
            n_h=[a.GetTotalNumHs() for a in heavy],
            hybridization=[hyb_map.get(a.GetHybridization(), 0) if a.GetSymbol() in ("C", "N", "O", "S", "B") else 0 for a in heavy],
            formal_charges=[a.GetFormalCharge() for a in heavy],
            bond_types=types,
        )
        values.update(kwargs)
        return cls(**values)


@dataclass
class CrystalSpec:
    spacegroup: int
    components: list[ComponentSpec]
    category: str = "molecular_organic"
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Space group and Wyckoff tables (pyxtal, ITA standard settings)
# ---------------------------------------------------------------------------


def group_operations(spacegroup: int):
    """Operations ``(R int [G,3,3], 24t int [G,3])`` of the standard setting."""

    from pyxtal.symmetry import Group

    general = Group(spacegroup).Wyckoff_positions[0]
    rots, trans = [], []
    for op in general.ops:
        m = op.affine_matrix
        rots.append(np.round(m[:3, :3]).astype(np.int64))
        trans.append(np.round(m[:3, 3] * DEN).astype(np.int64) % DEN)
    return normalize_ops(np.stack(rots), np.stack(trans))


def wyckoff_site(spacegroup: int, label: str):
    """Anchor point and free directions of a Wyckoff position like ``"4e"``."""

    from pyxtal.symmetry import Group

    letter = label.lstrip("0123456789")
    for wp in Group(spacegroup).Wyckoff_positions:
        if wp.letter == letter and (label[: len(label) - len(letter)] in ("", str(wp.multiplicity))):
            m = wp.ops[0].affine_matrix
            anchor = m[:3, 3].copy()
 # free directions = column space of the linear part
            u, s, _ = np.linalg.svd(m[:3, :3])
            free = u[:, s > 1e-8].T
            return anchor, free, wp.multiplicity
    raise ValueError(f"no Wyckoff position {label!r} in space group {spacegroup}")


def site_stabilizer_exact(anchor: np.ndarray, rot: np.ndarray, trans24: np.ndarray) -> np.ndarray:
    imgs = np.einsum("k,gjk->gj", anchor, rot.astype(np.float64)) + trans24 / DEN
    d = imgs - anchor
    d -= np.round(d)
    return np.flatnonzero(np.abs(d).max(-1) < 1e-8)


# ---------------------------------------------------------------------------
# Site-symmetry action on the molecular graph
# ---------------------------------------------------------------------------


def graph_automorphisms(
    elements: list[str], bonds: list[tuple[int, int]], limit: int = 20000, *,
    formal_charges=None, bond_types=None, n_h=None, hybridization=None,
) -> list[tuple[int, ...]]:
    import networkx as nx
    from networkx.algorithms.isomorphism import GraphMatcher

    g = nx.Graph()
    for i, element in enumerate(elements):
        label = (
            element,
            formal_charges[i] if formal_charges is not None else None,
            n_h[i] if n_h is not None else None,
            hybridization[i] if hybridization is not None else None,
        )
        g.add_node(i, label=label)
    for k, (a, b) in enumerate(bonds):
        kind = int(bond_types[k]) if bond_types is not None else 0
        if g.has_edge(a, b) and g[a][b]["kind"] != kind:
            raise ValueError("conflicting typed bonds between the same atoms")
        g.add_edge(a, b, kind=kind)
    matcher = GraphMatcher(
        g, g, node_match=lambda a, b: a["label"] == b["label"],
        edge_match=lambda a, b: a["kind"] == b["kind"],
    )
    autos = []
    for mapping in matcher.isomorphisms_iter():
        autos.append(tuple(mapping[i] for i in range(len(elements))))
        if len(autos) >= limit:
            break
    return autos


def _compose_perm(p, q):
    """(p o q)(i) = p[q[i]]."""

    return tuple(p[i] for i in q)


def site_homomorphisms(h_ops: list[int], rot, trans24, autos, max_results: int = 64):
    """Homomorphisms phi: H -> Aut(graph) (dict op index -> permutation)."""

    keys = {(rot[g].tobytes(), tuple(np.mod(trans24[g], DEN))) for g in h_ops}
    index = {(rot[g].tobytes(), tuple(np.mod(trans24[g], DEN))): g for g in h_ops}

    def mul(a, b):
        r = rot[a] @ rot[b]
        t = np.mod(trans24[b] @ rot[a].T + trans24[a], DEN)
        return index[(r.tobytes(), tuple(t))]

    identity = next(g for g in h_ops if (rot[g] == np.eye(3)).all() and not np.any(np.mod(trans24[g], DEN)))
 # generators
    gens, span = [], {identity}
    for g in h_ops:
        if g in span:
            continue
        gens.append(g)
        frontier = list(span)
        span = set(span)
        while frontier:
            new = []
            for a in frontier:
                for b in gens:
                    for c in (mul(a, b), mul(b, a)):
                        if c not in span:
                            span.add(c)
                            new.append(c)
            frontier = new
    del keys
    n = len(autos[0])
    ident_perm = tuple(range(n))
    results = []
    for choice in itertools.product(autos, repeat=len(gens)):
        phi = {identity: ident_perm}
        frontier = [identity]
        ok = True
        while frontier and ok:
            new = []
            for a in frontier:
                for g, p in zip(gens, choice):
                    c = mul(g, a)
                    perm = _compose_perm(p, phi[a])
                    if c in phi:
                        if phi[c] != perm:
                            ok = False
                            break
                    else:
                        phi[c] = perm
                        new.append(c)
                if not ok:
                    break
            frontier = new
        if ok and len(phi) == len(h_ops):
            fixed = sum(sum(1 for i in range(n) if perm[i] == i) for perm in phi.values())
            results.append((fixed, phi))
            if len(results) >= max_results * 8:
                break
    results.sort(key=lambda r: r[0])
    return [phi for _, phi in results[:max_results]]


# ---------------------------------------------------------------------------
# Condition assembly
# ---------------------------------------------------------------------------


class _Builder:
    def __init__(self, rot, trans24):
        self.rot = rot
        self.trans = trans24
        self.index = {(r.tobytes(), tuple(np.mod(t, DEN))): k for k, (r, t) in enumerate(zip(rot, trans24))}
        self.orbits: list[dict] = []
        self.atoms: list[dict] = []
        self.edges: list[tuple[int, int, np.ndarray, int]] = []
        self.component = 0

    def op_index(self, r, t24):
        return self.index[(r.astype(np.int64).tobytes(), tuple(np.mod(t24, DEN).astype(np.int64)))]

    def compose(self, a, b):
        r = self.rot[a] @ self.rot[b]
        t = self.trans[b] @ self.rot[a].T + self.trans[a]
        return r, t

    def apply(self, g, f):
        return f @ self.rot[g].T + self.trans[g] / DEN

    def add_component(self, comp: ComponentSpec, anchor, h_ops, phi, type_id, spacegroup, *, spec_index=None):
        n = len(comp.elements)
        rot, trans = self.rot, self.trans
 # atom orbits under phi(H)
        seen = set()
        atom_orbit_rep = {}
        orbit_of_atom = {}
        for i in range(n):
            if i in seen:
                continue
            members = sorted({phi[h][i] for h in h_ops})
            seen.update(members)
            stab = [h for h in h_ops if phi[h][i] == i]
            basis = fixed_subspace(rot[stab]) if len(stab) > 1 else np.eye(3)
            cosets = coset_representatives(np.array(stab), rot, trans)
            orbit_id = len(self.orbits)
 # anchor of the atom site = the component site's anchor
            rep = anchor.copy()
            self.orbits.append(
                {
                    "z": comp.elements[i],
                    "dof": len(basis),
                    "basis": basis,
                    "anchor": rep if len(basis) < 3 else np.zeros(3),
                    "rep": rep,
                    "mult": len(cosets),
                    "site_pg": POINT_GROUP_INDEX.get(site_point_group(rot[stab]), 0),
                    "site_pg_exact": POINT_GROUP_INDEX.get(site_point_group(rot[stab]), -1),
                    "stab": stab,
                    "cosets": cosets,
                    "first_atom": len(self.atoms),
                }
            )
            for g in cosets:
                self.atoms.append({"orbit": orbit_id, "op": g, "atom": i})
            for j in members:
                orbit_of_atom[j] = orbit_id
            atom_orbit_rep[orbit_id] = i
 # molecule copies: cosets of G / H
        copies = coset_representatives(np.array(h_ops), rot, trans)
        for c in copies:
 # full-cell atom of molecular atom j in copy c
            where = {}
            for j in range(n):
                o = orbit_of_atom[j]
                i_rep = atom_orbit_rep[o]
                h = next(h for h in h_ops if phi[h][i_rep] == j)
                r, t = self.compose(c, h)  # g_c o h (unreduced 24ths), maps rep_i -> atom j
                orbit = self.orbits[o]
                stab_keys = {(self.rot[q].tobytes(), tuple(np.mod(self.trans[q], DEN))): q for q in orbit["stab"]}
                found = None
                for idx, k in enumerate(orbit["cosets"]):
 # rel = k^-1 o (g_c o h); must be a stabilizer element s up to a lattice vector m
                    rk_inv = np.round(np.linalg.inv(self.rot[k])).astype(np.int64)
                    r_rel = rk_inv @ r
                    t_rel = (t - self.trans[k]) @ rk_inv.T
                    key = (r_rel.tobytes(), tuple(np.mod(t_rel, DEN)))
                    if key not in stab_keys:
                        continue
                    q = stab_keys[key]
                    m = (t_rel - self.trans[q]) // DEN
 # s(rep) = rep + n_s exactly, with n_s from the anchor
                    n_s = np.round(self.apply(q, anchor) - anchor).astype(np.int64)
                    shift = (n_s + m) @ self.rot[k].T
                    found = (orbit["first_atom"] + idx, shift.astype(np.int64))
                    break
                if found is None:
                    raise AssertionError("coset bookkeeping failed")
                where[j] = found
                self.atoms[found[0]]["component"] = self.component
                self.atoms[found[0]]["type"] = type_id
                self.atoms[found[0]]["spec_index"] = spec_index
            for k, (a, b) in enumerate(comp.bonds):
                (ia, sa), (ib, sb) = where[a], where[b]
                kind = int(comp.bond_types[k]) if comp.bond_types is not None else 0
                self.edges.append((ia, ib, sb - sa, kind))
                self.edges.append((ib, ia, sa - sb, kind))
            self.component += 1
        return orbit_of_atom


def _site_matching_bond_types(comp: ComponentSpec):
    """Use resonance equivalence only for site matching, never model labels."""
    kinds = comp.bond_types
    if kinds is None or len(comp.bonds) < len(comp.elements):
        return kinds
    if not all(k in (1, 2, 3, 4) for k in kinds):
        return kinds
    from rdkit import Chem
    mol = Chem.RWMol()
    for i, element in enumerate(comp.elements):
        atom = Chem.Atom(element)
        if comp.formal_charges is not None and comp.formal_charges[i] is not None:
            atom.SetFormalCharge(int(comp.formal_charges[i]))
        if comp.n_h is not None:
            atom.SetNumExplicitHs(int(comp.n_h[i]))
            atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    mapping = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
               3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}
    for (i, j), kind in zip(comp.bonds, kinds):
        mol.AddBond(int(i), int(j), mapping[kind])
    result = mol.GetMol()
    if Chem.SanitizeMol(result, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
        return kinds
    return [4 if bond.GetIsAromatic() else kind for kind, bond in zip(kinds, result.GetBonds())]


def build_condition(spec: CrystalSpec, *, integer_bonds: bool = True,
                    input_contract: str = "legacy") -> dict:
    """Assemble a condition with unwrapped coordinates and integral bond orders.

 Site matching uses resonance-equivalent chemical graphs before selecting
 one localized single/double assignment on the full periodic graph.
 Historical checkpoints may request integer_bonds=False explicitly.
 """

    from prism.periodic import elements as el

    if input_contract == "complete_identity_v1":
 # ComponentSpec preserves legacy sentinel semantics by default. Restore
 # the explicitly supplied counts only for the versioned exact contract.
        import copy
        spec = copy.copy(spec)
        spec.components = [copy.copy(component) for component in spec.components]
        for component in spec.components:
            exact = component._exact_n_h_input
            component.n_h = None if exact is None else list(exact)
    rot, trans24 = group_operations(spec.spacegroup)
    builder = _Builder(rot, trans24)
    identities = {}
    for spec_index, comp in enumerate(spec.components):
        type_id = comp.type_id if comp.type_id is not None else spec_index
 # A shared identity must not hide a different ordered chemical graph.
 # Placement, multiplicity and site-automorphism choices may differ.
        signature = (
            tuple(comp.elements), tuple(tuple(b) for b in comp.bonds),
            None if comp.n_h is None else tuple(comp.n_h),
            None if comp.hybridization is None else tuple(comp.hybridization),
            None if comp.formal_charges is None else tuple(comp.formal_charges),
            None if comp.bond_types is None else tuple(comp.bond_types),
        )
        if type_id in identities and identities[type_id] != signature:
            raise ValueError("shared type_id requires identical ordered chemical features")
        identities[type_id] = signature
        for _ in range(comp.count):
            if comp.wyckoff is None:
                anchor = np.zeros(3)
                h_ops = [0]
                phi = {0: tuple(range(len(comp.elements)))}
            else:
                anchor, _, _ = wyckoff_site(spec.spacegroup, comp.wyckoff)
                h_ops = [int(g) for g in site_stabilizer_exact(anchor, rot, trans24)]
                autos = graph_automorphisms(
                    comp.elements, comp.bonds, formal_charges=comp.formal_charges,
                    bond_types=_site_matching_bond_types(comp), n_h=comp.n_h, hybridization=comp.hybridization,
                )
                maps = site_homomorphisms(h_ops, rot, trans24, autos)
                if not maps:
                    raise ValueError(f"component cannot occupy Wyckoff {comp.wyckoff}: no compatible graph symmetry")
                phi = maps[min(comp.automorphism_index, len(maps) - 1)]
            builder.add_component(comp, anchor, h_ops, phi, type_id, spec.spacegroup, spec_index=spec_index)

    orbits, atoms = builder.orbits, builder.atoms
    n = len(atoms)
    atom_orbit = np.array([a["orbit"] for a in atoms], dtype=np.int64)
    atom_op = np.array([a["op"] for a in atoms], dtype=np.int64)
 # per-atom chemistry from the component spec
    z = np.zeros(n, dtype=np.int64)
    nh = np.full(n, NH_UNKNOWN, dtype=np.int64)
    exact_h = np.full(n, -1, dtype=np.int64)
    hyb = np.zeros(n, dtype=np.int64)
    charge = np.zeros(n, dtype=np.int16)
    charge_known = np.zeros(n, dtype=np.bool_)
    comp_of_type = []
    for a_idx, a in enumerate(atoms):
        comp = spec.components[a["spec_index"]]
        z[a_idx] = el.atomic_number(comp.elements[a["atom"]])
        if comp.n_h is not None:
            value = comp.n_h[a["atom"]]
            if input_contract == "complete_identity_v1":
                if value is None or not np.isfinite(value) or value != int(value) or not 0 <= value <= 8:
                    raise ValueError("complete_identity_v1 requires exact attached H in 0..8")
                nh[a_idx] = min(4, value)
                exact_h[a_idx] = value
            else:
                nh[a_idx] = hydrogen_count_code(value)
                if value is not None and value != NH_UNKNOWN:
                    exact_h[a_idx] = value
        if comp.hybridization is not None:
            hyb[a_idx] = comp.hybridization[a["atom"]]
        if comp.formal_charges is not None and comp.formal_charges[a["atom"]] is not None:
            charge[a_idx] = comp.formal_charges[a["atom"]]
            charge_known[a_idx] = True
        comp_of_type.append(a["type"])
    edge_index = np.array([[e[0] for e in builder.edges], [e[1] for e in builder.edges]], dtype=np.int64).reshape(2, -1)
    edge_shift = np.array([e[2] for e in builder.edges], dtype=np.int64).reshape(-1, 3)
    bond_type = np.array([e[3] for e in builder.edges], dtype=np.int8)
    bond_known = bond_type != 0
    basis = np.zeros((len(orbits), 3, 3))
    for k, o in enumerate(orbits):
        basis[k, : o["dof"]] = o["basis"]
    rep = np.stack([o["rep"] for o in orbits])
    degree = np.bincount(edge_index[0], minlength=n) if edge_index.size else np.zeros(n, dtype=np.int64)
    component = np.array([a["component"] for a in atoms], dtype=np.int64)
    sample = {
        "id": f"spec:sg{spec.spacegroup}",
        "sg": int(spec.spacegroup),
        "template": int(template_from_ops(rot, spec.spacegroup)),
        "category": CATEGORY_INDEX.get(spec.category, 0),
        "rot": rot.astype(np.float32),
        "trans": (trans24 / DEN).astype(np.float32),
        "lattice": np.eye(3) * 10.0,  # unused by sampling
        "orbit_z": np.array([el.atomic_number(o["z"]) for o in orbits], dtype=np.int64),
        "orbit_dof": np.array([o["dof"] for o in orbits], dtype=np.int64),
        "orbit_basis": basis,
        "orbit_anchor": np.stack([o["anchor"] for o in orbits]),
        "orbit_rep": rep,
        "orbit_mult": np.array([o["mult"] for o in orbits], dtype=np.int64),
        "orbit_site_pg": np.array([o["site_pg"] for o in orbits], dtype=np.int64),
        "orbit_site_pg_exact": np.array([o["site_pg_exact"] for o in orbits], dtype=np.int64),
        "atom_orbit": atom_orbit,
        "atom_op": atom_op,
        "atom_z": z,
        "atom_nh": nh,
        "atom_attached_h": exact_h,
        "atom_nh_count": np.where(exact_h >= 0, exact_h, 0),
        "atom_nh_count_known": exact_h >= 0,
        "atom_hyb": hyb,
        "atom_formal_charge": charge,
        "atom_formal_charge_known": charge_known,
        "atom_formal_charge_source": charge_known.astype(np.int8) * 3,
        "atom_degree": degree.clip(0, 12),
        "atom_component": component,
        "atom_comp_dim": np.zeros(n, dtype=np.int64),
        "atom_comp_type": np.array(comp_of_type, dtype=np.int64),
        "raw_frac": np.zeros((n, 3)),
        "edge_index": edge_index,
        "edge_shift": edge_shift,
        "edge_bond_type": bond_type,
        "edge_bond_type_known": bond_known,
        "edge_bond_type_source": bond_known.astype(np.int8) * 3,
    }


    return integer_bond_sample(sample, input_contract=input_contract) if integer_bonds else sample


def condition_from_record(record: dict, *, integer_bonds: bool = True,
                          input_contract: str = "legacy") -> dict:
    """Condition from a processed reference (keeps its Wyckoff orbits and graph)."""

    from prism.manifold.data import record_to_sample

    sample = record_to_sample(record, augment=False)
    return integer_bond_sample(sample, input_contract=input_contract) if integer_bonds else sample


def integer_bond_sample(sample: dict, *, input_contract: str = "legacy") -> dict:
    """Localize aromatic/delocalized labels without changing coordinates/edges."""
    if not np.isin(sample["edge_bond_type"], (4, 6)).any():
        return sample
    from prism.crystal_data.chemistry_kekule import kekulize_record
    from prism.manifold.data import NH_UNKNOWN
    data = dict(sample)
    data["atom_nh_known"] = np.asarray(sample.get(
        "atom_nh_known", np.asarray(sample["atom_nh"]) != NH_UNKNOWN,
    ), dtype=bool)
    if input_contract == "complete_identity_v1":
        if "atom_attached_h" not in sample:
            raise ValueError("complete_identity_v1 requires exact attached-H labels")
        exact_h = np.asarray(sample["atom_attached_h"])
        data["atom_nh"] = np.where(exact_h >= 0, exact_h, 0)
        data["atom_nh_known"] = exact_h >= 0
    converted, _ = kekulize_record(data)
    if input_contract == "complete_identity_v1":
 # Localization consumes exact H; do not rewrite the historical field.
        converted["atom_nh"] = sample["atom_nh"]
        if "atom_nh_known" in sample:
            converted["atom_nh_known"] = sample["atom_nh_known"]
        else:
            converted.pop("atom_nh_known", None)
    return converted
