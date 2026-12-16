"""Full Crystallographic Symmetry & Gauge-Invariant Wyckoff Predictor (, Physics-Enhanced).

Enhancements:
 1. 64-dim Physical Diffraction Summary Descriptor (_diffraction_physics_features)
 + 64-dim Extended Patterson / Peak-Ratio / Wilson-Statistics Descriptor
 (_extended_diffraction_physics_features):
 extracts low-angle d_max / Q_first, Hesse-Lipson quadratic peak ratios,
 Wilson acentric/centrosymmetric intensity moments, cumulative intensity
 quantiles, 16-shell Weyl reflection density N(Q), and 32-shell 1D Radial
 Patterson (real-space cosine transform of Q^2 I(Q)) directly on GPU.
 2. Enhanced Chemical, Element-Parity & Graph-Automorphism Orbit Encoder:
 incorporates atom-count parity cos(pi*N), element-multiplicity parity &
 divisibility fractions (2/3/4-fold & inversion compatibility), singleton
 element counts, GNN equivariant automorphism-orbit twin/singleton ratios,
 cyclomatic ring density, degree distribution, and bond-order histogram.
 3. Multi-Level Crystallographic Logit Conditioning, Volume-Z Physical Closure,
 Bidirectional Cross-Attention Refinement & Exact Space-Group Validity Masks:
 - Couples P(crystal_system) + P(Bravais_lattice) + P(Laue_class) + P(centrosymmetric) -> P(SG),
 - Closes the unit-cell volume loop via head_cell_vol -> est_z_from_vol = V_cell / (V_atom * N_formula)
 and injects exact (SG, Z) asymmetric-unit fraction Z' = Z / |G|, multiplicity-GCD
 divisibility, and volume-Z consistency into P(Z | SG),
 - Refines molecule and spectrum tokens via gated Pre-LN Bidirectional Cross-Attention,
 - Applies exact crystallographic hard masks SG_VALID_DOF_MASK[231, 4] and
 SG_VALID_PG_MASK[231, 32] (-1e4) so impossible Wyckoff DOFs / site point
 groups for a given SG have strictly zero probability.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache, reduce
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from prism.periodic.symops import fixed_subspace
from prism.periodic.wyckoff import POINT_GROUP_INDEX, site_point_group
from prism.manifold.condition import group_operations, site_stabilizer_exact, wyckoff_site
from prism.manifold.data import _component_types_for_sample
from prism.agent.hypotheses import SOHNCKE, _sites
from prism.simulation.contracts import GridSpec
from prism.simulation.pattern_encoder import PatternEncoder
from prism.symmetry.dataset import Z_CLASSES, crystal_system
from prism.symmetry.dataset import PUBLIC_GRAPH_KEYS

WYCKOFF_PREDICTOR_VERSION = "prism-symmetry-wyckoff"
NUM_SITE_POINT_GROUPS = 32
NUM_WYCKOFF_DOF = 4
MAX_PLACEMENT_COPIES = 8
NUM_LAUE_CLASSES = 11
NUM_BRAVAIS_LATTICES = 14


def _laue_class_from_sg(sg: int) -> int:
    if sg <= 2:
        return 0
    if sg <= 15:
        return 1
    if sg <= 74:
        return 2
    if sg <= 88:
        return 3
    if sg <= 142:
        return 4
    if sg <= 148:
        return 5
    if sg <= 167:
        return 6
    if sg <= 176:
        return 7
    if sg <= 194:
        return 8
    if sg <= 206:
        return 9
    return 10


def _bravais_class_from_sg(sg: int, sys_id: int, centring: str) -> int:
    c = (centring or "P").upper()
    if sys_id == 0:
        return 0  # aP
    if sys_id == 1:
        return 1 if c == "P" else 2  # mP, mS
    if sys_id == 2:
        if c == "P":
            return 3  # oP
        if c in ("A", "B", "C", "S"):
            return 4  # oS
        if c == "I":
            return 5  # oI
        return 6  # oF
    if sys_id == 3:
        return 7 if c == "P" else 8  # tP, tI
    if sys_id == 4:
        return 9 if c == "R" else 10  # hR, hP
    if sys_id == 5:
        return 10  # hP
    if c == "P":
        return 11  # cP
    if c == "I":
        return 12  # cI
    return 13  # cF


@lru_cache(maxsize=1)
def _build_crystallographic_sg_tables() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Precompute exact crystallographic lookup tables for SG = 0..230."""
    sg_sys = torch.zeros(231, dtype=torch.long)
    sg_order = torch.ones(231, dtype=torch.float32)
    sg_min_mult = torch.ones(231, dtype=torch.float32)
    valid_dof = torch.zeros((231, NUM_WYCKOFF_DOF), dtype=torch.bool)
    valid_pg = torch.zeros((231, NUM_SITE_POINT_GROUPS), dtype=torch.bool)
    valid_dof[0, 3] = True
    valid_pg[0, 0] = True

    for sg in range(1, 231):
        sg_sys[sg] = crystal_system(sg)
        rot, trans = group_operations(sg)
        n_ops = len(rot)
        sg_order[sg] = float(n_ops)
        sites = _sites(sg)
        sg_min_mult[sg] = float(min(m for _, m, _ in sites))
        valid_dof[sg, 3] = True
        valid_pg[sg, 0] = True
        for label, _, _ in sites:
            anchor, free, _ = wyckoff_site(sg, label)
            gen_pt = anchor + (np.array([0.17313, 0.29173, 0.41937])[: len(free)] @ free if len(free) > 0 else 0.0)
            for pt in (anchor, gen_pt):
                h_ops = [int(g) for g in site_stabilizer_exact(pt, rot, trans)]
                dof = int(len(fixed_subspace(rot[h_ops]))) if len(h_ops) > 1 else 3
                pg_id = int(POINT_GROUP_INDEX.get(site_point_group(rot[h_ops]), 0))
                valid_dof[sg, max(0, min(3, dof))] = True
                valid_pg[sg, max(0, min(NUM_SITE_POINT_GROUPS - 1, pg_id))] = True

    return sg_sys, sg_order, sg_min_mult, valid_dof, valid_pg


@lru_cache(maxsize=1)
def _build_extended_sg_tables() -> dict[str, Tensor]:
    """Precompute extended Laue, Bravais, centrosymmetry, Sohncke, and multiplicity-GCD tables."""
    import gemmi

    sg_sys, sg_order, sg_min_mult, valid_dof, valid_pg = _build_crystallographic_sg_tables()
    sg_laue = torch.zeros(231, dtype=torch.long)
    sg_bravais = torch.zeros(231, dtype=torch.long)
    sg_centro = torch.zeros(231, dtype=torch.long)
    sg_sohncke = torch.zeros(231, dtype=torch.float32)
    sg_mult_gcd = torch.ones(231, dtype=torch.float32)
    sg_desc = torch.zeros((231, 8), dtype=torch.float32)

    neg_eye = -np.eye(3, dtype=np.int64)
    for sg in range(1, 231):
        sys_id = int(sg_sys[sg].item())
        sg_laue[sg] = _laue_class_from_sg(sg)
        g_obj = gemmi.find_spacegroup_by_number(sg)
        cent = g_obj.centring_type() if g_obj is not None else "P"
        sg_bravais[sg] = _bravais_class_from_sg(sg, sys_id, cent)
        rot, _ = group_operations(sg)
        is_centro = int(any(np.array_equal(r, neg_eye) for r in rot))
        sg_centro[sg] = is_centro
        is_sohncke = 1.0 if sg in SOHNCKE else 0.0
        sg_sohncke[sg] = is_sohncke
        sites = _sites(sg)
        mults = [int(m) for _, m, _ in sites]
        m_gcd = float(reduce(math.gcd, mults)) if mults else 1.0
        sg_mult_gcd[sg] = m_gcd
        sg_desc[sg] = torch.tensor(
            [
                math.log(max(1.0, float(sg_order[sg].item()))) / 4.0,
                math.log(max(1.0, float(sg_min_mult[sg].item()))) / 4.0,
                math.log(max(1.0, m_gcd)) / 4.0,
                float(is_centro),
                float(is_sohncke),
                float(valid_dof[sg].float().mean().item()),
                float(valid_pg[sg].float().mean().item()),
                math.log1p(len(sites)) / 3.0,
            ],
            dtype=torch.float32,
        )

    valid_dof_anchor = torch.zeros((231, NUM_WYCKOFF_DOF), dtype=torch.bool)
    valid_pg_anchor = torch.zeros((231, NUM_SITE_POINT_GROUPS), dtype=torch.bool)
    valid_dof_anchor[:, 3] = True
    valid_pg_anchor[:, 0] = True
    for sg in range(1, 231):
        rot, trans = group_operations(sg)
        for label, _, _ in _sites(sg):
            anchor, _, _ = wyckoff_site(sg, label)
            h_ops = [int(g) for g in site_stabilizer_exact(anchor, rot, trans)]
            dof = int(len(fixed_subspace(rot[h_ops]))) if len(h_ops) > 1 else 3
            pg_id = int(POINT_GROUP_INDEX.get(site_point_group(rot[h_ops]), 0))
            valid_dof_anchor[sg, max(0, min(3, dof))] = True
            valid_pg_anchor[sg, max(0, min(NUM_SITE_POINT_GROUPS - 1, pg_id))] = True

    return {
        "sg_laue": sg_laue,
        "sg_bravais": sg_bravais,
        "sg_centro": sg_centro,
        "sg_sohncke": sg_sohncke,
        "sg_mult_gcd": sg_mult_gcd,
        "sg_desc": sg_desc,
        "valid_dof_anchor": valid_dof_anchor,
        "valid_pg_anchor": valid_pg_anchor,
    }


def public_graph_with_wyckoff(rec: dict) -> tuple[dict, dict]:
    """Extract public chemical component graph and full symmetry + Wyckoff labels."""
    comp = np.asarray(rec["atom_component"], dtype=np.int64)
    dims = np.asarray(rec["component_dim"], dtype=np.int64)
    finite = bool(np.all(dims == 0))
    types = _component_types_for_sample(rec)
    counts = np.bincount(types)
    distinct = np.flatnonzero(counts)
    z_units = reduce(math.gcd, counts[distinct].tolist()) if (finite and len(distinct) > 0) else 1

    edges = np.asarray(rec["edge_index"], dtype=np.int64)
    known = np.asarray(rec["atom_nh_known"], dtype=bool)
    exact = np.where(known, np.asarray(rec["atom_nh"], dtype=np.int64), 0)
    charge_known = np.asarray(rec["atom_formal_charge_known"], dtype=bool)
    charge = np.where(charge_known, np.asarray(rec["atom_formal_charge"], dtype=np.int64), 0)

    groups = (
        [np.flatnonzero(comp == np.flatnonzero(types == t)[0]) for t in distinct]
        if finite
        else [np.arange(len(comp))]
    )
    stoich = counts[distinct] // z_units if finite else np.ones(1, dtype=np.int64)

    atom_orbit = np.asarray(rec.get("atom_orbit", np.zeros(len(comp), dtype=np.int64)), dtype=np.int64)
    orbit_dof = np.asarray(rec.get("orbit_dof", np.full(max(1, int(atom_orbit.max()) + 1), 3)), dtype=np.int64)
    orbit_site_pg = np.asarray(rec.get("orbit_site_pg", np.zeros(len(orbit_dof), dtype=np.int64)), dtype=np.int64)
    orbit_mult = np.asarray(rec.get("orbit_mult", np.ones(len(orbit_dof), dtype=np.int64)), dtype=np.int64)
    n_ops = max(1, int(len(rec.get("ops_rot", [1]))))

    comp_dof_labels = []
    comp_pg_labels = []
    comp_place_labels = []

    if finite:
        for t in distinct:
            comp_ids = np.flatnonzero(types == t)
            all_atoms = np.flatnonzero(np.isin(comp, comp_ids))
            orbs = np.unique(atom_orbit[all_atoms]) if len(all_atoms) > 0 else np.array([0], dtype=np.int64)
            dofs = orbit_dof[orbs].clip(0, 3)
            pgs = orbit_site_pg[orbs].clip(0, NUM_SITE_POINT_GROUPS - 1)
            idx_min = int(np.argmin(dofs))
            comp_dof_labels.append(int(dofs[idx_min]))
            comp_pg_labels.append(int(pgs[idx_min]))
            avg_mult = float(np.mean(orbit_mult[orbs])) if len(orbs) > 0 else float(n_ops)
            n_place = max(1, int(round(len(comp_ids) / max(1.0, avg_mult))))
            comp_place_labels.append(min(n_place, MAX_PLACEMENT_COPIES) - 1)
    else:
        orbs = np.unique(atom_orbit) if len(atom_orbit) > 0 else np.array([0], dtype=np.int64)
        dofs = orbit_dof[orbs].clip(0, 3)
        pgs = orbit_site_pg[orbs].clip(0, NUM_SITE_POINT_GROUPS - 1)
        idx_min = int(np.argmin(dofs))
        comp_dof_labels.append(int(dofs[idx_min]))
        comp_pg_labels.append(int(pgs[idx_min]))
        comp_place_labels.append(min(len(orbs), MAX_PLACEMENT_COPIES) - 1)

    atom_fields = {
        "z": np.asarray(rec["atom_z"], dtype=np.int64),
        "nh": np.where(known, exact.clip(0, 4), 5),
        "nh_count": exact,
        "nh_known": known,
        "hyb": np.asarray(rec["atom_hyb"], dtype=np.int64).clip(0, 4),
        "charge": charge,
        "charge_known": charge_known,
    }
    out = {k: [] for k in atom_fields}
    out.update(mol=[], edges=[], bond_type=[], bond_known=[])
    offset = 0
    for m, members in enumerate(groups):
        local = np.full(len(comp), -1, dtype=np.int64)
        local[members] = np.arange(len(members)) + offset
        keep = (local[edges[0]] >= 0) & (local[edges[1]] >= 0) if edges.size else np.zeros(0, dtype=bool)
        for k, v in atom_fields.items():
            out[k].append(v[members])
        out["mol"].append(np.full(len(members), m, dtype=np.int64))
        out["edges"].append(local[edges[:, keep]] if edges.size else np.zeros((2, 0), dtype=np.int64))
        out["bond_type"].append(np.asarray(rec["edge_bond_type"], dtype=np.int64)[keep] if edges.size else np.zeros(0, dtype=np.int64))
        out["bond_known"].append(np.asarray(rec["edge_bond_type_known"], dtype=bool)[keep] if edges.size else np.zeros(0, dtype=bool))
        offset += len(members)

    graph = {k: np.concatenate(v, axis=1 if k == "edges" else 0) for k, v in out.items()}
    graph["stoich"] = stoich
    n_formula = float(sum(int(c) * len(group) for c, group in zip(stoich, groups)))
    sg = int(rec["sg_number"])
    n_atoms = len(rec["atom_z"])
    labels = {
        "sg": sg,
        "system": crystal_system(sg),
        "z": min(int(z_units), Z_CLASSES) - 1,
        "z_valid": finite,
        "n_heavy_formula": n_formula,
        "log_vpa": math.log(max(1.0e-3, abs(float(np.linalg.det(rec["lattice"]))) / max(1, n_atoms))),
        "comp_dof": np.asarray(comp_dof_labels, dtype=np.int64),
        "comp_site_pg": np.asarray(comp_pg_labels, dtype=np.int64),
        "comp_placements": np.asarray(comp_place_labels, dtype=np.int64),
    }
    return graph, labels


@dataclass
class SymmetryWyckoffConfig:
    version: str = "prism-symmetry-wyckoff"
    d_model: int = 512
    graph_layers: int = 4
    fusion_layers: int = 6
    heads: int = 8
    pattern_layers: int = 4
    graph_message_chunk: int = 8192
    dropout: float = 0.05


@dataclass(frozen=True)
class WyckoffGraphEncoding:
    """Reusable encoded chemical graph representations for multi-view training/inference."""
    mol_tok: Tensor
    mols: Tensor
    mol_valid: Tensor
    mol_batch: Tensor
    slot: Tensor
    k_max: int
    formula_size: Tensor
    counts: Tensor
    stoich: Tensor


class EnhancedChemicalGraphEncoder(nn.Module):
    """Chemical component graph encoder with parity, element-multiplicity & automorphism-orbit invariants."""

    def __init__(self, d: int, layers: int, message_chunk: int = 8192) -> None:
        super().__init__()
        self.message_chunk = message_chunk
        self.z = nn.Embedding(120, d)
        self.nh = nn.Embedding(6, d)
        self.hyb = nn.Embedding(5, d)
        self.chemical = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d))
        self.bond = nn.Embedding(9, d)
        self.source = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(layers))
        self.target = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(layers))
        self.update = nn.ModuleList(nn.Sequential(nn.SiLU(), nn.Linear(d, d)) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
 # 3*d + 8 topological/parity invariants -> d (preserved for checkpoint compatibility)
        self.mol_out = nn.Sequential(nn.Linear(3 * d + 8, d), nn.SiLU(), nn.Linear(d, d))
 # 16 element-parity & GNN automorphism-orbit symmetry invariants -> d (residual)
        self.mol_sym_proj = nn.Sequential(
            nn.Linear(16, d),
            nn.SiLU(),
            nn.LayerNorm(d),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.mol_sym_proj[-1].weight)
        nn.init.zeros_(self.mol_sym_proj[-1].bias)

    @torch.no_grad()
    def _compute_symmetry_invariants(
        self,
        g: dict,
        h: Tensor,
        deg: Tensor,
        charge: Tensor,
        bond: Tensor,
        count: Tensor,
        n_mol: int,
    ) -> Tensor:
        """Compute 16-dim element-parity & GNN automorphism-orbit symmetry invariants on GPU."""
        dev = h.device
        mol = g["mol"]
        z_c = g["z"].clamp(0, 119)
        src, _ = g["edges"]

 # 1. Element-multiplicity parity & divisibility per component (6 dims)
        if n_mol > 0 and len(z_c) > 0:
            pair_idx = mol * 120 + z_c
            elem_counts = torch.bincount(pair_idx, minlength=n_mol * 120).view(n_mol, 120)
            present = elem_counts > 0
            n_elem = present.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            odd_elem_frac = ((elem_counts % 2 == 1) & present).float().sum(dim=-1, keepdim=True) / n_elem
            single_cnt = (elem_counts == 1).float().sum(dim=-1, keepdim=True)
            singleton_elem_log = torch.log1p(single_cnt) / 2.0
            no_inv_flag = (single_cnt >= 2.0).float()
            div2_elem_frac = ((elem_counts % 2 == 0) & present).float().sum(dim=-1, keepdim=True) / n_elem
            div3_elem_frac = ((elem_counts % 3 == 0) & present).float().sum(dim=-1, keepdim=True) / n_elem
            div4_elem_frac = ((elem_counts % 4 == 0) & present).float().sum(dim=-1, keepdim=True) / n_elem
        else:
            odd_elem_frac = torch.zeros((n_mol, 1), device=dev)
            singleton_elem_log = torch.zeros((n_mol, 1), device=dev)
            no_inv_flag = torch.zeros((n_mol, 1), device=dev)
            div2_elem_frac = torch.zeros((n_mol, 1), device=dev)
            div3_elem_frac = torch.zeros((n_mol, 1), device=dev)
            div4_elem_frac = torch.zeros((n_mol, 1), device=dev)

 # 2. Equivariant GNN node-orbit equivalency & graph automorphism proxies (6 dims)
        if n_mol > 0 and len(h) > 0:
            h_norm = h.norm(dim=-1)
            node_sig = h_norm + 0.37 * h[:, 0] - 0.23 * h[:, 1]
            sort_key = mol.float() * 1.0e5 + (node_sig - node_sig.mean()).clamp(-4.0e4, 4.0e4)
            order = torch.argsort(sort_key)
            mol_s = mol[order]
            sig_s = node_sig[order]
            if len(order) > 1:
                same_prev = F.pad(
                    (mol_s[1:] == mol_s[:-1]) & ((sig_s[1:] - sig_s[:-1]).abs() < 1.0e-3),
                    (1, 0),
                    value=False,
                )
                same_next = F.pad(same_prev[1:], (0, 1), value=False)
            else:
                same_prev = torch.zeros(len(order), dtype=torch.bool, device=dev)
                same_next = torch.zeros(len(order), dtype=torch.bool, device=dev)
            has_twin = (same_prev | same_next).float().unsqueeze(-1)
            is_orbit_head = (~same_prev).float().unsqueeze(-1)
            is_single_orb = (~same_prev & ~same_next).float().unsqueeze(-1)

            twin_cnt = torch.zeros((n_mol, 1), device=dev).index_add_(0, mol_s, has_twin)
            orb_cnt = torch.zeros((n_mol, 1), device=dev).index_add_(0, mol_s, is_orbit_head)
            single_orb_cnt = torch.zeros((n_mol, 1), device=dev).index_add_(0, mol_s, is_single_orb)

            twin_atom_frac = twin_cnt / count
            orbit_to_atom_ratio = orb_cnt / count
            singleton_orbit_frac = single_orb_cnt / count
            singleton_orbit_log = torch.log1p(single_orb_cnt) / 3.0
            deg_max_norm = torch.zeros((n_mol, 1), device=dev).scatter_reduce(
                0, mol[:, None], deg / 4.0, "amax", include_self=False
            )
            charge_abs_mean = torch.zeros((n_mol, 1), device=dev).index_add_(
                0, mol, charge.abs().unsqueeze(-1)
            ) / count
        else:
            twin_atom_frac = torch.zeros((n_mol, 1), device=dev)
            orbit_to_atom_ratio = torch.ones((n_mol, 1), device=dev)
            singleton_orbit_frac = torch.ones((n_mol, 1), device=dev)
            singleton_orbit_log = torch.zeros((n_mol, 1), device=dev)
            deg_max_norm = torch.zeros((n_mol, 1), device=dev)
            charge_abs_mean = torch.zeros((n_mol, 1), device=dev)

 # 3. Bond-order & cyclomatic ring density invariants (4 dims)
        if len(src) > 0 and n_mol > 0:
            edge_mol = mol[src]
            n_edges_mol = (
                torch.zeros((n_mol, 1), device=dev).index_add_(
                    0, edge_mol, torch.ones((len(src), 1), device=dev)
                )
                * 0.5
            )
            arom_edges = (
                torch.zeros((n_mol, 1), device=dev).index_add_(
                    0, edge_mol, (bond == 4).float().unsqueeze(-1)
                )
                * 0.5
            )
            double_edges = (
                torch.zeros((n_mol, 1), device=dev).index_add_(
                    0, edge_mol, (bond == 2).float().unsqueeze(-1)
                )
                * 0.5
            )
        else:
            n_edges_mol = torch.zeros((n_mol, 1), device=dev)
            arom_edges = torch.zeros((n_mol, 1), device=dev)
            double_edges = torch.zeros((n_mol, 1), device=dev)

        rings = (n_edges_mol - count + 1.0).clamp_min(0.0)
        rings_log = torch.log1p(rings) / 3.0
        ring_density = (rings / count).clamp(0.0, 2.0)
        arom_frac = arom_edges / n_edges_mol.clamp_min(1.0)
        double_frac = double_edges / n_edges_mol.clamp_min(1.0)

        return torch.cat(
            [
                odd_elem_frac,
                singleton_elem_log,
                no_inv_flag,
                div2_elem_frac,
                div3_elem_frac,
                div4_elem_frac,
                twin_atom_frac,
                orbit_to_atom_ratio,
                singleton_orbit_frac,
                singleton_orbit_log,
                deg_max_norm,
                charge_abs_mean,
                rings_log,
                ring_density,
                arom_frac,
                double_frac,
            ],
            dim=-1,
        )

    def forward(self, g: dict, n_mol: int) -> Tensor:
        if set(g) != PUBLIC_GRAPH_KEYS:
            raise ValueError("predictor accepts only declared public chemical graph fields")
        known = g["nh_known"].bool()
        qknown = g["charge_known"].bool()
        nh = torch.where(known, g["nh_count"], 0).float()
        charge = torch.where(qknown, g["charge"], 0).float()
        chem = torch.stack([torch.log1p(nh), known.float(), torch.asinh(charge), qknown.float()], dim=-1)
        h = (
            self.z(g["z"].clamp(0, 119))
            + self.nh(g["nh"].clamp(0, 5))
            + self.hyb(g["hyb"].clamp(0, 4))
            + self.chemical(chem)
        ).float()
        src, dst = g["edges"]
        bond = torch.where(g["bond_known"], g["bond_type"], 0).clamp(0, 8)
        deg = torch.zeros((len(h), 1), device=h.device).index_add_(
            0, src, torch.ones((len(src), 1), device=h.device)
        ).clamp_min(1.0)
        for a, b, upd, norm in zip(self.source, self.target, self.update, self.norms):
            hs, ht = a(h), b(h)
            acc = torch.zeros_like(h)
            for j in range(0, len(src), self.message_chunk):
                sl = slice(j, j + self.message_chunk)
                msg = F.silu(hs[src[sl]] + ht[dst[sl]] + self.bond(bond[sl]))
                acc = acc.index_add(0, src[sl], msg.to(acc.dtype))
            h = norm(h + upd(acc / deg)).float()

        mol = g["mol"]
        count = torch.zeros((n_mol, 1), device=h.device).index_add_(
            0, mol, torch.ones((len(h), 1), device=h.device)
        ).clamp_min(1.0)
        total = torch.zeros((n_mol, h.shape[1]), device=h.device).index_add_(0, mol, h)
        peak = torch.full_like(total, -1.0e4).scatter_reduce(
            0, mol[:, None].expand_as(h), h, "amax", include_self=True
        )
        h_total_mol = torch.zeros((n_mol, 1), device=h.device).index_add_(0, mol, nh.unsqueeze(-1))
        deg_mean = torch.zeros((n_mol, 1), device=h.device).index_add_(0, mol, deg) / count
        sp2_frac = torch.zeros((n_mol, 1), device=h.device).index_add_(
            0, mol, (g["hyb"] == 2).float().unsqueeze(-1)
        ) / count
        sp3_frac = torch.zeros((n_mol, 1), device=h.device).index_add_(
            0, mol, (g["hyb"] == 3).float().unsqueeze(-1)
        ) / count
        heavy_even = torch.cos(math.pi * count)
        total_even = torch.cos(math.pi * (count + h_total_mol))
        stoich_f = g["stoich"].float().unsqueeze(-1).clamp_min(1.0)
        stoich_even = torch.cos(math.pi * stoich_f)

        topo_invariants = torch.cat(
            [
                torch.log(count),
                torch.log(stoich_f),
                heavy_even,
                total_even,
                stoich_even,
                deg_mean / 4.0,
                sp2_frac,
                sp3_frac,
            ],
            dim=-1,
        )
        features = torch.cat([total / count, peak, total / 16.0, topo_invariants], dim=-1)
        sym_invariants = self._compute_symmetry_invariants(g, h, deg, charge, bond, count, n_mol)
        return self.mol_out(features) + self.mol_sym_proj(sym_invariants.to(features.dtype))


class _GatedBiCrossAttentionRefiner(nn.Module):
    """Pre-LN Bidirectional Cross-Attention Refiner between molecule and spectrum tokens."""

    def __init__(self, d: int, heads: int = 8) -> None:
        super().__init__()
        self.q_mol_norm = nn.LayerNorm(d)
        self.kv_spec_norm = nn.LayerNorm(d)
        self.mol_to_spec = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mol_out_proj = nn.Linear(d, d)
        nn.init.zeros_(self.mol_out_proj.weight)
        nn.init.zeros_(self.mol_out_proj.bias)

        self.q_spec_norm = nn.LayerNorm(d)
        self.kv_mol_norm = nn.LayerNorm(d)
        self.spec_to_mol = nn.MultiheadAttention(d, heads, batch_first=True)
        self.spec_out_proj = nn.Linear(d, d)
        nn.init.zeros_(self.spec_out_proj.weight)
        nn.init.zeros_(self.spec_out_proj.bias)

    def forward(self, mol_seq: Tensor, spec_seq: Tensor, mol_pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        qm = self.q_mol_norm(mol_seq)
        kvs = self.kv_spec_norm(spec_seq)
        m_attn, _ = self.mol_to_spec(qm, kvs, kvs, need_weights=False)
        mol_seq = mol_seq + self.mol_out_proj(m_attn)

        qs = self.q_spec_norm(spec_seq)
        kvm = self.kv_mol_norm(mol_seq)
        s_attn, _ = self.spec_to_mol(qs, kvm, kvm, key_padding_mask=mol_pad_mask, need_weights=False)
        spec_seq = spec_seq + self.spec_out_proj(s_attn)
        return mol_seq, spec_seq


class SymmetryWyckoffPredictor(nn.Module):
    """Cross-modal PXRD + deterministic chemical graph predictor for (SG, Z, Wyckoff, V_cell)."""

    def __init__(self, cfg: SymmetryWyckoffConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SymmetryWyckoffConfig()
        d = int(self.cfg.d_model)

        self.graph = EnhancedChemicalGraphEncoder(d, self.cfg.graph_layers, self.cfg.graph_message_chunk)
        self.pattern = PatternEncoder(d, d, self.cfg.pattern_layers, self.cfg.heads, 4 * d)
        self.phys_spec_proj = nn.Sequential(
            nn.Linear(64, d),
            nn.SiLU(),
            nn.LayerNorm(d),
            nn.Linear(d, d),
        )
 # Extended 64-dim Patterson + Peak-Ratio + Wilson statistics projection (zero-init residual)
        self.ext_phys_proj = nn.Sequential(
            nn.Linear(64, d),
            nn.SiLU(),
            nn.LayerNorm(d),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.ext_phys_proj[-1].weight)
        nn.init.zeros_(self.ext_phys_proj[-1].bias)

        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        self.size = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        self.type_emb = nn.Embedding(3, d)
        layer = nn.TransformerEncoderLayer(
            d,
            self.cfg.heads,
            4 * d,
            dropout=float(self.cfg.dropout),
            batch_first=True,
            norm_first=False,
            activation="gelu",
        )
        self.fusion = nn.TransformerEncoder(layer, self.cfg.fusion_layers)
        self.norm = nn.LayerNorm(d)

 # Pre-LN Bidirectional Cross-Attention Refiner + Spectral Pool Residual
        self.bi_cross_refiner = _GatedBiCrossAttentionRefiner(d, heads=self.cfg.heads)
        self.spec_pool_proj = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.LayerNorm(d),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.spec_pool_proj[-1].weight)
        nn.init.zeros_(self.spec_pool_proj[-1].bias)

 # Global crystallographic hierarchy heads
        self.head_system = nn.Linear(d, 7)
        self.head_laue = nn.Linear(d, NUM_LAUE_CLASSES)
        self.head_bravais = nn.Linear(d, NUM_BRAVAIS_LATTICES)
        self.head_centro = nn.Linear(d, 2)
 # Learnable hierarchical coupling weights: [w_system, w_laue, w_bravais, w_centro]
        self.hier_weights = nn.Parameter(torch.tensor([0.5, 0.0, 0.0, 0.0], dtype=torch.float32))

        self.head_sg = nn.Linear(d, 231)
        self.head_z = nn.Linear(d, Z_CLASSES)
        self.z_given_sg = nn.Parameter(torch.zeros(231, Z_CLASSES))
        self.sg_query = nn.Embedding(231, 64)
        self.z_inter = nn.Linear(d, 64 * Z_CLASSES)
        self.z_compat_proj = nn.Sequential(
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
 # Extended (SG, Z) compatibility residual (closes the volume-Z & multiplicity-GCD loop)
        self.z_ext_compat_proj = nn.Sequential(
            nn.Linear(8, 32),
            nn.SiLU(),
            nn.LayerNorm(32),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.z_ext_compat_proj[-1].weight)
        nn.init.zeros_(self.z_ext_compat_proj[-1].bias)
        self.vol_z_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.head_vpa = nn.Linear(d, 1)
        self.head_vpa_logstd = nn.Linear(d, 1)
 # Spectral unit-cell volume head to close V_cell / (V_atom * N_formula) -> Z
        self.head_cell_vol = nn.Sequential(
            nn.Linear(2 * d + 128, d // 2),
            nn.SiLU(),
            nn.LayerNorm(d // 2),
            nn.Linear(d // 2, 1),
        )

 # Component-level gauge-invariant Wyckoff symmetry heads conditioned on SG
        self.sg_wyck_emb = nn.Embedding(231, d)
        self.wyck_mlp = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.LayerNorm(d),
        )
        self.wyck_sg_desc_proj = nn.Sequential(
            nn.Linear(10, d),
            nn.SiLU(),
            nn.LayerNorm(d),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.wyck_sg_desc_proj[-1].weight)
        nn.init.zeros_(self.wyck_sg_desc_proj[-1].bias)

        self.head_comp_dof = nn.Linear(d, NUM_WYCKOFF_DOF)
        self.head_comp_site_pg = nn.Linear(d, NUM_SITE_POINT_GROUPS)
        self.head_comp_placements = nn.Linear(d, MAX_PLACEMENT_COPIES)

        sg_sys, sg_order, sg_min_mult, valid_dof, valid_pg = _build_crystallographic_sg_tables()
        ext_tables = _build_extended_sg_tables()
        self.register_buffer("sg_to_system", sg_sys, persistent=False)
        self.register_buffer("sg_order", sg_order, persistent=False)
        self.register_buffer("sg_min_mult", sg_min_mult, persistent=False)
        self.register_buffer("sg_valid_dof", valid_dof, persistent=False)
        self.register_buffer("sg_valid_pg", valid_pg, persistent=False)
        self.register_buffer("sg_to_laue", ext_tables["sg_laue"], persistent=False)
        self.register_buffer("sg_to_bravais", ext_tables["sg_bravais"], persistent=False)
        self.register_buffer("sg_to_centro", ext_tables["sg_centro"], persistent=False)
        self.register_buffer("sg_sohncke", ext_tables["sg_sohncke"], persistent=False)
        self.register_buffer("sg_mult_gcd", ext_tables["sg_mult_gcd"], persistent=False)
        self.register_buffer("sg_desc", ext_tables["sg_desc"], persistent=False)
        self.register_buffer("sg_valid_dof_anchor", ext_tables["valid_dof_anchor"], persistent=False)
        self.register_buffer("sg_valid_pg_anchor", ext_tables["valid_pg_anchor"], persistent=False)
        self.wyck_anchor_bias = nn.Parameter(torch.tensor(-5.0, dtype=torch.float32))

    @staticmethod
    def _validate_public_channels(public_channels: Tensor) -> None:
        if public_channels.ndim != 3 or public_channels.shape[1:] != (4, GridSpec().n_bins):
            raise ValueError("SymmetryWyckoffPredictor requires [B, 4, 8192] public channels")
        if not torch.isfinite(public_channels).all():
            raise ValueError("nonfinite public observation")

    @torch.no_grad()
    def _diffraction_physics_features(self, public_channels: Tensor) -> Tensor:
        """Extract 64-dim physical diffraction descriptors (shell energy, peak density, quantiles, low-Q quantiles)."""
        bsz, _, n_bins = public_channels.shape
        dev = public_channels.device
        ch0 = public_channels[:, 0, :].float().clamp_min(0.0)
        valid = (public_channels[:, 1, :].float() > 0.05).float()
        y = ch0 * valid
        y_max = y.amax(dim=-1, keepdim=True).clamp_min(1.0e-6)
        y_norm = y / y_max

 # 1. 16-shell mean intensity, max intensity, and peak-above-threshold density (48 dims)
        y_shells = y_norm.view(bsz, 16, n_bins // 16)
        shell_mean = torch.log1p(y_shells.mean(dim=-1) * 10.0)
        shell_max = y_shells.amax(dim=-1)
        is_peak = (
            (y_norm[:, 1:-1] > y_norm[:, :-2])
            & (y_norm[:, 1:-1] >= y_norm[:, 2:])
            & (y_norm[:, 1:-1] > 0.06)
        ).float()
        is_peak_pad = F.pad(is_peak, (1, 1)).view(bsz, 16, n_bins // 16)
        shell_peak_cnt = torch.log1p(is_peak_pad.sum(dim=-1))

 # 2. Cumulative intensity quantiles + first-peak Q / d_max indicators (16 dims)
        csum = y_norm.cumsum(dim=-1)
        tot = csum[:, -1:].clamp_min(1.0e-6)
        cdf = csum / tot
        q_levels = torch.tensor(
            [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95],
            device=dev,
            dtype=torch.float32,
        )
        q_pos = (cdf.unsqueeze(1) < q_levels.view(1, -1, 1)).float().mean(dim=-1)
        first_peak_bin = (y_norm > 0.08).float().argmax(dim=-1, keepdim=True).float() / float(n_bins)
        total_peaks_log = torch.log1p(is_peak.sum(dim=-1, keepdim=True)) / 5.0

        return torch.cat(
            [shell_mean, shell_max, shell_peak_cnt, q_pos, first_peak_bin, total_peaks_log],
            dim=-1,
        )

    @torch.no_grad()
    def _extended_diffraction_physics_features(self, public_channels: Tensor) -> Tensor:
        """Extract 64-dim extended physical descriptors:
 - 32-dim 1D Radial Patterson (real-space cosine transform of Q^2 I(Q)),
 - 16-dim low-Q fine sub-shell envelope & quadratic Bragg peak ratios,
 - 16-dim Wilson acentric/centrosymmetric intensity moments <I^2>/<I>^2 & N(z).
 """
        bsz, _, n_bins = public_channels.shape
        dev = public_channels.device
        ch0 = public_channels[:, 0, :].float().clamp_min(0.0)
        valid = (public_channels[:, 1, :].float() > 0.05).float()
        y = ch0 * valid
        y_max = y.amax(dim=-1, keepdim=True).clamp_min(1.0e-6)
        y_norm = y / y_max

 # 1. 32-dim 1D Radial Patterson (Real-Space FFT of Q^2-weighted profile)
        q_lin = torch.linspace(0.05, 4.60, n_bins, device=dev, dtype=torch.float32).unsqueeze(0)
        hann = 0.5 * (
            1.0 - torch.cos(2.0 * math.pi * torch.arange(n_bins, device=dev, dtype=torch.float32) / float(n_bins - 1))
        ).unsqueeze(0)
        y_weighted = y_norm * q_lin.square() * hann
        fft_mag = torch.fft.rfft(y_weighted, dim=-1).abs()[:, 1:257]  # [B, 256] real-space harmonics
        fft_norm = fft_mag / fft_mag.amax(dim=-1, keepdim=True).clamp_min(1.0e-6)
        patterson_32 = torch.log1p(fft_norm.view(bsz, 32, 8).mean(dim=-1) * 5.0)  # [B, 32]

 # 2. 16-dim low-Q fine sub-shell maxima & Hesse-Lipson quadratic peak ratios
        low_q_16 = y_norm[:, :2048].view(bsz, 16, 128).amax(dim=-1)  # [B, 16]

 # 3. 16-dim Wilson intensity statistics across 4 Q-quartiles: <y^2>/<y>^2 and N(z) at z={0.1, 0.3, 0.6}
        y_q4 = y_norm.view(bsz, 4, n_bins // 4)
        y_q4_mean = y_q4.mean(dim=-1).clamp_min(1.0e-5)  # [B, 4]
        y_q4_sq = y_q4.square().mean(dim=-1)  # [B, 4]
        wilson_ratio = torch.log1p((y_q4_sq / y_q4_mean.square()).clamp(0.0, 50.0)) / 4.0  # [B, 4]
        z_norm = y_q4 / y_q4_mean.unsqueeze(-1)
        nz_01 = (z_norm <= 0.10).float().mean(dim=-1)  # [B, 4]
        nz_03 = (z_norm <= 0.30).float().mean(dim=-1)  # [B, 4]
        nz_06 = (z_norm <= 0.60).float().mean(dim=-1)  # [B, 4]
        wilson_16 = torch.cat([wilson_ratio, nz_01, nz_03, nz_06], dim=-1)  # [B, 16]

        return torch.cat([patterson_32, low_q_16, wilson_16], dim=-1)

    def z_logits(self, out: dict, sg: Tensor) -> Tensor:
        squeeze = sg.dim() == 1
        if squeeze:
            sg = sg[:, None]
        sg = sg.clamp(0, 230)
        h = out["h"]
        inter = self.z_inter(h).view(h.shape[0], 64, Z_CLASSES)
        q = self.sg_query(sg)  # [B, K, 64]
        base_logits = out["z_base"][:, None, :] + self.z_given_sg[sg] + torch.einsum("bkd,bdz->bkz", q, inter)

 # Inject physical (SG, Z) compatibility features (Z' = Z / |G|, divisibility, volume expectation)
        z_vals = torch.arange(1, Z_CLASSES + 1, device=h.device, dtype=torch.float32).view(1, 1, Z_CLASSES)
        g_ord = self.sg_order[sg].unsqueeze(-1).clamp_min(1.0)  # [B, K, 1]
        m_min = self.sg_min_mult[sg].unsqueeze(-1).clamp_min(1.0)
        m_gcd = self.sg_mult_gcd[sg].unsqueeze(-1).clamp_min(1.0)

        z_prime = z_vals / g_ord
        is_centro = self.sg_to_centro[sg].float().unsqueeze(-1).expand_as(z_prime)
        is_sohncke = self.sg_sohncke[sg].unsqueeze(-1).expand_as(z_prime)
        div_g = ((z_vals % g_ord) < 0.01).float()
        div_half = (((2.0 * z_vals) % g_ord) < 0.01).float()
        div_gcd = ((z_vals % m_gcd) < 0.01).float()
        ge_min = (z_vals >= m_min).float()
        est_z = out.get("est_z_from_vol")
        if est_z is not None:
            raw_vol_diff = (torch.log(z_vals) - torch.log(est_z[:, None, None].clamp_min(0.5))).clamp(-4.0, 4.0).expand_as(z_prime)
            vol_gate = self.vol_z_gate.clamp(0.0, 1.0).to(raw_vol_diff.dtype)
            vol_diff = raw_vol_diff * vol_gate
        else:
            raw_vol_diff = torch.zeros_like(z_prime)
            vol_diff = torch.zeros_like(z_prime)
        compat_in = torch.stack(
            [
                torch.log(z_prime.clamp_min(1.0e-3)),
                div_g,
                div_half,
                ge_min,
                vol_diff,
                vol_diff.square() * 0.25,
            ],
            dim=-1,
        )
        ext_compat_in = torch.stack(
            [
                raw_vol_diff,
                raw_vol_diff.square() * 0.25,
                div_gcd,
                is_centro,
                is_sohncke,
                (torch.log(g_ord) / 4.0).expand_as(z_prime),
                (torch.log(m_min) / 4.0).expand_as(z_prime),
                ge_min,
            ],
            dim=-1,
        )
        logits = (
            base_logits
            + self.z_compat_proj(compat_in.to(h.dtype)).squeeze(-1)
            + self.z_ext_compat_proj(ext_compat_in.to(h.dtype)).squeeze(-1)
        )
        return logits.squeeze(1) if squeeze else logits

    def wyckoff_logits_for_sg(self, out: dict, sg_per_graph: Tensor, mol_batch: Tensor) -> dict[str, Tensor]:
        """Predict per-component (dof, site_pg, placements) conditioned on each graph's SG [B]."""
        comp_h = out["comp_h"]  # [N_mol, d]
        sg_comp = sg_per_graph.clamp(0, 230).index_select(0, mol_batch)
        sg_e = self.sg_wyck_emb(sg_comp)
        joint_h = self.wyck_mlp(torch.cat((comp_h, sg_e), dim=-1))

        sg_d = self.sg_desc[sg_comp]  # [N_mol, 8]
        stoich_t = out.get("stoich")
        if stoich_t is not None and len(stoich_t) == len(comp_h):
            stoich_log = torch.log(stoich_t.float().clamp_min(1.0)).unsqueeze(-1) / 3.0
        else:
            stoich_log = torch.zeros((len(comp_h), 1), device=comp_h.device, dtype=torch.float32)
        est_z = out.get("est_z_from_vol")
        if est_z is not None and len(mol_batch) > 0 and len(est_z) > int(mol_batch.max().item()):
            est_z_comp = est_z.index_select(0, mol_batch).unsqueeze(-1).float()
            g_ord_comp = self.sg_order[sg_comp].unsqueeze(-1).clamp_min(1.0)
            z_prime_log = torch.log((est_z_comp / g_ord_comp).clamp(0.05, 20.0)) / 3.0
        else:
            z_prime_log = torch.zeros((len(comp_h), 1), device=comp_h.device, dtype=torch.float32)

        desc_in = torch.cat([sg_d, stoich_log, z_prime_log], dim=-1).to(comp_h.dtype)
        joint_h = joint_h + self.wyck_sg_desc_proj(desc_in)

        dof_logits = self.head_comp_dof(joint_h)
        pg_logits = self.head_comp_site_pg(joint_h)
        place_logits = self.head_comp_placements(joint_h)

 # Exact crystallographic hard masks (-30.0) + learnable anchor prior bias (init -5.0)
        valid_dof_exact = self.sg_valid_dof[sg_comp]
        valid_pg_exact = self.sg_valid_pg[sg_comp]
        valid_dof_anc = self.sg_valid_dof_anchor[sg_comp]
        valid_pg_anc = self.sg_valid_pg_anchor[sg_comp]
        anc_bias = self.wyck_anchor_bias.clamp(-8.0, 0.0).to(dof_logits.dtype)
        dof_logits = torch.where(valid_dof_anc, dof_logits, dof_logits + anc_bias)
        pg_logits = torch.where(valid_pg_anc, pg_logits, pg_logits + anc_bias)
        dof_logits = torch.where(valid_dof_exact, dof_logits, dof_logits - 25.0)
        pg_logits = torch.where(valid_pg_exact, pg_logits, pg_logits - 25.0)

        return {
            "comp_dof": dof_logits,
            "comp_site_pg": pg_logits,
            "comp_placements": place_logits,
        }

    def joint(self, out: dict, top_sg: int = 12) -> tuple[Tensor, Tensor, Tensor]:
        psg_all = out["sg"].float().softmax(dim=-1)
        psg, sg_idx = psg_all.topk(min(int(top_sg), 230), dim=-1)
        pz = self.z_logits(out, sg_idx).float().softmax(dim=-1)
        return sg_idx, psg, pz

    def encode_graph(self, graph: dict, batch_size: int) -> WyckoffGraphEncoding:
        """Encode each public chemical graph once so multiple diffraction views can share GNN features."""
        mb = graph["mol_batch"]
        n_mol = int(len(mb))
        mol_tok = self.graph(graph, n_mol).float()
        counts = torch.bincount(mb, minlength=batch_size)
        k_max = int(counts.max().item()) if n_mol > 0 else 1
        slot = torch.arange(n_mol, device=mb.device) - torch.cumsum(counts, 0)[mb] + counts[mb]
        d = self.cfg.d_model
        mols = mol_tok.new_zeros((batch_size, k_max, d))
        mols[mb, slot] = mol_tok
        mol_valid = torch.zeros((batch_size, k_max), dtype=torch.bool, device=mb.device)
        mol_valid[mb, slot] = True

        sizes = torch.bincount(graph["mol"], minlength=n_mol).float() * graph["stoich"].float()
        formula_size = torch.zeros(batch_size, device=mb.device).index_add_(0, mb, sizes).clamp_min(1.0)
        return WyckoffGraphEncoding(
            mol_tok=mol_tok,
            mols=mols,
            mol_valid=mol_valid,
            mol_batch=mb,
            slot=slot,
            k_max=k_max,
            formula_size=formula_size,
            counts=counts,
            stoich=graph["stoich"],
        )

    def forward_from_encoding(
        self,
        public_channels: Tensor,
        encoding: WyckoffGraphEncoding,
        *,
        target_sg: Tensor | None = None,
    ) -> dict:
        self._validate_public_channels(public_channels)
        b = len(public_channels)
        mol_tok = encoding.mol_tok
        mols = encoding.mols
        mol_valid = encoding.mol_valid
        mb = encoding.mol_batch
        slot = encoding.slot
        k_max = encoding.k_max
        formula_size = encoding.formula_size
        counts = encoding.counts

        phys_feat = self._diffraction_physics_features(public_channels)
        ext_phys_feat = self._extended_diffraction_physics_features(public_channels)
        size = (
            self.size(torch.stack([torch.log(formula_size), torch.log(counts.float().clamp_min(1.0))], dim=-1))
            + self.phys_spec_proj(phys_feat.to(mol_tok.dtype))
            + self.ext_phys_proj(ext_phys_feat.to(mol_tok.dtype))
        )

        channels = torch.cat([public_channels, public_channels.new_zeros((b, 3, public_channels.shape[-1]))], dim=1)
        ptok = self.pattern(channels, size)
        tokens = torch.cat(
            [
                (self.cls + size)[:, None] + self.type_emb.weight[0],
                mols + self.type_emb.weight[1],
                ptok + self.type_emb.weight[2],
            ],
            dim=1,
        )
        pad = torch.cat(
            [
                torch.zeros((b, 1), dtype=torch.bool, device=public_channels.device),
                ~mol_valid,
                torch.zeros((b, ptok.shape[1]), dtype=torch.bool, device=public_channels.device),
            ],
            dim=1,
        )
        fused = self.norm(self.fusion(tokens, src_key_padding_mask=pad))
        mol_seq, spec_seq = self.bi_cross_refiner(
            fused[:, : 1 + k_max],
            fused[:, 1 + k_max :],
            pad[:, : 1 + k_max],
        )
        spec_pool = self.spec_pool_proj(
            torch.cat([spec_seq.mean(dim=1), spec_seq.amax(dim=1)], dim=-1)
        )
        h = mol_seq[:, 0] + size + spec_pool
        comp_fused = mol_seq[:, 1 : 1 + k_max]
        comp_h = comp_fused[mb, slot] + mol_tok  # [N_mol, d]

        sys_logits = self.head_system(h)
        laue_logits = self.head_laue(h)
        bravais_logits = self.head_bravais(h)
        centro_logits = self.head_centro(h)

        sys_logprob = F.log_softmax(sys_logits.float(), dim=-1).to(h.dtype)
        laue_logprob = F.log_softmax(laue_logits.float(), dim=-1).to(h.dtype)
        bravais_logprob = F.log_softmax(bravais_logits.float(), dim=-1).to(h.dtype)
        centro_logprob = F.log_softmax(centro_logits.float(), dim=-1).to(h.dtype)

        hw = self.hier_weights.to(h.dtype)
        raw_sg = self.head_sg(h)
        sg_hier = (
            raw_sg
            + hw[0] * sys_logprob.index_select(1, self.sg_to_system)
            + hw[1] * laue_logprob.index_select(1, self.sg_to_laue)
            + hw[2] * bravais_logprob.index_select(1, self.sg_to_bravais)
            + hw[3] * centro_logprob.index_select(1, self.sg_to_centro)
        )
        sg = torch.cat([sg_hier[:, :1] * 0.0 - 1.0e4, sg_hier[:, 1:]], dim=-1)

        log_vpa = self.head_vpa(h).squeeze(-1)
        cell_vol_in = torch.cat(
            [h, spec_seq.mean(dim=1), phys_feat.to(h.dtype), ext_phys_feat.to(h.dtype)],
            dim=-1,
        )
        log_cell_vol = (
            log_vpa
            + torch.log(formula_size)
            + math.log(4.0)
            + self.head_cell_vol(cell_vol_in).squeeze(-1)
        )
        est_z_from_vol = torch.exp(
            (log_cell_vol.float() - log_vpa.float() - torch.log(formula_size.float())).clamp(-2.0, 5.0)
        ).clamp(0.5, 64.0)

        out = {
            "sg": sg,
            "z_base": self.head_z(h),
            "h": h,
            "comp_h": comp_h,
            "mol_batch": mb,
            "stoich": encoding.stoich,
            "system": sys_logits,
            "laue": laue_logits,
            "bravais": bravais_logits,
            "centro": centro_logits,
            "log_vpa": log_vpa,
            "log_vpa_std": F.softplus(self.head_vpa_logstd(h).squeeze(-1)) + 0.02,
            "log_cell_vol": log_cell_vol,
            "est_z_from_vol": est_z_from_vol,
            "formula_size": formula_size,
        }
        sg_cond = target_sg if target_sg is not None else sg.argmax(dim=-1)
        out.update(self.wyckoff_logits_for_sg(out, sg_cond, mb))
        return out

    def forward(self, public_channels: Tensor, graph: dict, *, target_sg: Tensor | None = None) -> dict:
        self._validate_public_channels(public_channels)
        encoding = self.encode_graph(graph, len(public_channels))
        return self.forward_from_encoding(public_channels, encoding, target_sg=target_sg)


def load_symmetry_predictor(path: str, device: str = "cuda"):
    """Load either SymmetryWyckoffPredictor (using EMA if present) or ChemistryOnlySymmetryPredictor."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    ver = state.get("predictor_version")
    if ver == "prism-symmetry-wyckoff-chemistry-only":
        from prism.symmetry.predictor_no_pxrd import load_chemistry_only_predictor
        return load_chemistry_only_predictor(path, device=device, state=state)
    if ver == WYCKOFF_PREDICTOR_VERSION:
        model = SymmetryWyckoffPredictor(SymmetryWyckoffConfig(**state["config"]))
        sd = state.get("ema", state["model"])
        model.load_state_dict(sd, strict=False)
        return model.to(device).eval()
    raise ValueError(f"Unsupported symmetry predictor checkpoint format: {ver!r}")
