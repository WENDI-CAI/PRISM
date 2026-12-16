"""Deterministic, zero-unknown chemical, electronic (VSEPR/hybridization/lone-pair),
and ring/resonance conformational encoding for crystals.

Every encoded field is a verified physical, electronic, or crystallographic invariant:
- Element identity: atomic number Z (1..118), IUPAC period (1..7), group (1..20), block (1..4).
- Exact attached hydrogen count: integer in 0..24 (no unknown bucket or <=4 clipping).
- Exact formal charge: integer in [-16, +16] (no unknown mask or charge_valid channel).
- Six deterministic bond types: single, double, triple, coordination, quadruple, ionic
 (no unknown tokens).
- Deterministic coordination vector: 6-channel incident bond counts + 6-channel periodic
 cycle-closing port counts + exact total coordination number (heavy degree + attached H).
- Deterministic Lewis/VSEPR electronic structure (zero unknowns for Z=1..118):
 * Outer-shell valence electrons V_e(Z),
 * Localized lone pairs n_LP (0..4) and p-pi delocalized lone pairs n_LP_deloc (0..1),
 * Pi-bond order (0..4) and VSEPR steric number S = CN_sigma + n_LP_localized (1..16),
 * Deterministic hybridization / coordination geometry class atom_hyb_det in 1..8
 (1=monovalent/terminal, 2=sp linear, 3=sp2 planar/conjugated, 4=sp3 tetrahedral,
 5=sp3 pyramidal-1LP, 6=sp3 bent-2LP, 7=sp3d/4-coord-metal/5-coord, 8=sp3d2/octahedral+),
 * Ideal VSEPR bond-angle cosine cos(theta_0) and planar sp2 indicator.
- Deterministic periodic ring & resonance topology:
 * 3-, 4-, 5-, and 6-membered zero-shift covalent ring participation per atom and per bond,
 * Aromatic 5/6-membered ring identity and symmetric functional-group resonance bond types,
 restoring full 6-fold equivalence to Kekulized benzene/heteroaromatic rings,
 * Pre-extracted 6-ring 1-4 para-diagonal pairs and 4-atom improper/planar quadruples
 for direct conformational supervision.
- Unified 0D/1D/2D/3D component dimensionality and exact Wyckoff site symmetry.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import Tensor

from prism.manifold.data import PeriodicBatch

DETERMINISTIC_CHEMISTRY_CONTRACT = "deterministic_chemistry"
MAX_DETERMINISTIC_H = 24
MAX_COORDINATION_NUMBER = 24
FORMAL_CHARGE_OFFSET = 16
NUM_DETERMINISTIC_BOND_TYPES = 6  # single=0, double=1, triple=2, coordination=3, quadruple=4, ionic=5
NUM_DETERMINISTIC_HYB_CLASSES = 9  # 0=padding, 1..8=deterministic electronic geometry classes
NUM_LONE_PAIR_BINS = 5             # 0..4 localized lone pairs
NUM_RING_CLASSES = 6               # 0=acyclic, 1=3-ring, 2=4-ring, 3=5-ring, 4=6-ring, 5=aromatic-5/6-ring
NUM_RESONANCE_BOND_TYPES = 4       # 0=localized, 1=conjugated-acyclic, 2=functional-resonance, 3=aromatic-ring


def _build_periodic_table() -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Deterministic (period 0..7, group 0..20, block 0..4, valence_e 0..12) for Z = 0..119."""
    period = [0] * 120
    group = [0] * 120
    block = [0] * 120
    valence = [0] * 120

    ranges = [
        (1, 1, 2),
        (2, 3, 10),
        (3, 11, 18),
        (4, 19, 36),
        (5, 37, 54),
        (6, 55, 86),
        (7, 87, 118),
    ]
    for p, start, end in ranges:
        for z in range(start, end + 1):
            period[z] = p

 # Period 1
    group[1], block[1], valence[1] = 1, 1, 1
    group[2], block[2], valence[2] = 18, 1, 2
 # Periods 2 & 3
    for base in (3, 11):
        group[base], block[base], valence[base] = 1, 1, 1
        group[base + 1], block[base + 1], valence[base + 1] = 2, 1, 2
        for offset, g in enumerate(range(13, 19)):
            z = base + 2 + offset
            group[z], block[z], valence[z] = g, 2, g - 10
 # Periods 4 & 5
    for base in (19, 37):
        group[base], block[base], valence[base] = 1, 1, 1
        group[base + 1], block[base + 1], valence[base + 1] = 2, 1, 2
        for offset, g in enumerate(range(3, 13)):
            z = base + 2 + offset
            group[z], block[z], valence[z] = g, 3, g
        for offset, g in enumerate(range(13, 19)):
            z = base + 12 + offset
            group[z], block[z], valence[z] = g, 2, g - 10
 # Periods 6 & 7
    for base, f_group in ((55, 19), (87, 20)):
        group[base], block[base], valence[base] = 1, 1, 1
        group[base + 1], block[base + 1], valence[base + 1] = 2, 1, 2
        for z in range(base + 2, base + 17):
            group[z], block[z], valence[z] = f_group, 4, 3
        for offset, g in enumerate(range(4, 13)):
            z = base + 17 + offset
            group[z], block[z], valence[z] = g, 3, g
        for offset, g in enumerate(range(13, 19)):
            z = base + 26 + offset
            group[z], block[z], valence[z] = g, 2, g - 10

    return tuple(period), tuple(group), tuple(block), tuple(valence)


PERIOD_TABLE, GROUP_TABLE, BLOCK_TABLE, VALENCE_TABLE = _build_periodic_table()

# Ideal VSEPR bond-angle cosines for classes 0..8
VSEPR_COS_ANGLE_TABLE = (
    0.0,        # 0: padding
    0.0,        # 1: terminal / monovalent (CN <= 1)
    -1.0,       # 2: sp linear (180.0 deg)
    -0.5,       # 3: sp2 trigonal planar / conjugated (120.0 deg)
    -0.333333,  # 4: sp3 tetrahedral (109.47 deg)
    -0.292372,  # 5: sp3 trigonal pyramidal, 1 lone pair (107.0 deg)
    -0.250380,  # 6: sp3 bent, 2 lone pairs (104.5 deg)
    -0.25,      # 7: sp3d / 4-coord planar or 5-coord TBP/sq-pyr
    0.0,        # 8: sp3d2 / octahedral & high-coordination (90.0 deg)
)

# Crystallographic point-group order and free-subspace dimension for IDs 0..31
POINT_GROUP_ORDER = (
    1, 2, 2, 2, 4, 4, 4, 8, 4, 4, 8, 8, 8, 8, 16, 3,
    6, 6, 6, 12, 6, 6, 12, 12, 12, 12, 24, 12, 24, 24, 24, 48,
)
POINT_GROUP_DOF = (
    3, 0, 1, 2, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1,
    0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
)

COV_RADIUS_TABLE = (0.0, 0.31, 0.28, 1.28, 0.96, 0.84, 0.73, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.7, 1.6, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.2, 1.19, 1.2, 1.2, 1.16, 2.2, 1.95, 1.9, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.4, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.9, 1.87, 1.75, 1.87, 1.7, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.4, 1.5, 1.5, 2.6, 2.21, 2.15, 2.06, 2.0, 1.96, 1.9, 1.87, 1.8, 1.69, 1.68, 1.68, 1.65, 1.67, 1.73, 1.76, 1.61, 1.57, 1.49, 1.43, 1.41, 1.34, 1.29, 1.28, 1.21, 1.22, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 0.0)

PAULING_CHI_TABLE = (0.0, 2.2, 0.0, 0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, 0.0, 0.93, 1.31, 1.61, 1.9, 2.19, 2.58, 3.16, 0.0, 0.82, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.81, 2.01, 2.18, 2.55, 2.96, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.78, 1.96, 2.05, 2.1, 2.66, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

_CHEM_DEVICE_LUTS: dict[torch.device, dict[str, Tensor]] = {}


def _get_chem_luts(device: torch.device) -> dict[str, Tensor]:
    luts = _CHEM_DEVICE_LUTS.get(device)
    if luts is not None:
        return luts
    luts = {
        "period": torch.tensor(PERIOD_TABLE, device=device, dtype=torch.long),
        "group": torch.tensor(GROUP_TABLE, device=device, dtype=torch.long),
        "block": torch.tensor(BLOCK_TABLE, device=device, dtype=torch.long),
        "valence": torch.tensor(VALENCE_TABLE, device=device, dtype=torch.long),
        "vsepr_cos": torch.tensor(VSEPR_COS_ANGLE_TABLE, device=device, dtype=torch.float32),
        "pg_order": torch.tensor(POINT_GROUP_ORDER, device=device, dtype=torch.long),
        "pg_freedom": torch.tensor(POINT_GROUP_DOF, device=device, dtype=torch.long),
        "bond_lut": torch.tensor([-1, 0, 1, 2, -1, 3, -1, 4, 5], device=device, dtype=torch.long),
        "r_cov": torch.tensor(COV_RADIUS_TABLE, device=device, dtype=torch.float32),
        "chi": torch.tensor(PAULING_CHI_TABLE, device=device, dtype=torch.float32),
        "not_eye_k6": ~torch.eye(6, device=device, dtype=torch.bool).unsqueeze(0),
        "pair_k1": torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4], device=device, dtype=torch.long),
        "pair_k2": torch.tensor([1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5], device=device, dtype=torch.long),
        "grid_i": torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2], device=device, dtype=torch.long),
        "grid_j": torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2], device=device, dtype=torch.long),
        "deltas_m2": torch.arange(1, 12, device=device, dtype=torch.long).unsqueeze(0),
    }
    _CHEM_DEVICE_LUTS[device] = luts
    return luts




@dataclass(frozen=True)
class DeterministicChemistryBatch:
    atom_z: Tensor                # [B, N] in 0..118 (0 on padding only)
    atom_period: Tensor           # [B, N] in 0..7
    atom_group: Tensor            # [B, N] in 0..20
    atom_block: Tensor            # [B, N] in 0..4
    atom_attached_h: Tensor       # [B, N] in 0..24
    atom_charge_idx: Tensor       # [B, N] in 0..32 (charge + 16)
    atom_bond_counts: Tensor      # [B, N, 6] float32 log1p counts per deterministic bond type
    atom_port_counts: Tensor      # [B, N, 6] float32 log1p periodic port counts per bond type
    atom_total_cn: Tensor         # [B, N] in 0..24 (heavy bond incidences + attached H)
    atom_comp_dim: Tensor         # [B, N] in 0..3 (0D molecule/ion, 1D chain, 2D layer, 3D net)
    atom_comp_charge_idx: Tensor  # [B, N] in 0..32 (component formal charge + 16)
    atom_comp_log_size: Tensor    # [B, N, 1] float32 log1p(component atom count)
    orbit_site_pg: Tensor         # [O] in 0..31
    orbit_dof: Tensor             # [O] in 0..3
    edge_graph: Tensor            # [E_dir]
    edge_src: Tensor              # [E_dir]
    edge_dst: Tensor              # [E_dir]
    edge_shift: Tensor            # [E_dir, 3]
    edge_type: Tensor             # [E_dir] in 0..5
 # Electronic & conformational invariants (VSEPR, hybridization, lone pairs, rings, resonance)
    atom_hyb_det: Tensor          # [B, N] in 0..8 (1..8 on valid atoms, 0 on padding)
    atom_lone_pairs: Tensor       # [B, N] in 0..4 (localized lone pairs)
    atom_smallest_ring: Tensor    # [B, N] in 0..5 (0=acyclic, 1=r3, 2=, 3=, 4=, 5=aromatic)
    atom_is_aromatic: Tensor      # [B, N] bool
    atom_vsepr_features: Tensor   # [B, N, 6] float32 (cos_angle, log_lp_tot, log_lp_loc, deloc_lp, log_pi, is_planar_sp2)
    atom_ring_counts: Tensor      # [B, N, 4] float32 log1p ring participation in (r3, , , )
    edge_resonance_type: Tensor   # [E_dir] in 0..3 (0=localized, 1=conj, 2=func_res, 3=aromatic_ring)
    edge_ring_flags: Tensor       # [E_dir, 4] float32 indicator for (r3, , , )
 # Pre-extracted conformational supervision tuples
    ring6_para_batch: Tensor      # [P_para] graph index
    ring6_para_src: Tensor        # [P_para] atom u
    ring6_para_dst: Tensor        # [P_para] para atom d
    ring6_para_shift: Tensor      # [P_para, 3] float32 net lattice shift u -> d
    planar_batch: Tensor          # [Q_plan] graph index
    planar_u: Tensor              # [Q_plan] central/origin atom u
    planar_a: Tensor              # [Q_plan] neighbor/ring atom a
    planar_b: Tensor              # [Q_plan] neighbor/ring atom b
    planar_c: Tensor              # [Q_plan] neighbor/ring atom c
    planar_sa: Tensor             # [Q_plan, 3] float32 shift u -> a
    planar_sb: Tensor             # [Q_plan, 3] float32 shift u -> b
    planar_sc: Tensor             # [Q_plan, 3] float32 shift u -> c
    atom_bfs_pot: Tensor | None = None          # [B, N, 3] float32 topological spanning-tree potential
    edge_cycle_shift: Tensor | None = None      # [E_dir, 3] float32 cycle-closing shift residual
    edge_ideal_dist: Tensor | None = None       # [E_dir] float32 deterministic equilibrium bond length (A)
    ring6_para_ideal_dist: Tensor | None = None # [P_para] float32 deterministic 6-ring para + exocyclic 1-4/1-5 distance (A)
    ang13_batch: Tensor | None = None           # [A_13] graph index
    ang13_u: Tensor | None = None               # [A_13] center atom u
    ang13_a: Tensor | None = None               # [A_13] neighbor atom a
    ang13_c: Tensor | None = None               # [A_13] neighbor atom c
    ang13_sa: Tensor | None = None              # [A_13, 3] float32 shift u -> a
    ang13_sc: Tensor | None = None              # [A_13, 3] float32 shift u -> c
    ang13_sac: Tensor | None = None             # [A_13, 3] float32 shift a -> c (sc - sa)
    ang13_ideal_dist: Tensor | None = None      # [A_13] float32 VSEPR ideal 1-3 distance (A)
    tor14_batch: Tensor | None = None           # [T_14] graph index
    tor14_a: Tensor | None = None               # [T_14] terminal atom a (bonded to u)
    tor14_u: Tensor | None = None               # [T_14] central atom u
    tor14_v: Tensor | None = None               # [T_14] central atom v
    tor14_d: Tensor | None = None               # [T_14] terminal atom d (bonded to v)
    tor14_sua: Tensor | None = None             # [T_14, 3] float32 shift u -> a
    tor14_suv: Tensor | None = None             # [T_14, 3] float32 shift u -> v
    tor14_svd: Tensor | None = None             # [T_14, 3] float32 shift v -> d
    tor14_sad: Tensor | None = None             # [T_14, 3] float32 net shift a -> d (-sua + suv + svd)
    tor14_is_planar: Tensor | None = None       # [T_14] bool: planar conjugated dihedral (0/180 deg)
    tor14_is_acyclic_conj: Tensor | None = None # [T_14] bool: acyclic conjugated linker (trans 180 deg preferred)
    ang13_u_flat: Tensor | None = None
    ang13_a_flat: Tensor | None = None
    ang13_c_flat: Tensor | None = None
    ang13_inv_cnt: Tensor | None = None
    tor14_u_flat: Tensor | None = None
    tor14_v_flat: Tensor | None = None
    tor14_a_flat: Tensor | None = None
    tor14_d_flat: Tensor | None = None
    tor14_inv_cnt: Tensor | None = None
    all_formal_charge_known: bool = True


def _exact_attached_h(batch: PeriodicBatch, valid: Tensor) -> Tensor:
    """Resolve exact nonnegative attached H count per atom, rejecting unknown H."""
    if getattr(batch, "atom_attached_h", None) is not None:
        nh = batch.atom_attached_h.long()
        has_fallback = (
            getattr(batch, "atom_nh_count", None) is not None
            and getattr(batch, "atom_nh_count_known", None) is not None
        )
        if has_fallback:
            fallback_nh = torch.where(
                batch.atom_nh_count_known, batch.atom_nh_count.long(), torch.full_like(nh, -1)
            )
            nh = torch.where(nh >= 0, nh, fallback_nh)
        if bool((valid & (nh < 0)).any()):
            raise ValueError("deterministic_chemistry rejects unknown attached-H counts")
    elif (getattr(batch, "atom_nh_count", None) is not None
          and getattr(batch, "atom_nh_count_known", None) is not None):
        if bool((valid & (~batch.atom_nh_count_known)).any()):
            raise ValueError("deterministic_chemistry requires known attached-H counts on all valid atoms")
        nh = batch.atom_nh_count.long()
    else:
        if bool((valid & (batch.atom_nh >= 5)).any()):
            raise ValueError("deterministic_chemistry rejects NH_UNKNOWN=5")
        nh = batch.atom_nh.long()

    if bool((valid & ((nh < 0) | (nh > MAX_DETERMINISTIC_H))).any()):
        raise ValueError(f"attached-H count outside supported deterministic range 0..{MAX_DETERMINISTIC_H}")
    return torch.where(valid, nh, torch.zeros_like(nh))


def _exact_site_pg(batch: PeriodicBatch) -> Tensor:
    luts = _get_chem_luts(batch.orbit_dof.device)
    pg_exact = getattr(batch, "orbit_site_pg_exact", None)
    if pg_exact is not None and batch.orbit_site_pg is not None:
        pg = torch.where(pg_exact >= 0, pg_exact.long(), batch.orbit_site_pg.long())
    elif pg_exact is not None:
        pg = pg_exact.long()
    else:
        pg = batch.orbit_site_pg.long()
    order = luts["pg_order"]
    freedom = luts["pg_freedom"]
    pg_safe = pg.clamp(0, 31)
    bad = (
        (pg < 0)
        | (pg >= 32)
        | (batch.orbit_dof != freedom[pg_safe])
        | (batch.orbit_mult * order[pg_safe] != batch.n_ops[batch.orbit_batch])
    )
    if bool(bad.any()):
        if bool(((pg < 0) | (pg >= 32)).any()):
            raise ValueError("deterministic_chemistry requires explicit site point-group IDs in 0..31")
        if bool((batch.orbit_dof != freedom[pg_safe]).any()):
            raise ValueError("site point-group ID disagrees with orbit_dof")
        raise ValueError("site point-group ID disagrees with orbit multiplicity and space-group order")
    return pg


def map_deterministic_bond_types(edge_bond_type: Tensor, edge_bond_type_known: Tensor | None) -> Tensor:
    """Map {1,2,3,5,7,8} -> 0..5, rejecting unknown(0), aromatic(4), delocalized(6)."""
    if edge_bond_type.numel() == 0:
        return edge_bond_type.long()
    luts = _get_chem_luts(edge_bond_type.device)
    kinds = edge_bond_type.long()
    lut = luts["bond_lut"]
    kinds_safe = kinds.clamp(0, lut.numel() - 1)
    mapped = lut[kinds_safe]
    bad = (kinds < 1) | (kinds >= lut.numel()) | (mapped < 0)
    if edge_bond_type_known is not None:
        bad = bad | (~edge_bond_type_known)
    if bool(bad.any()):
        if edge_bond_type_known is not None and not bool(edge_bond_type_known.all()):
            raise ValueError("deterministic_chemistry forbids unknown bond types")
        if bool(((kinds < 1) | (kinds >= lut.numel())).any()):
            raise ValueError("bond type out of valid enum range")
        raise ValueError("deterministic_chemistry requires integral/coordination/ionic bonds (no unknown/aromatic)")
    return mapped


def _extract_rings_and_conformational_topology(
    bsz: int,
    n_max: int,
    device: torch.device,
    z_flat: Tensor,
    is_conjugated_flat: Tensor,
    has_pi_flat: Tensor,
    is_planar_sp2_flat: Tensor,
    eb: Tensor,
    u: Tensor,
    v: Tensor,
    s_int: Tensor,
    edge_type: Tensor,
):
    """Vectorized 3-, 4-, 5-, and 6-membered zero-shift periodic ring & planarity extractor."""
    luts = _get_chem_luts(device)
    flat_n = bsz * n_max
    num_e = u.numel()
    atom_ring_counts = torch.zeros((flat_n, 4), device=device, dtype=torch.float32)
    edge_ring_flags = torch.zeros((num_e, 4), device=device, dtype=torch.float32)
    atom_is_aromatic = torch.zeros(flat_n, device=device, dtype=torch.bool)
    edge_resonance_type = torch.zeros(num_e, device=device, dtype=torch.long)

    empty_long = torch.zeros(0, device=device, dtype=torch.long)
    empty_shift = torch.zeros((0, 3), device=device, dtype=torch.float32)
    K = 6

    if num_e == 0 or flat_n == 0:
        nbr_atom = torch.full((flat_n + 1, K), -1, device=device, dtype=torch.long)
        nbr_shift = torch.zeros((flat_n + 1, K, 3), device=device, dtype=torch.long)
        nbr_edge = torch.full((flat_n + 1, K), -1, device=device, dtype=torch.long)
        nbr_valid = torch.zeros((flat_n + 1, K), device=device, dtype=torch.bool)
        return (
            atom_ring_counts.view(bsz, n_max, 4),
            edge_ring_flags,
            atom_is_aromatic.view(bsz, n_max),
            edge_resonance_type,
            empty_long, empty_long, empty_long, empty_shift,
            empty_long, empty_long, empty_long, empty_long, empty_long,
            empty_shift, empty_shift, empty_shift,
            nbr_atom, nbr_shift, nbr_edge, nbr_valid,
        )

 # Covalent bonds (single=0, double=1, triple=2, quadruple=4) define molecular/framework rings
    cov_mask = (edge_type == 0) | (edge_type == 1) | (edge_type == 2) | (edge_type == 4)
    u_flat = eb * n_max + u
    v_flat = eb * n_max + v
    eid = torch.arange(num_e, device=device, dtype=torch.long)

 # 1. Build fixed-degree neighbor table [flat_n + 1, K] with K = 6
    sort_key = torch.where(cov_mask, u_flat, flat_n)
    order = torch.argsort(sort_key)
    u_s = u_flat.index_select(0, order)
    v_s = v_flat.index_select(0, order)
    s_s = s_int.index_select(0, order)
    eid_s = eid.index_select(0, order)
    cov_s = cov_mask.index_select(0, order)

    idx_e = eid
    slot = torch.zeros_like(u_s)
    for k in range(1, K):
        prev = (idx_e - k).clamp_min(0)
        slot = slot + ((idx_e >= k) & (u_s == u_s.index_select(0, prev))).long()
    valid_k = cov_s & (slot < K)

    nbr_atom = torch.full((flat_n + 1, K), -1, device=device, dtype=torch.long)
    nbr_shift = torch.zeros((flat_n + 1, K, 3), device=device, dtype=torch.long)
    nbr_edge = torch.full((flat_n + 1, K), -1, device=device, dtype=torch.long)
    nbr_valid = torch.zeros((flat_n + 1, K), device=device, dtype=torch.bool)

    target_u = torch.where(valid_k, u_s, flat_n)
    target_slot = slot.clamp_max(K - 1)
    flat_uslot = target_u * K + target_slot
    nbr_atom.view(-1).scatter_(0, flat_uslot, v_s)
    nbr_shift.view(-1, 3).scatter_(0, flat_uslot.unsqueeze(-1).expand(-1, 3), s_s)
    nbr_edge.view(-1).scatter_(0, flat_uslot, eid_s)
    nbr_valid.view(-1).scatter_(0, flat_uslot, valid_k)

 # 2. Extract 3-coordinate planar sp2 heavy centers directly from nbr_atom[:, :3]
    deg_cov = nbr_valid[:flat_n].sum(dim=-1)
    sp2_deg3 = is_planar_sp2_flat & (deg_cov == 3)
    sp2_u_flat = torch.nonzero(sp2_deg3, as_tuple=False).squeeze(-1)
    if sp2_u_flat.numel() > 0:
        sp2_gb = sp2_u_flat // n_max
        sp2_u_loc = sp2_u_flat % n_max
        nbr_sp2 = nbr_atom.index_select(0, sp2_u_flat)
        sh_sp2 = nbr_shift.index_select(0, sp2_u_flat).float()
        sp2_a_loc = nbr_sp2[:, 0] % n_max
        sp2_b_loc = nbr_sp2[:, 1] % n_max
        sp2_c_loc = nbr_sp2[:, 2] % n_max
        sp2_sa = sh_sp2[:, 0]
        sp2_sb = sh_sp2[:, 1]
        sp2_sc = sh_sp2[:, 2]
    else:
        sp2_gb = sp2_u_loc = sp2_a_loc = sp2_b_loc = sp2_c_loc = empty_long
        sp2_sa = sp2_sb = sp2_sc = empty_shift

 # 3. Functional-group resonance detection (e.g., -COO-, -NO2, -SO3-, carbonate, amidinium)
    nbr_atom_clamped = nbr_atom[:flat_n].clamp_min(0)
    nbr_z = torch.where(nbr_valid[:flat_n], z_flat[nbr_atom_clamped], -1)
    nbr_conj = nbr_valid[:flat_n] & is_conjugated_flat[nbr_atom_clamped]
    same_z_conj = (
        nbr_conj.unsqueeze(2)
        & nbr_conj.unsqueeze(1)
        & (nbr_z.unsqueeze(2) == nbr_z.unsqueeze(1))
        & luts["not_eye_k6"]
    ).any(dim=-1)  # [flat_n, K]
    func_res_slot = has_pi_flat.unsqueeze(1) & same_z_conj
    func_u_idx, func_k = torch.nonzero(func_res_slot, as_tuple=True)
    if func_u_idx.numel() > 0:
        func_eids = nbr_edge[func_u_idx, func_k]
        edge_resonance_type[func_eids] = 2
        nbr_v_func = nbr_atom[func_u_idx, func_k]
        rev_match = (
            nbr_valid[nbr_v_func]
            & (nbr_atom[nbr_v_func] == func_u_idx.unsqueeze(1))
            & (nbr_shift[nbr_v_func] == -nbr_shift[func_u_idx, func_k].unsqueeze(1)).all(dim=-1)
        )
        r_row, r_col = torch.nonzero(rev_match, as_tuple=True)
        if r_row.numel() > 0:
            edge_resonance_type[nbr_edge[nbr_v_func[r_row], r_col]] = 2

 # Acyclic conjugated bonds (both endpoints conjugated) default to 1 if not functional resonance
    both_conj = cov_mask & is_conjugated_flat[u_flat] & is_conjugated_flat[v_flat]
    edge_resonance_type = torch.where(
        both_conj & (edge_resonance_type == 0),
        torch.ones_like(edge_resonance_type),
        edge_resonance_type,
    )

 # 4. Build 2-hop simple paths u -> v -> w
    v_nbr_atom = nbr_atom.index_select(0, v_s)
    v_nbr_shift = nbr_shift.index_select(0, v_s)
    v_nbr_edge = nbr_edge.index_select(0, v_s)
    v_nbr_valid = nbr_valid.index_select(0, v_s) & valid_k.unsqueeze(1)

    s2_total = s_s.unsqueeze(1) + v_nbr_shift
    not_backtrack = ~((v_nbr_atom == u_s.unsqueeze(1)) & (s2_total == 0).all(dim=-1))
    valid_2hop = v_nbr_valid & not_backtrack

    p2_e1_idx, p2_k2 = torch.nonzero(valid_2hop, as_tuple=True)
    if p2_e1_idx.numel() == 0:
        return (
            torch.log1p(atom_ring_counts).view(bsz, n_max, 4),
            edge_ring_flags,
            atom_is_aromatic.view(bsz, n_max),
            edge_resonance_type,
            empty_long, empty_long, empty_long, empty_shift,
            sp2_gb, sp2_u_loc, sp2_a_loc, sp2_b_loc, sp2_c_loc,
            sp2_sa, sp2_sb, sp2_sc,
            nbr_atom, nbr_shift, nbr_edge, nbr_valid,
        )

    p2_u = u_s.index_select(0, p2_e1_idx)
    p2_v = v_s.index_select(0, p2_e1_idx)
    p2_w = v_nbr_atom[p2_e1_idx, p2_k2]
    p2_s1 = s_s.index_select(0, p2_e1_idx)
    p2_s2 = s2_total[p2_e1_idx, p2_k2]
    p2_e1 = eid_s.index_select(0, p2_e1_idx)
    p2_e2 = v_nbr_edge[p2_e1_idx, p2_k2]

 # Pair 2-hop paths starting at the same atom u (already ordered by p2_u)
    n_p2 = p2_u.numel()
    idx_p2 = torch.arange(n_p2, device=device, dtype=torch.long).unsqueeze(1)
    deltas = luts["deltas_m2"]
    prev_mat = (idx_p2 - deltas).clamp_min(0)
    same_u_mat = (
        (idx_p2 >= deltas)
        & (p2_u.unsqueeze(1) == p2_u[prev_mat])
        & ((p2_v.unsqueeze(1) != p2_v[prev_mat]) | (p2_s1.unsqueeze(1) != p2_s1[prev_mat]).any(dim=-1))
    )
    b_idx, d_col = torch.nonzero(same_u_mat, as_tuple=True)
    if b_idx.numel() == 0:
        return (
            torch.log1p(atom_ring_counts).view(bsz, n_max, 4),
            edge_ring_flags,
            atom_is_aromatic.view(bsz, n_max),
            edge_resonance_type,
            empty_long, empty_long, empty_long, empty_shift,
            sp2_gb, sp2_u_loc, sp2_a_loc, sp2_b_loc, sp2_c_loc,
            sp2_sa, sp2_sb, sp2_sc,
            nbr_atom, nbr_shift, nbr_edge, nbr_valid,
        )

    a_idx = b_idx - (d_col + 1)
    u_ab = p2_u.index_select(0, a_idx)
    va = p2_v.index_select(0, a_idx)
    wa = p2_w.index_select(0, a_idx)
    s1a = p2_s1.index_select(0, a_idx)
    s2a = p2_s2.index_select(0, a_idx)
    e1a = p2_e1.index_select(0, a_idx)
    e2a = p2_e2.index_select(0, a_idx)
    vb = p2_v.index_select(0, b_idx)
    wb = p2_w.index_select(0, b_idx)
    s1b = p2_s1.index_select(0, b_idx)
    s2b = p2_s2.index_select(0, b_idx)
    e1b = p2_e1.index_select(0, b_idx)
    e2b = p2_e2.index_select(0, b_idx)

 # --- 3-Rings (sync-free index_add_) ---
    is_r3 = (wa == vb) & (s2a == s1b).all(dim=-1)
    r3_f = is_r3.to(dtype=torch.float32)
    atom_ring_counts[:, 0].index_add_(0, u_ab, r3_f)
    for e_arr in (e1a, e2a, e1b):
        edge_ring_flags[:, 0].index_add_(0, e_arr, r3_f)
    edge_ring_flags[:, 0].clamp_max_(1.0)

 # --- 4-Rings (sync-free index_add_) ---
    is_r4 = (~is_r3) & (wa == wb) & (s2a == s2b).all(dim=-1)
    r4_f = is_r4.to(dtype=torch.float32)
    atom_ring_counts[:, 1].index_add_(0, u_ab, r4_f)
    for e_arr in (e1a, e2a, e1b, e2b):
        edge_ring_flags[:, 1].index_add_(0, e_arr, r4_f)
    edge_ring_flags[:, 1].clamp_max_(1.0)

 # --- 5-Rings: wa has 1-hop neighbor wb with shift s2b - s2a ---
    wa_nbr_atom = nbr_atom.index_select(0, wa)
    wa_nbr_shift = nbr_shift.index_select(0, wa)
    wa_nbr_edge = nbr_edge.index_select(0, wa)
    wa_nbr_valid = nbr_valid.index_select(0, wa)
    s_3a = s2a.unsqueeze(1) + wa_nbr_shift

    r5_match = (
        (~is_r3).unsqueeze(1)
        & (~is_r4).unsqueeze(1)
        & wa_nbr_valid
        & (wa_nbr_atom == wb.unsqueeze(1))
        & (s_3a == s2b.unsqueeze(1)).all(dim=-1)
        & (wa != vb).unsqueeze(1)
        & (wb != va).unsqueeze(1)
    )
    r5_pair_idx, r5_k = torch.nonzero(r5_match, as_tuple=True)
    if r5_pair_idx.numel() > 0:
        r5_u = u_ab.index_select(0, r5_pair_idx)
        r5_va = va.index_select(0, r5_pair_idx)
        r5_vb = vb.index_select(0, r5_pair_idx)
        r5_wa = wa.index_select(0, r5_pair_idx)
        r5_wb = wb.index_select(0, r5_pair_idx)
        r5_e3 = wa_nbr_edge[r5_pair_idx, r5_k]
        ones_r5 = torch.ones(r5_u.numel(), device=device, dtype=torch.float32)
        atom_ring_counts[:, 2].index_add_(0, r5_u, ones_r5)
        for e_arr in (
            e1a.index_select(0, r5_pair_idx),
            e2a.index_select(0, r5_pair_idx),
            e1b.index_select(0, r5_pair_idx),
            e2b.index_select(0, r5_pair_idx),
            r5_e3,
        ):
            edge_ring_flags[e_arr, 2] = 1.0
        arom5 = (
            is_conjugated_flat.index_select(0, r5_u)
            & is_conjugated_flat.index_select(0, r5_va)
            & is_conjugated_flat.index_select(0, r5_vb)
            & is_conjugated_flat.index_select(0, r5_wa)
            & is_conjugated_flat.index_select(0, r5_wb)
        )
        arom5_idx = torch.nonzero(arom5, as_tuple=False).squeeze(-1)
        if arom5_idx.numel() > 0:
            r5_p_arom = r5_pair_idx.index_select(0, arom5_idx)
            for a_arr in (r5_u, r5_va, r5_vb, r5_wa, r5_wb):
                atom_is_aromatic[a_arr.index_select(0, arom5_idx)] = True
            for e_arr in (
                e1a.index_select(0, r5_p_arom),
                e2a.index_select(0, r5_p_arom),
                e1b.index_select(0, r5_p_arom),
                e2b.index_select(0, r5_p_arom),
                r5_e3.index_select(0, arom5_idx),
            ):
                edge_resonance_type[e_arr] = 3
        organic_r5 = (
            (deg_cov.index_select(0, r5_u) <= 3)
            & (deg_cov.index_select(0, r5_va) <= 3)
            & (deg_cov.index_select(0, r5_vb) <= 3)
            & (deg_cov.index_select(0, r5_wa) <= 3)
            & (deg_cov.index_select(0, r5_wb) <= 3)
        )
        r5_planar_mask = organic_r5 & (
            arom5
            | (
                is_planar_sp2_flat.index_select(0, r5_u)
                & is_planar_sp2_flat.index_select(0, r5_wa)
                & is_planar_sp2_flat.index_select(0, r5_wb)
            )
        )
        r5_pl_idx = torch.nonzero(r5_planar_mask, as_tuple=False).squeeze(-1)
        if r5_pl_idx.numel() > 0:
            r5_p_pl = r5_pair_idx.index_select(0, r5_pl_idx)
            r5_u_pl = r5_u.index_select(0, r5_pl_idx)
            r5_gb = r5_u_pl // n_max
            r5_u_loc = r5_u_pl % n_max
            r5_va_loc = r5_va.index_select(0, r5_pl_idx) % n_max
            r5_vb_loc = r5_vb.index_select(0, r5_pl_idx) % n_max
            r5_wa_loc = r5_wa.index_select(0, r5_pl_idx) % n_max
            r5_s1a = s1a.index_select(0, r5_p_pl).float()
            r5_s1b = s1b.index_select(0, r5_p_pl).float()
            r5_s2a = s2a.index_select(0, r5_p_pl).float()
        else:
            r5_gb = r5_u_loc = r5_va_loc = r5_vb_loc = r5_wa_loc = empty_long
            r5_s1a = r5_s1b = r5_s2a = empty_shift
    else:
        r5_gb = r5_u_loc = r5_va_loc = r5_vb_loc = r5_wa_loc = empty_long
        r5_s1a = r5_s1b = r5_s2a = empty_shift

    is_r5 = r5_match.any(dim=-1)

 # --- 6-Rings: wa and wb share neighbor d not in {u, va, vb, wa, wb} with s_3a == s_3b ---
    wb_nbr_atom = nbr_atom.index_select(0, wb)
    wb_nbr_shift = nbr_shift.index_select(0, wb)
    wb_nbr_edge = nbr_edge.index_select(0, wb)
    wb_nbr_valid = nbr_valid.index_select(0, wb)
    s_3b = s2b.unsqueeze(1) + wb_nbr_shift

    d_a = wa_nbr_atom.unsqueeze(2)
    d_b = wb_nbr_atom.unsqueeze(1)
    valid_ab = (
        (~is_r3)[:, None, None]
        & (~is_r4)[:, None, None]
        & (~is_r5)[:, None, None]
        & wa_nbr_valid.unsqueeze(2)
        & wb_nbr_valid.unsqueeze(1)
    )
    r6_match = (
        valid_ab
        & (d_a == d_b)
        & (s_3a.unsqueeze(2) == s_3b.unsqueeze(1)).all(dim=-1)
        & (d_a != u_ab[:, None, None])
        & (d_a != va[:, None, None])
        & (d_a != vb[:, None, None])
        & (wa != wb)[:, None, None]
        & (wa != vb)[:, None, None]
        & (wb != va)[:, None, None]
    )
    r6_pair_idx, r6_ka, r6_kb = torch.nonzero(r6_match, as_tuple=True)

    ring_gb = ring_u_loc = ring_va_loc = ring_vb_loc = ring_wa_loc = empty_long
    ring_s1a = ring_s1b = ring_s2a = empty_shift
    para_gb = para_u = para_d = empty_long
    para_shift = empty_shift
    para_u0_exo = para_kind_exo = empty_long
    n_inring_para = 0

    if r6_pair_idx.numel() > 0:
        r6_u = u_ab.index_select(0, r6_pair_idx)
        r6_va = va.index_select(0, r6_pair_idx)
        r6_vb = vb.index_select(0, r6_pair_idx)
        r6_wa = wa.index_select(0, r6_pair_idx)
        r6_wb = wb.index_select(0, r6_pair_idx)
        r6_d = wa_nbr_atom[r6_pair_idx, r6_ka]
        r6_e3a = wa_nbr_edge[r6_pair_idx, r6_ka]
        r6_e3b = wb_nbr_edge[r6_pair_idx, r6_kb]
        r6_s_para = s_3a[r6_pair_idx, r6_ka]

        ones_r6 = torch.ones(r6_u.numel(), device=device, dtype=torch.float32)
        atom_ring_counts[:, 3].index_add_(0, r6_u, ones_r6)
        for e_arr in (
            e1a.index_select(0, r6_pair_idx),
            e2a.index_select(0, r6_pair_idx),
            e1b.index_select(0, r6_pair_idx),
            e2b.index_select(0, r6_pair_idx),
            r6_e3a,
            r6_e3b,
        ):
            edge_ring_flags[e_arr, 3] = 1.0

        arom6 = (
            is_conjugated_flat.index_select(0, r6_u)
            & is_conjugated_flat.index_select(0, r6_va)
            & is_conjugated_flat.index_select(0, r6_vb)
            & is_conjugated_flat.index_select(0, r6_wa)
            & is_conjugated_flat.index_select(0, r6_wb)
            & is_conjugated_flat.index_select(0, r6_d)
        )
        arom6_idx = torch.nonzero(arom6, as_tuple=False).squeeze(-1)
        if arom6_idx.numel() > 0:
            r6_p_arom = r6_pair_idx.index_select(0, arom6_idx)
            for a_arr in (r6_u, r6_va, r6_vb, r6_wa, r6_wb, r6_d):
                atom_is_aromatic[a_arr.index_select(0, arom6_idx)] = True
            for e_arr in (
                e1a.index_select(0, r6_p_arom),
                e2a.index_select(0, r6_p_arom),
                e1b.index_select(0, r6_p_arom),
                e2b.index_select(0, r6_p_arom),
                r6_e3a.index_select(0, arom6_idx),
                r6_e3b.index_select(0, arom6_idx),
            ):
                edge_resonance_type[e_arr] = 3

 # Keep each undirected 1-4 para pair once: u_loc < d_loc or (u_loc == d_loc and positive shift)
        u_loc_6 = r6_u % n_max
        d_loc_6 = r6_d % n_max
        pos_s = (
            (r6_s_para[:, 0] > 0)
            | ((r6_s_para[:, 0] == 0) & (r6_s_para[:, 1] > 0))
            | ((r6_s_para[:, 0] == 0) & (r6_s_para[:, 1] == 0) & (r6_s_para[:, 2] > 0))
        )
        organic_r6 = (
            (deg_cov.index_select(0, r6_u) <= 3)
            & (deg_cov.index_select(0, r6_va) <= 3)
            & (deg_cov.index_select(0, r6_vb) <= 3)
            & (deg_cov.index_select(0, r6_wa) <= 3)
            & (deg_cov.index_select(0, r6_wb) <= 3)
            & (deg_cov.index_select(0, r6_d) <= 3)
        )
        keep_para = organic_r6 & ((u_loc_6 < d_loc_6) | ((u_loc_6 == d_loc_6) & pos_s))
        kp_idx = torch.nonzero(keep_para, as_tuple=False).squeeze(-1)
        para_gb = r6_u.index_select(0, kp_idx) // n_max
        para_u = u_loc_6.index_select(0, kp_idx)
        para_d = d_loc_6.index_select(0, kp_idx)
        para_shift = r6_s_para.index_select(0, kp_idx).float()
        n_inring_para = int(para_u.numel())

 # 4-atom ring planarity quadruples (u, va, vb, wa) for all unbridged planar/sp2 6-rings
        r6_planar_mask = organic_r6 & (
            arom6 | (is_planar_sp2_flat.index_select(0, r6_u) & is_planar_sp2_flat.index_select(0, r6_d))
        )
        r6_pl_idx = torch.nonzero(r6_planar_mask, as_tuple=False).squeeze(-1)
        if r6_pl_idx.numel() > 0:
            r6_p_pl = r6_pair_idx.index_select(0, r6_pl_idx)
            r6_p_u = r6_u.index_select(0, r6_pl_idx)
            r6_p_va = r6_va.index_select(0, r6_pl_idx)
            r6_p_vb = r6_vb.index_select(0, r6_pl_idx)
            r6_p_wa = r6_wa.index_select(0, r6_pl_idx)
            r6_p_wb = r6_wb.index_select(0, r6_pl_idx)
            r6_p_d = r6_d.index_select(0, r6_pl_idx)
            r6_p_s1a = s1a.index_select(0, r6_p_pl)
            r6_p_s1b = s1b.index_select(0, r6_p_pl)
            r6_p_s2a = s2a.index_select(0, r6_p_pl).float()
            r6_p_s2b = s2b.index_select(0, r6_p_pl).float()
            r6_p_spara = r6_s_para.index_select(0, r6_pl_idx).float()

            ring_gb = r6_p_u // n_max
            ring_u_loc = r6_p_u % n_max
            ring_va_loc = r6_p_va % n_max
            ring_vb_loc = r6_p_vb % n_max
            ring_wa_loc = r6_p_wa % n_max
            ring_s1a = r6_p_s1a.float()
            ring_s1b = r6_p_s1b.float()
            ring_s2a = r6_p_s2a

 # Wide-span exocyclic-to-ring meta planarity (u0, wa, wb, x_exo) for 3-coordinate planar 6-ring vertices
            exo_idx = torch.nonzero(deg_cov.index_select(0, r6_p_u) == 3, as_tuple=False).squeeze(-1)
            if exo_idx.numel() > 0:
                eu0 = r6_p_u.index_select(0, exo_idx)
                eva = r6_p_va.index_select(0, exo_idx)
                evb = r6_p_vb.index_select(0, exo_idx)
                ewa = r6_p_wa.index_select(0, exo_idx)
                ewb = r6_p_wb.index_select(0, exo_idx)
                es1a = r6_p_s1a.index_select(0, exo_idx)
                es1b = r6_p_s1b.index_select(0, exo_idx)
                es2a = r6_p_s2a.index_select(0, exo_idx)
                es2b = r6_p_s2b.index_select(0, exo_idx)
                cand_nbr = nbr_atom.index_select(0, eu0)[:, :3]
                cand_sh = nbr_shift.index_select(0, eu0)[:, :3]
                is_va = (cand_nbr == eva.unsqueeze(1)) & (cand_sh == es1a.unsqueeze(1)).all(dim=-1)
                is_vb = (cand_nbr == evb.unsqueeze(1)) & (cand_sh == es1b.unsqueeze(1)).all(dim=-1)
                is_exo_slot = (~is_va) & (~is_vb) & nbr_valid.index_select(0, eu0)[:, :3]
                exo_row, exo_slot = torch.nonzero(is_exo_slot, as_tuple=True)
                if exo_row.numel() > 0:
                    u0_e = eu0.index_select(0, exo_row)
                    wa_e = ewa.index_select(0, exo_row)
                    wb_e = ewb.index_select(0, exo_row)
                    x_e = cand_nbr[exo_row, exo_slot]
                    s_exo = cand_sh[exo_row, exo_slot].float()
                    s2a_e = es2a.index_select(0, exo_row)
                    s2b_e = es2b.index_select(0, exo_row)
                    ring_gb = torch.cat((ring_gb, u0_e // n_max), dim=0)
                    ring_u_loc = torch.cat((ring_u_loc, u0_e % n_max), dim=0)
                    ring_va_loc = torch.cat((ring_va_loc, wa_e % n_max), dim=0)
                    ring_vb_loc = torch.cat((ring_vb_loc, wb_e % n_max), dim=0)
                    ring_wa_loc = torch.cat((ring_wa_loc, x_e % n_max), dim=0)
                    ring_s1a = torch.cat((ring_s1a, s2a_e), dim=0)
                    ring_s1b = torch.cat((ring_s1b, s2b_e), dim=0)
                    ring_s2a = torch.cat((ring_s2a, s_exo), dim=0)

 # Propagate edge_ring_flags and edge_resonance_type symmetrically to reverse directed edges
    v_nbr_all = nbr_atom.index_select(0, v_flat)
    v_sh_all = nbr_shift.index_select(0, v_flat)
    v_ed_all = nbr_edge.index_select(0, v_flat)
    v_val_all = nbr_valid.index_select(0, v_flat) & cov_mask.unsqueeze(1)
    rev_hit = v_val_all & (v_nbr_all == u_flat.unsqueeze(1)) & (v_sh_all == -s_int.unsqueeze(1)).all(dim=-1)
    e_fwd, k_rev = torch.nonzero(rev_hit, as_tuple=True)
    if e_fwd.numel() > 0:
        e_rev = v_ed_all[e_fwd, k_rev]
        edge_ring_flags[e_fwd] = torch.maximum(edge_ring_flags.index_select(0, e_fwd), edge_ring_flags.index_select(0, e_rev))
        edge_resonance_type[e_fwd] = torch.maximum(
            edge_resonance_type.index_select(0, e_fwd), edge_resonance_type.index_select(0, e_rev)
        )

    planar_batch = torch.cat((sp2_gb, r5_gb, ring_gb), dim=0)
    planar_u = torch.cat((sp2_u_loc, r5_u_loc, ring_u_loc), dim=0)
    planar_a = torch.cat((sp2_a_loc, r5_va_loc, ring_va_loc), dim=0)
    planar_b = torch.cat((sp2_b_loc, r5_vb_loc, ring_vb_loc), dim=0)
    planar_c = torch.cat((sp2_c_loc, r5_wa_loc, ring_wa_loc), dim=0)
    planar_sa = torch.cat((sp2_sa, r5_s1a, ring_s1a), dim=0)
    planar_sb = torch.cat((sp2_sb, r5_s1b, ring_s1b), dim=0)
    planar_sc = torch.cat((sp2_sc, r5_s2a, ring_s2a), dim=0)

    para_shift._n_inring = n_inring_para
    para_shift._exo_u0 = para_u0_exo
    para_shift._exo_kind = para_kind_exo
    return (
        torch.log1p(atom_ring_counts).view(bsz, n_max, 4),
        edge_ring_flags,
        atom_is_aromatic.view(bsz, n_max),
        edge_resonance_type,
        para_gb, para_u, para_d, para_shift,
        planar_batch, planar_u, planar_a, planar_b, planar_c,
        planar_sa, planar_sb, planar_sc,
        nbr_atom, nbr_shift, nbr_edge, nbr_valid,
    )


def extract_deterministic_chemistry(batch: PeriodicBatch) -> DeterministicChemistryBatch:
    """Validate and extract 100% deterministic chemical, VSEPR, and ring/resonance tensors."""
    cached = batch.cache.get(DETERMINISTIC_CHEMISTRY_CONTRACT)
    if cached is not None:
        return cached

    valid = batch.atom_valid
    bsz, n_max = valid.shape
    device = valid.device
    luts = _get_chem_luts(device)

    z = torch.where(valid, batch.atom_z.long(), torch.zeros_like(batch.atom_z, dtype=torch.long))
    if bool((valid & ((z < 1) | (z > 118))).any()):
        raise ValueError("valid atoms must have atomic number Z in 1..118")

    atom_period = luts["period"][z]
    atom_group = luts["group"][z]
    atom_block = luts["block"][z]
    atom_valence = luts["valence"][z]

    nh = _exact_attached_h(batch, valid)

    if batch.atom_formal_charge is None or batch.atom_formal_charge_known is None:
        raise ValueError("deterministic_chemistry requires explicit formal charges")
    if bool((valid & (~batch.atom_formal_charge_known)).any()):
        raise ValueError("deterministic_chemistry forbids unknown formal charges")
    charge = torch.where(valid, batch.atom_formal_charge.long(), torch.zeros_like(z))
    charge_clamped = charge.clamp(-FORMAL_CHARGE_OFFSET, FORMAL_CHARGE_OFFSET)
    charge_idx = torch.where(valid, charge_clamped + FORMAL_CHARGE_OFFSET, torch.full_like(z, FORMAL_CHARGE_OFFSET))

    orbit_site_pg = _exact_site_pg(batch)
    edge_type = map_deterministic_bond_types(batch.edge_bond_type, batch.edge_bond_type_known)

 # Fast vectorized calculation of 6-channel incident bond counts and cross-cell periodic port counts
    flat_atoms = bsz * n_max
    bond_counts_flat = torch.zeros((flat_atoms, NUM_DETERMINISTIC_BOND_TYPES), device=device, dtype=torch.float32)
    port_counts_flat = torch.zeros((flat_atoms, NUM_DETERMINISTIC_BOND_TYPES), device=device, dtype=torch.float32)
    eb_long = batch.edge_batch.long()
    u_long = batch.edge_src.long()
    v_long = batch.edge_dst.long()
    shift_long = batch.edge_shift.round().long()

    if u_long.numel() > 0:
        src_flat = eb_long * n_max + u_long
        idx_2d = src_flat * NUM_DETERMINISTIC_BOND_TYPES + edge_type
        ones_e = torch.ones_like(idx_2d, dtype=torch.float32)
        bond_counts_flat.view(-1).index_add_(0, idx_2d, ones_e)
        cross_cell = (shift_long.abs().sum(dim=-1) > 0).to(dtype=torch.float32)
        port_counts_flat.view(-1).index_add_(0, idx_2d, cross_cell)

    bond_counts = bond_counts_flat.view(bsz, n_max, NUM_DETERMINISTIC_BOND_TYPES)
    port_counts = port_counts_flat.view(bsz, n_max, NUM_DETERMINISTIC_BOND_TYPES)
    heavy_deg = bond_counts.sum(dim=-1).round().long()
    total_cn = torch.where(valid, (heavy_deg + nh).clamp(0, MAX_COORDINATION_NUMBER), torch.zeros_like(z))

 # Deterministic Lewis & VSEPR electronic structure
    n_single = bond_counts[..., 0]
    n_double = bond_counts[..., 1]
    n_triple = bond_counts[..., 2]
    n_coord = bond_counts[..., 3]
    n_quad = bond_counts[..., 4]
    covalent_bo_sum = (nh.float() + n_single + 2.0 * n_double + 3.0 * n_triple + 4.0 * n_quad).round().long()
    pi_bonds = (n_double + 2.0 * n_triple + 3.0 * n_quad).round().long().clamp(0, 4)
    sigma_cn = (n_single + n_double + n_triple + n_quad + n_coord + nh.float()).round().long().clamp(0, MAX_COORDINATION_NUMBER)

    is_main_group = valid & (atom_block <= 2)
    rem_e = torch.where(is_main_group, (atom_valence - charge - covalent_bo_sum).clamp(0, 8), torch.zeros_like(z))
    lp_total = (rem_e // 2).clamp(0, 4)
    lp_coord = torch.where(atom_block == 2, torch.minimum(lp_total, n_coord.round().long()), torch.zeros_like(lp_total))
    lp_free = (lp_total - lp_coord).clamp(0, 4)

 # Identify pi-centers and 1-hop p-pi lone-pair delocalization (sync-free via index_add_)
    has_pi = valid & ((pi_bonds >= 1) | ((z == 5) & (sigma_cn == 3) & (charge == 0)))
    has_pi_flat = has_pi.view(-1)
    if u_long.numel() > 0 and flat_atoms > 0:
        cov_e = (edge_type == 0) | (edge_type == 1) | (edge_type == 2) | (edge_type == 4)
        u_f = eb_long * n_max + u_long
        v_f = eb_long * n_max + v_long
        adj_pi_cnt = torch.zeros(flat_atoms, device=device, dtype=torch.int32)
        adj_pi_cnt.index_add_(0, u_f, (cov_e & has_pi_flat.index_select(0, v_f)).to(dtype=torch.int32))
        adj_pi = (adj_pi_cnt > 0).view(bsz, n_max)
    else:
        adj_pi = torch.zeros((bsz, n_max), device=device, dtype=torch.bool)

    deloc_lp = valid & (pi_bonds == 0) & (lp_free >= 1) & (sigma_cn <= 3) & adj_pi
    lp_localized = torch.where(valid, (lp_free - deloc_lp.long()).clamp(0, 4), torch.zeros_like(z))
    is_conjugated = valid & (has_pi | deloc_lp)
    steric_number = (sigma_cn + lp_localized).clamp(0, 16)
    is_planar_sp2_init = valid & (((steric_number == 3) & ((sigma_cn == 3) | (sigma_cn == 2))) | ((sigma_cn == 3) & is_conjugated))

 # Extract 3-, 4-, 5-, 6-membered rings, aromaticity, resonance bond types, para-pairs, planar quadruples, and K=6 neighbor table
    (
        atom_ring_counts,
        edge_ring_flags,
        atom_is_aromatic,
        edge_resonance_type,
        ring6_para_batch,
        ring6_para_src,
        ring6_para_dst,
        ring6_para_shift,
        planar_batch,
        planar_u,
        planar_a,
        planar_b,
        planar_c,
        planar_sa,
        planar_sb,
        planar_sc,
        c_nbr_v,
        c_nbr_sh,
        c_nbr_eid,
        c_nbr_val,
    ) = _extract_rings_and_conformational_topology(
        bsz=bsz,
        n_max=n_max,
        device=device,
        z_flat=z.view(-1),
        is_conjugated_flat=is_conjugated.view(-1),
        has_pi_flat=has_pi_flat,
        is_planar_sp2_flat=is_planar_sp2_init.view(-1),
        eb=eb_long,
        u=u_long,
        v=v_long,
        s_int=shift_long,
        edge_type=edge_type,
    )

    is_planar_sp2 = is_planar_sp2_init | (valid & atom_is_aromatic)

 # Deterministic hybridization / electronic geometry class in 1..8 for every valid atom (0 on padding)
    hyb_det = torch.full_like(z, 8)
    hyb_det = torch.where((sigma_cn == 5) | ((steric_number == 5) & (sigma_cn >= 2)) | ((sigma_cn == 4) & (atom_block >= 3)), torch.full_like(z, 7), hyb_det)
    hyb_det = torch.where((sigma_cn == 2) & (lp_localized >= 2) & (atom_block <= 2), torch.full_like(z, 6), hyb_det)
    hyb_det = torch.where((sigma_cn == 3) & (lp_localized >= 1) & (atom_block <= 2), torch.full_like(z, 5), hyb_det)
    hyb_det = torch.where((sigma_cn == 4) & (lp_localized == 0) & (atom_block <= 2), torch.full_like(z, 4), hyb_det)
    hyb_det = torch.where(is_planar_sp2, torch.full_like(z, 3), hyb_det)
    hyb_det = torch.where((sigma_cn == 2) & ((steric_number <= 2) | (pi_bonds >= 2)), torch.full_like(z, 2), hyb_det)
    hyb_det = torch.where(sigma_cn <= 1, torch.full_like(z, 1), hyb_det)
    hyb_det = torch.where(valid, hyb_det, torch.zeros_like(z))

    cos_lut = luts["vsepr_cos"]
    vsepr_cos = cos_lut[hyb_det]
    atom_vsepr_features = torch.stack(
        (
            vsepr_cos,
            torch.log1p(lp_total.float()),
            torch.log1p(lp_localized.float()),
            deloc_lp.float(),
            torch.log1p(pi_bonds.float()),
            is_planar_sp2.float(),
        ),
        dim=-1,
    ) * valid.unsqueeze(-1).to(dtype=torch.float32)

 # Smallest ring class per atom: 0=acyclic, 1=r3, 2=, 3=, 4=, 5=aromatic-5/6-ring
    smallest_ring = torch.zeros_like(z)
    smallest_ring = torch.where(atom_ring_counts[..., 3] > 0, torch.full_like(z, 4), smallest_ring)
    smallest_ring = torch.where(atom_ring_counts[..., 2] > 0, torch.full_like(z, 3), smallest_ring)
    smallest_ring = torch.where(atom_ring_counts[..., 1] > 0, torch.full_like(z, 2), smallest_ring)
    smallest_ring = torch.where(atom_ring_counts[..., 0] > 0, torch.full_like(z, 1), smallest_ring)
    smallest_ring = torch.where(atom_is_aromatic, torch.full_like(z, 5), smallest_ring)
    smallest_ring = torch.where(valid, smallest_ring, torch.zeros_like(z))

 # Sync-free vectorized component periodic dimensionality (0D, 1D, 2D, 3D), component charge, and size
    comp_dim = torch.where(valid, batch.atom_comp_dim.long().clamp(0, 3), torch.zeros_like(z))
    max_comp_per_graph = max(1, n_max)
    local_comp = batch.atom_component.long().clamp(0, max_comp_per_graph - 1)
    global_comp = (
        torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1) * max_comp_per_graph
        + local_comp
    )
    total_comp_slots = max(1, bsz * max_comp_per_graph)
    comp_charge = torch.zeros(total_comp_slots, device=device, dtype=torch.long)
    comp_sizes_tab = torch.zeros(total_comp_slots, device=device, dtype=torch.float32)
    if flat_atoms > 0:
        gc_flat = global_comp.reshape(-1)
        comp_charge.index_add_(0, gc_flat, (charge * valid.long()).reshape(-1))
        comp_sizes_tab.index_add_(0, gc_flat, valid.reshape(-1).to(dtype=torch.float32))
    comp_charge_idx = torch.where(
        valid,
        comp_charge[global_comp].clamp(-FORMAL_CHARGE_OFFSET, FORMAL_CHARGE_OFFSET) + FORMAL_CHARGE_OFFSET,
        torch.full_like(z, FORMAL_CHARGE_OFFSET),
    )
    comp_sizes = comp_sizes_tab[global_comp]
    comp_log_size = torch.where(valid, torch.log1p(comp_sizes), torch.zeros_like(comp_sizes)).unsqueeze(-1)

    r_cov_lut = luts["r_cov"]
    chi_lut = luts["chi"]

    atom_bfs_pot = torch.zeros((bsz, n_max, 3), device=device, dtype=torch.float32)
    if u_long.numel() > 0:
        u_f_all = eb_long * n_max + u_long
        v_f_all = eb_long * n_max + v_long
        z_f = z.view(-1)
        hyb_f = hyb_det.view(-1)
        blk_f = atom_block.view(-1)
        per_f = atom_period.view(-1)
        zu_e = z_f.index_select(0, u_f_all)
        zv_e = z_f.index_select(0, v_f_all)
        hybu_e = hyb_f.index_select(0, u_f_all)
        hybv_e = hyb_f.index_select(0, v_f_all)
        blku_e = blk_f.index_select(0, u_f_all)
        blkv_e = blk_f.index_select(0, v_f_all)
        peru_e = per_f.index_select(0, u_f_all)
        perv_e = per_f.index_select(0, v_f_all)

        ru_e = (
            r_cov_lut[zu_e]
            + torch.where((zu_e == 6) & (hybu_e == 4), 0.035, 0.0)
            - torch.where((zu_e == 6) & (hybu_e == 2), 0.040, 0.0)
        )
        rv_e = (
            r_cov_lut[zv_e]
            + torch.where((zv_e == 6) & (hybv_e == 4), 0.035, 0.0)
            - torch.where((zv_e == 6) & (hybv_e == 2), 0.040, 0.0)
        )
        d0_e = ru_e + rv_e
        polar_e = (
            ((peru_e >= 3) & (blku_e == 2) & ((zv_e == 7) | (zv_e == 8) | (zv_e == 9)))
            | ((perv_e >= 3) & (blkv_e == 2) & ((zu_e == 7) | (zu_e == 8) | (zu_e == 9)))
        )
        chi_u = chi_lut[zu_e]
        chi_v = chi_lut[zv_e]
        d0_e = torch.where(polar_e & (chi_u > 0) & (chi_v > 0), d0_e - 0.08 * (chi_u - chi_v).abs(), d0_e)

        edge_ideal_dist = d0_e.clone()
        edge_ideal_dist = torch.where(edge_type == 1, d0_e - 0.16, edge_ideal_dist)
        edge_ideal_dist = torch.where(edge_type == 2, d0_e - 0.28, edge_ideal_dist)
        edge_ideal_dist = torch.where((edge_resonance_type == 3) & (edge_type <= 1), d0_e - 0.065, edge_ideal_dist)
        edge_ideal_dist = torch.where((edge_resonance_type == 2) & (edge_type <= 1), d0_e - 0.110, edge_ideal_dist)
        edge_ideal_dist = torch.where(edge_type == 3, d0_e + 0.10, edge_ideal_dist)
        is_metal_metal = (blku_e >= 3) & (blkv_e >= 3)
        edge_ideal_dist = torch.where(is_metal_metal & (edge_type == 0), d0_e * 0.85, edge_ideal_dist)
        edge_ideal_dist = edge_ideal_dist.clamp_min(0.85)

 # Synchronous 8-step Bellman-Ford spanning-tree shift potential on covalent edges
        cov_dir_mask = (edge_type <= 2) | (edge_type == 4)
        sh_f_all = batch.edge_shift.to(dtype=torch.float32)
        num_e_all = u_f_all.numel()
        eid_all = torch.arange(num_e_all, device=device, dtype=torch.long)
        root_id = torch.arange(flat_atoms, device=device, dtype=torch.long)
        pot_flat = torch.zeros((flat_atoms, 3), device=device, dtype=torch.float32)
        sentinel_key = (flat_atoms << 32) | num_e_all
        for _ in range(8):
            cand_key = torch.where(cov_dir_mask, (root_id.index_select(0, v_f_all) << 32) | eid_all, sentinel_key)
            self_key = (root_id << 32) | num_e_all
            best_key = self_key.scatter_reduce(0, u_f_all, cand_key, reduce="amin", include_self=True)
            best_root = best_key >> 32
            best_eid = (best_key & 0xFFFFFFFF).clamp_max(max(0, num_e_all - 1))
            improved = best_root < root_id
            root_id = torch.where(improved, best_root, root_id)
            win_v = v_f_all.index_select(0, best_eid)
            win_sh = sh_f_all.index_select(0, best_eid)
            pot_flat = torch.where(improved.unsqueeze(-1), pot_flat.index_select(0, win_v) + win_sh, pot_flat)
        atom_bfs_pot = (pot_flat.view(bsz, n_max, 3) * valid.unsqueeze(-1).to(dtype=torch.float32)).clamp(-4.0, 4.0)
        pot_f_clamped = atom_bfs_pot.view(flat_atoms, 3)
        edge_cycle_shift = (
            sh_f_all + pot_f_clamped.index_select(0, v_f_all) - pot_f_clamped.index_select(0, u_f_all)
        ).clamp(-4.0, 4.0)
    else:
        edge_ideal_dist = torch.zeros(0, device=device, dtype=torch.float32)
        edge_cycle_shift = torch.zeros((0, 3), device=device, dtype=torch.float32)

    if ring6_para_src.numel() > 0:
        z_f = z.view(-1)
        z_pu = z_f.index_select(0, ring6_para_batch * n_max + ring6_para_src)
        z_pd = z_f.index_select(0, ring6_para_batch * n_max + ring6_para_dst)
        ring6_para_ideal_dist = ((r_cov_lut[z_pu] + r_cov_lut[z_pd]) * 1.915).clamp_min(2.2)
    else:
        ring6_para_ideal_dist = torch.zeros(0, device=device, dtype=torch.float32)

 # Extract 1-3 covalent angle pairs (ang13_*) and 1-4 dihedral/torsion quadruples (tor14_*) reusing c_nbr_*
    ang13_batch = ang13_u = ang13_a = ang13_c = torch.zeros(0, device=device, dtype=torch.long)
    ang13_sa = ang13_sc = ang13_sac = torch.zeros((0, 3), device=device, dtype=torch.float32)
    ang13_ideal_dist = torch.zeros(0, device=device, dtype=torch.float32)
    ang13_u_flat = ang13_a_flat = ang13_c_flat = torch.zeros(0, device=device, dtype=torch.long)
    ang13_inv_cnt = torch.ones((flat_atoms, 1), device=device, dtype=torch.float32)

    tor14_batch = tor14_a = tor14_u = tor14_v = tor14_d = torch.zeros(0, device=device, dtype=torch.long)
    tor14_sua = tor14_suv = tor14_svd = tor14_sad = torch.zeros((0, 3), device=device, dtype=torch.float32)
    tor14_is_planar = tor14_is_acyclic_conj = torch.zeros(0, device=device, dtype=torch.bool)
    tor14_u_flat = tor14_v_flat = tor14_a_flat = tor14_d_flat = torch.zeros(0, device=device, dtype=torch.long)
    tor14_inv_cnt = torch.ones((flat_atoms, 1), device=device, dtype=torch.float32)

    if u_long.numel() > 0 and flat_atoms > 0:
        cov_dir = (edge_type <= 2) | (edge_type == 4)
        c_nbr_d0 = torch.where(
            c_nbr_val,
            edge_ideal_dist.index_select(0, c_nbr_eid.clamp_min(0).view(-1)).view_as(c_nbr_eid),
            torch.zeros_like(c_nbr_eid, dtype=torch.float32),
        )

 # 1. All 1-3 covalent bond-angle pairs around each atom u in [0, flat_atoms)
        pair_k1 = luts["pair_k1"]
        pair_k2 = luts["pair_k2"]
        val_13 = c_nbr_val[:flat_atoms][:, pair_k1] & c_nbr_val[:flat_atoms][:, pair_k2]
        u_13_f, p_13_idx = torch.nonzero(val_13, as_tuple=True)
        if u_13_f.numel() > 0:
            k1_sel = pair_k1.index_select(0, p_13_idx)
            k2_sel = pair_k2.index_select(0, p_13_idx)
            a_13_f = c_nbr_v[u_13_f, k1_sel]
            c_13_f = c_nbr_v[u_13_f, k2_sel]
            sa_13_i = c_nbr_sh[u_13_f, k1_sel].float()
            sc_13_i = c_nbr_sh[u_13_f, k2_sel].float()
            d1_13 = c_nbr_d0[u_13_f, k1_sel]
            d2_13 = c_nbr_d0[u_13_f, k2_sel]
            e1_13 = c_nbr_eid[u_13_f, k1_sel]
            e2_13 = c_nbr_eid[u_13_f, k2_sel]

            ang13_batch = u_13_f // n_max
            ang13_u = u_13_f % n_max
            ang13_a = a_13_f % n_max
            ang13_c = c_13_f % n_max
            ang13_sa = sa_13_i
            ang13_sc = sc_13_i
            ang13_sac = sc_13_i - sa_13_i
            ang13_u_flat = u_13_f
            ang13_a_flat = a_13_f
            ang13_c_flat = c_13_f
            cnt_13 = torch.zeros((flat_atoms, 1), device=device, dtype=torch.float32)
            ones_13 = torch.ones((u_13_f.numel(), 1), device=device, dtype=torch.float32)
            cnt_13.index_add_(0, u_13_f, ones_13)
            cnt_13.index_add_(0, a_13_f, ones_13)
            cnt_13.index_add_(0, c_13_f, ones_13)
            ang13_inv_cnt = cnt_13.clamp_min(1.0).reciprocal()

            cos_t0 = vsepr_cos.view(-1).index_select(0, u_13_f).clamp(-1.0, 0.0)
            cos_t0 = torch.where(cos_t0 == 0.0, torch.full_like(cos_t0, -0.333333), cos_t0)
            in_r5_both = (
                (edge_ring_flags[e1_13, 2] > 0)
                & (edge_ring_flags[e2_13, 2] > 0)
                & (edge_ring_flags[e1_13, 3] == 0)
            )
            cos_t0 = torch.where(in_r5_both, torch.full_like(cos_t0, -0.309017), cos_t0)
            ang13_ideal_dist = torch.sqrt(
                (d1_13.square() + d2_13.square() - 2.0 * d1_13 * d2_13 * cos_t0).clamp_min(0.8)
            )

 # 2. All 1-4 dihedral/torsion quadruples (a - u - v - d) across undirected covalent bonds (u, v)
        u_f_c = eb_long * n_max + u_long
        v_f_c = eb_long * n_max + v_long
        sh_c = shift_long
        pos_sh = (
            (sh_c[:, 0] > 0)
            | ((sh_c[:, 0] == 0) & (sh_c[:, 1] > 0))
            | ((sh_c[:, 0] == 0) & (sh_c[:, 1] == 0) & (sh_c[:, 2] > 0))
        )
        undir_cov = cov_dir & ((u_long < v_long) | ((u_long == v_long) & pos_sh))
        e_uv = torch.nonzero(undir_cov, as_tuple=False).squeeze(-1)
        if e_uv.numel() > 0:
            uf_e = u_f_c.index_select(0, e_uv)
            vf_e = v_f_c.index_select(0, e_uv)
            suv_e = sh_c.index_select(0, e_uv)
            grid_i = luts["grid_i"]
            grid_j = luts["grid_j"]
            a_cand = c_nbr_v.index_select(0, uf_e)[:, grid_i]
            d_cand = c_nbr_v.index_select(0, vf_e)[:, grid_j]
            sua_cand = c_nbr_sh.index_select(0, uf_e)[:, grid_i]
            svd_cand = c_nbr_sh.index_select(0, vf_e)[:, grid_j]
            eua_cand = c_nbr_eid.index_select(0, uf_e)[:, grid_i]
            evd_cand = c_nbr_eid.index_select(0, vf_e)[:, grid_j]
            val_ij = c_nbr_val.index_select(0, uf_e)[:, grid_i] & c_nbr_val.index_select(0, vf_e)[:, grid_j]
            not_bt_u = ~((a_cand == vf_e.unsqueeze(1)) & (sua_cand == suv_e.unsqueeze(1)).all(dim=-1))
            not_bt_v = ~((d_cand == uf_e.unsqueeze(1)) & (svd_cand == -suv_e.unsqueeze(1)).all(dim=-1))
            sad_cand = -sua_cand + suv_e.unsqueeze(1) + svd_cand
            not_r3 = ~((a_cand == d_cand) & (sad_cand == 0).all(dim=-1))
            valid_tor = val_ij & not_bt_u & not_bt_v & not_r3
            row_t, col_t = torch.nonzero(valid_tor, as_tuple=True)
            if row_t.numel() > 0:
                e_t = e_uv.index_select(0, row_t)
                uf_t = uf_e.index_select(0, row_t)
                vf_t = vf_e.index_select(0, row_t)
                af_t = a_cand[row_t, col_t]
                df_t = d_cand[row_t, col_t]
                sua_t = sua_cand[row_t, col_t].float()
                suv_t = suv_e.index_select(0, row_t).float()
                svd_t = svd_cand[row_t, col_t].float()
                sad_t = sad_cand[row_t, col_t].float()
                eua_t = eua_cand[row_t, col_t]
                evd_t = evd_cand[row_t, col_t]

                tor14_batch = uf_t // n_max
                tor14_a = af_t % n_max
                tor14_u = uf_t % n_max
                tor14_v = vf_t % n_max
                tor14_d = df_t % n_max
                tor14_sua = sua_t
                tor14_suv = suv_t
                tor14_svd = svd_t
                tor14_sad = sad_t
                tor14_u_flat = uf_t
                tor14_v_flat = vf_t
                tor14_a_flat = af_t
                tor14_d_flat = df_t
                cnt_14 = torch.zeros((flat_atoms, 1), device=device, dtype=torch.float32)
                ones_14 = torch.ones((uf_t.numel(), 1), device=device, dtype=torch.float32)
                cnt_14.index_add_(0, uf_t, ones_14)
                cnt_14.index_add_(0, vf_t, ones_14)
                cnt_14.index_add_(0, af_t, ones_14)
                cnt_14.index_add_(0, df_t, ones_14)
                tor14_inv_cnt = cnt_14.clamp_min(1.0).reciprocal()

                sp2_f = is_planar_sp2.view(-1)
                deg_c_f = c_nbr_val[:flat_atoms].sum(dim=-1)
                et_t = edge_type.index_select(0, e_t)
                res_t = edge_resonance_type.index_select(0, e_t)
                rflags_t = edge_ring_flags.index_select(0, e_t)
                in_any_ring = rflags_t.sum(dim=-1) > 0
                in_r56 = (rflags_t[:, 2] > 0) | (rflags_t[:, 3] > 0)
                deg_u_t = deg_c_f.index_select(0, uf_t)
                deg_v_t = deg_c_f.index_select(0, vf_t)

                tor14_is_planar = (
                    sp2_f.index_select(0, uf_t)
                    & sp2_f.index_select(0, vf_t)
                    & (
                        (et_t == 1)
                        | (res_t >= 2)
                        | in_r56
                        | ((res_t == 1) & ((deg_u_t == 2) | (deg_v_t == 2)))
                    )
                )
                rf_ua = edge_ring_flags.index_select(0, eua_t)
                rf_vd = edge_ring_flags.index_select(0, evd_t)
                in_r56_ua = (rf_ua[:, 2] > 0) | (rf_ua[:, 3] > 0)
                in_r56_vd = (rf_vd[:, 2] > 0) | (rf_vd[:, 3] > 0)
                is_exo_ring_trans = (
                    tor14_is_planar
                    & in_r56
                    & (in_r56_ua ^ in_r56_vd)
                    & (rf_ua[:, :2].sum(dim=-1) == 0)
                    & (rf_vd[:, :2].sum(dim=-1) == 0)
                )
                tor14_is_acyclic_conj = (
                    (
                        tor14_is_planar
                        & (~in_any_ring)
                        & ((deg_u_t == 2) | (deg_v_t == 2))
                    )
                    | is_exo_ring_trans
                )

                deg2_planar = tor14_is_planar & ((deg_u_t == 2) | (deg_v_t == 2))
                deg2_idx = torch.nonzero(deg2_planar, as_tuple=False).squeeze(-1)
                if deg2_idx.numel() > 0:
                    planar_batch = torch.cat((planar_batch, tor14_batch.index_select(0, deg2_idx)), dim=0)
                    planar_u = torch.cat((planar_u, tor14_u.index_select(0, deg2_idx)), dim=0)
                    planar_a = torch.cat((planar_a, tor14_a.index_select(0, deg2_idx)), dim=0)
                    planar_b = torch.cat((planar_b, tor14_v.index_select(0, deg2_idx)), dim=0)
                    planar_c = torch.cat((planar_c, tor14_d.index_select(0, deg2_idx)), dim=0)
                    planar_sa = torch.cat((planar_sa, tor14_sua.index_select(0, deg2_idx)), dim=0)
                    planar_sb = torch.cat((planar_sb, tor14_suv.index_select(0, deg2_idx)), dim=0)
                    planar_sc = torch.cat((planar_sc, (tor14_suv + tor14_svd).index_select(0, deg2_idx)), dim=0)

    result = DeterministicChemistryBatch(
        atom_z=z,
        atom_period=atom_period,
        atom_group=atom_group,
        atom_block=atom_block,
        atom_attached_h=nh,
        atom_charge_idx=charge_idx,
        atom_bond_counts=torch.log1p(bond_counts),
        atom_port_counts=torch.log1p(port_counts),
        atom_total_cn=total_cn,
        atom_comp_dim=comp_dim,
        atom_comp_charge_idx=comp_charge_idx,
        atom_comp_log_size=comp_log_size,
        orbit_site_pg=orbit_site_pg,
        orbit_dof=batch.orbit_dof.long(),
        edge_graph=eb_long,
        edge_src=u_long,
        edge_dst=v_long,
        edge_shift=batch.edge_shift.to(dtype=torch.float32),
        edge_type=edge_type,
        atom_hyb_det=hyb_det,
        atom_lone_pairs=lp_localized,
        atom_smallest_ring=smallest_ring,
        atom_is_aromatic=atom_is_aromatic & valid,
        atom_vsepr_features=atom_vsepr_features,
        atom_ring_counts=atom_ring_counts * valid.unsqueeze(-1).to(dtype=torch.float32),
        edge_resonance_type=edge_resonance_type,
        edge_ring_flags=edge_ring_flags,
        ring6_para_batch=ring6_para_batch,
        ring6_para_src=ring6_para_src,
        ring6_para_dst=ring6_para_dst,
        ring6_para_shift=ring6_para_shift,
        planar_batch=planar_batch,
        planar_u=planar_u,
        planar_a=planar_a,
        planar_b=planar_b,
        planar_c=planar_c,
        planar_sa=planar_sa,
        planar_sb=planar_sb,
        planar_sc=planar_sc,
        atom_bfs_pot=atom_bfs_pot,
        edge_cycle_shift=edge_cycle_shift,
        edge_ideal_dist=edge_ideal_dist,
        ring6_para_ideal_dist=ring6_para_ideal_dist,
        ang13_batch=ang13_batch,
        ang13_u=ang13_u,
        ang13_a=ang13_a,
        ang13_c=ang13_c,
        ang13_sa=ang13_sa,
        ang13_sc=ang13_sc,
        ang13_sac=ang13_sac,
        ang13_ideal_dist=ang13_ideal_dist,
        tor14_batch=tor14_batch,
        tor14_a=tor14_a,
        tor14_u=tor14_u,
        tor14_v=tor14_v,
        tor14_d=tor14_d,
        tor14_sua=tor14_sua,
        tor14_suv=tor14_suv,
        tor14_svd=tor14_svd,
        tor14_sad=tor14_sad,
        tor14_is_planar=tor14_is_planar,
        tor14_is_acyclic_conj=tor14_is_acyclic_conj,
        ang13_u_flat=ang13_u_flat,
        ang13_a_flat=ang13_a_flat,
        ang13_c_flat=ang13_c_flat,
        ang13_inv_cnt=ang13_inv_cnt,
        tor14_u_flat=tor14_u_flat,
        tor14_v_flat=tor14_v_flat,
        tor14_a_flat=tor14_a_flat,
        tor14_d_flat=tor14_d_flat,
        tor14_inv_cnt=tor14_inv_cnt,
        all_formal_charge_known=True,
    )
    batch.cache[DETERMINISTIC_CHEMISTRY_CONTRACT] = result
    return result
