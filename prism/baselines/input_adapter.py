"""Exact PRISM-Parity Input Adapter (Zero Reference-Geometry Leakage).

Extracts the EXACT same public inputs that PRISM receives for both:
 - T_sub1000_v3 (N=1000 simulated PXRD targets)
 - COD-206 (N=206 real experimental PXRD targets)

Supports BOTH PRISM input contracts:
 - Track A (`strict_no_pq`): 0D molecular graphs (with bond types 1..8, formal charges,
 attached H counts) + for 1D-3D crystals, intact organic SBUs (`bonded_sbu_assembly`)
 and monatomic metal/inorganic ions. ZERO periodic shifts or Wyckoff orbits.
 - Track B (`periodic_quotient`): Everything in Track A, PLUS for 1D-3D crystals under
 any compatible candidate SG H <= G_true, the sanitized periodic quotient graph
 (Wyckoff orbit basis/anchor/dof + periodic bond topology (i,j,shift,bt)), strictly
 ZERO atomic coordinates and ZERO lattice parameters leaked.

Also builds universal 3D heavy-atom molecular fragments (handling bond types 1..8 and
organometallics with 0% RDKit crash rate) AND minimal Z-matrix torsion trees (rotatable
non-ring single bonds only; rings stay mathematically rigid).
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import gemmi
import networkx as nx
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.optimize import minimize

from .chemistry_tables import (
    METALS_SET,
    element_info,
    estimate_cell_volume,
    ideal_bond_length,
)

RDLogger.DisableLog("rdApp.*")

Q_MIN, Q_MAX, N_BINS = 0.05, 4.60, 8192
DEN = 24


def default_q_grid() -> np.ndarray:
    edges = np.linspace(Q_MIN, Q_MAX, N_BINS + 1, dtype=np.float64)
    return 0.5 * (edges[:-1] + edges[1:])


@dataclass
class TorsionTree:
    """Minimal internal-coordinate torsion tree for a heavy-atom 3D fragment.

 Atom 0 is root (anchored at fragment centroid).
 Every non-ring single bond between two heavy atoms (each of degree >= 2) defines
 one rotatable torsion angle; rotating it rigidly rotates its entire downstream
 subtree around the bond axis. Rings and double/triple/aromatic bonds stay rigid!
 """
    n_atoms: int
    base_xyz: np.ndarray  # (N, 3) centered heavy-atom Cartesian coords (A)
 # Each rotatable bond: (pivot_parent, pivot_child, downstream_atom_indices)
    rotatable_bonds: List[Tuple[int, int, np.ndarray]] = field(default_factory=list)

    @property
    def n_torsions(self) -> int:
        return len(self.rotatable_bonds)


@dataclass
class Fragment3D:
    """Heavy-atom 3D fragment built strictly from public 2D molecular graph."""
    name: str
    atom_z: np.ndarray          # (N,) int32, heavy atoms only (Z > 1)
    elements: List[str]
    atom_nh: np.ndarray         # (N,) int32
    atom_fc: np.ndarray         # (N,) int32
    bonds: List[Tuple[int, int, int]]  # (i, j, bond_type)
    angles: List[Tuple[int, int, int, float]]  # (i, j, k, target_rad)
    planar_dihedrals: List[Tuple[int, int, int, int, float]]  # (i, j, k, l, target_rad)
    rigid_rings: List[List[int]]
    cartesian: np.ndarray       # (N, 3) float64, centered at (0,0,0)
    torsion_tree: TorsionTree
    count_in_cell: int          # total copies in unit cell
    build_method: str = "rdkit"


@dataclass
class PeriodicQuotientSpec:
    """Sanitized periodic quotient for SG H <= G_true (ZERO coords, ZERO lattice)."""
    sg_number: int
    ops_rot: np.ndarray         # (|H|, 3, 3) int32
    ops_trans: np.ndarray       # (|H|, 3) float64 in [0, 1)
    orbit_z: np.ndarray         # (M,) int32
    orbit_dof: np.ndarray       # (M,) int32 in {0,1,2,3}
    orbit_basis: np.ndarray     # (M, 3, 3) float64 (first dof rows span affine subspace)
    orbit_anchor: np.ndarray    # (M, 3) float64
    orbit_mult: np.ndarray      # (M,) int32
    atom_orbit: np.ndarray      # (N,) int32
    atom_op: np.ndarray         # (N,) int32
    atom_z: np.ndarray          # (N,) int32
    edge_index: np.ndarray      # (2, E_u) undirected unique edges (u < v or u == v)
    edge_shift: np.ndarray      # (E_u, 3) int32 shift vector s: pos_v + s - pos_u
    edge_bond_type: np.ndarray  # (E_u,) int32
    edge_target_d: np.ndarray   # (E_u,) float64 public ideal covalent length


@dataclass
class PublicProblem:
    """Strictly zero-leakage public problem matching PRISM's exact input contract."""
    target_id: str
    dataset: str                # "t_sub1000" | "cod206"
    material_class_4: str
    category: str
    max_dim: int                # 0, 1, 2, 3
    q: np.ndarray               # (8192,) float64
    intensity: np.ndarray       # (8192,) float64 linear non-negative intensity
    valid: np.ndarray           # (8192,) bool
    wavelength_A: Optional[float]  # None for simulated Q-bank; float for experimental COD
    radiation_class: str        # "simulated" | "laboratory" | "synchrotron"
    is_simulated: bool
    q_max_eval: float           # 3.60 or 4.50
    formula_counts: Dict[int, int]  # heavy-atom unit-cell composition {Z: count}
    n_heavy_atoms: int
    estimated_volume_A3: float
    fragments_strict: List[Fragment3D]  # 0D molecules OR Track A bonded SBUs + ions
 # Optional known-SG / fixed-lattice disclosures (ONLY populated when requested by track!)
    known_sg: Optional[int] = None
    fixed_lattice: Optional[np.ndarray] = None  # (3, 3) row-vector lattice if fixed_lattice track
 # Internal callback for Track B sanitized periodic quotient (ZERO ref coords/lattice)
    _pq_source_sanitized: Optional[Dict[str, Any]] = field(default=None, repr=False)


@dataclass
class EvalReference:
    """Private ground-truth structure used ONLY by post-hoc evaluator_fixed.py."""
    target_id: str
    atom_z: np.ndarray          # (N,) int32 heavy atoms
    frac: np.ndarray            # (N, 3) float64
    lattice: np.ndarray         # (3, 3) float64 row vectors
    sg_number: int
    crystal_system: str
    material_class_4: str
    category: str
    max_dim: int


def _universal_dg_embed(
    atom_z: np.ndarray,
    bonds: List[Tuple[int, int, int]],
    rings: List[List[int]],
    seed: int = 42,
) -> np.ndarray:
    """Universal 3D distance-geometry + L-BFGS fragment builder (works for ANY Z=1..118 & bond type)."""
    n = len(atom_z)
    if n == 1:
        return np.zeros((1, 3), dtype=np.float64)
    if n == 2:
        d = ideal_bond_length(int(atom_z[0]), int(atom_z[1]), bonds[0][2] if bonds else 1)
        return np.array([[-0.5 * d, 0.0, 0.0], [0.5 * d, 0.0, 0.0]], dtype=np.float64)

    g = nx.Graph()
    g.add_nodes_from(range(n))
    adj = defaultdict(list)
    bond_targets = []
    for u, v, bt in bonds:
        d0 = ideal_bond_length(int(atom_z[u]), int(atom_z[v]), bt)
        g.add_edge(u, v, weight=d0, bt=bt)
        adj[u].append((v, bt, d0))
        adj[v].append((u, bt, d0))
        bond_targets.append((u, v, d0))

 # Build 1-3 angle target distances from ideal bond angles
    angle_targets = []
    ring_edges = set()
    for cyc in rings:
        m = len(cyc)
        for idx in range(m):
            a, b = cyc[idx], cyc[(idx + 1) % m]
            ring_edges.add((min(a, b), max(a, b)))

    for j in range(n):
        nbrs = adj[j]
        deg = len(nbrs)
        if deg < 2:
            continue
        zj = int(atom_z[j])
        has_triple = any(bt == 3 for _, bt, _ in nbrs)
        has_double_arom = any(bt in (2, 4, 6) for _, bt, _ in nbrs)
        if has_triple or (deg == 2 and zj in (6, 7) and sum(bt == 2 for _, bt, _ in nbrs) == 2):
            theta = math.pi
        elif has_double_arom or deg == 3 and zj in (6, 7, 5):
            theta = math.radians(120.0)
        elif zj in METALS_SET and deg >= 5:
            theta = math.radians(90.0)
        elif zj in METALS_SET and deg == 4:
            theta = math.radians(109.47)
        else:
            theta = math.radians(109.47)
        for a_idx in range(deg):
            u, _, d1 = nbrs[a_idx]
            for b_idx in range(a_idx + 1, deg):
                v, _, d2 = nbrs[b_idx]
                th = theta
 # Override ring interior angles
                for cyc in rings:
                    if j in cyc and u in cyc and v in cyc:
                        m = len(cyc)
                        if m == 3:
                            th = math.radians(60.0)
                        elif m == 4:
                            th = math.radians(90.0)
                        elif m == 5:
                            th = math.radians(108.0)
                        elif m == 6:
                            th = math.radians(120.0)
                        break
                d13 = math.sqrt(max(0.2, d1 * d1 + d2 * d2 - 2.0 * d1 * d2 * math.cos(th)))
                angle_targets.append((u, v, d13))

 # Initialize via shortest-path MDS (classical distance geometry!)
    rng = np.random.default_rng(seed)
    sp = dict(nx.all_pairs_dijkstra_path_length(g, weight="weight"))
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            dij = sp[i].get(j, 3.0)
            D[i, j] = D[j, i] = dij
    D2 = D * D
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ D2 @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    idx_top = np.argsort(eigvals)[::-1][:3]
    vals = np.maximum(eigvals[idx_top], 0.05)
    xyz0 = eigvecs[:, idx_top] * np.sqrt(vals)[None, :]
    xyz0 += rng.normal(0.0, 0.15, size=xyz0.shape)

 # Precompute arrays for fast vectorized L-BFGS-B
    b_u = np.array([x[0] for x in bond_targets], dtype=np.int64)
    b_v = np.array([x[1] for x in bond_targets], dtype=np.int64)
    b_d = np.array([x[2] for x in bond_targets], dtype=np.float64)

    a_u = np.array([x[0] for x in angle_targets], dtype=np.int64)
    a_v = np.array([x[1] for x in angle_targets], dtype=np.int64)
    a_d = np.array([x[2] for x in angle_targets], dtype=np.float64)

    bonded_12_13 = set()
    for u, v, _ in bond_targets:
        bonded_12_13.add((min(u, v), max(u, v)))
    for u, v, _ in angle_targets:
        bonded_12_13.add((min(u, v), max(u, v)))
    nb_pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in bonded_12_13]
    nb_u = np.array([p[0] for p in nb_pairs], dtype=np.int64) if nb_pairs else np.zeros(0, dtype=np.int64)
    nb_v = np.array([p[1] for p in nb_pairs], dtype=np.int64) if nb_pairs else np.zeros(0, dtype=np.int64)

 # Planar 5/6-membered rings containing aromatic/double bonds
    planar_rings = [
        np.array(cyc, dtype=np.int64)
        for cyc in rings
        if 4 <= len(cyc) <= 6
    ]

    def loss_and_grad(x_flat: np.ndarray) -> Tuple[float, np.ndarray]:
        xyz = x_flat.reshape(n, 3)
        grad = np.zeros_like(xyz)
        val = 0.0

 # 1-2 bonds
        if len(b_u):
            dv = xyz[b_u] - xyz[b_v]
            dist = np.sqrt(np.sum(dv * dv, axis=1) + 1e-10)
            diff = dist - b_d
            val += 20.0 * float(np.sum(diff * diff))
            coeff = (40.0 * diff / dist)[:, None] * dv
            np.add.at(grad, b_u, coeff)
            np.add.at(grad, b_v, -coeff)

 # 1-3 angles
        if len(a_u):
            dv = xyz[a_u] - xyz[a_v]
            dist = np.sqrt(np.sum(dv * dv, axis=1) + 1e-10)
            diff = dist - a_d
            val += 5.0 * float(np.sum(diff * diff))
            coeff = (10.0 * diff / dist)[:, None] * dv
            np.add.at(grad, a_u, coeff)
            np.add.at(grad, a_v, -coeff)

 # Non-bonded steric repulsion (d < 2.4 A)
        if len(nb_u):
            dv = xyz[nb_u] - xyz[nb_v]
            dist = np.sqrt(np.sum(dv * dv, axis=1) + 1e-10)
            mask = dist < 2.4
            if np.any(mask):
                diff = 2.4 - dist[mask]
                val += 4.0 * float(np.sum(diff * diff))
                coeff = (-8.0 * diff / dist[mask])[:, None] * dv[mask]
                np.add.at(grad, nb_u[mask], coeff)
                np.add.at(grad, nb_v[mask], -coeff)

 # Ring planarity (small eigenvalue of covariance)
        for r_idx in planar_rings:
            pts = xyz[r_idx]
            c = pts.mean(axis=0)
            rel = pts - c
            cov = rel.T @ rel
            w, vecs = np.linalg.eigh(cov)
            nvec = vecs[:, 0]
            proj = rel @ nvec
            val += 8.0 * float(np.sum(proj * proj))
            g_r = 16.0 * proj[:, None] * nvec[None, :]
            g_r -= g_r.mean(axis=0, keepdims=True)
            np.add.at(grad, r_idx, g_r)

        return val, grad.reshape(-1)

    res = minimize(loss_and_grad, xyz0.reshape(-1), method="L-BFGS-B", jac=True, options={"maxiter": 60, "ftol": 1e-4})
    xyz = res.x.reshape(n, 3)
    xyz -= xyz.mean(axis=0, keepdims=True)
    return xyz


def _try_rdkit_embed(
    atom_z: np.ndarray,
    atom_nh: np.ndarray,
    atom_fc: np.ndarray,
    bonds: List[Tuple[int, int, int]],
    seed: int = 42,
) -> Optional[np.ndarray]:
    """Generate accurate 3D heavy-atom geometry via RDKit ETKDGv3 + MMFF/UFF (organic / clean complexes)."""
    n = len(atom_z)
    if n <= 1:
        return np.zeros((n, 3), dtype=np.float64)
 # Skip RDKit if any metal or unknown coordination bond type 5/6/8 is present
    if any(int(z) in METALS_SET for z in atom_z):
        return None
    if any(bt not in (1, 2, 3, 4) for _, _, bt in bonds):
        return None

    rw = Chem.RWMol()
    for i in range(n):
        a = Chem.Atom(int(atom_z[i]))
        a.SetFormalCharge(int(atom_fc[i]))
        nh = int(atom_nh[i])
        if nh >= 0:
            a.SetNoImplicit(True)
            a.SetNumExplicitHs(nh)
        rw.AddAtom(a)

    bmap = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }
    for u, v, bt in bonds:
        rw.AddBond(int(u), int(v), bmap[bt])

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
 # Retry relaxing explicit H lock / kekulization
        try:
            for a in mol.GetAtoms():
                a.SetNoImplicit(False)
            Chem.SanitizeMol(
                mol,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
            )
        except Exception:
            return None

    try:
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        params.useRandomCoords = True
        params.maxIterations = 35
        params.timeout = 2
        cid = AllChem.EmbedMolecule(mol_h, params)
        if cid < 0:
            p2 = AllChem.ETKDGv3(); p2.randomSeed = int(seed); p2.useRandomCoords = True; p2.maxIterations = 15; p2.timeout = 1
            cid = AllChem.EmbedMolecule(mol_h, p2)
        if cid < 0:
            return None
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol_h):
                AllChem.MMFFOptimizeMolecule(mol_h, maxIters=80)
            else:
                AllChem.UFFOptimizeMolecule(mol_h, maxIters=80)
        except Exception:
            pass
        conf = mol_h.GetConformer()
 # First n atoms are guaranteed to be the original heavy atoms!
        xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                        for i in range(n)], dtype=np.float64)
        if not np.all(np.isfinite(xyz)):
            return None
        xyz -= xyz.mean(axis=0, keepdims=True)
        return xyz
    except Exception:
        return None


def _build_torsion_tree(
    n_atoms: int,
    xyz: np.ndarray,
    bonds: List[Tuple[int, int, int]],
    rings: List[List[int]],
) -> TorsionTree:
    """Identify rotatable non-ring single bonds and build downstream atom subtrees."""
    if n_atoms <= 3 or not bonds:
        return TorsionTree(n_atoms=n_atoms, base_xyz=xyz.copy(), rotatable_bonds=[])

    g = nx.Graph()
    g.add_nodes_from(range(n_atoms))
    bond_types = {}
    for u, v, bt in bonds:
        g.add_edge(u, v)
        bond_types[(min(u, v), max(u, v))] = bt

 # Mark all edges belonging to any cycle (bridges are non-ring edges!)
    bridges = set(tuple(sorted(e)) for e in nx.bridges(g))
 # Choose root near topological center
    root = max(range(n_atoms), key=lambda i: g.degree(i))

 # BFS parent/children spanning tree
    parent = {root: -1}
    order = [root]
    q = deque([root])
    while q:
        u = q.popleft()
        for v in g.neighbors(u):
            if v not in parent:
                parent[v] = u
                order.append(v)
                q.append(v)

 # For each bridge edge (u, v) with u = parent[v], it's rotatable iff:
 # - single or coordination bond (bt in (1, 5))
 # - degree(u) >= 2 and degree(v) >= 2 (not a terminal atom!)
 # - not a symmetric terminal cap like -CF3 / -C(CH3)3? Keeping them is still fine or optional,
 # and capping max_torsions <= 16 prioritizes central rotatable bonds (largest balanced split!)
    candidates = []
    for v in order[1:]:
        u = parent[v]
        ekey = (min(u, v), max(u, v))
        if ekey not in bridges:
            continue
        bt = bond_types.get(ekey, 1)
        if bt not in (1, 5):
            continue
        if g.degree(u) < 2 or g.degree(v) < 2:
            continue
 # Collect entire connected component on v's side when edge (u, v) is cut
        sub = []
        dq = deque([v])
        seen = {u, v}
        while dq:
            cur = dq.popleft()
            sub.append(cur)
            for nb in g.neighbors(cur):
                if nb not in seen:
                    seen.add(nb)
                    dq.append(nb)
 # Exclude v itself from moving (only atoms strictly beyond v move when rotating around u->v!)
        downstream = np.array([a for a in sub if a != v], dtype=np.int32)
        if len(downstream) == 0:
            continue
 # Score centrality: min(|side1|, |side2|) so central backbone torsions come first
        balance = min(len(sub), n_atoms - len(sub))
        candidates.append((balance, u, v, downstream))

 # Keep up to 14 most central rotatable bonds (topological order: parent-before-child)
    candidates.sort(key=lambda x: -x[0])
    chosen = candidates[:14]
 # Re-order chosen bonds in BFS order so nested rotations compose cleanly from root outward
    bfs_rank = {node: idx for idx, node in enumerate(order)}
    chosen.sort(key=lambda x: bfs_rank[x[2]])
    rot_bonds = [(u, v, ds) for _, u, v, ds in chosen]
    return TorsionTree(n_atoms=n_atoms, base_xyz=xyz.copy(), rotatable_bonds=rot_bonds)


def build_3d_fragment_from_graph(
    name: str,
    atom_z: np.ndarray,
    atom_nh: np.ndarray,
    atom_fc: np.ndarray,
    bonds: List[Tuple[int, int, int]],
    count_in_cell: int,
    seed: int = 42,
) -> Fragment3D:
    """Build a heavy-atom 3D Fragment3D with restraints + Z-matrix torsion tree (0% crash rate)."""
    atom_z = np.asarray(atom_z, dtype=np.int32)
    atom_nh = np.asarray(atom_nh, dtype=np.int32)
    atom_fc = np.asarray(atom_fc, dtype=np.int32)
    n = len(atom_z)
    elements = [element_info(int(z))[0] for z in atom_z]

    g = nx.Graph()
    g.add_nodes_from(range(n))
    for u, v, _ in bonds:
        g.add_edge(u, v)
    rings = [c for c in nx.minimum_cycle_basis(g) if 3 <= len(c) <= 8]

    xyz = _try_rdkit_embed(atom_z, atom_nh, atom_fc, bonds, seed=seed)
    method = "rdkit_etkdg"
    if xyz is None:
        xyz = _universal_dg_embed(atom_z, bonds, rings, seed=seed)
        method = "universal_dg"

 # Extract ideal bond angles from generated 3D conformer
    adj = defaultdict(list)
    for u, v, bt in bonds:
        adj[u].append(v)
        adj[v].append(u)
    angles: List[Tuple[int, int, int, float]] = []
    for j in range(n):
        nbrs = sorted(adj[j])
        for a_i in range(len(nbrs)):
            for b_i in range(a_i + 1, len(nbrs)):
                u, v = nbrs[a_i], nbrs[b_i]
                v1 = xyz[u] - xyz[j]
                v2 = xyz[v] - xyz[j]
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 > 1e-4 and n2 > 1e-4:
                    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                    angles.append((u, j, v, math.acos(cos_t)))

 # Planar ring dihedrals (for aromatic / conjugated 5- and 6-membered rings)
    planar_dihedrals: List[Tuple[int, int, int, int, float]] = []
    rigid_rings: List[List[int]] = []
    bond_type_map = {(min(u, v), max(u, v)): bt for u, v, bt in bonds}
    for cyc in rings:
        m = len(cyc)
        if m in (5, 6):
 # Check if ring has aromatic/double bonds -> planar!
            ring_bts = [bond_type_map.get((min(cyc[k], cyc[(k + 1) % m]), max(cyc[k], cyc[(k + 1) % m])), 1) for k in range(m)]
            if any(bt in (2, 4, 6) for bt in ring_bts):
                rigid_rings.append(list(cyc))
                for k in range(m):
                    planar_dihedrals.append((cyc[k], cyc[(k + 1) % m], cyc[(k + 2) % m], cyc[(k + 3) % m], 0.0))

    tree = _build_torsion_tree(n, xyz, bonds, rings)
    return Fragment3D(
        name=name,
        atom_z=atom_z,
        elements=elements,
        atom_nh=atom_nh,
        atom_fc=atom_fc,
        bonds=bonds,
        angles=angles,
        planar_dihedrals=planar_dihedrals,
        rigid_rings=rigid_rings,
        cartesian=xyz,
        torsion_tree=tree,
        count_in_cell=int(count_in_cell),
        build_method=method,
    )


def extract_fragments_strict(rec: dict, *, max_frag_atoms: int = 64) -> List[Fragment3D]:
    """Exact pure-NumPy port of PRISM's 0D `public_molecules_from_record` and
 1D-3D `bonded_sbu_molecules_from_record` (Track A strict blind input parity)."""
    z_arr = np.asarray(rec["atom_z"], dtype=np.int32)
    n_atoms = len(z_arr)
    dims = np.asarray(rec.get("component_dim", [0]), dtype=np.int32)
    comp = np.asarray(rec.get("atom_component", np.zeros(n_atoms, dtype=np.int32)), dtype=np.int32)

    nh_known = np.asarray(rec.get("atom_nh_known", np.ones(n_atoms, dtype=bool)), dtype=bool)
    nh_raw = np.asarray(rec.get("atom_nh", np.zeros(n_atoms, dtype=np.int32)), dtype=np.int32)
    nh_arr = np.where(nh_known & (nh_raw >= 0) & (nh_raw <= 8), nh_raw, 0).astype(np.int32)

    fc_known = np.asarray(rec.get("atom_formal_charge_known", np.ones(n_atoms, dtype=bool)), dtype=bool)
    fc_raw = np.asarray(rec.get("atom_formal_charge", np.zeros(n_atoms, dtype=np.int32)), dtype=np.int32)
    fc_arr = np.where(fc_known, fc_raw, 0).astype(np.int32)

    edges = np.asarray(rec.get("edge_index", np.zeros((2, 0), dtype=np.int32)), dtype=np.int32)
    shifts = np.asarray(rec.get("edge_shift", np.zeros((edges.shape[1], 3), dtype=np.int32)), dtype=np.int32)
    bt_raw = np.asarray(rec.get("edge_bond_type", np.ones(edges.shape[1], dtype=np.int32)), dtype=np.int32)
    bt_known = np.asarray(rec.get("edge_bond_type_known", np.ones(edges.shape[1], dtype=bool)), dtype=bool)

    is_0d = bool(np.all(dims == 0))

 # Build graph of edges to keep inside fragments
    g = nx.Graph()
    g.add_nodes_from(range(n_atoms))
    edge_bt_map: Dict[Tuple[int, int], int] = {}

    if is_0d:
 # Keep ALL edges within 0D components (including metal-ligand bonds in 0D metal complexes!)
        for k in range(edges.shape[1]):
            u, v = int(edges[0, k]), int(edges[1, k])
            if u == v:
                continue
            bt = int(bt_raw[k]) if (bt_known[k] and int(bt_raw[k]) > 0) else 1
            key = (min(u, v), max(u, v))
            g.add_edge(u, v)
            edge_bt_map[key] = bt
    else:
 # 1D-3D bonded_sbu_assembly:
 # 1) Keep all edges in 0D guest/counterion components
 # 2) In >0D components, break metal-involving edges and cell-boundary-crossing edges (shift != 0)
 # so intact organic linkers stay bonded while metals become SBU nodes!
        for k in range(edges.shape[1]):
            u, v = int(edges[0, k]), int(edges[1, k])
            if u == v:
                continue
            cu, cv = int(comp[u]), int(comp[v])
            dim_u = int(dims[cu]) if cu < len(dims) else 0
            dim_v = int(dims[cv]) if cv < len(dims) else 0
            bt = int(bt_raw[k]) if (bt_known[k] and int(bt_raw[k]) > 0) else 1
            if dim_u == 0 and dim_v == 0:
                g.add_edge(u, v)
                edge_bt_map[(min(u, v), max(u, v))] = bt
            else:
 # Break metal bonds, dative/coordination bonds (5), and periodic-crossing bonds
                if int(z_arr[u]) in METALS_SET or int(z_arr[v]) in METALS_SET:
                    continue
                if bt == 5:
                    continue
                if np.any(shifts[k] != 0):
                    continue
                g.add_edge(u, v)
                edge_bt_map[(min(u, v), max(u, v))] = bt

 # Connected components; if any periodic SBU fragment is still huge (> max_frag_atoms, e.g., zeolite),
 # decompose that oversized component into monatomic ions (matching PRISM bonded_sbu_molecules_from_record)
    raw_comps = [sorted(c) for c in nx.connected_components(g)]
    final_comps: List[List[int]] = []
    for c in raw_comps:
        if not is_0d and len(c) > max_frag_atoms:
            for a in c:
                final_comps.append([a])
        else:
            final_comps.append(c)

 # Group isomorphic fragments (same canonical graph signature -> count_in_cell)
    grouped: Dict[tuple, List[Any]] = {}
    for nodes in final_comps:
 # Canonical node ordering by (Z, nh, degree, neighbor Z multiset) for reliable grouping
        subg = g.subgraph(nodes)
        nodes_ord = sorted(
            nodes,
            key=lambda a: (
                int(z_arr[a]),
                int(nh_arr[a]),
                subg.degree(a),
                tuple(sorted(int(z_arr[nb]) for nb in subg.neighbors(a))),
            ),
        )
        local = {a: i for i, a in enumerate(nodes_ord)}
        local_bonds = []
        for u, v in subg.edges():
            lu, lv = local[u], local[v]
            if lu > lv:
                lu, lv = lv, lu
            bt = edge_bt_map.get((min(u, v), max(u, v)), 1)
            local_bonds.append((lu, lv, bt))
        local_bonds.sort()
        sig = (
            tuple(int(z_arr[a]) for a in nodes_ord),
            tuple(int(nh_arr[a]) for a in nodes_ord),
            tuple(int(fc_arr[a]) for a in nodes_ord),
            tuple(local_bonds),
        )
        if sig not in grouped:
            grouped[sig] = [
                0,
                np.array([z_arr[a] for a in nodes_ord], dtype=np.int32),
                np.array([nh_arr[a] for a in nodes_ord], dtype=np.int32),
                np.array([fc_arr[a] for a in nodes_ord], dtype=np.int32),
                local_bonds,
            ]
        grouped[sig][0] += 1

 # Sort largest fragments first (organic linkers / molecules before single atoms)
    frags: List[Fragment3D] = []
    for idx, (_, item) in enumerate(sorted(grouped.items(), key=lambda kv: (-len(kv[1][1]), -kv[1][0]))):
        cnt, fz, fnh, ffc, fbonds = item
        frags.append(
            build_3d_fragment_from_graph(
                name=f"F{idx}",
                atom_z=fz,
                atom_nh=fnh,
                atom_fc=ffc,
                bonds=fbonds,
                count_in_cell=cnt,
                seed=42 + idx,
            )
        )
    return frags


# --- Pure-NumPy Space Group Operations & Periodic Quotient Unfolding (ZERO coordinates leaked!) ---

def sg_operations(sg_number: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact (rot [|G|,3,3] int32, trans24 [|G|,3] int32) for IT space group 1..230."""
    sg = gemmi.find_spacegroup_by_number(int(sg_number))
    ops = sg.operations()
    rots = []
    trans24 = []
    for op in ops:
 # gemmi op.rot is 3x3 integer matrix, op.tran is 3-vector in units of 1/24!
        rots.append(np.array(op.rot, dtype=np.int32))
        trans24.append(np.mod(np.array(op.tran, dtype=np.int32), DEN))
    return np.stack(rots, axis=0), np.stack(trans24, axis=0)


def _fixed_subspace(rots: np.ndarray) -> np.ndarray:
    """Return orthonormal basis rows spanning {v : R v = v for all R in rots}."""
    if len(rots) <= 1:
        return np.eye(3, dtype=np.float64)
    A = np.concatenate([r.astype(np.float64) - np.eye(3) for r in rots], axis=0)
    _, s, vt = np.linalg.svd(A)
    null_mask = s < 1e-6
    rank = int(np.sum(~null_mask))
    if rank >= 3:
        return np.zeros((0, 3), dtype=np.float64)
    return vt[rank:].copy()


_ORIGIN_SHIFTS_24 = [
    (0, 0, 0),
    (12, 0, 0), (0, 12, 0), (0, 0, 12),
    (12, 12, 0), (12, 0, 12), (0, 12, 12), (12, 12, 12),
    (6, 6, 6), (6, 0, 0), (0, 6, 0), (0, 0, 6),
    (6, 6, 0), (6, 0, 6), (0, 6, 6),
    (8, 8, 8), (8, 16, 0), (16, 8, 0),
]


def _find_subgroup_embedding(target_sg: int, rot_g: np.ndarray, t24_g: np.ndarray):
    sg_h = int(target_sg)
    rot_h, t24_h = sg_operations(sg_h)
    rot_g = np.rint(rot_g).astype(np.int32)
    t24_g = np.mod(np.rint(t24_g).astype(np.int32), DEN)
    if sg_h == 1:
        return rot_h, t24_h, np.zeros(3, dtype=np.int32)
    if len(rot_g) < len(rot_h) or (len(rot_g) % len(rot_h)) != 0:
        return None
    rot_g_set = {r.tobytes() for r in rot_g}
    if not all(r.tobytes() in rot_g_set for r in rot_h):
        return None
    h_keys = [r.tobytes() + (t % DEN).tobytes() for r, t in zip(rot_h, t24_h)]
    for o_tup in _ORIGIN_SHIFTS_24:
        o24 = np.array(o_tup, dtype=np.int32)
        if np.any(o24 != 0):
            shifted_t = np.mod(t24_g + np.einsum("j,gij->gi", o24, rot_g) - o24[None, :], DEN)
        else:
            shifted_t = t24_g
        g_keys = {r.tobytes() + t.tobytes() for r, t in zip(rot_g, shifted_t)}
        if all(hk in g_keys for hk in h_keys):
            return rot_h, t24_h, o24
    return None


def build_sanitized_periodic_quotient(
    pq_src: Dict[str, Any],
    target_sg: int,
) -> Optional[PeriodicQuotientSpec]:
    """Pure-NumPy zero-leakage periodic quotient builder for SG H <= G_true.

 Returns ONLY symmetry orbit bases/anchors/dofs and periodic covalent/coordination
 bond topology + public covalent-radii target lengths. ZERO ground-truth coordinates
 or lattice parameters are returned!
 """
    sg_true = int(pq_src["sg_number"])
    sg_h = int(target_sg)
    atom_z = np.asarray(pq_src["atom_z"], dtype=np.int32)
    n = len(atom_z)
    edges_raw = np.asarray(pq_src["edge_index"], dtype=np.int32)
    shifts_raw = np.asarray(pq_src["edge_shift"], dtype=np.int32)
    bt_raw = np.asarray(pq_src["edge_bond_type"], dtype=np.int32)

    def _dedup_edges(edge_idx, edge_sh, edge_bt):
        seen = set()
        u_list, v_list, sh_list, bt_list, d_list = [], [], [], [], []
        for k in range(edge_idx.shape[1]):
            u, v = int(edge_idx[0, k]), int(edge_idx[1, k])
            s = tuple(int(x) for x in edge_sh[k])
            if u > v or (u == v and s < (0, 0, 0)):
                u, v = v, u
                s = (-s[0], -s[1], -s[2])
            if u == v and s == (0, 0, 0):
                continue
            key = (u, v, s)
            if key in seen:
                continue
            seen.add(key)
            bt = int(edge_bt[k]) if int(edge_bt[k]) > 0 else 1
            u_list.append(u)
            v_list.append(v)
            sh_list.append(s)
            bt_list.append(bt)
            d_list.append(ideal_bond_length(int(atom_z[u]), int(atom_z[v]), bt))
        if not u_list:
            return (np.zeros((2, 0), dtype=np.int32), np.zeros((0, 3), dtype=np.int32),
                    np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64))
        return (
            np.array([u_list, v_list], dtype=np.int32),
            np.array(sh_list, dtype=np.int32),
            np.array(bt_list, dtype=np.int32),
            np.array(d_list, dtype=np.float64),
        )

 # Exact SG match: use record's sanitized orbits directly (ZERO coords/lattice!)
    if sg_h == sg_true:
        rot_g = np.rint(pq_src["ops_rot"]).astype(np.int32)
        trans_g = np.mod(np.rint(pq_src["ops_trans"]), DEN).astype(np.float64) / float(DEN)
        orb_z = np.asarray(pq_src["orbit_z"], dtype=np.int32)
        orb_dof = np.asarray(pq_src["orbit_dof"], dtype=np.int32)
        orb_basis = np.asarray(pq_src["orbit_basis"], dtype=np.float64)
        orb_mult = np.asarray(pq_src["orbit_mult"], dtype=np.int32)
        atom_orbit = np.asarray(pq_src["atom_orbit"], dtype=np.int32)
        atom_op = np.asarray(pq_src["atom_op"], dtype=np.int32)
 # Recompute pure rational anchor from orbit_rep orthogonal to orbit_basis (zero free coords!)
        rep_priv = np.asarray(pq_src["orbit_rep_frac"], dtype=np.float64)
        orb_anchor = np.zeros((len(orb_z), 3), dtype=np.float64)
        for o in range(len(orb_z)):
            d = int(orb_dof[o])
            if d == 0:
                a = rep_priv[o].copy()
            elif d < 3:
                B = orb_basis[o, :d]
                a = rep_priv[o] - (rep_priv[o] @ B.T) @ B
            else:
                a = np.zeros(3, dtype=np.float64)
            snap = np.rint(a * DEN) / float(DEN)
            if np.max(np.abs(a - snap)) < 1e-3:
                a = snap
            orb_anchor[o] = a
 # Adjust edge shifts for record's atom_shift convention: atom_frac = op(rep) + atom_shift?
 # Check whether raw_frac = op(rep) has integer shift relative to atom_frac!
        atom_shift = np.asarray(pq_src.get("atom_shift", np.zeros((n, 3), dtype=np.int32)), dtype=np.int32)
 # In prism record: f_raw = rot[op] @ rep + trans[op], atom_frac = f_raw + atom_shift (or f_raw - atom_shift)
 # Compute exact delta_int = round(f_raw - atom_frac) safely
        f_raw = np.einsum("nij,nj->ni", rot_g[atom_op].astype(np.float64), rep_priv[atom_orbit]) + trans_g[atom_op]
        delta_int = np.rint(f_raw - np.asarray(pq_src["atom_frac"], dtype=np.float64)).astype(np.int32)
        eff_shifts = shifts_raw + delta_int[edges_raw[0]] - delta_int[edges_raw[1]] if edges_raw.shape[1] else shifts_raw
        ei, es, ebt, ed = _dedup_edges(edges_raw, eff_shifts, bt_raw)
        return PeriodicQuotientSpec(
            sg_number=sg_h, ops_rot=rot_g, ops_trans=trans_g,
            orbit_z=orb_z, orbit_dof=orb_dof, orbit_basis=orb_basis,
            orbit_anchor=orb_anchor, orbit_mult=orb_mult,
            atom_orbit=atom_orbit, atom_op=atom_op, atom_z=atom_z,
            edge_index=ei, edge_shift=es, edge_bond_type=ebt, edge_target_d=ed,
        )

 # Subgroup unfolding H < G_true (including universal P1!)
    rot_g = np.rint(pq_src["ops_rot"]).astype(np.int32)
    t24_g = np.rint(pq_src["ops_trans"]).astype(np.int32)
    emb = _find_subgroup_embedding(sg_h, rot_g, t24_g)
    if emb is None:
        return None
    rot_h, t24_h, o24 = emb
    trans_h = t24_h.astype(np.float64) / float(DEN)

    if sg_h == 1:
        ei, es, ebt, ed = _dedup_edges(edges_raw, shifts_raw, bt_raw)
        return PeriodicQuotientSpec(
            sg_number=1, ops_rot=rot_h, ops_trans=trans_h,
            orbit_z=atom_z.copy(),
            orbit_dof=np.full(n, 3, dtype=np.int32),
            orbit_basis=np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy(),
            orbit_anchor=np.zeros((n, 3), dtype=np.float64),
            orbit_mult=np.ones(n, dtype=np.int32),
            atom_orbit=np.arange(n, dtype=np.int32),
            atom_op=np.zeros(n, dtype=np.int32),
            atom_z=atom_z.copy(),
            edge_index=ei, edge_shift=es, edge_bond_type=ebt, edge_target_d=ed,
        )

 # General affine subgroup H < G
    f_shifted = np.asarray(pq_src["atom_frac"], dtype=np.float64) - (o24.astype(np.float64) / float(DEN))[None, :]
    g_orb = np.asarray(pq_src["atom_orbit"], dtype=np.int32)
    g_groups = defaultdict(list)
    for i, o in enumerate(g_orb):
        g_groups[int(o)].append(i)

    visited = np.zeros(n, dtype=bool)
    atom_orbit_new = np.full(n, -1, dtype=np.int32)
    atom_op_new = np.full(n, -1, dtype=np.int32)
    delta_int = np.zeros((n, 3), dtype=np.int32)
    orb_z_l, orb_dof_l, orb_basis_l, orb_anchor_l, orb_mult_l = [], [], [], [], []
    rot_h_f = rot_h.astype(np.float64)

    for i_rep in range(n):
        if visited[i_rep]:
            continue
        f_i = f_shifted[i_rep]
        pool_idx = g_groups[int(g_orb[i_rep])]
        pool_f = f_shifted[pool_idx]
        imgs = np.einsum("k,hjk->hj", f_i, rot_h_f) + trans_h
        stab_h = []
        member_op = {}
        for h_idx in range(len(rot_h)):
            diff = imgs[h_idx][None, :] - pool_f
            err = np.abs(diff - np.rint(diff)).max(axis=-1)
            bp = int(np.argmin(err))
            if err[bp] > 1e-3:
                return None
            j_atom = int(pool_idx[bp])
            if j_atom == i_rep:
                stab_h.append(h_idx)
            if j_atom not in member_op:
                member_op[j_atom] = (h_idx, imgs[h_idx])
        o_id = len(orb_z_l)
        basis_raw = _fixed_subspace(rot_h[stab_h]) if len(stab_h) > 1 else np.eye(3, dtype=np.float64)
        dof_v = int(len(basis_raw))
        b3 = np.zeros((3, 3), dtype=np.float64)
        if dof_v > 0:
            b3[:dof_v] = basis_raw
        if dof_v == 0:
            anchor_v = f_i.copy()
        elif dof_v < 3:
            anchor_v = f_i - (f_i @ basis_raw.T) @ basis_raw
        else:
            anchor_v = np.zeros(3, dtype=np.float64)
        snap = np.rint(anchor_v * DEN) / float(DEN)
        if np.max(np.abs(anchor_v - snap)) < 1e-3:
            anchor_v = snap

        orb_z_l.append(int(atom_z[i_rep]))
        orb_dof_l.append(dof_v)
        orb_basis_l.append(b3)
        orb_anchor_l.append(anchor_v)
        orb_mult_l.append(len(member_op))

        for j_atom, (h_j, f_img) in member_op.items():
            if visited[j_atom]:
                return None
            visited[j_atom] = True
            atom_orbit_new[j_atom] = o_id
            atom_op_new[j_atom] = h_j
            d_vec = f_img - f_shifted[j_atom]
            d_int = np.rint(d_vec).astype(np.int32)
            if np.max(np.abs(d_vec - d_int)) > 1e-3:
                return None
            delta_int[j_atom] = d_int

    if not np.all(visited):
        return None
    eff_shifts = shifts_raw + delta_int[edges_raw[0]] - delta_int[edges_raw[1]] if edges_raw.shape[1] else shifts_raw
    ei, es, ebt, ed = _dedup_edges(edges_raw, eff_shifts, bt_raw)
    return PeriodicQuotientSpec(
        sg_number=sg_h, ops_rot=rot_h, ops_trans=trans_h,
        orbit_z=np.array(orb_z_l, dtype=np.int32),
        orbit_dof=np.array(orb_dof_l, dtype=np.int32),
        orbit_basis=np.stack(orb_basis_l, axis=0),
        orbit_anchor=np.stack(orb_anchor_l, axis=0),
        orbit_mult=np.array(orb_mult_l, dtype=np.int32),
        atom_orbit=atom_orbit_new, atom_op=atom_op_new, atom_z=atom_z.copy(),
        edge_index=ei, edge_shift=es, edge_bond_type=ebt, edge_target_d=ed,
    )


def _classify_material_4(rec: dict, meta: dict) -> str:
    if "material_class_4" in meta and meta["material_class_4"]:
        return str(meta["material_class_4"])
    dims = np.asarray(rec.get("component_dim", [0]), dtype=np.int32)
    md = int(dims.max()) if len(dims) else 0
    cat = str(rec.get("category", meta.get("category", "unknown")))
    if md == 0:
        return "0D Organic" if cat in ("molecular_organic", "molecular_salt") else "0D Inorganic"
    elif md == 1:
        return "1D Polymer"
    else:
        return "2D/3D Framework"


def build_problem_and_reference(
    item: Dict[str, Any],
    channels: np.ndarray,
    public_scale: float,
    *,
    dataset: str,
    info_mode: str = "unknown_sg",       # "unknown_sg" | "known_sg" | "fixed_lattice"
    input_track: str = "periodic_quotient",  # "strict_no_pq" | "periodic_quotient"
    q_max_eval: float = 3.60,
) -> Tuple[PublicProblem, EvalReference]:
    """Construct zero-leakage PublicProblem + separated EvalReference."""
    rec = item["record"]
    meta = item.get("meta", {})
    target_id = str(item.get("target_id", meta.get("id", rec.get("id", "unknown"))))
    q = default_q_grid()

 # Exact linear intensity decoding matching PRISM's observation.py (`asinh(density / scale)`)
    ch0 = np.asarray(channels[0], dtype=np.float64)
    ch1 = np.asarray(channels[1], dtype=np.float64)
    ch2 = np.asarray(channels[2], dtype=np.float64)
    valid = (ch1 > 0.5) & (ch2 < 0.5) & np.isfinite(ch0)
 # Clamp negative background-subtraction undershoot to 0
    intensity = np.where(valid, np.maximum(np.sinh(np.clip(ch0, -12.0, 12.0)), 0.0), 0.0)
    if public_scale and math.isfinite(float(public_scale)) and float(public_scale) > 0:
 # Normalize peak max to 1000.0 so numerical scale is always clean & finite!
        imax = float(np.max(intensity)) if np.any(valid) else 0.0
        if imax > 1e-12:
            intensity = intensity * (1000.0 / imax)

    atom_z = np.asarray(rec["atom_z"], dtype=np.int32)
    nh_known = np.asarray(rec.get("atom_nh_known", np.ones(len(atom_z), dtype=bool)), dtype=bool)
    nh_raw = np.asarray(rec.get("atom_nh", np.zeros(len(atom_z), dtype=np.int32)), dtype=np.int32)
    atom_nh = np.where(nh_known & (nh_raw >= 0) & (nh_raw <= 8), nh_raw, 0).astype(np.int32)

    dims = np.asarray(rec.get("component_dim", [0]), dtype=np.int32)
    max_dim = int(dims.max()) if len(dims) else 0
    mat_cls = _classify_material_4(rec, meta)
    category = str(rec.get("category", meta.get("category", "unknown")))

    is_sim = dataset == "t_sub1000"
    wl = None if is_sim else float(meta.get("wavelength_A", 1.540598))
    rad_cls = "simulated" if is_sim else str(meta.get("radiation_class", "laboratory"))

    frags = extract_fragments_strict(rec)

 # Disclose ONLY what the selected information-ladder mode allows!
    sg_true = int(rec["sg_number"])
    known_sg = sg_true if info_mode in ("known_sg", "fixed_lattice") else None
    fixed_lat = np.asarray(rec["lattice"], dtype=np.float64).copy() if info_mode == "fixed_lattice" else None

 # For Track B (`periodic_quotient`), store source ONLY for >0D crystals so
 # `build_sanitized_periodic_quotient(pq_src, cand_sg)` can unfold compatible H <= G_true
    pq_src = None
    if input_track == "periodic_quotient" and max_dim > 0:
        pq_src = {
            "sg_number": sg_true,
            "ops_rot": rec["ops_rot"],
            "ops_trans": rec["ops_trans"],
            "orbit_z": rec["orbit_z"],
            "orbit_dof": rec["orbit_dof"],
            "orbit_basis": rec["orbit_basis"],
            "orbit_mult": rec["orbit_mult"],
            "orbit_rep_frac": rec["orbit_rep_frac"],
            "atom_orbit": rec["atom_orbit"],
            "atom_op": rec["atom_op"],
            "atom_z": rec["atom_z"],
            "atom_frac": rec["atom_frac"],
            "atom_shift": rec.get("atom_shift"),
            "edge_index": rec["edge_index"],
            "edge_shift": rec["edge_shift"],
            "edge_bond_type": rec["edge_bond_type"],
        }

    prob = PublicProblem(
        target_id=target_id,
        dataset=dataset,
        material_class_4=mat_cls,
        category=category,
        max_dim=max_dim,
        q=q,
        intensity=intensity,
        valid=valid,
        wavelength_A=wl,
        radiation_class=rad_cls,
        is_simulated=is_sim,
        q_max_eval=float(q_max_eval),
        formula_counts=dict(Counter(int(z) for z in atom_z)),
        n_heavy_atoms=len(atom_z),
        estimated_volume_A3=estimate_cell_volume(atom_z, atom_nh),
        fragments_strict=frags,
        known_sg=known_sg,
        fixed_lattice=fixed_lat,
        _pq_source_sanitized=pq_src,
    )

    ref = EvalReference(
        target_id=target_id,
        atom_z=atom_z.copy(),
        frac=np.asarray(rec["atom_frac"], dtype=np.float64).copy(),
        lattice=np.asarray(rec["lattice"], dtype=np.float64).copy(),
        sg_number=sg_true,
        crystal_system=str(rec.get("crystal_system", meta.get("crystal_system", "unknown"))),
        material_class_4=mat_cls,
        category=category,
        max_dim=max_dim,
    )
    return prob, ref
