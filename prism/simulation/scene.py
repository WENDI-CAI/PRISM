"""Structure-defined finite configurations and label-preserving mean strain.

No operation selects a recipe from a material-family label. Finite configurations
are unrelaxed reference ensembles, not a defect thermodynamics model.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
import math
import numpy as np
import torch

from .contracts import CrystalStructure, LatentScene, Microstructure, Phase, SimulationConfig


@dataclass
class FiniteConfiguration:
    cart_A: np.ndarray
    atomic_numbers: np.ndarray
    hydrogen_counts: np.ndarray
    source_atom: np.ndarray
    provenance: dict


def _numpy(value, dtype=None):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def atomic_masses(atomic_numbers) -> np.ndarray:
    """Natural-isotope masses in atomic mass units (gemmi's element table)."""
    import gemmi
    z = _numpy(atomic_numbers, np.int64)
    if np.any((z < 1) | (z > 118)):
        raise ValueError("atomic numbers must be in 1..118")
    return np.array([gemmi.Element(int(item)).weight for item in z], dtype=np.float64)


def mass_amu(atomic_numbers, hydrogen_counts=None, occupancy=None) -> float:
    z = _numpy(atomic_numbers, np.int64)
    h = np.zeros(len(z)) if hydrogen_counts is None else _numpy(hydrogen_counts, np.float64)
    o = np.ones(len(z)) if occupancy is None else _numpy(occupancy, np.float64)
    if h.shape != z.shape or o.shape != z.shape or not np.isfinite(h).all() or not np.isfinite(o).all():
        raise ValueError("invalid hydrogen/occupancy arrays")
    if np.any(h < 0) or np.any((o < 0) | (o > 1)):
        raise ValueError("invalid hydrogen counts or occupancy")
    masses = atomic_masses(z) + h * atomic_masses(np.array([1]))[0]
    return float(np.dot(o, masses))


def apply_mean_strain(structure: CrystalStructure, strain) -> CrystalStructure:
    """Apply a symmetric Cartesian mean strain to both cell and target geometry."""
    structure.validate()
    e = torch.as_tensor(strain, device=structure.lattice.device, dtype=structure.lattice.dtype)
    if e.shape != (3, 3) or not torch.isfinite(e).all() or not torch.allclose(e, e.T, atol=1e-8, rtol=1e-6):
        raise ValueError("mean strain must be a finite symmetric 3x3 tensor")
    deformation = torch.eye(3, device=e.device, dtype=e.dtype) + e
    if bool((torch.linalg.eigvalsh(deformation.double()) <= 0).any()):
        raise ValueError("mean strain collapses or inverts the cell")
    new_lattice = structure.lattice @ deformation
 # Fractional coordinates stay fixed. Keep the declared symmetry only when
 # the transformed metric still obeys its explicit operations (or for a
 # scalar dilation); otherwise the full-cell representation becomes P1.
    isotropic = torch.allclose(e, torch.eye(3, device=e.device, dtype=e.dtype) * torch.trace(e) / 3,
                               atol=1e-8, rtol=1e-6)
    preserves = bool(isotropic) or structure.spacegroup == 1
    if structure.ops_rot is not None:
        rotations = structure.ops_rot.to(new_lattice.device, new_lattice.dtype)
        metric = new_lattice @ new_lattice.T
        transformed = rotations.transpose(-1, -2) @ metric @ rotations
        preserves = torch.allclose(transformed, metric.expand_as(transformed), atol=1e-6, rtol=1e-5)
 # A geometry transform invalidates the identity of the materialized record.
 # A replay may only bind this transformed structure after a new audited
 # record has been materialized and assigned its own content digest.
    fields = {"lattice": new_lattice, "chemical_record_digest": ""}
    if not preserves:
        fields.update(spacegroup=1,
                      ops_rot=torch.eye(3, device=e.device, dtype=torch.long)[None],
                      ops_trans24=torch.zeros((1,3), device=e.device, dtype=torch.long))
    return replace(structure, **fields).validate()


def apply_mean_strain_to_scene(scene: LatentScene, strain, phase_indices=None) -> LatentScene:
    """Update selected phase structures and the unique periodic target together.

 General strain can lower crystal symmetry. This operation consequently
 resets SG to P1 unless the caller supplied a symmetry-compatible strain.
 """
    scene.validate()
    selected = set(range(len(scene.phases))) if phase_indices is None else set(phase_indices)
    if any(not isinstance(i, int) or i < 0 or i >= len(scene.phases) for i in selected):
        raise ValueError("invalid strained phase index")
    target_indices = [i for i, p in enumerate(scene.phases) if p.is_target and p.mass_fraction > 0]
    if scene.target.ambiguous and any(i in selected for i in target_indices):
        raise ValueError("ambiguous target strain requires an explicitly updated alternative set")
    phases = []
    changed_target = None
    for i, phase in enumerate(scene.phases):
        if i not in selected:
            phases.append(phase)
            continue
        st = apply_mean_strain(phase.structure, strain)
        phases.append(replace(phase, structure=st))
        if phase.is_target and phase.mass_fraction > 0:
            if changed_target is not None:
                raise ValueError("multiple target phases need explicit target selection")
            changed_target = st
    target = scene.target if changed_target is None else replace(scene.target, structure=changed_target)
    provenance = dict(
        scene.provenance, mean_strain_applied=True, target_updated=changed_target is not None,
        target_transform="mean_strain" if changed_target is not None else scene.provenance.get("target_transform", "identity"),
    )
    return replace(scene, phases=tuple(phases), target=target, provenance=provenance).validate()


def validate_microstructure(micro: Microstructure) -> None:
    lengths = np.asarray(micro.domain_lengths_A, dtype=np.float64)
    strain = np.asarray(micro.microstrain, dtype=np.float64)
    if lengths.shape != (3,) or np.any(np.isnan(lengths)) or np.any(lengths <= 0):
        raise ValueError("domain lengths must be positive (infinity means no analytic size broadening)")
    if strain.shape != (3,) or not np.isfinite(strain).all() or np.any(strain < 0):
        raise ValueError("microstrain must contain three finite nonnegative RMS values")
    for name in ("biso_A2", "displacement_rms_A", "domain_translation_std_A"):
        if not math.isfinite(getattr(micro, name)) or getattr(micro, name) < 0:
            raise ValueError(name + " must be finite and nonnegative")
    if not math.isfinite(micro.correlation_length_A) or micro.correlation_length_A <= 0:
        raise ValueError("correlation length must be positive")
    if not math.isfinite(micro.texture_r) or micro.texture_r <= 0:
        raise ValueError("texture ratio must be positive")
    axis = np.asarray(micro.texture_axis_hkl, dtype=np.float64)
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
        raise ValueError("texture axis must be finite and nonzero")
    if micro.ensemble_size < 1 or int(micro.ensemble_size) != micro.ensemble_size:
        raise ValueError("ensemble_size must be a positive integer")


def _protected_edges(structure, translations, source_indices):
    if structure.edge_index is None:
        raise ValueError("domain translations require an explicit protected bond graph")
    edges = _numpy(structure.edge_index, np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("edge_index must have shape [2,E]")
    shifts = np.zeros((edges.shape[1], 3), dtype=np.int64) if structure.edge_shift is None else _numpy(structure.edge_shift, np.int64)
    if shifts.shape != (edges.shape[1], 3):
        raise ValueError("edge_shift must have shape [E,3]")
    n = len(structure.atomic_numbers)
    if np.any((edges < 0) | (edges >= n)):
        raise ValueError("protected bond index out of range")
 # finite_configurations wraps each atom into the reference cell. Preserve
 # the same physical bonds when the input uses raw, possibly unwrapped frac.
    image = np.floor(_numpy(structure.frac, np.float64)).astype(np.int64)
    shifts = shifts + image[edges[1]] - image[edges[0]]
    lookup = {tuple(t): k for k, t in enumerate(translations)}
    result = []
    for c, t in enumerate(translations):
        for e, (a, b) in enumerate(edges.T):
            other = lookup.get(tuple(t + shifts[e]))
            if other is not None:  # external finite-cluster surface is allowed
                result.append((c * n + int(a), other * n + int(b)))
    return np.asarray(result, dtype=np.int64).reshape(-1, 2)


def _domain_labels(structure, translations, source_indices, requested):
    n = len(source_indices)
    edges = _protected_edges(structure, translations, source_indices)
    if requested is None:
        parent = np.arange(n)
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return int(i)
        for a, b in edges:
            pa, pb = find(a), find(b)
            parent[pb] = pa
        ids = np.array([find(i) for i in range(n)])
    else:
        ids = np.asarray(requested)
        if ids.shape == (len(structure.atomic_numbers),):
            ids = ids[source_indices]
        if ids.shape != (n,) or not np.isfinite(ids).all() or not np.equal(ids, np.round(ids)).all():
            raise ValueError("domain_ids must label base-cell or finite-cluster atoms")
    if len(edges) and np.any(ids[edges[:, 0]] != ids[edges[:, 1]]):
        raise ValueError("domain partition cuts a protected bond")
    _, compact = np.unique(ids, return_inverse=True)
    if len(np.unique(compact)) < 2:
        raise ValueError("no independent bond-preserving domains exist for relative translation")
    return compact


def _correlated_displacement(cart, rms, length, rng, modes=64):
    """Bounded random-Fourier approximation to a Gaussian covariance field."""
    if rms == 0:
        return np.zeros_like(cart)
    k = rng.normal(size=(modes, 3)) / length
    phase = rng.uniform(0, 2 * np.pi, size=modes)
    weights = rng.normal(size=(modes, 3))
    u = math.sqrt(2 / modes) * np.cos(cart @ k.T + phase) @ weights
    u -= u.mean(axis=0, keepdims=True)
 # rms is the per-atom vector RMS, after removal of the translation gauge.
    actual = float(np.sqrt(np.mean(np.sum(u * u, axis=1))))
    if actual <= 1e-14:
        raise ValueError("nonzero internal displacement needs more than one distinguishable site")
    return u * (rms / actual)


def finite_configurations(phase: Phase, config: SimulationConfig, *, seed=None) -> list[FiniteConfiguration]:
    """Construct bounded finite atomic configurations; never silently crop budget.

 Size comes only from explicit repeats. Analytic domain_lengths_A does not
 broaden this backend. Microstrain and static displacements are represented
 once, as paired +/- real configurations. Independent thermal motion is
 accounted analytically in the Debye kernel, not again in this builder.
 """
    st, micro = phase.structure.validate(), phase.microstructure
    validate_microstructure(micro)
    repeats = np.asarray(micro.finite_repeats)
    if repeats.shape != (3,) or not np.equal(repeats, np.round(repeats)).all() or np.any(repeats < 1):
        raise ValueError("finite repeats must be three positive integers")
    n = len(st.atomic_numbers)
    total = n * math.prod(map(int, repeats))
    if total > config.max_scatter_atoms:
        raise ValueError(f"finite configuration requires {total} atoms, budget is {config.max_scatter_atoms}")
    if total < 1:
        raise ValueError("finite configuration must contain atoms")
    count = int(micro.ensemble_size)
    has_displacement = micro.displacement_rms_A > 0 or micro.domain_translation_std_A > 0 or any(micro.microstrain)
    if has_displacement and (count < 2 or count % 2):
        raise ValueError("zero-mean displacement/strain ensembles require an even ensemble_size >= 2")
    rng = np.random.default_rng(config.seed if seed is None else seed)
    translations = np.array(list(itertools.product(*(range(int(r)) for r in repeats))), dtype=np.int64)
    source = np.tile(np.arange(n), len(translations))
    lattice = _numpy(st.lattice, np.float64)
    frac = np.mod(_numpy(st.frac, np.float64), 1.0)
    base = (frac[None, :, :] + translations[:, None, :]).reshape(-1, 3) @ lattice
    base -= base.mean(axis=0, keepdims=True)
    z = _numpy(st.atomic_numbers, np.int64)[source]
    h = np.zeros(total) if st.hydrogen_counts is None else _numpy(st.hydrogen_counts, np.float64)[source]
    occupancy = np.ones(total) if st.occupancy is None else _numpy(st.occupancy, np.float64)[source]
    if np.any(occupancy != 1) and not micro.occupancy_disorder:
        raise ValueError("finite partial occupancy requires explicit occupancy_disorder sampling")
    ids = None
    if micro.domain_translation_std_A > 0:
        ids = _domain_labels(st, translations, source, micro.domain_ids)
    axes = np.linalg.qr(lattice.T)[0].T
    configs = []
    for k in range(count):
        if k % 2 == 0:
            displacement = _correlated_displacement(base, micro.displacement_rms_A, micro.correlation_length_A, rng)
            strain_diagonal = rng.normal(size=3) * np.asarray(micro.microstrain)
            if np.any(np.abs(strain_diagonal) >= 1):
                raise ValueError("sampled strain collapses an antithetic configuration")
            strain = axes.T @ np.diag(strain_diagonal) @ axes
            domain_delta = np.zeros_like(base)
            if ids is not None:
                offsets = rng.normal(size=(ids.max() + 1, 3)) * micro.domain_translation_std_A
                domain_delta = offsets[ids]
                domain_delta -= domain_delta.mean(axis=0, keepdims=True)
        sign = 1 if k % 2 == 0 else -1
        cart = base @ (np.eye(3) + sign * strain) + sign * (displacement + domain_delta)
        selected = rng.random(total) < occupancy if micro.occupancy_disorder else np.ones(total, bool)
        configs.append(FiniteConfiguration(
            cart_A=cart[selected], atomic_numbers=z[selected], hydrogen_counts=h[selected],
            source_atom=source[selected],
            provenance={
                "configuration": k, "unrelaxed_reference_ensemble": True,
                "finite_repeats": tuple(map(int, repeats)), "periodic_images": False,
                "displacement_method": "paired_rff64_zero_mean" if micro.displacement_rms_A else "none",
                "displacement_mean_exact_before_occupancy": bool(has_displacement),
                "occupancy_sampling": "independent_bernoulli" if micro.occupancy_disorder else "none",
                "protected_domains": int(ids.max() + 1) if ids is not None else 0,
                "strain_method": "paired_independent_principal_diagonal",
            },
        ))
    if not any(len(c.atomic_numbers) for c in configs):
        raise ValueError("occupancy ensemble contains no scattering mass")
    return configs
