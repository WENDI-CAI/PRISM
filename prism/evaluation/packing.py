from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from prism.postprocess.geometry.canonical import (
    CanonicalCrystal,
    ComponentImage,
)
from prism.postprocess.geometry.component_topology import (
    ComponentTopology,
    component_isomorphisms,
)
from prism.postprocess.geometry.context import (
    GeometryEvaluationContext,
    build_geometry_context,
)
from prism.postprocess.geometry.periodic import (
    PeriodicSearchBudgetExceeded,
    translations_within_cutoff,
)

_SHELL_NUMERICAL_TOLERANCE_A = 1e-3
PACKING_ALGORITHM_VERSION = "prism-pack-compack-aligned"


@dataclass(frozen=True)
class PackingConfig:
    """Configuration for the licence-free PRISM packing matcher.

 The implementation follows the public COMPACK contract where that contract
 is documented and uses a versioned PAC-family clean-room search elsewhere.
 It must not be described as numerically identical to CCDC COMPACK.
 """

    shell_size: int = 15
    required_matches: int = 15
    molecule_rmsd_tolerance_A: float | None = 2.0
    distance_tolerance_fraction: float = 0.2
    angle_tolerance_deg: float = 20.0
    atom_scope: str = "heavy"
    candidate_multiplier: int = 3
    max_search_radius: int = 3
    refinement_iterations: int = 2
    allow_inversion: bool = True
    ignore_bond_types: bool = True
    require_all_component_types: bool = False
    max_candidate_pool: int = 4096
    max_anchor_types: int | None = None
    dedup_tolerance_A: float = 1e-3
    max_periodic_candidates: int = 262_144
    max_atom_mappings: int = 4_096
    max_seed_hypotheses: int = 16_384
    max_search_states: int = 65_536

    def __post_init__(self) -> None:
        if self.shell_size < 1:
            raise ValueError("shell_size must be positive")
        if not 1 <= self.required_matches <= self.shell_size:
            raise ValueError("required_matches must be in [1, shell_size]")
        if self.molecule_rmsd_tolerance_A is not None and (
            not math.isfinite(self.molecule_rmsd_tolerance_A)
            or self.molecule_rmsd_tolerance_A <= 0
        ):
            raise ValueError("molecule_rmsd_tolerance_A must be positive or None")
        if (
            not math.isfinite(self.distance_tolerance_fraction)
            or self.distance_tolerance_fraction < 0
        ):
            raise ValueError("distance_tolerance_fraction must be non-negative")
        if (
            not math.isfinite(self.angle_tolerance_deg)
            or not 0 <= self.angle_tolerance_deg <= 180
        ):
            raise ValueError("angle_tolerance_deg must be in [0, 180]")
        if self.atom_scope not in {"heavy", "all"}:
            raise ValueError("atom_scope must be 'heavy' or 'all'")
        if type(self.allow_inversion) is not bool:
            raise TypeError("allow_inversion must be a boolean")
        if type(self.ignore_bond_types) is not bool:
            raise TypeError("ignore_bond_types must be a boolean")
        if self.candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be positive")
        if self.max_search_radius < 1:
            raise ValueError("max_search_radius must be positive")
        if self.refinement_iterations < 0:
            raise ValueError("refinement_iterations must be non-negative")
        if self.max_candidate_pool < 1:
            raise ValueError("max_candidate_pool must be positive")
        if self.max_anchor_types is not None and self.max_anchor_types < 1:
            raise ValueError("max_anchor_types must be positive when provided")
        if not math.isfinite(self.dedup_tolerance_A) or self.dedup_tolerance_A <= 0:
            raise ValueError("dedup_tolerance_A must be positive")
        if self.max_periodic_candidates < 1:
            raise ValueError("max_periodic_candidates must be positive")
        if self.max_atom_mappings < 1:
            raise ValueError("max_atom_mappings must be positive")
        if self.max_seed_hypotheses < 1:
            raise ValueError("max_seed_hypotheses must be positive")
        if self.max_search_states < 1:
            raise ValueError("max_search_states must be positive")

    @property
    def cluster_rmsd_threshold_A(self) -> float | None:
        """Canonical name for the legacy configuration field."""

        return self.molecule_rmsd_tolerance_A

    @property
    def allow_artificial_inversion(self) -> bool:
        """Canonical name for the inversion-enabled overlay policy."""

        return self.allow_inversion

    @classmethod
    def oxtal_threshold_profile(cls) -> PackingConfig:
        """Reuse numeric threshold values reported by OXtal/CLARI in SALA-Pack.

 The matcher remains SALA-Pack rather than licensed CCDC COMPACK. In
 particular, sharing threshold values does not imply numerical parity.
 """

        return cls(
            shell_size=15,
            required_matches=8,
            molecule_rmsd_tolerance_A=None,
            distance_tolerance_fraction=0.5,
            angle_tolerance_deg=75.0,
            allow_inversion=True,
            require_all_component_types=False,
        )


@dataclass(frozen=True)
class PackingMoleculeMatch:
    reference_component_id: int
    reference_symop_index: int
    reference_cell_shift: tuple[int, int, int]
    predicted_component_id: int
    predicted_symop_index: int
    predicted_cell_shift: tuple[int, int, int]
    component_type: str
    atom_count: int
    rmsd_A: float
    radial_relative_error: float
    angular_error_deg: float
    matched: bool
    max_interatomic_distance_relative_error: float = math.nan
    max_triangle_angle_error_deg: float = math.nan
    shell_rank: int = -1


@dataclass(frozen=True, slots=True)
class PackingCenterEvaluation:
    """Compact result for one crystallographically independent ASU centre.

 The aggregate :class:`PackingEvaluation` exposes the deterministic best
 centre through its historical scalar fields. Keeping a deliberately
 compact, non-recursive record for every independent reference centre makes
 the reduction auditable without embedding complete evaluation objects
 inside one another.
 """

    reference_center_component_id: int
    reference_center_symop_index: int
    reference_center_unit_shift: tuple[int, int, int]
    status: str
    evaluated: bool
    search_complete: bool
    n_assigned: int
    n_matched: int
    passed: bool | None
    rmsd_assigned_A: float
    rmsd_matched_A: float
    rmsd_full_shell_A: float
    rmsd1_A: float
    rmsd3_A: float
    proper_only_selected_correspondence_rmsd_A: float
    predicted_center_component_id: int | None
    predicted_center_symop_index: int | None
    predicted_center_cell_shift: tuple[int, int, int] | None
    inversion_used: bool
    center_hypotheses_total: int
    center_hypotheses_evaluated: int
    seed_hypotheses_total: int
    seed_hypotheses_evaluated: int
    search_states_explored: int
    candidate_pool_size: int
    candidate_budget: int
    candidate_truncated: bool
    shell_boundary_tie_count: int
    candidate_contact_cutoff_A: float
    max_periodic_candidates: int = 0
    periodic_candidates_consumed: int = 0
    periodic_candidates_truncated: bool = False
    max_atom_mappings: int = 0
    atom_mappings_consumed: int = 0
    atom_mappings_truncated: bool = False
    max_seed_hypotheses: int = 0
    seed_hypotheses_consumed: int = 0
    seed_hypotheses_truncated: bool = False
    max_search_states: int = 0
    search_states_consumed: int = 0
    search_states_truncated: bool = False
    global_rotation: tuple[tuple[float, ...], ...] | None = None
    global_translation_A: tuple[float, ...] | None = None
    search_truncation_reasons: tuple[str, ...] = ()
    failure_reason: str | None = None

    def to_record(self) -> dict[str, Any]:
        """Return a strict-JSON-friendly centre summary."""

        return {
            "reference_center_component_id": self.reference_center_component_id,
            "reference_center_symop_index": self.reference_center_symop_index,
            "reference_center_unit_shift": self.reference_center_unit_shift,
            "status": self.status,
            "evaluated": self.evaluated,
            "search_complete": self.search_complete,
            "n_assigned": self.n_assigned,
            "n_matched": self.n_matched,
            "passed": self.passed,
            "rmsd_assigned_A": self.rmsd_assigned_A,
            "rmsd_matched_A": self.rmsd_matched_A,
            "rmsd_full_shell_A": self.rmsd_full_shell_A,
            "rmsd1_A": self.rmsd1_A,
            "rmsd3_A": self.rmsd3_A,
            "proper_only_selected_correspondence_rmsd_A": (
                self.proper_only_selected_correspondence_rmsd_A
            ),
            "predicted_center_component_id": (self.predicted_center_component_id),
            "predicted_center_symop_index": self.predicted_center_symop_index,
            "predicted_center_cell_shift": self.predicted_center_cell_shift,
            "inversion_used": self.inversion_used,
            "center_hypotheses_total": self.center_hypotheses_total,
            "center_hypotheses_evaluated": self.center_hypotheses_evaluated,
            "seed_hypotheses_total": self.seed_hypotheses_total,
            "seed_hypotheses_evaluated": self.seed_hypotheses_evaluated,
            "search_states_explored": self.search_states_explored,
            "candidate_pool_size": self.candidate_pool_size,
            "candidate_budget": self.candidate_budget,
            "candidate_truncated": self.candidate_truncated,
            "shell_boundary_tie_count": self.shell_boundary_tie_count,
            "candidate_contact_cutoff_A": self.candidate_contact_cutoff_A,
            "max_periodic_candidates": self.max_periodic_candidates,
            "periodic_candidates_consumed": self.periodic_candidates_consumed,
            "periodic_candidates_truncated": self.periodic_candidates_truncated,
            "max_atom_mappings": self.max_atom_mappings,
            "atom_mappings_consumed": self.atom_mappings_consumed,
            "atom_mappings_truncated": self.atom_mappings_truncated,
            "max_seed_hypotheses": self.max_seed_hypotheses,
            "seed_hypotheses_consumed": self.seed_hypotheses_consumed,
            "seed_hypotheses_truncated": self.seed_hypotheses_truncated,
            "max_search_states": self.max_search_states,
            "search_states_consumed": self.search_states_consumed,
            "search_states_truncated": self.search_states_truncated,
            "global_rotation": self.global_rotation,
            "global_translation_A": self.global_translation_A,
            "search_truncation_reasons": self.search_truncation_reasons,
            "failure_reason": self.failure_reason,
        }


@dataclass(frozen=True)
class PackingEvaluation:
    status: str
    atom_scope: str
    molecule_rmsd_tolerance_A: float | None
    distance_tolerance_fraction: float
    angle_tolerance_deg: float
    allow_inversion: bool
    require_all_component_types: bool
    n_requested: int
    n_assigned: int
    n_matched: int
    passed: bool
    rmsd_assigned_A: float
    rmsd_matched_A: float
    rmsd_full_shell_A: float
    molecule_macro_rmsd_A: float
    anchor_component_type: str | None
    anchor_reference_component_id: int | None
    anchor_predicted_component_id: int | None
    inversion_used: bool
    search_complete: bool
    assignment_converged: bool | None
    candidate_pool_size: int
    candidate_budget: int
    candidate_truncated: bool
    candidate_radial_cutoff_A: float
    component_required: dict[str, int]
    component_matched: dict[str, int]
    component_coverage: dict[str, float]
    worst_component_coverage: float
    cluster_rg_reference_A: float
    cluster_rg_predicted_A: float
    cluster_anisotropy_reference: float
    cluster_anisotropy_predicted: float
    molecule_matches: tuple[PackingMoleculeMatch, ...]
    failure_reason: str | None = None
    public_spec_aligned: bool = False
    ignore_bond_types: bool = False
    dedup_tolerance_A: float = math.nan
    alignment_target: str = "legacy_sala_pack"
    shell_definition: str = "typed_single_linkage_contact"
    linkage: str = "single"
    descriptor_backend: str = "centroid_radial_angle"
    search_strategy: str = "iterative_hungarian_refit"
    rmsd1_A: float = math.nan
    rmsd3_A: float = math.nan
    proper_only_selected_correspondence_rmsd_A: float = math.nan
    center_hypotheses_total: int = 0
    center_hypotheses_evaluated: int = 0
    seed_hypotheses_total: int = 0
    seed_hypotheses_evaluated: int = 0
    search_states_explored: int = 0
    shell_boundary_tie_count: int = 0
    candidate_contact_cutoff_A: float = math.nan
    max_periodic_candidates: int = 0
    periodic_candidates_consumed: int = 0
    periodic_candidates_consumed_total: int = 0
    periodic_candidates_truncated: bool = False
    max_atom_mappings: int = 0
    atom_mappings_consumed: int = 0
    atom_mappings_consumed_total: int = 0
    atom_mappings_truncated: bool = False
    max_seed_hypotheses: int = 0
    seed_hypotheses_consumed: int = 0
    seed_hypotheses_consumed_total: int = 0
    seed_hypotheses_truncated: bool = False
    max_search_states: int = 0
    search_states_consumed: int = 0
    search_states_consumed_total: int = 0
    search_states_truncated: bool = False
    global_rotation: tuple[tuple[float, ...], ...] | None = None
    global_translation_A: tuple[float, ...] | None = None
    search_truncation_reasons: tuple[str, ...] = ()
    center_results: tuple[PackingCenterEvaluation, ...] = ()

    @property
    def match_fraction(self) -> float:
        return float(self.n_matched / self.n_requested) if self.n_requested else 0.0

    @property
    def all_component_types_matched(self) -> bool:
        return bool(self.component_required) and all(
            self.component_matched.get(component_type, 0) > 0
            for component_type, required in self.component_required.items()
            if required > 0
        )

    @property
    def packing_pass_strict_15of15(self) -> bool:
        return bool(
            self.n_requested == 15
            and self.n_assigned == 15
            and self.n_matched == 15
            and len(self.molecule_matches) == 15
            and all(match.matched for match in self.molecule_matches)
            and self.search_complete
            and self.passed
            and self.molecule_rmsd_tolerance_A is not None
            and self.rmsd_full_shell_A < self.molecule_rmsd_tolerance_A
            and not self.inversion_used
            and math.isfinite(self.rmsd_full_shell_A)
        )

    @property
    def packing_pass_partial_8of15(self) -> bool:
        """Reuse only the published numeric 8-of-15 count cutoff in SALA-Pack."""

        return bool(
            self.n_requested == 15
            and self.n_assigned >= 8
            and self.n_matched >= 8
            and sum(match.matched for match in self.molecule_matches) >= 8
            and self.search_complete
            and math.isfinite(self.rmsd_matched_A)
        )

    @property
    def packing_pass_typed_partial_8of15(self) -> bool:
        """SALA extension requiring every reference shell type to be represented."""

        return bool(
            self.packing_pass_partial_8of15 and self.all_component_types_matched
        )

    @property
    def independent_center_count(self) -> int:
        return len(self.center_results)

    @property
    def evaluated_center_count(self) -> int:
        return sum(center.evaluated for center in self.center_results)

    @property
    def complete_center_count(self) -> int:
        return sum(center.search_complete for center in self.center_results)

    @property
    def best_reference_center_component_id(self) -> int | None:
        return self.anchor_reference_component_id

    def to_metrics(self, *, prefix: str = "packing") -> dict[str, Any]:
        root = prefix.strip().rstrip(".") or "packing"

        def key(name: str) -> str:
            return f"{root}.{name}"

        passed: bool | None = self.passed if self.search_complete else None
        pass_strict: bool | None = (
            self.packing_pass_strict_15of15 if self.search_complete else None
        )
        pass_partial: bool | None = (
            self.packing_pass_partial_8of15 if self.search_complete else None
        )
        pass_typed_partial: bool | None = (
            self.packing_pass_typed_partial_8of15 if self.search_complete else None
        )

        return {
            key("status"): self.status,
            key("algorithm_version"): PACKING_ALGORITHM_VERSION,
            key("algorithm_name"): "SALA-Pack",
            key("backend"): "sala_pack",
            key("implementation_family"): "pac_progressive_clean_room",
            key("public_spec_aligned"): self.public_spec_aligned,
            key("alignment_target"): self.alignment_target,
            key("shell_definition"): self.shell_definition,
            key("linkage"): self.linkage,
            key("descriptor_backend"): self.descriptor_backend,
            key("search_strategy"): self.search_strategy,
            key("ccdc_compack_equivalent"): False,
            key("ccdc_runtime_used"): False,
            key("numerical_parity_validated"): False,
            key("ccdc_default_chemistry_profile_reproduced"): False,
            key("chemistry_match_deviation"): ("missing_authoritative_hydrogen_counts"),
            key("atom_scope"): self.atom_scope,
            key("molecule_rmsd_tolerance_A"): self.molecule_rmsd_tolerance_A,
            key("cluster_rmsd_threshold_A"): self.molecule_rmsd_tolerance_A,
            key("distance_tolerance_fraction"): self.distance_tolerance_fraction,
            key("angle_tolerance_deg"): self.angle_tolerance_deg,
            key("allow_inversion"): self.allow_inversion,
            key("ignore_bond_types"): self.ignore_bond_types,
            key("dedup_tolerance_A"): self.dedup_tolerance_A,
            key("require_all_component_types"): self.require_all_component_types,
            key("n_requested"): self.n_requested,
            key("n_assigned"): self.n_assigned,
            key("n_matched"): self.n_matched,
            key("match_fraction"): self.match_fraction,
            key("passed"): passed,
            key("pass_strict_15of15"): pass_strict,
            key("pass_partial_8of15"): pass_partial,
            key("pass_typed_partial_8of15"): pass_typed_partial,
            key("rmsd_assigned_A"): self.rmsd_assigned_A,
            key("rmsd_matched_A"): self.rmsd_matched_A,
            key("rmsd_full_shell_A"): self.rmsd_full_shell_A,
            key("molecule_macro_rmsd_A"): self.molecule_macro_rmsd_A,
            key("rmsd1_A"): self.rmsd1_A,
            key("rmsd3_A"): self.rmsd3_A,
            key("proper_only_selected_correspondence_rmsd_A"): (
                self.proper_only_selected_correspondence_rmsd_A
            ),
            key("anchor_component_type"): self.anchor_component_type,
            key("anchor_reference_component_id"): self.anchor_reference_component_id,
            key("anchor_predicted_component_id"): self.anchor_predicted_component_id,
            key("inversion_used"): self.inversion_used,
            key("search_complete"): self.search_complete,
            key("assignment_converged"): self.assignment_converged,
            key("candidate_pool_size"): self.candidate_pool_size,
            key("candidate_budget"): self.candidate_budget,
            key("candidate_truncated"): self.candidate_truncated,
            key("candidate_radial_cutoff_A"): self.candidate_radial_cutoff_A,
            key("candidate_contact_cutoff_A"): self.candidate_contact_cutoff_A,
            key("center_hypotheses_total"): self.center_hypotheses_total,
            key("center_hypotheses_evaluated"): self.center_hypotheses_evaluated,
            key("independent_center_count"): self.independent_center_count,
            key("evaluated_center_count"): self.evaluated_center_count,
            key("complete_center_count"): self.complete_center_count,
            key("best_reference_center_component_id"): (
                self.best_reference_center_component_id
            ),
            key("center_results"): tuple(
                center.to_record() for center in self.center_results
            ),
            key("seed_hypotheses_total"): self.seed_hypotheses_total,
            key("seed_hypotheses_evaluated"): self.seed_hypotheses_evaluated,
            key("search_states_explored"): self.search_states_explored,
            key("shell_boundary_tie_count"): self.shell_boundary_tie_count,
            key("budget_scope"): "per_independent_reference_center",
            key("consumption_scope"): ("maximum_per_center_with_aggregate_total"),
            key("max_periodic_candidates"): self.max_periodic_candidates,
            key("periodic_candidates_consumed"): (self.periodic_candidates_consumed),
            key("periodic_candidates_consumed_total"): (
                self.periodic_candidates_consumed_total
            ),
            key("periodic_candidates_truncated"): (self.periodic_candidates_truncated),
            key("max_atom_mappings"): self.max_atom_mappings,
            key("atom_mappings_consumed"): self.atom_mappings_consumed,
            key("atom_mappings_consumed_total"): (self.atom_mappings_consumed_total),
            key("atom_mappings_truncated"): self.atom_mappings_truncated,
            key("max_seed_hypotheses"): self.max_seed_hypotheses,
            key("seed_hypotheses_consumed"): self.seed_hypotheses_consumed,
            key("seed_hypotheses_consumed_total"): (
                self.seed_hypotheses_consumed_total
            ),
            key("seed_hypotheses_truncated"): self.seed_hypotheses_truncated,
            key("max_search_states"): self.max_search_states,
            key("search_states_consumed"): self.search_states_consumed,
            key("search_states_consumed_total"): (self.search_states_consumed_total),
            key("search_states_truncated"): self.search_states_truncated,
            key("global_rotation"): self.global_rotation,
            key("global_translation_A"): self.global_translation_A,
            key("search_truncation_reasons"): self.search_truncation_reasons,
            key("component_required"): self.component_required,
            key("component_matched"): self.component_matched,
            key("component_coverage"): self.component_coverage,
            key("worst_component_coverage"): self.worst_component_coverage,
            key("all_component_types_matched"): self.all_component_types_matched,
            key("cluster_rg_reference_A"): self.cluster_rg_reference_A,
            key("cluster_rg_predicted_A"): self.cluster_rg_predicted_A,
            key("cluster_anisotropy_reference"): self.cluster_anisotropy_reference,
            key("cluster_anisotropy_predicted"): self.cluster_anisotropy_predicted,
            key("failure_reason"): self.failure_reason,
        }


@dataclass(frozen=True)
class _Assignment:
    reference: ComponentImage
    predicted: ComponentImage
    reference_topology: ComponentTopology
    predicted_topology: ComponentTopology
    predicted_order: tuple[int, ...]


@dataclass(frozen=True)
class _Candidate:
    assignments: tuple[_Assignment, ...]
    rotation: Tensor
    translation: Tensor
    inversion_used: bool
    reference_anchor: ComponentImage
    predicted_anchor: ComponentImage
    reference_cluster: tuple[ComponentImage, ...]
    reference_complete: bool
    predicted_complete: bool
    assignment_converged: bool | None
    candidate_pool_size: int
    candidate_budget: int
    candidate_truncated: bool
    candidate_radial_cutoff_A: float


@dataclass(frozen=True)
class _CandidatePool:
    images: tuple[ComponentImage, ...]
    complete: bool
    truncated: bool
    budget: int
    radial_cutoff_A: float


def _image_key(
    image: ComponentImage,
) -> tuple[int, int, tuple[int, int, int], tuple[int, int, int]]:
    return (
        int(image.component_id),
        int(image.symop_index),
        tuple(int(value) for value in image.unit_shift),
        tuple(int(value) for value in image.supercell_shift),
    )


def _topology_map(crystal: CanonicalCrystal) -> dict[int, ComponentTopology]:
    return {int(topology.component_id): topology for topology in crystal.topologies}


AtomIdentity = tuple[int, int, int, int]


def _atom_identity(asu: Any, atom_index: int) -> AtomIdentity:
    index = int(atom_index)
    charge_mask = bool(torch.as_tensor(asu.atom_charge_mask)[index].item())
    formal_charge = (
        int(torch.as_tensor(asu.atom_formal_charge)[index].item()) if charge_mask else 0
    )
    hybridization = getattr(asu, "hybridization", None)
    return (
        int(torch.as_tensor(asu.atom_types)[index].item()),
        int(charge_mask),
        formal_charge,
        (
            int(torch.as_tensor(hybridization)[index].item())
            if hybridization is not None
            else -1
        ),
    )


def _component_atom_identities(
    asu: Any,
    topologies: Mapping[int, ComponentTopology],
) -> dict[int, tuple[AtomIdentity, ...]]:
    return {
        int(component_id): tuple(
            _atom_identity(asu, atom_index) for atom_index in topology.atom_indices
        )
        for component_id, topology in topologies.items()
    }


def _component_type_map(
    asu: Any,
    topologies: Mapping[int, ComponentTopology],
) -> dict[int, str]:
    """Return stable chemistry-aware component keys for one native artifact.

 ``component_type_id`` is authoritative within SALA's paired PT contract,
 while the topology signature, total component charge, and atom-identity
 multiset make accidental or stale type-id aliases explicit.
 """

    declared_types = torch.as_tensor(asu.component_type_id).detach().cpu().reshape(-1)
    output: dict[int, str] = {}
    identities = _component_atom_identities(asu, topologies)
    for component_id, topology in topologies.items():
        if component_id < 0 or component_id >= int(declared_types.numel()):
            raise ValueError("component_id cannot index component_type_id")
        atom_identity_counts = tuple(sorted(Counter(identities[component_id]).items()))
        output[component_id] = (
            f"component_type_id={int(declared_types[component_id].item())}|"
            f"{topology.signature}|"
            f"component_charge={float(topology.component_formal_charge):.8g}|"
            f"atom_identities={atom_identity_counts!r}"
        )
    return output


def _component_type(
    image: ComponentImage,
    component_types: Mapping[int, str],
) -> str:
    try:
        return component_types[int(image.component_id)]
    except KeyError as exc:
        raise ValueError(
            f"component {int(image.component_id)} has no chemistry-aware type"
        ) from exc


def _compatible_mappings(
    predicted_topology: ComponentTopology,
    reference_topology: ComponentTopology,
    predicted_identities: tuple[AtomIdentity, ...],
    reference_identities: tuple[AtomIdentity, ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(int(value) for value in mapping)
        for mapping in component_isomorphisms(
            predicted_topology,
            reference_topology,
        )
        if all(
            predicted_identities[source] == reference_identities[target]
            for source, target in enumerate(mapping)
        )
    )


def _minimum_component_distance(left: ComponentImage, right: ComponentImage) -> float:
    if left.cart_coords.numel() == 0 or right.cart_coords.numel() == 0:
        return math.inf
    distance = torch.cdist(
        left.cart_coords.detach().cpu().to(torch.float64),
        right.cart_coords.detach().cpu().to(torch.float64),
    ).min()
    return float(distance.item())


def _translated_image(
    image: ComponentImage,
    shift: tuple[int, int, int],
    lattice: Tensor,
) -> ComponentImage:
    shift_frac = torch.tensor(
        shift,
        dtype=torch.float64,
        device=image.frac_coords.device,
    )
    shift_cart = shift_frac @ lattice.to(
        dtype=torch.float64,
        device=image.frac_coords.device,
    )
    return replace(
        image,
        supercell_shift=shift,
        frac_coords=image.frac_coords.to(torch.float64) + shift_frac,
        cart_coords=image.cart_coords.to(torch.float64) + shift_cart,
        centroid_frac=image.centroid_frac.to(torch.float64) + shift_frac,
        centroid_cart=image.centroid_cart.to(torch.float64) + shift_cart,
        central_cell=shift == (0, 0, 0),
    )


def _next_shell_member(
    crystal: CanonicalCrystal,
    selected: tuple[ComponentImage, ...],
    *,
    component_types: Mapping[int, str],
    max_cutoff_expansions: int,
    allowed_types: frozenset[str] | None = None,
) -> tuple[ComponentImage | None, bool]:
    """Return the exact nearest unselected periodic component image.

 At trial contact cutoff ``d``, every image whose atom-contact distance can
 be at most ``d`` is contained inside a centroid ball enlarged by the two
 molecular radii. ``translations_within_cutoff`` enumerates that ball
 exactly for a general triclinic lattice. Therefore, once any candidate is
 observed at contact distance <= ``d``, the best candidate is globally
 complete rather than merely complete inside a cubic translation box.
 """

    selected_keys = {_image_key(image) for image in selected}
    anchor = selected[0]
    shortest_lattice_vector = float(
        torch.linalg.norm(crystal.periodic.reduced_lattice, dim=-1).min().item()
    )
    cutoff_A = max(0.25, 0.05 * shortest_lattice_vector)
    tolerance_A = _SHELL_NUMERICAL_TOLERANCE_A
    for _ in range(max_cutoff_expansions):
        candidates: dict[
            tuple[int, int, tuple[int, int, int], tuple[int, int, int]],
            ComponentImage,
        ] = {}
        for selected_image in selected:
            for base in crystal.unit_components:
                if (
                    allowed_types is not None
                    and _component_type(base, component_types) not in allowed_types
                ):
                    continue
                centroid_cutoff = (
                    cutoff_A
                    + float(selected_image.radius_A)
                    + float(base.radius_A)
                    + tolerance_A
                )
                periodic = translations_within_cutoff(
                    base.centroid_frac.detach().to(torch.float64)
                    - selected_image.centroid_frac.detach().to(torch.float64),
                    crystal.periodic,
                    cutoff_A=centroid_cutoff,
                    tolerance_A=tolerance_A,
                )
                for shift_tensor in periodic.shifts:
                    shift = tuple(int(value) for value in shift_tensor.tolist())
                    image = _translated_image(base, shift, crystal.lattice)
                    key = _image_key(image)
                    if key not in selected_keys:
                        candidates[key] = image

        ranked: list[
            tuple[
                int,
                int,
                tuple[int, int, tuple[int, int, int], tuple[int, int, int]],
                ComponentImage,
            ]
        ] = []
        for key, image in candidates.items():
            link_distance = min(
                _minimum_component_distance(image, selected_image)
                for selected_image in selected
            )
            if link_distance > cutoff_A + tolerance_A:
                continue
            anchor_distance = _minimum_component_distance(image, anchor)
 # Equivalent periodic contacts often differ by float32 noise after
 # a global lattice rotation. Quantized ordering preserves the
 # exact distance test above while making symmetry ties invariant.
            ranking_tolerance_A = _SHELL_NUMERICAL_TOLERANCE_A
            ranked.append(
                (
                    round(link_distance / ranking_tolerance_A),
                    round(anchor_distance / ranking_tolerance_A),
                    key,
                    image,
                )
            )
        if ranked:
            ranked.sort(key=lambda item: item[:3])
            return ranked[0][3], True
        cutoff_A *= 2.0
    return None, False


def _single_linkage_shell(
    crystal: CanonicalCrystal,
    anchor: ComponentImage,
    *,
    component_types: Mapping[int, str],
    shell_size: int,
    max_search_radius: int,
) -> tuple[tuple[ComponentImage, ...], bool]:
    """Grow an exact deterministic contact shell (centre plus neighbours)."""

    selected: list[ComponentImage] = [anchor]
 # The public option is retained as a bounded effort control, not as a
 # cubic-cell completeness assumption. Failure to converge is explicit.
    max_cutoff_expansions = max(16, 8 * int(max_search_radius))
    all_types = sorted(
        {_component_type(image, component_types) for image in crystal.unit_components}
    )
    if len(all_types) > shell_size:
        return tuple(selected), False
    uncovered_types = [
        type_key
        for type_key in all_types
        if type_key != _component_type(anchor, component_types)
    ]
 # Seed every chemical component type before filling the remaining shell.
 # Otherwise a short lattice direction can fill all 15 slots with copies of
 # the anchor type and silently erase a smaller coformer or counterion.
    for type_key in uncovered_types:
        next_image, complete = _next_shell_member(
            crystal,
            tuple(selected),
            component_types=component_types,
            max_cutoff_expansions=max_cutoff_expansions,
            allowed_types=frozenset((type_key,)),
        )
        if not complete or next_image is None:
            return tuple(selected), False
        selected.append(next_image)
    while len(selected) < shell_size:
        next_image, complete = _next_shell_member(
            crystal,
            tuple(selected),
            component_types=component_types,
            max_cutoff_expansions=max_cutoff_expansions,
        )
        if not complete or next_image is None:
            return tuple(selected), False
        selected.append(next_image)
    return tuple(selected), True


def _reference_shell_radii(
    reference_cluster: tuple[ComponentImage, ...],
    reference_anchor: ComponentImage,
) -> tuple[float, ...]:
    anchor = reference_anchor.centroid_cart.detach().cpu().to(torch.float64)
    return tuple(
        float(
            torch.linalg.norm(
                image.centroid_cart.detach().cpu().to(torch.float64) - anchor
            ).item()
        )
        for image in reference_cluster
    )


def _radial_candidate_pool(
    crystal: CanonicalCrystal,
    predicted_anchor: ComponentImage,
    reference_cluster: tuple[ComponentImage, ...],
    reference_anchor: ComponentImage,
    *,
    config: PackingConfig,
) -> _CandidatePool:
    """Enumerate every generated image that could pass the radial packing gate.

 The maximum reference-shell radius defines a complete periodic search
 bound. The pool deliberately does not use the angle gate because the global
 transform changes during assignment/refit; pruning on an earlier transform
 would make a later iteration incomplete. Exceeding the public pool budget or
 the independent integer-box allocation budget makes the search explicitly
 incomplete.
 """

    reference_radii = _reference_shell_radii(
        reference_cluster,
        reference_anchor,
    )
    tolerance_A = _SHELL_NUMERICAL_TOLERANCE_A
    maximum_radius = max(reference_radii, default=0.0)
    radial_cutoff = maximum_radius * (1.0 + float(config.distance_tolerance_fraction))
    search_cutoff = radial_cutoff + tolerance_A
 # The central anchor is fixed by the current hypothesis and does not
 # consume the budget for alternative molecule candidates.
    candidate_budget = max(
        int(config.max_candidate_pool),
        1 + int(config.shell_size) * int(config.candidate_multiplier),
    )
    integer_box_budget = max(262_144, candidate_budget * 128)
    ranked_candidates: dict[
        tuple[int, int, tuple[int, int, int], tuple[int, int, int]],
        tuple[float, ComponentImage],
    ] = {}
    complete = True
    truncated = False

    for base in sorted(crystal.unit_components, key=_image_key):
        delta = base.centroid_frac.detach().to(
            torch.float64
        ) - predicted_anchor.centroid_frac.detach().to(torch.float64)
        try:
            periodic = translations_within_cutoff(
                delta,
                crystal.periodic,
                cutoff_A=search_cutoff,
                tolerance_A=tolerance_A,
                max_candidates=integer_box_budget,
            )
        except PeriodicSearchBudgetExceeded:
            complete = False
            truncated = True
            break
        complete = complete and bool(periodic.complete)
        for shift_tensor, distance_tensor in zip(
            periodic.shifts,
            periodic.distances_A,
        ):
            radial_distance = float(distance_tensor.item())
            can_pass_radial_gate = any(
                (
                    radial_distance <= tolerance_A
                    if reference_radius <= 1.0e-10
                    else abs(radial_distance - reference_radius)
                    <= (
                        reference_radius * float(config.distance_tolerance_fraction)
                        + tolerance_A
                    )
                )
                for reference_radius in reference_radii
            )
            if not can_pass_radial_gate:
                continue
            shift = tuple(int(value) for value in shift_tensor.tolist())
            image = _translated_image(base, shift, crystal.lattice)
            ranked_candidates[_image_key(image)] = (
                radial_distance,
                image,
            )
        if len(ranked_candidates) > candidate_budget:
            truncated = True
            nearest = sorted(
                ranked_candidates.items(),
                key=lambda item: (
                    round(item[1][0] / tolerance_A),
                    item[0],
                ),
            )[:candidate_budget]
            ranked_candidates = dict(nearest)

    ranked = sorted(
        ranked_candidates.items(),
        key=lambda item: (
            round(item[1][0] / tolerance_A),
            item[0],
        ),
    )
    return _CandidatePool(
        images=tuple(item[1][1] for item in ranked),
        complete=bool(complete and not truncated),
        truncated=bool(truncated),
        budget=candidate_budget,
        radial_cutoff_A=float(radial_cutoff),
    )


def _inverse_permutation(mapping: tuple[int, ...]) -> tuple[int, ...]:
    inverse = [-1] * len(mapping)
    for source, target in enumerate(mapping):
        inverse[int(target)] = int(source)
    if any(index < 0 for index in inverse):
        raise ValueError("component mapping is not a permutation")
    return tuple(inverse)


def _fit_rigid(
    moving: Tensor,
    fixed: Tensor,
    *,
    weights: Tensor | None = None,
    allow_inversion: bool = False,
) -> tuple[Tensor, Tensor, bool]:
    """Fit one row-vector rigid transform, proper unless explicitly relaxed."""

    moving = torch.as_tensor(moving, dtype=torch.float64)
    fixed = torch.as_tensor(fixed, dtype=torch.float64)
    if moving.shape != fixed.shape or moving.ndim != 2 or moving.shape[1] != 3:
        raise ValueError("rigid alignment requires matching [N,3] tensors")
    if moving.shape[0] == 0:
        raise ValueError("rigid alignment requires at least one atom")
    if weights is None:
        weights = torch.ones(moving.shape[0], dtype=moving.dtype, device=moving.device)
    weights = torch.as_tensor(weights, dtype=moving.dtype, device=moving.device)
    if weights.shape != (moving.shape[0],):
        raise ValueError("weights must have shape [N]")
    weights = weights / weights.sum().clamp_min(1e-12)
    moving_center = (moving * weights[:, None]).sum(dim=0)
    fixed_center = (fixed * weights[:, None]).sum(dim=0)
    moving_centered = moving - moving_center
    fixed_centered = fixed - fixed_center
    covariance = (moving_centered * weights[:, None]).T @ fixed_centered
    left, _values, right_t = torch.linalg.svd(covariance)
    raw = left @ right_t
    reflected = float(torch.linalg.det(raw).item()) < 0.0
    if reflected and not allow_inversion:
        correction = torch.eye(3, dtype=moving.dtype, device=moving.device)
        correction[-1, -1] = -1.0
        rotation = left @ correction @ right_t
        reflected = False
    else:
        rotation = raw
    translation = fixed_center - moving_center @ rotation
    return rotation, translation, reflected


def _transform(coords: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    return (
        coords.to(dtype=rotation.dtype, device=rotation.device) @ rotation + translation
    )


def _relative_position_errors(
    reference: ComponentImage,
    predicted: ComponentImage,
    reference_anchor: ComponentImage,
    predicted_anchor: ComponentImage,
    rotation: Tensor,
    translation: Tensor,
) -> tuple[float, float]:
    anchor_ref_centroid = (
        reference_anchor.centroid_cart.detach().cpu().to(torch.float64)
    )
    transformed_anchor_pred = _transform(
        predicted_anchor.centroid_cart.detach().cpu().to(torch.float64).view(1, 3),
        rotation,
        translation,
    )[0]
    ref_vector = (
        reference.centroid_cart.detach().cpu().to(torch.float64) - anchor_ref_centroid
    )
    pred_centroid = _transform(
        predicted.centroid_cart.detach().cpu().to(torch.float64).view(1, 3),
        rotation,
        translation,
    )[0]
    pred_vector = pred_centroid - transformed_anchor_pred
    ref_radius = float(torch.linalg.norm(ref_vector).item())
    pred_radius = float(torch.linalg.norm(pred_vector).item())
    if ref_radius <= 1e-10 and pred_radius <= 1e-10:
        return 0.0, 0.0
    if ref_radius <= 1e-10 or pred_radius <= 1e-10:
        return math.inf, math.inf
    radial_error = abs(pred_radius - ref_radius) / ref_radius
    cosine = float(torch.dot(ref_vector, pred_vector).item()) / (
        ref_radius * pred_radius
    )
    angle_error = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    return radial_error, angle_error


def _gate_first_linear_assignment(
    geometric_costs: np.ndarray,
    gate_passes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Maximize gated matches, then minimize total geometric cost.

 A normalized geometric tie-breaker is strictly smaller than the penalty
 for one additional gate failure over the largest possible assignment.
 """

    costs = np.asarray(geometric_costs, dtype=np.float64)
    gates = np.asarray(gate_passes, dtype=np.bool_)
    if costs.ndim != 2 or gates.shape != costs.shape:
        raise ValueError("geometric_costs and gate_passes must have the same 2D shape")
    finite = np.isfinite(costs)
    if not finite.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    assignment_size = min(costs.shape)
    max_cost = float(costs[finite].max(initial=0.0))
    normalized = np.zeros_like(costs)
    normalized[finite] = costs[finite] / (max_cost + 1.0)
    objective = np.full_like(costs, np.inf)
    objective[finite] = normalized[finite] + (
        (~gates[finite]).astype(np.float64) * float(assignment_size + 1)
    )
    return linear_sum_assignment(objective)


def _molecule_rmsd_gate_pass(value: float, config: PackingConfig) -> bool:
    tolerance = config.molecule_rmsd_tolerance_A
    return tolerance is None or value <= tolerance


def _mapping_cost(
    reference: ComponentImage,
    predicted: ComponentImage,
    reference_topology: ComponentTopology,
    predicted_topology: ComponentTopology,
    reference_identities: tuple[AtomIdentity, ...],
    predicted_identities: tuple[AtomIdentity, ...],
    rotation: Tensor,
    translation: Tensor,
) -> tuple[float, tuple[int, ...]]:
    mappings = _compatible_mappings(
        predicted_topology,
        reference_topology,
        predicted_identities,
        reference_identities,
    )
    if not mappings:
        return math.inf, ()
    reference_coords = reference.cart_coords.detach().cpu().to(torch.float64)
    predicted_coords = predicted.cart_coords.detach().cpu().to(torch.float64)
    if predicted_coords.shape != reference_coords.shape:
        return math.inf, ()

    best_value = math.inf
    best_order: tuple[int, ...] = ()
    for mapping in mappings:
        order = _inverse_permutation(tuple(mapping))
        order_tensor = torch.tensor(order, dtype=torch.long)
        candidate = predicted_coords.index_select(0, order_tensor)
        residual = _transform(candidate, rotation, translation) - reference_coords
        value = math.sqrt(
            float(residual.square().sum().item()) / max(1, len(candidate))
        )
        if value < best_value:
            best_value = value
            best_order = order
    return best_value, best_order


def _assign_by_type(
    reference_cluster: tuple[ComponentImage, ...],
    predicted_candidates: tuple[ComponentImage, ...],
    reference_anchor: ComponentImage,
    predicted_anchor: ComponentImage,
    reference_topologies: Mapping[int, ComponentTopology],
    predicted_topologies: Mapping[int, ComponentTopology],
    reference_component_types: Mapping[int, str],
    predicted_component_types: Mapping[int, str],
    reference_atom_identities: Mapping[int, tuple[AtomIdentity, ...]],
    predicted_atom_identities: Mapping[int, tuple[AtomIdentity, ...]],
    config: PackingConfig,
    rotation: Tensor,
    translation: Tensor,
) -> tuple[_Assignment, ...]:
    reference_by_type: dict[str, list[ComponentImage]] = defaultdict(list)
    predicted_by_type: dict[str, list[ComponentImage]] = defaultdict(list)
    for image in reference_cluster:
        reference_by_type[_component_type(image, reference_component_types)].append(
            image
        )
    for image in predicted_candidates:
        predicted_by_type[_component_type(image, predicted_component_types)].append(
            image
        )

    assignments: list[_Assignment] = []
    for type_key, reference_images in sorted(reference_by_type.items()):
        reference_images = sorted(reference_images, key=_image_key)
        predicted_images = sorted(predicted_by_type.get(type_key, []), key=_image_key)
        if not predicted_images:
            continue
        costs = np.full((len(reference_images), len(predicted_images)), np.inf)
        gates = np.zeros((len(reference_images), len(predicted_images)), dtype=np.bool_)
        orders: dict[tuple[int, int], tuple[int, ...]] = {}
        for row, reference in enumerate(reference_images):
            reference_topology = reference_topologies[int(reference.component_id)]
            for column, predicted in enumerate(predicted_images):
                predicted_topology = predicted_topologies[int(predicted.component_id)]
                value, order = _mapping_cost(
                    reference,
                    predicted,
                    reference_topology,
                    predicted_topology,
                    reference_atom_identities[int(reference.component_id)],
                    predicted_atom_identities[int(predicted.component_id)],
                    rotation,
                    translation,
                )
                costs[row, column] = value
                orders[(row, column)] = order
                radial_error, angle_error = _relative_position_errors(
                    reference,
                    predicted,
                    reference_anchor,
                    predicted_anchor,
                    rotation,
                    translation,
                )
                gates[row, column] = bool(
                    math.isfinite(value)
                    and _molecule_rmsd_gate_pass(value, config)
                    and radial_error <= config.distance_tolerance_fraction
                    and angle_error <= config.angle_tolerance_deg
                )
        finite_rows = np.isfinite(costs).any(axis=1)
        finite_columns = np.isfinite(costs).any(axis=0)
        if not finite_rows.any() or not finite_columns.any():
            continue
        row_lookup = np.flatnonzero(finite_rows)
        column_lookup = np.flatnonzero(finite_columns)
        reduced = costs[np.ix_(row_lookup, column_lookup)]
        reduced_gates = gates[np.ix_(row_lookup, column_lookup)]
        rows, columns = _gate_first_linear_assignment(reduced, reduced_gates)
        for reduced_row, reduced_column in zip(rows.tolist(), columns.tolist()):
            row = int(row_lookup[reduced_row])
            column = int(column_lookup[reduced_column])
            if not math.isfinite(float(costs[row, column])):
                continue
            reference = reference_images[row]
            predicted = predicted_images[column]
            assignments.append(
                _Assignment(
                    reference=reference,
                    predicted=predicted,
                    reference_topology=reference_topologies[
                        int(reference.component_id)
                    ],
                    predicted_topology=predicted_topologies[
                        int(predicted.component_id)
                    ],
                    predicted_order=orders[(row, column)],
                )
            )

    reference_order = {
        _image_key(image): index for index, image in enumerate(reference_cluster)
    }
    assignments.sort(
        key=lambda assignment: reference_order[_image_key(assignment.reference)]
    )
    return tuple(assignments)


def _assignment_signature(
    assignments: Iterable[_Assignment],
) -> tuple[
    tuple[
        tuple[int, int, tuple[int, int, int], tuple[int, int, int]],
        tuple[int, int, tuple[int, int, int], tuple[int, int, int]],
        tuple[int, ...],
    ],
    ...,
]:
    """Return the complete discrete identity of an assignment iteration."""

    return tuple(
        sorted(
            (
                _image_key(assignment.reference),
                _image_key(assignment.predicted),
                tuple(int(index) for index in assignment.predicted_order),
            )
            for assignment in assignments
        )
    )


def _refit(
    assignments: Iterable[_Assignment],
    *,
    allow_inversion: bool,
) -> tuple[Tensor, Tensor, bool]:
    moving_parts: list[Tensor] = []
    fixed_parts: list[Tensor] = []
    weight_parts: list[Tensor] = []
    for assignment in assignments:
        moving = (
            assignment.predicted.cart_coords.detach()
            .cpu()
            .to(torch.float64)
            .index_select(0, torch.tensor(assignment.predicted_order, dtype=torch.long))
        )
        fixed = assignment.reference.cart_coords.detach().cpu().to(torch.float64)
        if len(moving) == 0:
            continue
        moving_parts.append(moving)
        fixed_parts.append(fixed)
 # Give each molecule equal leverage; otherwise the largest component
 # silently becomes the only packing metric in a multicomponent solid.
        weight_parts.append(
            torch.full((len(moving),), 1.0 / len(moving), dtype=torch.float64)
        )
    if not moving_parts:
        raise ValueError("packing alignment contains no atoms")
    return _fit_rigid(
        torch.cat(moving_parts, dim=0),
        torch.cat(fixed_parts, dim=0),
        weights=torch.cat(weight_parts, dim=0),
        allow_inversion=allow_inversion,
    )


def _cluster_shape(
    images: Iterable[ComponentImage],
    *,
    rotation: Tensor | None = None,
    translation: Tensor | None = None,
) -> tuple[float, float]:
    centroids: list[Tensor] = []
    for image in images:
        value = image.centroid_cart.detach().cpu().to(torch.float64)
        if rotation is not None and translation is not None:
            value = value @ rotation + translation
        centroids.append(value)
    if not centroids:
        return math.nan, math.nan
    points = torch.stack(centroids)
    centered = points - points.mean(dim=0, keepdim=True)
    rg = math.sqrt(float(centered.square().sum(dim=-1).mean().item()))
    if len(points) < 2:
        return rg, 0.0
    covariance = centered.T @ centered / float(len(points))
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
    maximum = float(eigenvalues[-1].item())
    anisotropy = (
        0.0 if maximum <= 1e-12 else 1.0 - float(eigenvalues[0].item()) / maximum
    )
    return rg, anisotropy


def _empty_evaluation(
    config: PackingConfig,
    *,
    status: str,
    reason: str,
    search_complete: bool = False,
) -> PackingEvaluation:
    return PackingEvaluation(
        status=status,
        atom_scope=config.atom_scope,
        molecule_rmsd_tolerance_A=config.molecule_rmsd_tolerance_A,
        distance_tolerance_fraction=float(config.distance_tolerance_fraction),
        angle_tolerance_deg=float(config.angle_tolerance_deg),
        allow_inversion=bool(config.allow_inversion),
        require_all_component_types=bool(config.require_all_component_types),
        n_requested=config.shell_size,
        n_assigned=0,
        n_matched=0,
        passed=False,
        rmsd_assigned_A=math.nan,
        rmsd_matched_A=math.nan,
        rmsd_full_shell_A=math.nan,
        molecule_macro_rmsd_A=math.nan,
        anchor_component_type=None,
        anchor_reference_component_id=None,
        anchor_predicted_component_id=None,
        inversion_used=False,
        search_complete=search_complete,
        assignment_converged=None,
        candidate_pool_size=0,
        candidate_budget=max(
            int(config.max_candidate_pool),
            1 + int(config.shell_size) * int(config.candidate_multiplier),
        ),
        candidate_truncated=False,
        candidate_radial_cutoff_A=math.nan,
        component_required={},
        component_matched={},
        component_coverage={},
        worst_component_coverage=0.0,
        cluster_rg_reference_A=math.nan,
        cluster_rg_predicted_A=math.nan,
        cluster_anisotropy_reference=math.nan,
        cluster_anisotropy_predicted=math.nan,
        molecule_matches=(),
        failure_reason=reason,
    )


def _evaluate_candidate(
    candidate: _Candidate,
    config: PackingConfig,
    *,
    reference_component_types: Mapping[int, str],
) -> PackingEvaluation:
    assignments = candidate.assignments
    if not assignments:
        return replace(
            _empty_evaluation(
                config,
                status=(
                    "incomplete_search"
                    if candidate.candidate_truncated
                    or not candidate.reference_complete
                    or not candidate.predicted_complete
                    else "no_assignment"
                ),
                reason=(
                    "Generated radial candidate pool exceeded its budget"
                    if candidate.candidate_truncated
                    else "No type-compatible molecule assignment"
                ),
                search_complete=(
                    candidate.reference_complete
                    and candidate.predicted_complete
                    and not candidate.candidate_truncated
                    and candidate.assignment_converged is not False
                ),
            ),
            assignment_converged=candidate.assignment_converged,
            candidate_pool_size=int(candidate.candidate_pool_size),
            candidate_budget=int(candidate.candidate_budget),
            candidate_truncated=bool(candidate.candidate_truncated),
            candidate_radial_cutoff_A=float(candidate.candidate_radial_cutoff_A),
        )

    type_required: Counter[str] = Counter()
    type_matched: Counter[str] = Counter()
    for reference in candidate.reference_cluster:
        type_required[_component_type(reference, reference_component_types)] += 1

    molecule_matches: list[PackingMoleculeMatch] = []
    squared_atom_error = 0.0
    matched_squared_atom_error = 0.0
    assigned_atom_count = 0
    matched_atom_count = 0
    for assignment in assignments:
        predicted_coords = (
            assignment.predicted.cart_coords.detach()
            .cpu()
            .to(torch.float64)
            .index_select(0, torch.tensor(assignment.predicted_order, dtype=torch.long))
        )
        transformed = _transform(
            predicted_coords, candidate.rotation, candidate.translation
        )
        reference_coords = (
            assignment.reference.cart_coords.detach().cpu().to(torch.float64)
        )
        squared = float((transformed - reference_coords).square().sum().item())
        atom_count = int(reference_coords.shape[0])
        rmsd = math.sqrt(squared / max(1, atom_count))
        type_key = _component_type(
            assignment.reference,
            reference_component_types,
        )

        radial_error, angle_error = _relative_position_errors(
            assignment.reference,
            assignment.predicted,
            candidate.reference_anchor,
            candidate.predicted_anchor,
            candidate.rotation,
            candidate.translation,
        )

        matched = bool(
            _molecule_rmsd_gate_pass(rmsd, config)
            and radial_error <= config.distance_tolerance_fraction
            and angle_error <= config.angle_tolerance_deg
        )
        if matched:
            type_matched[type_key] += 1
            matched_squared_atom_error += squared
            matched_atom_count += atom_count
        squared_atom_error += squared
        assigned_atom_count += atom_count
        molecule_matches.append(
            PackingMoleculeMatch(
                reference_component_id=int(assignment.reference.component_id),
                reference_symop_index=int(assignment.reference.symop_index),
                reference_cell_shift=tuple(
                    int(value) for value in assignment.reference.supercell_shift
                ),
                predicted_component_id=int(assignment.predicted.component_id),
                predicted_symop_index=int(assignment.predicted.symop_index),
                predicted_cell_shift=tuple(
                    int(value) for value in assignment.predicted.supercell_shift
                ),
                component_type=type_key,
                atom_count=atom_count,
                rmsd_A=rmsd,
                radial_relative_error=radial_error,
                angular_error_deg=angle_error,
                matched=matched,
            )
        )

    coverage = {
        key: float(type_matched.get(key, 0) / count)
        for key, count in sorted(type_required.items())
    }
    n_matched = sum(match.matched for match in molecule_matches)
    rmsd_assigned = (
        math.sqrt(squared_atom_error / assigned_atom_count)
        if assigned_atom_count
        else math.nan
    )
    rmsd_matched = (
        math.sqrt(matched_squared_atom_error / matched_atom_count)
        if matched_atom_count
        else math.nan
    )
    full_shell = (
        rmsd_assigned
        if len(assignments) == config.shell_size and n_matched == config.shell_size
        else math.nan
    )
    molecule_macro = (
        float(sum(match.rmsd_A for match in molecule_matches) / len(molecule_matches))
        if molecule_matches
        else math.nan
    )
    ref_rg, ref_anisotropy = _cluster_shape(candidate.reference_cluster)
    pred_rg, pred_anisotropy = _cluster_shape(
        (assignment.predicted for assignment in assignments),
        rotation=candidate.rotation,
        translation=candidate.translation,
    )
    search_complete = (
        candidate.reference_complete
        and candidate.predicted_complete
        and not candidate.candidate_truncated
        and candidate.assignment_converged is not False
    )
    all_component_types_matched = bool(type_required) and all(
        type_matched.get(type_key, 0) > 0 for type_key in type_required
    )
    passed = bool(
        n_matched >= config.required_matches
        and (not config.require_all_component_types or all_component_types_matched)
        and math.isfinite(rmsd_matched)
        and _molecule_rmsd_gate_pass(rmsd_matched, config)
        and search_complete
    )
    failure_reasons: list[str] = []
    if candidate.candidate_truncated:
        failure_reasons.append("Generated radial candidate pool exceeded its budget")
    elif not candidate.predicted_complete:
        failure_reasons.append("Generated radial candidate enumeration was incomplete")
    if not candidate.reference_complete:
        failure_reasons.append("Reference shell construction was incomplete")
    if candidate.assignment_converged is False:
        failure_reasons.append(
            "Molecule assignment did not converge within the refinement budget"
        )
    if len(assignments) != config.shell_size:
        failure_reasons.append("Not all reference shell molecules were assigned")
    anchor_type = _component_type(
        candidate.reference_anchor,
        reference_component_types,
    )
    return PackingEvaluation(
        status=(
            "incomplete_search"
            if not search_complete
            else "ok"
            if len(assignments) == config.shell_size
            else "incomplete_assignment"
        ),
        atom_scope=config.atom_scope,
        molecule_rmsd_tolerance_A=config.molecule_rmsd_tolerance_A,
        distance_tolerance_fraction=float(config.distance_tolerance_fraction),
        angle_tolerance_deg=float(config.angle_tolerance_deg),
        allow_inversion=bool(config.allow_inversion),
        require_all_component_types=bool(config.require_all_component_types),
        n_requested=config.shell_size,
        n_assigned=len(assignments),
        n_matched=int(n_matched),
        passed=passed,
        rmsd_assigned_A=rmsd_assigned,
        rmsd_matched_A=rmsd_matched,
        rmsd_full_shell_A=full_shell,
        molecule_macro_rmsd_A=molecule_macro,
        anchor_component_type=anchor_type,
        anchor_reference_component_id=int(candidate.reference_anchor.component_id),
        anchor_predicted_component_id=int(candidate.predicted_anchor.component_id),
        inversion_used=bool(candidate.inversion_used),
        search_complete=search_complete,
        assignment_converged=candidate.assignment_converged,
        candidate_pool_size=int(candidate.candidate_pool_size),
        candidate_budget=int(candidate.candidate_budget),
        candidate_truncated=bool(candidate.candidate_truncated),
        candidate_radial_cutoff_A=float(candidate.candidate_radial_cutoff_A),
        component_required=dict(type_required),
        component_matched=dict(type_matched),
        component_coverage=coverage,
        worst_component_coverage=min(coverage.values()) if coverage else 0.0,
        cluster_rg_reference_A=ref_rg,
        cluster_rg_predicted_A=pred_rg,
        cluster_anisotropy_reference=ref_anisotropy,
        cluster_anisotropy_predicted=pred_anisotropy,
        molecule_matches=tuple(molecule_matches),
        failure_reason="; ".join(failure_reasons) if failure_reasons else None,
    )


def _candidate_rank(
    result: PackingEvaluation,
    config: PackingConfig,
) -> tuple[Any, ...]:
    rmsd = result.rmsd_matched_A if math.isfinite(result.rmsd_matched_A) else math.inf
    if result.passed:
 # Packing correspondence cardinality is primary; RMSD is evaluated only
 # after the largest compatible molecular subcluster has been selected.
        return (
            0 if result.search_complete else 1,
            0,
            -result.n_matched,
            rmsd,
            1 if result.inversion_used else 0,
        )
    return (
        0 if result.search_complete else 1,
        1,
        math.inf,
        -result.n_matched,
        -result.worst_component_coverage if config.require_all_component_types else 0.0,
        rmsd,
        result.rmsd_assigned_A if math.isfinite(result.rmsd_assigned_A) else math.inf,
        1 if result.inversion_used else 0,
    )


def _as_context(
    value: Any,
    *,
    meta: Mapping[str, Any] | None,
    source_cif_root: str | None,
    config: PackingConfig,
) -> GeometryEvaluationContext:
    if isinstance(value, GeometryEvaluationContext):
        if value.atom_scope != config.atom_scope:
            raise ValueError(
                f"context atom_scope={value.atom_scope!r} does not match "
                f"packing atom_scope={config.atom_scope!r}"
            )
        return value
    return build_geometry_context(
        value,
        meta=meta or {},
        source_cif_root=source_cif_root,
        atom_scope=config.atom_scope,
        dedup_tolerance_A=config.dedup_tolerance_A,
    )


def _evaluate_packing_standard(
    predicted: Any,
    reference: Any,
    config: PackingConfig | None = None,
    *,
    predicted_meta: Mapping[str, Any] | None = None,
    reference_meta: Mapping[str, Any] | None = None,
    source_cif_root: str | None = None,
) -> PackingEvaluation:
    """Evaluate a typed periodic molecular packing neighbourhood.

 Every component type in the reference shell participates in the matching.
 The largest non-singleton type is tried first as an alignment hypothesis,
 but all eligible anchor types are searched by default. Atom mappings may
 vary by molecule; the spatial transform is shared by the entire cluster.
 """

    config = config or PackingConfig()
    predicted_context = _as_context(
        predicted,
        meta=predicted_meta,
        source_cif_root=source_cif_root,
        config=config,
    )
    reference_context = _as_context(
        reference,
        meta=reference_meta,
        source_cif_root=source_cif_root,
        config=config,
    )
    predicted_crystal = predicted_context.canonical
    reference_crystal = reference_context.canonical
    predicted_topologies = _topology_map(predicted_crystal)
    reference_topologies = _topology_map(reference_crystal)
    predicted_component_types = _component_type_map(
        predicted_context.asu,
        predicted_topologies,
    )
    reference_component_types = _component_type_map(
        reference_context.asu,
        reference_topologies,
    )
    predicted_atom_identities = _component_atom_identities(
        predicted_context.asu,
        predicted_topologies,
    )
    reference_atom_identities = _component_atom_identities(
        reference_context.asu,
        reference_topologies,
    )

    if not predicted_crystal.unit_components or not reference_crystal.unit_components:
        return _empty_evaluation(
            config,
            status="inapplicable",
            reason="No molecular components are available",
        )

    reference_types = Counter(
        _component_type(image, reference_component_types)
        for image in reference_crystal.unit_components
    )
    predicted_types = Counter(
        _component_type(image, predicted_component_types)
        for image in predicted_crystal.unit_components
    )
    if reference_types != predicted_types:
        raise ValueError("reference and predicted unit-cell component types differ")

    type_sizes: dict[str, int] = {}
    for image in reference_crystal.unit_components:
        topology = reference_topologies[int(image.component_id)]
        type_sizes[_component_type(image, reference_component_types)] = len(
            topology.atom_indices
        )
    anchor_types = sorted(type_sizes, key=lambda key: (-type_sizes[key], key))
    non_singletons = [key for key in anchor_types if type_sizes[key] > 1]
 # Singletons stay in every shell. They are only used as anchors for the
 # degenerate all-singleton case, where no molecular frame exists.
    anchor_types = non_singletons or anchor_types
    if config.max_anchor_types is not None:
        anchor_types = anchor_types[: int(config.max_anchor_types)]
    type_priority = {type_key: index for index, type_key in enumerate(anchor_types)}

    reference_anchors = sorted(
        (
            image
            for image in reference_crystal.unit_components
            if _component_type(image, reference_component_types) in type_priority
        ),
        key=lambda image: (
            type_priority[_component_type(image, reference_component_types)],
            _image_key(image),
        ),
    )
    predicted_anchors = sorted(
        (
            image
            for image in predicted_crystal.unit_components
            if _component_type(image, predicted_component_types) in type_priority
        ),
        key=lambda image: (
            type_priority[_component_type(image, predicted_component_types)],
            _image_key(image),
        ),
    )
    best_result: PackingEvaluation | None = None
    for reference_anchor in reference_anchors:
        reference_type = _component_type(reference_anchor, reference_component_types)
        reference_cluster, reference_complete = _single_linkage_shell(
            reference_crystal,
            reference_anchor,
            component_types=reference_component_types,
            shell_size=config.shell_size,
            max_search_radius=config.max_search_radius,
        )
        if len(reference_cluster) < config.shell_size:
            continue

        for predicted_anchor in predicted_anchors:
            predicted_type = _component_type(
                predicted_anchor, predicted_component_types
            )
            if predicted_type != reference_type:
                continue
            candidate_pool = _radial_candidate_pool(
                predicted_crystal,
                predicted_anchor,
                reference_cluster,
                reference_anchor,
                config=config,
            )
            predicted_shell = candidate_pool.images
            predicted_complete = candidate_pool.complete
            anchor_pred_topology = predicted_topologies[
                int(predicted_anchor.component_id)
            ]
            anchor_ref_topology = reference_topologies[
                int(reference_anchor.component_id)
            ]
            for mapping in _compatible_mappings(
                anchor_pred_topology,
                anchor_ref_topology,
                predicted_atom_identities[int(predicted_anchor.component_id)],
                reference_atom_identities[int(reference_anchor.component_id)],
            ):
                order = _inverse_permutation(tuple(mapping))
                moving = (
                    predicted_anchor.cart_coords.detach()
                    .cpu()
                    .to(torch.float64)
                    .index_select(0, torch.tensor(order, dtype=torch.long))
                )
                fixed = reference_anchor.cart_coords.detach().cpu().to(torch.float64)
                rotation, translation, reflected = _fit_rigid(
                    moving,
                    fixed,
                    allow_inversion=config.allow_inversion,
                )
                assignments = _assign_by_type(
                    reference_cluster,
                    predicted_shell,
                    reference_anchor,
                    predicted_anchor,
                    reference_topologies,
                    predicted_topologies,
                    reference_component_types,
                    predicted_component_types,
                    reference_atom_identities,
                    predicted_atom_identities,
                    config,
                    rotation,
                    translation,
                )
                assignment_converged: bool | None = None
                if config.refinement_iterations > 0 and assignments:
                    assignment_converged = False
                    previous_signature = _assignment_signature(assignments)
                    for _ in range(config.refinement_iterations):
                        if not assignments:
                            break
                        rotation, translation, reflected_now = _refit(
                            assignments,
                            allow_inversion=config.allow_inversion,
                        )
                        reflected = reflected or reflected_now
                        updated_assignments = _assign_by_type(
                            reference_cluster,
                            predicted_shell,
                            reference_anchor,
                            predicted_anchor,
                            reference_topologies,
                            predicted_topologies,
                            reference_component_types,
                            predicted_component_types,
                            reference_atom_identities,
                            predicted_atom_identities,
                            config,
                            rotation,
                            translation,
                        )
                        current_signature = _assignment_signature(updated_assignments)
                        assignments = updated_assignments
                        if current_signature == previous_signature:
                            assignment_converged = True
                            break
                        previous_signature = current_signature
                result = _evaluate_candidate(
                    _Candidate(
                        assignments=assignments,
                        rotation=rotation,
                        translation=translation,
                        inversion_used=reflected,
                        reference_anchor=reference_anchor,
                        predicted_anchor=predicted_anchor,
                        reference_cluster=reference_cluster,
                        reference_complete=reference_complete,
                        predicted_complete=predicted_complete,
                        assignment_converged=assignment_converged,
                        candidate_pool_size=len(candidate_pool.images),
                        candidate_budget=candidate_pool.budget,
                        candidate_truncated=candidate_pool.truncated,
                        candidate_radial_cutoff_A=candidate_pool.radial_cutoff_A,
                    ),
                    config,
                    reference_component_types=reference_component_types,
                )
                if best_result is None or _candidate_rank(
                    result, config
                ) < _candidate_rank(best_result, config):
                    best_result = result

    if best_result is not None:
        return best_result
    return _empty_evaluation(
        config,
        status="incomplete_search",
        reason="No complete compatible anchor hypothesis was available",
    )


def evaluate_packing(
    predicted: Any,
    reference: Any,
    config: PackingConfig | None = None,
    *,
    predicted_meta: Mapping[str, Any] | None = None,
    reference_meta: Mapping[str, Any] | None = None,
    source_cif_root: str | None = None,
) -> PackingEvaluation:
    """Evaluate packing with the clean-room PAC/COMPACK-aligned engine."""

    from ._packing_pac import evaluate_packing_fast

    resolved = config or PackingConfig()
    return evaluate_packing_fast(
        predicted,
        reference,
        resolved,
        predicted_meta=predicted_meta,
        reference_meta=reference_meta,
        source_cif_root=source_cif_root,
    )


__all__ = [
    "PACKING_ALGORITHM_VERSION",
    "PackingCenterEvaluation",
    "PackingConfig",
    "PackingEvaluation",
    "PackingMoleculeMatch",
    "evaluate_packing",
]
