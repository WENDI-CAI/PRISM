from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import networkx as nx
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from prism.postprocess.geometry.canonical import CanonicalCrystal, ComponentImage
from prism.postprocess.geometry.component_topology import (
    ComponentTopology,
    bounded_component_isomorphisms,
)
from prism.postprocess.geometry.context import (
    GeometryEvaluationContext,
    build_geometry_context,
)
from prism.postprocess.geometry.periodic import (
    PeriodicSearchBudgetExceeded,
    translations_within_cutoff,
)

from .packing import (
    PackingCenterEvaluation,
    PackingConfig,
    PackingEvaluation,
    PackingMoleculeMatch,
)

_GEOMETRY_TOLERANCE_A = 1.0e-3
_DISTANCE_DENOMINATOR_FLOOR_A = 1.0e-6
_ALIGNMENT_TARGET = "COMPACK public method + PAC single-linkage"
_SHELL_DEFINITION = "central_molecule_single_linkage_contact"
_DESCRIPTOR_BACKEND = "all_cross_distance_contact_triangles_v1"
_SEARCH_STRATEGY = "progressive_rmsd1_rmsd3_rmsdN"

ImageKey = tuple[int, int, tuple[int, int, int], tuple[int, int, int]]
AtomIdentity = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class _ShellMember:
    image: ComponentImage
    chemistry_key: str
    rank: int
    center_contact_A: float


@dataclass(frozen=True, slots=True)
class _ImagePool:
    members: tuple[_ShellMember, ...]
    complete: bool
    truncated: bool
    cutoff_A: float
    boundary_tie_count: int = 0
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class _MappedNode:
    reference: _ShellMember
    predicted: ComponentImage
    predicted_order: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Overlay:
    rotation: Tensor
    translation: Tensor
    inversion_used: bool
    rmsd_A: float
    molecule_rmsd_A: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _SearchState:
    nodes: tuple[_MappedNode, ...]
    overlay: _Overlay
    rmsd1_A: float
    rmsd3_A: float
    max_distance_relative_error: float
    max_triangle_angle_error_deg: float


@dataclass(frozen=True, slots=True)
class _SearchOutcome:
    state: _SearchState
    complete: bool
    states_explored: int
    seed_hypotheses_total: int
    seed_hypotheses_evaluated: int
    truncation_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _MappingCacheEntry:
    orders: tuple[tuple[int, ...], ...]
    truncated: bool


@dataclass(frozen=True, slots=True)
class _BudgetSnapshot:
    periodic_candidates: int
    atom_mappings: int
    seed_hypotheses: int
    search_states: int


@dataclass
class _Workspace:
    predicted_context: GeometryEvaluationContext
    reference_context: GeometryEvaluationContext
    config: PackingConfig
    predicted_topologies: dict[int, ComponentTopology] = field(init=False)
    reference_topologies: dict[int, ComponentTopology] = field(init=False)
    predicted_identities: dict[int, tuple[AtomIdentity, ...]] = field(init=False)
    reference_identities: dict[int, tuple[AtomIdentity, ...]] = field(init=False)
    predicted_chemistry: dict[int, str] = field(init=False)
    reference_chemistry: dict[int, str] = field(init=False)
    mapping_cache: dict[tuple[int, int], _MappingCacheEntry] = field(
        default_factory=dict
    )
    contact_cache: dict[tuple[str, ImageKey, ImageKey], float] = field(
        default_factory=dict
    )
    pair_error_cache: dict[
        tuple[ImageKey, ImageKey, tuple[int, ...], ImageKey, ImageKey, tuple[int, ...]],
        float,
    ] = field(default_factory=dict)
    truncation_reasons: set[str] = field(default_factory=set)
    periodic_candidates_consumed: int = 0
    atom_mappings_consumed: int = 0
    seed_hypotheses_consumed: int = 0
    seed_hypotheses_attempted: int = 0
    search_states_consumed: int = 0
    periodic_candidates_truncated: bool = False
    atom_mappings_truncated: bool = False
    seed_hypotheses_truncated: bool = False
    search_states_truncated: bool = False
    budget_scope_start: _BudgetSnapshot = field(
        default_factory=lambda: _BudgetSnapshot(0, 0, 0, 0)
    )

    def __post_init__(self) -> None:
        self.predicted_topologies = _topology_map(self.predicted_context.canonical)
        self.reference_topologies = _topology_map(self.reference_context.canonical)
        self.predicted_identities = _component_atom_identities(
            self.predicted_context.asu,
            self.predicted_topologies,
            ignore_bond_types=self.config.ignore_bond_types,
        )
        self.reference_identities = _component_atom_identities(
            self.reference_context.asu,
            self.reference_topologies,
            ignore_bond_types=self.config.ignore_bond_types,
        )
        self.predicted_chemistry = _component_chemistry_map(
            self.predicted_topologies,
            self.predicted_identities,
            ignore_bond_types=self.config.ignore_bond_types,
        )
        self.reference_chemistry = _component_chemistry_map(
            self.reference_topologies,
            self.reference_identities,
            ignore_bond_types=self.config.ignore_bond_types,
        )

    @property
    def predicted_crystal(self) -> CanonicalCrystal:
        return self.predicted_context.canonical

    @property
    def reference_crystal(self) -> CanonicalCrystal:
        return self.reference_context.canonical

    @property
    def candidate_budget(self) -> int:
        """Legacy result alias for the periodic-candidate budget."""

        return int(self.config.max_periodic_candidates)

    def budget_snapshot(self) -> _BudgetSnapshot:
        return _BudgetSnapshot(
            periodic_candidates=self.periodic_candidates_consumed,
            atom_mappings=self.atom_mappings_consumed,
            seed_hypotheses=self.seed_hypotheses_consumed,
            search_states=self.search_states_consumed,
        )

    def begin_center_budget(self) -> _BudgetSnapshot:
 # Mapping budgets are scoped per independent reference centre. A
 # truncated prefix from one centre must not poison the fresh budget of
 # the next centre, while hypotheses within one centre still share the
 # cache.
        self.mapping_cache.clear()
        self.budget_scope_start = self.budget_snapshot()
        return self.budget_scope_start

    def _center_seed_hypotheses_consumed(self) -> int:
        return self.seed_hypotheses_consumed - self.budget_scope_start.seed_hypotheses

    def _center_search_states_consumed(self) -> int:
        return self.search_states_consumed - self.budget_scope_start.search_states

    def consume_seed_hypothesis(self) -> bool:
        self.seed_hypotheses_attempted += 1
        if self._center_seed_hypotheses_consumed() >= int(
            self.config.max_seed_hypotheses
        ):
            self.seed_hypotheses_truncated = True
            self.truncation_reasons.add("seed_hypothesis_budget")
            return False
        self.seed_hypotheses_consumed += 1
        return True

    def consume_seed_search_state(self) -> bool:
        """Atomically reserve work for one RMSD3 seed-state attempt."""

        self.seed_hypotheses_attempted += 1
        seed_available = self._center_seed_hypotheses_consumed() < int(
            self.config.max_seed_hypotheses
        )
        state_available = self._center_search_states_consumed() < int(
            self.config.max_search_states
        )
        if not seed_available:
            self.seed_hypotheses_truncated = True
            self.truncation_reasons.add("seed_hypothesis_budget")
        if not state_available:
            self.search_states_truncated = True
            self.truncation_reasons.add("search_state_budget")
        if not seed_available or not state_available:
            return False
        self.seed_hypotheses_consumed += 1
        self.search_states_consumed += 1
        return True

    def consume_search_state(self) -> bool:
        if self._center_search_states_consumed() >= int(self.config.max_search_states):
            self.search_states_truncated = True
            self.truncation_reasons.add("search_state_budget")
            return False
        self.search_states_consumed += 1
        return True

    def chemistry(self, image: ComponentImage, *, side: str) -> str:
        mapping = (
            self.reference_chemistry
            if side == "reference"
            else self.predicted_chemistry
        )
        return mapping[int(image.component_id)]

    def compatible_orders(
        self,
        predicted_component_id: int,
        reference_component_id: int,
    ) -> tuple[tuple[int, ...], ...]:
        cache_key = (int(predicted_component_id), int(reference_component_id))
        cached = self.mapping_cache.get(cache_key)
        if cached is not None:
            if cached.truncated:
                self.atom_mappings_truncated = True
                self.truncation_reasons.add("atom_mapping_budget")
            return cached.orders
        predicted_topology = self.predicted_topologies[cache_key[0]]
        reference_topology = self.reference_topologies[cache_key[1]]
        if (
            self.predicted_chemistry[cache_key[0]]
            != self.reference_chemistry[cache_key[1]]
        ):
            self.mapping_cache[cache_key] = _MappingCacheEntry((), False)
            return ()
        remaining = max(
            0,
            int(self.config.max_atom_mappings)
            - (self.atom_mappings_consumed - self.budget_scope_start.atom_mappings),
        )

        def identity_compatible(mapping: tuple[int, ...]) -> bool:
            return all(
                self.predicted_identities[cache_key[0]][source]
                == self.reference_identities[cache_key[1]][target]
                for source, target in enumerate(mapping)
            )

        bounded = bounded_component_isomorphisms(
            predicted_topology,
            reference_topology,
            limit=remaining,
            max_inspected=remaining,
            mapping_predicate=identity_compatible,
            ignore_bond_types=self.config.ignore_bond_types,
        )
        self.atom_mappings_consumed += int(bounded.num_inspected)
        mappings = sorted(
            {
                _inverse_permutation(tuple(int(value) for value in mapping))
                for mapping in bounded.mappings
            }
        )
        if bounded.truncated:
            self.atom_mappings_truncated = True
            self.truncation_reasons.add("atom_mapping_budget")
        entry = _MappingCacheEntry(tuple(mappings), bool(bounded.truncated))
        self.mapping_cache[cache_key] = entry
        return entry.orders


def _image_key(image: ComponentImage) -> ImageKey:
    return (
        int(image.component_id),
        int(image.symop_index),
        tuple(int(value) for value in image.unit_shift),
        tuple(int(value) for value in image.supercell_shift),
    )


def _topology_map(crystal: CanonicalCrystal) -> dict[int, ComponentTopology]:
    return {int(topology.component_id): topology for topology in crystal.topologies}


def _atom_identity(
    asu: Any,
    atom_index: int,
    *,
    ignore_bond_types: bool,
) -> AtomIdentity:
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
            if hybridization is not None and not ignore_bond_types
            else -1
        ),
    )


def _component_atom_identities(
    asu: Any,
    topologies: Mapping[int, ComponentTopology],
    *,
    ignore_bond_types: bool,
) -> dict[int, tuple[AtomIdentity, ...]]:
    return {
        int(component_id): tuple(
            _atom_identity(
                asu,
                atom_index,
                ignore_bond_types=ignore_bond_types,
            )
            for atom_index in topology.atom_indices
        )
        for component_id, topology in topologies.items()
    }


def _connectivity_hash(topology: ComponentTopology) -> str:
    graph = nx.Graph()
    for index, atomic_number in enumerate(topology.atomic_numbers):
        graph.add_node(index, atomic_number=int(atomic_number))
    graph.add_edges_from((int(left), int(right)) for left, right, _ in topology.edges)
    return nx.weisfeiler_lehman_graph_hash(graph, node_attr="atomic_number")


def _component_chemistry_map(
    topologies: Mapping[int, ComponentTopology],
    identities: Mapping[int, tuple[AtomIdentity, ...]],
    *,
    ignore_bond_types: bool,
) -> dict[int, str]:
    """Build cross-crystal chemistry keys without local component type IDs."""

    output: dict[int, str] = {}
    for component_id, topology in topologies.items():
        identity_counts = tuple(sorted(Counter(identities[component_id]).items()))
        formula = tuple(sorted(Counter(topology.atomic_numbers).items()))
        topology_key = (
            _connectivity_hash(topology) if ignore_bond_types else topology.signature
        )
        output[int(component_id)] = (
            f"formula={formula}|topology={topology_key}|"
            f"component_charge={float(topology.component_formal_charge):.8g}|"
            f"atom_identities={identity_counts!r}"
        )
    return output


def _inverse_permutation(mapping: tuple[int, ...]) -> tuple[int, ...]:
    inverse = [-1] * len(mapping)
    for source, target in enumerate(mapping):
        inverse[int(target)] = int(source)
    if any(index < 0 for index in inverse):
        raise ValueError("component mapping is not a permutation")
    return tuple(inverse)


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


def _minimum_component_distance(left: ComponentImage, right: ComponentImage) -> float:
    if left.cart_coords.numel() == 0 or right.cart_coords.numel() == 0:
        return math.inf
    return float(
        torch.cdist(
            left.cart_coords.detach().cpu().to(torch.float64),
            right.cart_coords.detach().cpu().to(torch.float64),
        )
        .min()
        .item()
    )


def _contact_distance(
    workspace: _Workspace,
    left: ComponentImage,
    right: ComponentImage,
    *,
    side: str,
) -> float:
    key = (side, _image_key(left), _image_key(right))
    reverse = (side, _image_key(right), _image_key(left))
    if key in workspace.contact_cache:
        return workspace.contact_cache[key]
    if reverse in workspace.contact_cache:
        return workspace.contact_cache[reverse]
    value = _minimum_component_distance(left, right)
    workspace.contact_cache[key] = value
    return value


def _enumerate_contact_pool(
    workspace: _Workspace,
    crystal: CanonicalCrystal,
    anchor: ComponentImage,
    *,
    side: str,
    cutoff_A: float,
    allowed_chemistry: frozenset[str] | None = None,
) -> _ImagePool:
    candidates: dict[ImageKey, _ShellMember] = {}
    truncated = False
    reason: str | None = None
    anchor_key = _image_key(anchor)
    anchor_centroid = anchor.centroid_cart.detach().cpu().to(torch.float64)

    for base in sorted(crystal.unit_components, key=_image_key):
        chemistry_key = workspace.chemistry(base, side=side)
        if allowed_chemistry is not None and chemistry_key not in allowed_chemistry:
            continue
        centroid_cutoff = (
            float(cutoff_A)
            + float(anchor.radius_A)
            + float(base.radius_A)
            + _GEOMETRY_TOLERANCE_A
        )
        remaining = max(
            0,
            int(workspace.config.max_periodic_candidates)
            - (
                workspace.periodic_candidates_consumed
                - workspace.budget_scope_start.periodic_candidates
            ),
        )
        if remaining == 0:
            truncated = True
            reason = "periodic_candidate_budget"
            workspace.periodic_candidates_truncated = True
            workspace.truncation_reasons.add(reason)
            break
        try:
            periodic = translations_within_cutoff(
                base.centroid_frac.detach().to(torch.float64)
                - anchor.centroid_frac.detach().to(torch.float64),
                crystal.periodic,
                cutoff_A=centroid_cutoff,
                tolerance_A=_GEOMETRY_TOLERANCE_A,
                max_candidates=remaining,
            )
        except PeriodicSearchBudgetExceeded:
            truncated = True
            reason = "periodic_candidate_budget"
            workspace.periodic_candidates_truncated = True
            workspace.truncation_reasons.add(reason)
            break
        workspace.periodic_candidates_consumed += int(periodic.candidate_count)
        for shift_tensor in periodic.shifts:
            shift = tuple(int(value) for value in shift_tensor.tolist())
            image = _translated_image(base, shift, crystal.lattice)
            image_key = _image_key(image)
            if image_key == anchor_key:
                continue
            contact = _contact_distance(
                workspace,
                anchor,
                image,
                side=side,
            )
            if contact > float(cutoff_A) + _GEOMETRY_TOLERANCE_A:
                continue
            candidates[image_key] = _ShellMember(
                image=image,
                chemistry_key=chemistry_key,
                rank=-1,
                center_contact_A=contact,
            )

    ranked = sorted(
        candidates.values(),
        key=lambda member: (
            round(member.center_contact_A / _GEOMETRY_TOLERANCE_A),
            member.center_contact_A,
            float(
                torch.linalg.norm(
                    member.image.centroid_cart.detach().cpu().to(torch.float64)
                    - anchor_centroid
                ).item()
            ),
            member.chemistry_key,
            _image_key(member.image),
        ),
    )
    return _ImagePool(
        members=tuple(ranked),
        complete=not truncated,
        truncated=truncated,
        cutoff_A=float(cutoff_A),
        reason=reason,
    )


def _reference_shell(
    workspace: _Workspace,
    anchor: ComponentImage,
) -> _ImagePool:
    crystal = workspace.reference_crystal
    shortest_lattice_vector = float(
        torch.linalg.norm(crystal.periodic.reduced_lattice, dim=-1).min().item()
    )
    cutoff_A = max(0.25, 0.05 * shortest_lattice_vector)
    needed = int(workspace.config.shell_size) - 1
    center = _ShellMember(
        image=anchor,
        chemistry_key=workspace.chemistry(anchor, side="reference"),
        rank=0,
        center_contact_A=0.0,
    )
    if needed <= 0:
        return _ImagePool(
            members=(center,),
            complete=True,
            truncated=False,
            cutoff_A=0.0,
        )

    while True:
        pool = _enumerate_contact_pool(
            workspace,
            crystal,
            anchor,
            side="reference",
            cutoff_A=cutoff_A,
        )
        if pool.truncated:
            return _ImagePool(
                members=(center, *pool.members[:needed]),
                complete=False,
                truncated=True,
                cutoff_A=cutoff_A,
                reason=pool.reason,
            )
        if len(pool.members) >= needed:
            chosen = pool.members[:needed]
            boundary = chosen[-1].center_contact_A
            boundary_ties = sum(
                abs(member.center_contact_A - boundary) <= _GEOMETRY_TOLERANCE_A
                for member in pool.members
            )
            ranked = tuple(
                replace(member, rank=index + 1) for index, member in enumerate(chosen)
            )
            return _ImagePool(
                members=(center, *ranked),
                complete=True,
                truncated=False,
                cutoff_A=cutoff_A,
                boundary_tie_count=max(0, boundary_ties - 1),
            )
        cutoff_A *= 2.0


def _predicted_pool(
    workspace: _Workspace,
    anchor: ComponentImage,
    reference_shell: _ImagePool,
) -> _ImagePool:
    maximum_contact = max(
        (member.center_contact_A for member in reference_shell.members),
        default=0.0,
    )
    cutoff_A = (
        maximum_contact * (1.0 + float(workspace.config.distance_tolerance_fraction))
        + _GEOMETRY_TOLERANCE_A
    )
    allowed = frozenset(member.chemistry_key for member in reference_shell.members)
    pool = _enumerate_contact_pool(
        workspace,
        workspace.predicted_crystal,
        anchor,
        side="predicted",
        cutoff_A=cutoff_A,
        allowed_chemistry=allowed,
    )
    return replace(pool, cutoff_A=cutoff_A)


def _ordered_coords(image: ComponentImage, order: tuple[int, ...]) -> Tensor:
    coords = image.cart_coords.detach().cpu().to(torch.float64)
    if len(order) != int(coords.shape[0]):
        raise ValueError("atom order does not match component atom count")
    return coords.index_select(0, torch.tensor(order, dtype=torch.long))


def _fit_rigid(
    moving: Tensor,
    fixed: Tensor,
    *,
    allow_inversion: bool,
) -> tuple[Tensor, Tensor, bool]:
    moving = torch.as_tensor(moving, dtype=torch.float64)
    fixed = torch.as_tensor(fixed, dtype=torch.float64)
    if moving.shape != fixed.shape or moving.ndim != 2 or moving.shape[1] != 3:
        raise ValueError("rigid alignment requires matching [N,3] tensors")
    if moving.shape[0] == 0:
        raise ValueError("rigid alignment requires at least one atom")
    moving_center = moving.mean(dim=0)
    fixed_center = fixed.mean(dim=0)
    covariance = (moving - moving_center).T @ (fixed - fixed_center)
    left, _values, right_t = torch.linalg.svd(covariance)
    raw = left @ right_t
    reflected = float(torch.linalg.det(raw).item()) < 0.0
    if reflected:
        correction = torch.eye(3, dtype=moving.dtype, device=moving.device)
        correction[-1, -1] = -1.0
        proper = left @ correction @ right_t
        if allow_inversion:
            moving_centered = moving - moving_center
            fixed_centered = fixed - fixed_center
            raw_error = float(
                (moving_centered @ raw - fixed_centered).square().sum().item()
            )
            proper_error = float(
                (moving_centered @ proper - fixed_centered).square().sum().item()
            )
            tolerance = 1.0e-12 * max(1.0, raw_error, proper_error)
            if raw_error + tolerance < proper_error:
                rotation = raw
            else:
                rotation = proper
                reflected = False
        else:
            rotation = proper
            reflected = False
    else:
        rotation = raw
    translation = fixed_center - moving_center @ rotation
    return rotation, translation, reflected


def _transform(coords: Tensor, overlay: _Overlay) -> Tensor:
    return coords.to(torch.float64) @ overlay.rotation + overlay.translation


def _fit_overlay(
    nodes: tuple[_MappedNode, ...],
    *,
    allow_inversion: bool,
) -> _Overlay:
    moving_parts: list[Tensor] = []
    fixed_parts: list[Tensor] = []
    for node in nodes:
        moving_parts.append(_ordered_coords(node.predicted, node.predicted_order))
        fixed_parts.append(
            node.reference.image.cart_coords.detach().cpu().to(torch.float64)
        )
    moving = torch.cat(moving_parts, dim=0)
    fixed = torch.cat(fixed_parts, dim=0)
    rotation, translation, reflected = _fit_rigid(
        moving,
        fixed,
        allow_inversion=allow_inversion,
    )
    residual = moving @ rotation + translation - fixed
    rmsd = math.sqrt(float(residual.square().sum().item()) / max(1, len(moving)))
    molecule_rmsd: list[float] = []
    offset = 0
    for part in moving_parts:
        size = len(part)
        local = residual[offset : offset + size]
        molecule_rmsd.append(
            math.sqrt(float(local.square().sum().item()) / max(1, size))
        )
        offset += size
    return _Overlay(
        rotation=rotation,
        translation=translation,
        inversion_used=reflected,
        rmsd_A=rmsd,
        molecule_rmsd_A=tuple(molecule_rmsd),
    )


def _pair_distance_error(
    workspace: _Workspace,
    left: _MappedNode,
    right: _MappedNode,
) -> float:
    cache_key = (
        _image_key(left.reference.image),
        _image_key(left.predicted),
        left.predicted_order,
        _image_key(right.reference.image),
        _image_key(right.predicted),
        right.predicted_order,
    )
    if cache_key in workspace.pair_error_cache:
        return workspace.pair_error_cache[cache_key]
    reference_left = left.reference.image.cart_coords.detach().cpu().to(torch.float64)
    reference_right = right.reference.image.cart_coords.detach().cpu().to(torch.float64)
    predicted_left = _ordered_coords(left.predicted, left.predicted_order)
    predicted_right = _ordered_coords(right.predicted, right.predicted_order)
    if (
        reference_left.shape != predicted_left.shape
        or reference_right.shape != predicted_right.shape
    ):
        return math.inf
    reference_distances = torch.cdist(reference_left, reference_right)
    predicted_distances = torch.cdist(predicted_left, predicted_right)
    denominator = reference_distances.clamp_min(_DISTANCE_DENOMINATOR_FLOOR_A)
    error = float(
        ((predicted_distances - reference_distances).abs() / denominator).max().item()
    )
    workspace.pair_error_cache[cache_key] = error
    return error


def _primary_contact_vector_options(
    left: _MappedNode,
    right: _MappedNode,
) -> tuple[tuple[Tensor, Tensor], ...]:
    reference_left = left.reference.image.cart_coords.detach().cpu().to(torch.float64)
    reference_right = right.reference.image.cart_coords.detach().cpu().to(torch.float64)
    predicted_left = _ordered_coords(left.predicted, left.predicted_order)
    predicted_right = _ordered_coords(right.predicted, right.predicted_order)
    distances = torch.cdist(reference_left, reference_right)
    minimum = distances.min()
    tied = torch.nonzero(
        (distances - minimum).abs() <= _GEOMETRY_TOLERANCE_A,
        as_tuple=False,
    )
    return tuple(
        (
            reference_right[int(right_index)] - reference_left[int(left_index)],
            predicted_right[int(right_index)] - predicted_left[int(left_index)],
        )
        for left_index, right_index in tied.tolist()
    )


def _angle_deg(left: Tensor, right: Tensor) -> float:
    left_norm = float(torch.linalg.norm(left).item())
    right_norm = float(torch.linalg.norm(right).item())
    if left_norm <= 1.0e-12 or right_norm <= 1.0e-12:
        return math.nan
    cosine = float(torch.dot(left, right).item()) / (left_norm * right_norm)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _triangle_angle_error(
    first: _MappedNode,
    second: _MappedNode,
    third: _MappedNode,
) -> float:
    errors: list[float] = []
    nodes = (first, second, third)
    for center_index, other_indices in (
        (0, (1, 2)),
        (1, (0, 2)),
        (2, (0, 1)),
    ):
        left_options = _primary_contact_vector_options(
            nodes[center_index],
            nodes[other_indices[0]],
        )
        right_options = _primary_contact_vector_options(
            nodes[center_index],
            nodes[other_indices[1]],
        )
        tied_errors: list[float] = []
        for reference_left, predicted_left in left_options:
            for reference_right, predicted_right in right_options:
                reference_angle = _angle_deg(reference_left, reference_right)
                predicted_angle = _angle_deg(predicted_left, predicted_right)
                if math.isnan(reference_angle) or math.isnan(predicted_angle):
                    continue
                tied_errors.append(abs(predicted_angle - reference_angle))
        if tied_errors:
            errors.append(min(tied_errors))
    return max(errors, default=0.0)


def _state_signature(state: _SearchState) -> tuple[Any, ...]:
    return tuple(
        (
            node.reference.rank,
            _image_key(node.predicted),
            node.predicted_order,
        )
        for node in state.nodes
    )


def _state_rank(state: _SearchState) -> tuple[Any, ...]:
    return (
        -len(state.nodes),
        state.overlay.rmsd_A,
        state.max_distance_relative_error,
        state.max_triangle_angle_error_deg,
        1 if state.overlay.inversion_used else 0,
        _state_signature(state),
    )


def _new_node_pose_rmsd(state: _SearchState, reference_rank: int) -> float:
    node = next(
        item for item in state.nodes if item.reference.rank == int(reference_rank)
    )
    moving = _ordered_coords(node.predicted, node.predicted_order)
    fixed = node.reference.image.cart_coords.detach().cpu().to(torch.float64)
    residual = _transform(moving, state.overlay) - fixed
    return math.sqrt(float(residual.square().sum().item()) / max(1, len(moving)))


def _extend_state(
    workspace: _Workspace,
    state: _SearchState,
    reference: _ShellMember,
    predicted: ComponentImage,
    order: tuple[int, ...],
    *,
    refit: bool,
) -> _SearchState | None:
    node = _MappedNode(
        reference=reference,
        predicted=predicted,
        predicted_order=order,
    )
    distance_errors = [
        _pair_distance_error(workspace, existing, node) for existing in state.nodes
    ]
    max_distance_error = max(distance_errors, default=0.0)
    if max_distance_error > float(workspace.config.distance_tolerance_fraction) + 1e-12:
        return None

    triangle_errors: list[float] = []
    if len(state.nodes) >= 2:
        center = state.nodes[0]
        for existing in state.nodes[1:]:
            triangle_errors.append(_triangle_angle_error(center, existing, node))
    max_triangle_error = max(triangle_errors, default=0.0)
    if max_triangle_error > float(workspace.config.angle_tolerance_deg) + 1e-10:
        return None

    nodes = tuple(sorted((*state.nodes, node), key=lambda item: item.reference.rank))
    overlay = (
        _fit_overlay(
            nodes,
            allow_inversion=workspace.config.allow_inversion,
        )
        if refit
        else state.overlay
    )
    exact_first_three = {item.reference.rank for item in nodes} >= {0, 1, 2}
    return _SearchState(
        nodes=nodes,
        overlay=overlay,
        rmsd1_A=state.rmsd1_A,
        rmsd3_A=(
            overlay.rmsd_A
            if refit and exact_first_three and not math.isfinite(state.rmsd3_A)
            else state.rmsd3_A
        ),
        max_distance_relative_error=max(
            state.max_distance_relative_error,
            max_distance_error,
        ),
        max_triangle_angle_error_deg=max(
            state.max_triangle_angle_error_deg,
            max_triangle_error,
        ),
    )


def _candidate_options(
    workspace: _Workspace,
    state: _SearchState,
    reference: _ShellMember,
    predicted_pool: _ImagePool,
    *,
    refit: bool,
) -> Iterator[_SearchState]:
    """Yield legal child states without materializing an unbounded domain."""

    used = {_image_key(node.predicted) for node in state.nodes}
    for predicted_member in predicted_pool.members:
        predicted = predicted_member.image
        if _image_key(predicted) in used:
            continue
        if predicted_member.chemistry_key != reference.chemistry_key:
            continue
        for order in workspace.compatible_orders(
            int(predicted.component_id),
            int(reference.image.component_id),
        ):
            reserved = (
                workspace.consume_seed_search_state()
                if refit
                else workspace.consume_search_state()
            )
            if not reserved:
                return
            extended = _extend_state(
                workspace,
                state,
                reference,
                predicted,
                order,
                refit=refit,
            )
            if extended is not None:
                yield extended


def _cardinality_upper_bound(
    workspace: _Workspace,
    state: _SearchState,
    references: tuple[_ShellMember, ...],
    predicted_pool: _ImagePool,
) -> int:
    used = {_image_key(node.predicted) for node in state.nodes}
    needed = Counter(reference.chemistry_key for reference in references)
    available = Counter(
        workspace.chemistry(member.image, side="predicted")
        for member in predicted_pool.members
        if _image_key(member.image) not in used
    )
    return len(state.nodes) + sum(
        min(count, available.get(chemistry, 0)) for chemistry, count in needed.items()
    )


def _search_remaining_exact(
    workspace: _Workspace,
    seeds: tuple[_SearchState, ...],
    references: tuple[_ShellMember, ...],
    predicted_pool: _ImagePool,
    *,
    states_explored: int,
) -> tuple[_SearchState, int, bool]:
    """Exhaustively grow every legal seed subject to an explicit state budget."""

    best: _SearchState | None = None
    truncated = False
    optimal = False
    state_budget = int(workspace.config.max_search_states)
    tracks_global_budget = hasattr(workspace, "search_states_consumed")
    global_start = (
        int(workspace.search_states_consumed) - int(states_explored)
        if tracks_global_budget
        else 0
    )
    global_cardinality_upper_bound = max(
        _cardinality_upper_bound(
            workspace,
            seed,
            references,
            predicted_pool,
        )
        for seed in seeds
    )

    def consider(candidate: _SearchState) -> None:
        nonlocal best, optimal
        final = replace(
            candidate,
            overlay=_fit_overlay(
                candidate.nodes,
                allow_inversion=workspace.config.allow_inversion,
            ),
        )
        if best is None or _state_rank(final) < _state_rank(best):
            best = final
        if (
            len(final.nodes) == global_cardinality_upper_bound
            and final.overlay.rmsd_A <= 1.0e-10
            and not final.overlay.inversion_used
        ):
            optimal = True

    def visit(index: int, state: _SearchState) -> None:
        nonlocal states_explored, truncated
        if truncated or optimal:
            return
        remaining = references[index:]
        if best is not None and _cardinality_upper_bound(
            workspace,
            state,
            remaining,
            predicted_pool,
        ) < len(best.nodes):
            return
        if index >= len(references):
            consider(state)
            return

        reference = references[index]
        options = _candidate_options(
            workspace,
            state,
            reference,
            predicted_pool,
            refit=False,
        )
 # Matching branches come first so a strong incumbent is available for
 # cardinality-bound pruning before the explicit skip branch is visited.
        for candidate in options:
            if not tracks_global_budget:
                if states_explored >= state_budget:
                    truncated = True
                    workspace.truncation_reasons.add("search_state_budget")
                    return
                states_explored += 1
            visit(index + 1, candidate)
            if truncated or optimal:
                return
        if "search_state_budget" in workspace.truncation_reasons:
            truncated = True
            return
        if tracks_global_budget:
            if not workspace.consume_search_state():
                truncated = True
                return
        else:
            if states_explored >= state_budget:
                truncated = True
                workspace.truncation_reasons.add("search_state_budget")
                return
            states_explored += 1
        visit(index + 1, state)

    for seed in seeds:
        if optimal:
            break
        visit(0, seed)
        if truncated:
            break
    if best is None:
        best = min(seeds, key=_state_rank)
        consider(best)
        assert best is not None
    if tracks_global_budget:
        states_explored = int(workspace.search_states_consumed) - global_start
    return best, states_explored, truncated


def _maximum_cardinality_minimum_cost_assignment(
    costs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve a partial assignment lexicographically by cardinality then cost."""

    finite = np.isfinite(costs)
    if not finite.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    maximum = float(costs[finite].max(initial=0.0))
    normalized = np.full_like(costs, np.inf)
    normalized[finite] = costs[finite] / (maximum + 1.0)
 # Every real edge costs strictly less than one. A dummy penalty larger
 # than the number of rows makes losing even one real assignment more
 # expensive than every possible residual-cost improvement combined.
    dummy_penalty = float(len(costs) + 1)
    dummy = np.full((len(costs), len(costs)), dummy_penalty, dtype=np.float64)
    return linear_sum_assignment(np.concatenate((normalized, dummy), axis=1))


def _diagnostic_assignments(
    workspace: _Workspace,
    matched_nodes: tuple[_MappedNode, ...],
    reference_shell: _ImagePool,
    predicted_pool: _ImagePool,
    overlay: _Overlay,
) -> tuple[_MappedNode, ...]:
    """Complete a chemistry-only assignment for diagnostic assigned RMSD.

 Matched correspondence nodes are fixed. Remaining molecules are paired by
 their residual under the already-fitted matched-subcluster transform. They
 never enter the primary fit and therefore cannot contaminate RMSD_N.
 """

    by_rank = {node.reference.rank: node for node in matched_nodes}
    used = {_image_key(node.predicted) for node in matched_nodes}
    references = tuple(
        member for member in reference_shell.members if member.rank not in by_rank
    )
    candidates = tuple(
        member.image
        for member in predicted_pool.members
        if _image_key(member.image) not in used
    )
    if not references or not candidates:
        return tuple(sorted(matched_nodes, key=lambda node: node.reference.rank))

    costs = np.full((len(references), len(candidates)), np.inf, dtype=np.float64)
    orders: dict[tuple[int, int], tuple[int, ...]] = {}
    for row, reference in enumerate(references):
        fixed = reference.image.cart_coords.detach().cpu().to(torch.float64)
        for column, predicted in enumerate(candidates):
            if (
                workspace.chemistry(predicted, side="predicted")
                != reference.chemistry_key
            ):
                continue
            for order in workspace.compatible_orders(
                int(predicted.component_id),
                int(reference.image.component_id),
            ):
                moving = _ordered_coords(predicted, order)
                residual = _transform(moving, overlay) - fixed
                value = math.sqrt(
                    float(residual.square().sum().item()) / max(1, len(moving))
                )
                if value < float(costs[row, column]):
                    costs[row, column] = value
                    orders[(row, column)] = order

    if not np.isfinite(costs).any():
        return tuple(sorted(matched_nodes, key=lambda node: node.reference.rank))
    rows, columns = _maximum_cardinality_minimum_cost_assignment(costs)
    assigned = list(matched_nodes)
    for row, column in zip(rows.tolist(), columns.tolist()):
        if column >= len(candidates) or not math.isfinite(float(costs[row, column])):
            continue
        assigned.append(
            _MappedNode(
                reference=references[row],
                predicted=candidates[column],
                predicted_order=orders[(row, column)],
            )
        )
    return tuple(sorted(assigned, key=lambda node: node.reference.rank))


def _progressive_search(
    workspace: _Workspace,
    reference_shell: _ImagePool,
    predicted_pool: _ImagePool,
    predicted_anchor: ComponentImage,
    anchor_order: tuple[int, ...],
) -> _SearchOutcome:
    search_start = workspace.search_states_consumed
    seed_attempt_start = workspace.seed_hypotheses_attempted
    seed_consumed_start = workspace.seed_hypotheses_consumed
    center_node = _MappedNode(
        reference=reference_shell.members[0],
        predicted=predicted_anchor,
        predicted_order=anchor_order,
    )
    center_overlay = _fit_overlay(
        (center_node,),
        allow_inversion=workspace.config.allow_inversion,
    )
    initial = _SearchState(
        nodes=(center_node,),
        overlay=center_overlay,
        rmsd1_A=center_overlay.rmsd_A,
        rmsd3_A=math.nan,
        max_distance_relative_error=0.0,
        max_triangle_angle_error_deg=0.0,
    )
    states: list[_SearchState] = [initial]
    truncated = not workspace.consume_search_state()

 # PAC establishes its pose progressively from RMSD1 to the explicit second
 # and third reference-shell molecules, then uses that shared RMSD3 pose to
 # choose the remaining N-3 partners before one final atom-micro overlay.
    for reference in reference_shell.members[1:3]:
        if truncated:
            break
        next_by_signature: dict[tuple[Any, ...], _SearchState] = {}
        for state in states:
            options = _candidate_options(
                workspace,
                state,
                reference,
                predicted_pool,
                refit=reference.rank == 2,
            )
            for candidate in options:
                signature = _state_signature(candidate)
                existing = next_by_signature.get(signature)
                if existing is None or _state_rank(candidate) < _state_rank(existing):
                    next_by_signature[signature] = candidate
            if (
                "search_state_budget" in workspace.truncation_reasons
                or "seed_hypothesis_budget" in workspace.truncation_reasons
            ):
                truncated = True
                break
            if not workspace.consume_search_state():
                truncated = True
                break
            signature = _state_signature(state)
            existing = next_by_signature.get(signature)
            if existing is None or _state_rank(state) < _state_rank(existing):
                next_by_signature[signature] = state
            if truncated:
                break
        ranked = sorted(next_by_signature.values(), key=_state_rank)
        states = ranked or states
        if truncated:
            break

    if truncated:
        best = min(states, key=_state_rank)
        best = replace(
            best,
            overlay=_fit_overlay(
                best.nodes,
                allow_inversion=workspace.config.allow_inversion,
            ),
        )
    else:
        best, states_explored, growth_truncated = _search_remaining_exact(
            workspace,
            tuple(states),
            reference_shell.members[3:],
            predicted_pool,
            states_explored=workspace.search_states_consumed - search_start,
        )
        truncated = truncated or growth_truncated
    states_explored = workspace.search_states_consumed - search_start
    seed_total = workspace.seed_hypotheses_attempted - seed_attempt_start
    seed_evaluated = workspace.seed_hypotheses_consumed - seed_consumed_start
    complete = bool(
        not truncated
        and reference_shell.complete
        and predicted_pool.complete
        and not workspace.truncation_reasons
    )
    return _SearchOutcome(
        state=best,
        complete=complete,
        states_explored=states_explored,
        seed_hypotheses_total=seed_total,
        seed_hypotheses_evaluated=seed_evaluated,
        truncation_reasons=tuple(sorted(workspace.truncation_reasons)),
    )


def _cluster_shape(images: tuple[ComponentImage, ...]) -> tuple[float, float]:
    if not images:
        return math.nan, math.nan
    points = torch.stack(
        [image.centroid_cart.detach().cpu().to(torch.float64) for image in images]
    )
    centered = points - points.mean(dim=0, keepdim=True)
    radius = math.sqrt(float(centered.square().sum(dim=-1).mean().item()))
    if len(points) < 2:
        return radius, 0.0
    covariance = centered.T @ centered / float(len(points))
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
    maximum = float(eigenvalues[-1].item())
    anisotropy = (
        0.0 if maximum <= 1.0e-12 else 1.0 - float(eigenvalues[0].item()) / maximum
    )
    return radius, anisotropy


def _empty_evaluation(
    config: PackingConfig,
    *,
    status: str,
    reason: str,
    reference_center: ComponentImage | None = None,
    search_complete: bool = False,
    center_hypotheses_total: int = 0,
    center_hypotheses_evaluated: int = 0,
    truncation_reasons: tuple[str, ...] = (),
) -> PackingEvaluation:
    candidate_budget = int(config.max_periodic_candidates)
    return PackingEvaluation(
        status=status,
        atom_scope=config.atom_scope,
        molecule_rmsd_tolerance_A=config.molecule_rmsd_tolerance_A,
        distance_tolerance_fraction=float(config.distance_tolerance_fraction),
        angle_tolerance_deg=float(config.angle_tolerance_deg),
        allow_inversion=bool(config.allow_inversion),
        require_all_component_types=bool(config.require_all_component_types),
        n_requested=int(config.shell_size),
        n_assigned=0,
        n_matched=0,
        passed=False,
        rmsd_assigned_A=math.nan,
        rmsd_matched_A=math.nan,
        rmsd_full_shell_A=math.nan,
        molecule_macro_rmsd_A=math.nan,
        anchor_component_type=None,
        anchor_reference_component_id=(
            None if reference_center is None else int(reference_center.component_id)
        ),
        anchor_predicted_component_id=None,
        inversion_used=False,
        search_complete=search_complete,
        assignment_converged=None,
        candidate_pool_size=0,
        candidate_budget=candidate_budget,
        candidate_truncated="periodic_candidate_budget" in truncation_reasons,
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
        public_spec_aligned=True,
        ignore_bond_types=bool(config.ignore_bond_types),
        dedup_tolerance_A=float(config.dedup_tolerance_A),
        alignment_target=_ALIGNMENT_TARGET,
        shell_definition=_SHELL_DEFINITION,
        linkage="single",
        descriptor_backend=_DESCRIPTOR_BACKEND,
        search_strategy=_SEARCH_STRATEGY,
        center_hypotheses_total=center_hypotheses_total,
        center_hypotheses_evaluated=center_hypotheses_evaluated,
        max_periodic_candidates=int(config.max_periodic_candidates),
        max_atom_mappings=int(config.max_atom_mappings),
        max_seed_hypotheses=int(config.max_seed_hypotheses),
        max_search_states=int(config.max_search_states),
        search_truncation_reasons=truncation_reasons,
    )


def _with_budget_usage(
    result: PackingEvaluation,
    workspace: _Workspace,
    *,
    start: _BudgetSnapshot | None = None,
) -> PackingEvaluation:
    """Attach either global or per-centre budget consumption to a result."""

    if start is None:
        centers = result.center_results
        if centers:
            periodic_total = sum(
                center.periodic_candidates_consumed for center in centers
            )
            atom_total = sum(center.atom_mappings_consumed for center in centers)
            seed_total = sum(center.seed_hypotheses_consumed for center in centers)
            search_total = sum(center.search_states_consumed for center in centers)
            periodic_consumed = max(
                (center.periodic_candidates_consumed for center in centers),
                default=0,
            )
            atom_consumed = max(
                (center.atom_mappings_consumed for center in centers),
                default=0,
            )
            seed_consumed = max(
                (center.seed_hypotheses_consumed for center in centers),
                default=0,
            )
            search_consumed = max(
                (center.search_states_consumed for center in centers),
                default=0,
            )
            periodic_truncated = any(
                center.periodic_candidates_truncated for center in centers
            )
            atom_truncated = any(center.atom_mappings_truncated for center in centers)
            seed_truncated = any(center.seed_hypotheses_truncated for center in centers)
            search_truncated = any(center.search_states_truncated for center in centers)
        else:
            periodic_consumed = workspace.periodic_candidates_consumed
            atom_consumed = workspace.atom_mappings_consumed
            seed_consumed = workspace.seed_hypotheses_consumed
            search_consumed = workspace.search_states_consumed
            periodic_total = periodic_consumed
            atom_total = atom_consumed
            seed_total = seed_consumed
            search_total = search_consumed
            periodic_truncated = workspace.periodic_candidates_truncated
            atom_truncated = workspace.atom_mappings_truncated
            seed_truncated = workspace.seed_hypotheses_truncated
            search_truncated = workspace.search_states_truncated
    else:
        periodic_consumed = (
            workspace.periodic_candidates_consumed - start.periodic_candidates
        )
        atom_consumed = workspace.atom_mappings_consumed - start.atom_mappings
        seed_consumed = workspace.seed_hypotheses_consumed - start.seed_hypotheses
        search_consumed = workspace.search_states_consumed - start.search_states
        periodic_total = periodic_consumed
        atom_total = atom_consumed
        seed_total = seed_consumed
        search_total = search_consumed
        reasons = set(result.search_truncation_reasons)
        periodic_truncated = "periodic_candidate_budget" in reasons
        atom_truncated = "atom_mapping_budget" in reasons
        seed_truncated = "seed_hypothesis_budget" in reasons
        search_truncated = "search_state_budget" in reasons
    return replace(
        result,
        candidate_budget=int(workspace.config.max_periodic_candidates),
        candidate_truncated=bool(periodic_truncated),
        max_periodic_candidates=int(workspace.config.max_periodic_candidates),
        periodic_candidates_consumed=int(periodic_consumed),
        periodic_candidates_consumed_total=int(periodic_total),
        periodic_candidates_truncated=bool(periodic_truncated),
        max_atom_mappings=int(workspace.config.max_atom_mappings),
        atom_mappings_consumed=int(atom_consumed),
        atom_mappings_consumed_total=int(atom_total),
        atom_mappings_truncated=bool(atom_truncated),
        max_seed_hypotheses=int(workspace.config.max_seed_hypotheses),
        seed_hypotheses_consumed=int(seed_consumed),
        seed_hypotheses_consumed_total=int(seed_total),
        seed_hypotheses_truncated=bool(seed_truncated),
        max_search_states=int(workspace.config.max_search_states),
        search_states_consumed=int(search_consumed),
        search_states_consumed_total=int(search_total),
        search_states_truncated=bool(search_truncated),
    )


def _evaluate_outcome(
    workspace: _Workspace,
    reference_shell: _ImagePool,
    predicted_pool: _ImagePool,
    outcome: _SearchOutcome,
    *,
    center_hypotheses_total: int,
    center_hypotheses_evaluated: int,
) -> PackingEvaluation:
    state = outcome.state
    nodes = state.nodes
    overlay = _fit_overlay(
        nodes,
        allow_inversion=workspace.config.allow_inversion,
    )
    proper_overlay = (
        _fit_overlay(nodes, allow_inversion=False)
        if workspace.config.allow_inversion
        else overlay
    )
    assigned_nodes = _diagnostic_assignments(
        workspace,
        nodes,
        reference_shell,
        predicted_pool,
        overlay,
    )
    matched_signatures = {
        (
            node.reference.rank,
            _image_key(node.predicted),
            node.predicted_order,
        )
        for node in nodes
    }
    required = Counter(member.chemistry_key for member in reference_shell.members)
    matched = Counter(node.reference.chemistry_key for node in nodes)
    coverage = {
        key: float(matched.get(key, 0) / count)
        for key, count in sorted(required.items())
    }
    all_types = bool(required) and all(matched.get(key, 0) > 0 for key in required)
    truncation_reasons = tuple(
        sorted(set(outcome.truncation_reasons) | workspace.truncation_reasons)
    )
    search_complete = bool(outcome.complete and not truncation_reasons)
    cluster_threshold = workspace.config.molecule_rmsd_tolerance_A
    rmsd_pass = (
        True if cluster_threshold is None else overlay.rmsd_A < float(cluster_threshold)
    )
    descriptor_match = len(nodes) >= int(workspace.config.required_matches)
    passed = bool(
        descriptor_match
        and (not workspace.config.require_all_component_types or all_types)
        and rmsd_pass
        and search_complete
    )

    matches: list[PackingMoleculeMatch] = []
    assigned_squared_error = 0.0
    assigned_atom_count = 0
    for node in assigned_nodes:
        moving = _ordered_coords(node.predicted, node.predicted_order)
        fixed = node.reference.image.cart_coords.detach().cpu().to(torch.float64)
        residual = _transform(moving, overlay) - fixed
        squared_error = float(residual.square().sum().item())
        atom_count = int(fixed.shape[0])
        molecule_rmsd = math.sqrt(squared_error / max(1, atom_count))
        assigned_squared_error += squared_error
        assigned_atom_count += atom_count
        node_signature = (
            node.reference.rank,
            _image_key(node.predicted),
            node.predicted_order,
        )
        is_matched = node_signature in matched_signatures
        matched_predecessors = (
            tuple(
                other for other in nodes if other.reference.rank < node.reference.rank
            )
            if is_matched
            else ()
        )
        pair_errors = [
            _pair_distance_error(workspace, other, node)
            for other in matched_predecessors
        ]
        triangle_errors = [
            _triangle_angle_error(nodes[0], other, node)
            for other in nodes[1:]
            if is_matched and other.reference.rank < node.reference.rank
        ]
        max_pair_error = max(pair_errors, default=math.nan if not is_matched else 0.0)
        max_triangle_error = max(
            triangle_errors,
            default=math.nan if not is_matched else 0.0,
        )
        matches.append(
            PackingMoleculeMatch(
                reference_component_id=int(node.reference.image.component_id),
                reference_symop_index=int(node.reference.image.symop_index),
                reference_cell_shift=tuple(
                    int(value) for value in node.reference.image.supercell_shift
                ),
                predicted_component_id=int(node.predicted.component_id),
                predicted_symop_index=int(node.predicted.symop_index),
                predicted_cell_shift=tuple(
                    int(value) for value in node.predicted.supercell_shift
                ),
                component_type=node.reference.chemistry_key,
                atom_count=atom_count,
                rmsd_A=float(molecule_rmsd),
                radial_relative_error=max_pair_error,
                angular_error_deg=max_triangle_error,
                matched=is_matched,
                max_interatomic_distance_relative_error=max_pair_error,
                max_triangle_angle_error_deg=max_triangle_error,
                shell_rank=int(node.reference.rank),
            )
        )

    reference_images = tuple(node.reference.image for node in nodes)
    predicted_images = tuple(
        replace(
            node.predicted,
            centroid_cart=(
                node.predicted.centroid_cart.detach().cpu().to(torch.float64)
                @ overlay.rotation
                + overlay.translation
            ),
        )
        for node in nodes
    )
    ref_rg, ref_anisotropy = _cluster_shape(reference_images)
    pred_rg, pred_anisotropy = _cluster_shape(predicted_images)
    rmsd_assigned = (
        math.sqrt(assigned_squared_error / assigned_atom_count)
        if assigned_atom_count
        else math.nan
    )
    failure_reasons = list(truncation_reasons)
    if len(nodes) < int(workspace.config.required_matches):
        failure_reasons.append("partial_molecular_correspondence")
    if not rmsd_pass:
        failure_reasons.append("cluster_rmsd_threshold")
    status = (
        "incomplete_search"
        if not search_complete
        else "complete_match"
        if descriptor_match
        else "complete_no_match"
    )
    return PackingEvaluation(
        status=status,
        atom_scope=workspace.config.atom_scope,
        molecule_rmsd_tolerance_A=workspace.config.molecule_rmsd_tolerance_A,
        distance_tolerance_fraction=float(workspace.config.distance_tolerance_fraction),
        angle_tolerance_deg=float(workspace.config.angle_tolerance_deg),
        allow_inversion=bool(workspace.config.allow_inversion),
        require_all_component_types=bool(workspace.config.require_all_component_types),
        n_requested=int(workspace.config.shell_size),
        n_assigned=len(assigned_nodes),
        n_matched=len(nodes),
        passed=passed,
        rmsd_assigned_A=float(rmsd_assigned),
        rmsd_matched_A=float(overlay.rmsd_A),
        rmsd_full_shell_A=(
            float(overlay.rmsd_A)
            if len(nodes) == int(workspace.config.shell_size)
            else math.nan
        ),
        proper_only_selected_correspondence_rmsd_A=float(proper_overlay.rmsd_A),
        molecule_macro_rmsd_A=float(
            sum(overlay.molecule_rmsd_A) / len(overlay.molecule_rmsd_A)
        ),
        anchor_component_type=reference_shell.members[0].chemistry_key,
        anchor_reference_component_id=int(
            reference_shell.members[0].image.component_id
        ),
        anchor_predicted_component_id=int(nodes[0].predicted.component_id),
        inversion_used=bool(overlay.inversion_used),
        search_complete=search_complete,
        assignment_converged=search_complete,
        candidate_pool_size=len(predicted_pool.members),
        candidate_budget=workspace.candidate_budget,
        candidate_truncated=bool(predicted_pool.truncated),
        candidate_radial_cutoff_A=float(predicted_pool.cutoff_A),
        component_required=dict(required),
        component_matched=dict(matched),
        component_coverage=coverage,
        worst_component_coverage=min(coverage.values()) if coverage else 0.0,
        cluster_rg_reference_A=ref_rg,
        cluster_rg_predicted_A=pred_rg,
        cluster_anisotropy_reference=ref_anisotropy,
        cluster_anisotropy_predicted=pred_anisotropy,
        molecule_matches=tuple(matches),
        failure_reason="; ".join(failure_reasons) if failure_reasons else None,
        public_spec_aligned=True,
        ignore_bond_types=bool(workspace.config.ignore_bond_types),
        dedup_tolerance_A=float(workspace.config.dedup_tolerance_A),
        alignment_target=_ALIGNMENT_TARGET,
        shell_definition=_SHELL_DEFINITION,
        linkage="single",
        descriptor_backend=_DESCRIPTOR_BACKEND,
        search_strategy=_SEARCH_STRATEGY,
        rmsd1_A=float(state.rmsd1_A),
        rmsd3_A=float(state.rmsd3_A),
        center_hypotheses_total=center_hypotheses_total,
        center_hypotheses_evaluated=center_hypotheses_evaluated,
        seed_hypotheses_total=outcome.seed_hypotheses_total,
        seed_hypotheses_evaluated=outcome.seed_hypotheses_evaluated,
        search_states_explored=outcome.states_explored,
        shell_boundary_tie_count=reference_shell.boundary_tie_count,
        candidate_contact_cutoff_A=float(predicted_pool.cutoff_A),
        max_periodic_candidates=int(workspace.config.max_periodic_candidates),
        periodic_candidates_consumed=workspace.periodic_candidates_consumed,
        periodic_candidates_truncated=workspace.periodic_candidates_truncated,
        max_atom_mappings=int(workspace.config.max_atom_mappings),
        atom_mappings_consumed=workspace.atom_mappings_consumed,
        atom_mappings_truncated=workspace.atom_mappings_truncated,
        max_seed_hypotheses=int(workspace.config.max_seed_hypotheses),
        seed_hypotheses_consumed=workspace.seed_hypotheses_consumed,
        seed_hypotheses_truncated=workspace.seed_hypotheses_truncated,
        max_search_states=int(workspace.config.max_search_states),
        search_states_consumed=workspace.search_states_consumed,
        search_states_truncated=workspace.search_states_truncated,
        global_rotation=tuple(
            tuple(float(value) for value in row)
            for row in overlay.rotation.detach().cpu().tolist()
        ),
        global_translation_A=tuple(
            float(value) for value in overlay.translation.detach().cpu().tolist()
        ),
        search_truncation_reasons=truncation_reasons,
    )


def _result_rank(result: PackingEvaluation) -> tuple[Any, ...]:
    rmsd = result.rmsd_matched_A if math.isfinite(result.rmsd_matched_A) else math.inf
    return (
        -int(result.n_matched),
        rmsd,
        0 if result.search_complete else 1,
        1 if result.inversion_used else 0,
        int(result.anchor_reference_component_id or 0),
        int(result.anchor_predicted_component_id or 0),
    )


def _center_summary(
    result: PackingEvaluation,
    reference_center: ComponentImage,
    *,
    evaluated: bool,
) -> PackingCenterEvaluation:
    center_match = next(
        (match for match in result.molecule_matches if match.shell_rank == 0),
        None,
    )
    return PackingCenterEvaluation(
        reference_center_component_id=int(reference_center.component_id),
        reference_center_symop_index=int(reference_center.symop_index),
        reference_center_unit_shift=tuple(
            int(value) for value in reference_center.unit_shift
        ),
        status=result.status,
        evaluated=bool(evaluated),
        search_complete=bool(result.search_complete),
        n_assigned=int(result.n_assigned),
        n_matched=int(result.n_matched),
        passed=result.passed if result.search_complete else None,
        rmsd_assigned_A=float(result.rmsd_assigned_A),
        rmsd_matched_A=float(result.rmsd_matched_A),
        rmsd_full_shell_A=float(result.rmsd_full_shell_A),
        rmsd1_A=float(result.rmsd1_A),
        rmsd3_A=float(result.rmsd3_A),
        proper_only_selected_correspondence_rmsd_A=float(
            result.proper_only_selected_correspondence_rmsd_A
        ),
        predicted_center_component_id=(
            None if center_match is None else int(center_match.predicted_component_id)
        ),
        predicted_center_symop_index=(
            None if center_match is None else int(center_match.predicted_symop_index)
        ),
        predicted_center_cell_shift=(
            None
            if center_match is None
            else tuple(int(value) for value in center_match.predicted_cell_shift)
        ),
        inversion_used=bool(result.inversion_used),
        center_hypotheses_total=int(result.center_hypotheses_total),
        center_hypotheses_evaluated=int(result.center_hypotheses_evaluated),
        seed_hypotheses_total=int(result.seed_hypotheses_total),
        seed_hypotheses_evaluated=int(result.seed_hypotheses_evaluated),
        search_states_explored=int(result.search_states_explored),
        candidate_pool_size=int(result.candidate_pool_size),
        candidate_budget=int(result.candidate_budget),
        candidate_truncated=bool(result.candidate_truncated),
        shell_boundary_tie_count=int(result.shell_boundary_tie_count),
        candidate_contact_cutoff_A=float(result.candidate_contact_cutoff_A),
        max_periodic_candidates=int(result.max_periodic_candidates),
        periodic_candidates_consumed=int(result.periodic_candidates_consumed),
        periodic_candidates_truncated=bool(result.periodic_candidates_truncated),
        max_atom_mappings=int(result.max_atom_mappings),
        atom_mappings_consumed=int(result.atom_mappings_consumed),
        atom_mappings_truncated=bool(result.atom_mappings_truncated),
        max_seed_hypotheses=int(result.max_seed_hypotheses),
        seed_hypotheses_consumed=int(result.seed_hypotheses_consumed),
        seed_hypotheses_truncated=bool(result.seed_hypotheses_truncated),
        max_search_states=int(result.max_search_states),
        search_states_consumed=int(result.search_states_consumed),
        search_states_truncated=bool(result.search_states_truncated),
        global_rotation=result.global_rotation,
        global_translation_A=result.global_translation_A,
        search_truncation_reasons=tuple(result.search_truncation_reasons),
        failure_reason=result.failure_reason,
    )


def _mark_incomplete(
    result: PackingEvaluation,
    reasons: tuple[str, ...],
) -> PackingEvaluation:
    ordered_reasons = tuple(sorted(set(reasons)))
    failure_parts = [result.failure_reason, *ordered_reasons]
    failure_reason = "; ".join(dict.fromkeys(value for value in failure_parts if value))
    return replace(
        result,
        status="incomplete_search",
        passed=False,
        search_complete=False,
        assignment_converged=False,
        search_truncation_reasons=ordered_reasons,
        failure_reason=failure_reason or None,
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
        if math.isclose(
            float(value.dedup_tolerance_A),
            float(config.dedup_tolerance_A),
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            return value
        return build_geometry_context(
            value.asu,
            meta=meta or {},
            source_cif_root=source_cif_root,
            atom_scope=config.atom_scope,
            dedup_tolerance_A=config.dedup_tolerance_A,
            symmetry_override=value.symmetry,
        )
    return build_geometry_context(
        value,
        meta=meta or {},
        source_cif_root=source_cif_root,
        atom_scope=config.atom_scope,
        dedup_tolerance_A=config.dedup_tolerance_A,
    )


def evaluate_packing_fast(
    predicted: Any,
    reference: Any,
    config: PackingConfig,
    *,
    predicted_meta: Mapping[str, Any] | None,
    reference_meta: Mapping[str, Any] | None,
    source_cif_root: str | None,
) -> PackingEvaluation:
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
    workspace = _Workspace(
        predicted_context=predicted_context,
        reference_context=reference_context,
        config=config,
    )
    if (
        not workspace.predicted_crystal.unit_components
        or not workspace.reference_crystal.unit_components
    ):
        return _empty_evaluation(
            config,
            status="inapplicable",
            reason="No molecular components are available",
        )

    type_sizes: dict[str, int] = {}
    for image in workspace.reference_crystal.unit_components:
        chemistry = workspace.chemistry(image, side="reference")
        type_sizes[chemistry] = max(
            type_sizes.get(chemistry, 0),
            int(image.cart_coords.shape[0]),
        )
    all_anchor_types = sorted(type_sizes, key=lambda key: (-type_sizes[key], key))
    selected_anchor_types = all_anchor_types
    if config.max_anchor_types is not None:
        selected_anchor_types = all_anchor_types[: int(config.max_anchor_types)]
    selected_type_set = frozenset(selected_anchor_types)
    type_priority = {key: index for index, key in enumerate(all_anchor_types)}
    reference_by_component: dict[int, ComponentImage] = {}
    for image in sorted(workspace.reference_crystal.unit_components, key=_image_key):
        reference_by_component.setdefault(int(image.component_id), image)
    all_reference_anchors = sorted(
        reference_by_component.values(),
        key=lambda image: (
            type_priority[workspace.chemistry(image, side="reference")],
            int(image.component_id),
            _image_key(image),
        ),
    )
    reference_anchors = tuple(
        image
        for image in all_reference_anchors
        if workspace.chemistry(image, side="reference") in selected_type_set
    )
    filtered_reference_anchors = tuple(
        image
        for image in all_reference_anchors
        if workspace.chemistry(image, side="reference") not in selected_type_set
    )
    predicted_anchors = sorted(
        workspace.predicted_crystal.unit_components,
        key=_image_key,
    )

    center_evaluations: list[PackingEvaluation] = []
    center_summaries: list[PackingCenterEvaluation] = []
    center_hypotheses_total = 0
    center_hypotheses_evaluated = 0

    for reference_anchor in filtered_reference_anchors:
        center_result = _empty_evaluation(
            config,
            status="incomplete_search",
            reason="anchor_type_budget",
            reference_center=reference_anchor,
            truncation_reasons=("anchor_type_budget",),
        )
        center_evaluations.append(center_result)
        center_summaries.append(
            _center_summary(center_result, reference_anchor, evaluated=False)
        )

    for reference_anchor in reference_anchors:
 # Truncation is scoped to one independent reference centre. The final
 # aggregate later unions these reasons, while a clean centre is not
 # contaminated merely because another centre exhausted a budget.
        workspace.truncation_reasons.clear()
        budget_start = workspace.begin_center_budget()
        reference_shell = _reference_shell(workspace, reference_anchor)
        if not reference_shell.complete or len(reference_shell.members) < int(
            config.shell_size
        ):
            if reference_shell.reason:
                workspace.truncation_reasons.add(reference_shell.reason)
            reasons = tuple(sorted(workspace.truncation_reasons))
            center_result = _empty_evaluation(
                config,
                status="incomplete_search",
                reason="; ".join(reasons) or "Reference shell construction failed",
                reference_center=reference_anchor,
                truncation_reasons=reasons,
            )
            center_result = _with_budget_usage(
                center_result,
                workspace,
                start=budget_start,
            )
            center_evaluations.append(center_result)
            center_summaries.append(
                _center_summary(center_result, reference_anchor, evaluated=False)
            )
            continue

        reference_chemistry = workspace.chemistry(
            reference_anchor,
            side="reference",
        )
        best_for_center: PackingEvaluation | None = None
        local_total = 0
        local_evaluated = 0
        stop_hypotheses = False
        for predicted_anchor in predicted_anchors:
            if (
                workspace.chemistry(predicted_anchor, side="predicted")
                != reference_chemistry
            ):
                continue
            orders = workspace.compatible_orders(
                int(predicted_anchor.component_id),
                int(reference_anchor.component_id),
            )
            for order in orders:
                local_total += 1
                center_hypotheses_total += 1
                if not workspace.consume_seed_hypothesis():
                    stop_hypotheses = True
                    break
                predicted_pool = _predicted_pool(
                    workspace,
                    predicted_anchor,
                    reference_shell,
                )
                outcome = _progressive_search(
                    workspace,
                    reference_shell,
                    predicted_pool,
                    predicted_anchor,
                    order,
                )
                local_evaluated += 1
                center_hypotheses_evaluated += 1
                result = _evaluate_outcome(
                    workspace,
                    reference_shell,
                    predicted_pool,
                    outcome,
                    center_hypotheses_total=local_total,
                    center_hypotheses_evaluated=local_evaluated,
                )
                if best_for_center is None or _result_rank(result) < _result_rank(
                    best_for_center
                ):
                    best_for_center = result
                if (
                    best_for_center.n_matched == int(config.shell_size)
                    and best_for_center.rmsd_matched_A <= 1.0e-10
                    and not best_for_center.inversion_used
                    and best_for_center.search_complete
                    and not workspace.truncation_reasons
                ):
                    stop_hypotheses = True
                    break
                if workspace.truncation_reasons:
                    stop_hypotheses = True
                    break
            if stop_hypotheses:
                break

        if best_for_center is None:
            reasons = tuple(sorted(workspace.truncation_reasons))
            best_for_center = _empty_evaluation(
                config,
                status="incomplete_search" if reasons else "complete_no_match",
                reason=(
                    "; ".join(reasons)
                    if reasons
                    else "No packing correspondence was found"
                ),
                reference_center=reference_anchor,
                search_complete=not reasons,
                center_hypotheses_total=local_total,
                center_hypotheses_evaluated=local_evaluated,
                truncation_reasons=reasons,
            )
        else:
            best_for_center = replace(
                best_for_center,
                center_hypotheses_total=local_total,
                center_hypotheses_evaluated=local_evaluated,
            )
            if workspace.truncation_reasons:
                best_for_center = _mark_incomplete(
                    best_for_center,
                    tuple(workspace.truncation_reasons),
                )

        best_for_center = _with_budget_usage(
            best_for_center,
            workspace,
            start=budget_start,
        )

        center_evaluations.append(best_for_center)
        center_summaries.append(
            _center_summary(
                best_for_center,
                reference_anchor,
                evaluated=bool(local_evaluated > 0 or best_for_center.search_complete),
            )
        )

    if not center_evaluations:
        return _empty_evaluation(
            config,
            status="complete_no_match",
            reason="No eligible independent reference centre was available",
            search_complete=True,
        )

    best = min(center_evaluations, key=_result_rank)
    aggregate_complete = all(center.search_complete for center in center_evaluations)
    aggregate_reasons = tuple(
        sorted(
            {
                reason
                for center in center_evaluations
                for reason in center.search_truncation_reasons
            }
        )
    )
    if aggregate_complete:
        status = (
            "complete_match"
            if best.n_matched >= int(config.required_matches)
            else "complete_no_match"
        )
        failure_reason = best.failure_reason
    else:
        status = "incomplete_search"
        failure_parts = [
            best.failure_reason,
            *(
                center.failure_reason
                for center in center_evaluations
                if not center.search_complete
            ),
        ]
        failure_reason = (
            "; ".join(dict.fromkeys(value for value in failure_parts if value)) or None
        )
    aggregate = replace(
        best,
        status=status,
        passed=bool(best.passed and aggregate_complete),
        search_complete=aggregate_complete,
        assignment_converged=(
            best.assignment_converged if aggregate_complete else False
        ),
        center_hypotheses_total=center_hypotheses_total,
        center_hypotheses_evaluated=center_hypotheses_evaluated,
        search_states_explored=workspace.search_states_consumed,
        search_truncation_reasons=aggregate_reasons,
        failure_reason=failure_reason,
        center_results=tuple(
            sorted(
                center_summaries,
                key=lambda center: (
                    type_priority[
                        workspace.reference_chemistry[
                            int(center.reference_center_component_id)
                        ]
                    ],
                    int(center.reference_center_component_id),
                    int(center.reference_center_symop_index),
                    tuple(center.reference_center_unit_shift),
                ),
            )
        ),
    )
    return _with_budget_usage(aggregate, workspace)


__all__ = ["evaluate_packing_fast"]
