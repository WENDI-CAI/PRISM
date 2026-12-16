"""Formal target-symmetry compliance and independent space-group detection."""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor

from prism.core.lattice_manifold import lattice_invariance_residual
from prism.core.orbit import (
    UnsupportedSpecialPositionError,
    validate_general_position_orbits,
)
from prism.core.symmetry import (
    extract_explicit_symmetry_ops,
    get_sym_ops_from_hall,
    spacegroup_number_from_symmetry_ops,
)
from prism.postprocess.geometry.periodic import (
    closest_lattice_shift,
    prepare_periodic_lattice,
)

SYMMETRY_ALGORITHM_VERSION = "conditioned-symmetry"
DEFAULT_SPGLIB_TOLERANCES_A = (1.0e-4, 1.0e-3, 1.0e-2, 5.0e-2, 1.0e-1)


def _metric_key(prefix: str, name: str) -> str:
    normalized = str(prefix).strip().rstrip(".")
    return f"{normalized}.{name}" if normalized else name


def _as_lattice(value: Any) -> Tensor:
    lattice = torch.as_tensor(value, dtype=torch.float64)
    if lattice.shape != (3, 3):
        raise ValueError(f"lattice must have shape [3, 3], got {tuple(lattice.shape)}")
    if not bool(torch.isfinite(lattice).all().item()):
        raise ValueError("lattice must contain only finite values")
    if abs(float(torch.det(lattice).item())) < 1.0e-12:
        raise ValueError("lattice must be nonsingular")
    return lattice


def _as_fractional_coordinates(value: Any) -> Tensor:
    coordinates = torch.as_tensor(value, dtype=torch.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(
            "full_cell_frac_coords must have shape [N, 3], got "
            f"{tuple(coordinates.shape)}"
        )
    if coordinates.shape[0] == 0:
        raise ValueError("full_cell_frac_coords must contain at least one site")
    if not bool(torch.isfinite(coordinates).all().item()):
        raise ValueError("full_cell_frac_coords must contain only finite values")
    return coordinates


def _encode_site_types(site_types: Any, *, num_sites: int) -> Tensor:
    """Encode scalar or composite site labels as consecutive integers."""

    if torch.is_tensor(site_types):
        raw = site_types.detach().cpu().numpy()
    else:
        raw = np.asarray(site_types)
    if raw.ndim not in (1, 2) or raw.shape[0] != num_sites:
        raise ValueError(
            "site_types must have shape [N] or [N, K] matching coordinates, "
            f"got {tuple(raw.shape)} for N={num_sites}"
        )
    if raw.dtype.kind in "fc" and not np.isfinite(raw).all():
        raise ValueError("site_types must contain only finite values")
    keys = (
        [(value.item() if hasattr(value, "item") else value,) for value in raw]
        if raw.ndim == 1
        else [
            tuple(value.item() if hasattr(value, "item") else value for value in row)
            for row in raw
        ]
    )
    mapping: dict[tuple[Any, ...], int] = {}
    encoded: list[int] = []
    for key in keys:
        try:
            code = mapping.setdefault(key, len(mapping))
        except TypeError as exc:
            raise ValueError("site_types rows must be hashable") from exc
        encoded.append(code)
    return torch.tensor(encoded, dtype=torch.long)


def _canonical_translation(value: Tensor, *, tolerance: float) -> Tensor:
    translation = torch.remainder(value, 1.0)
    near_boundary = torch.isclose(
        translation,
        torch.ones_like(translation),
        atol=float(tolerance),
        rtol=0.0,
    ) | torch.isclose(
        translation,
        torch.zeros_like(translation),
        atol=float(tolerance),
        rtol=0.0,
    )
    return torch.where(near_boundary, torch.zeros_like(translation), translation)


def _operation_key(
    operation: Tensor,
    *,
    tolerance: float,
) -> tuple[int | float, ...]:
    decimals = max(0, min(12, math.ceil(-math.log10(float(tolerance)))))
    rotation = torch.round(operation[:3, :3]).to(torch.int64).reshape(-1)
    translation = _canonical_translation(
        operation[:3, 3].to(torch.float64),
        tolerance=tolerance,
    )
    scale = float(10**decimals)
    translation = torch.round(translation * scale) / scale
    return tuple(int(value) for value in rotation.tolist()) + tuple(
        float(value) for value in translation.tolist()
    )


@dataclass(frozen=True)
class SymmetryOperationValidation:
    num_operations: int
    shape_valid: bool
    finite: bool
    homogeneous: bool
    integral_rotations: bool
    unimodular_rotations: bool
    duplicate_free: bool
    identity_present: bool
    inverse_closed: bool
    composition_closed: bool
    valid: bool
    errors: tuple[str, ...]


def validate_symmetry_operations(
    symmetry_ops: Any,
    *,
    tolerance: float = 1.0e-6,
) -> SymmetryOperationValidation:
    """Validate an affine operation set as a finite fractional group."""

    if not math.isfinite(float(tolerance)) or float(tolerance) <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    errors: list[str] = []
    try:
        operations = torch.as_tensor(symmetry_ops, dtype=torch.float64)
    except Exception as exc:  # noqa: BLE001 - malformed external array-likes vary
        return SymmetryOperationValidation(
            num_operations=0,
            shape_valid=False,
            finite=False,
            homogeneous=False,
            integral_rotations=False,
            unimodular_rotations=False,
            duplicate_free=False,
            identity_present=False,
            inverse_closed=False,
            composition_closed=False,
            valid=False,
            errors=(f"operations could not be converted to a tensor: {exc}",),
        )
    num_operations = int(operations.shape[0]) if operations.ndim else 0
    shape_valid = (
        operations.ndim == 3
        and operations.shape[0] > 0
        and tuple(operations.shape[1:]) == (4, 4)
    )
    if not shape_valid:
        errors.append("symmetry_ops must have non-empty shape [G, 4, 4]")
    finite = shape_valid and bool(torch.isfinite(operations).all().item())
    if shape_valid and not finite:
        errors.append("symmetry operations contain non-finite values")
    homogeneous = False
    integral = False
    unimodular = False
    duplicate_free = False
    identity_present = False
    inverse_closed = False
    composition_closed = False
    if finite:
        expected_bottom = operations.new_tensor([0.0, 0.0, 0.0, 1.0]).expand(
            num_operations, -1
        )
        homogeneous = bool(
            torch.allclose(
                operations[:, 3],
                expected_bottom,
                atol=float(tolerance),
                rtol=0.0,
            )
        )
        if not homogeneous:
            errors.append("symmetry operations are not homogeneous affine matrices")
        rounded_rotations = torch.round(operations[:, :3, :3])
        integral = bool(
            torch.allclose(
                operations[:, :3, :3],
                rounded_rotations,
                atol=float(tolerance),
                rtol=0.0,
            )
        )
        if not integral:
            errors.append("symmetry rotations are not integral")
        if integral:
            determinants = torch.det(rounded_rotations)
            unimodular = bool(
                torch.allclose(
                    determinants.abs(),
                    torch.ones_like(determinants),
                    atol=float(tolerance),
                    rtol=0.0,
                )
            )
            if not unimodular:
                errors.append("symmetry rotations are not unimodular")
    if finite and homogeneous and integral and unimodular:
        keys = [
            _operation_key(operation, tolerance=tolerance) for operation in operations
        ]
        key_set = set(keys)
        duplicate_free = len(key_set) == num_operations
        if not duplicate_free:
            errors.append(
                "symmetry operation set contains duplicates modulo lattice translations"
            )
        identity = torch.eye(4, dtype=operations.dtype, device=operations.device)
        identity_present = _operation_key(identity, tolerance=tolerance) in key_set
        if not identity_present:
            errors.append("symmetry operation set does not contain identity")
        try:
            inverse_closed = all(
                _operation_key(torch.linalg.inv(operation), tolerance=tolerance)
                in key_set
                for operation in operations
            )
        except RuntimeError:
            inverse_closed = False
        if not inverse_closed:
            errors.append("symmetry operation set is not closed under inverses")
        composition_closed = all(
            _operation_key(left @ right, tolerance=tolerance) in key_set
            for left in operations
            for right in operations
        )
        if not composition_closed:
            errors.append("symmetry operation set is not closed under composition")
    valid = all(
        (
            shape_valid,
            finite,
            homogeneous,
            integral,
            unimodular,
            duplicate_free,
            identity_present,
            inverse_closed,
            composition_closed,
        )
    )
    return SymmetryOperationValidation(
        num_operations=num_operations,
        shape_valid=shape_valid,
        finite=finite,
        homogeneous=homogeneous,
        integral_rotations=integral,
        unimodular_rotations=unimodular,
        duplicate_free=duplicate_free,
        identity_present=identity_present,
        inverse_closed=inverse_closed,
        composition_closed=composition_closed,
        valid=valid,
        errors=tuple(errors),
    )


def _exact_periodic_distances(
    deltas_frac: Tensor,
    lattice: Tensor,
    *,
    max_shift_candidates: int,
) -> Tensor:
    """Return exact closest-image distances for an arbitrary delta batch."""

    deltas = torch.as_tensor(
        deltas_frac,
        dtype=torch.float64,
        device=lattice.device,
    )
    if deltas.ndim != 2 or deltas.shape[1] != 3:
        raise ValueError("deltas_frac must have shape [P, 3]")
    if deltas.shape[0] == 0:
        return torch.empty((0,), dtype=torch.float64, device=lattice.device)
    if int(max_shift_candidates) < 1:
        raise ValueError("max_shift_candidates must be positive")

    periodic = prepare_periodic_lattice(lattice)
    transform = periodic.reduced_transform.to(
        device=lattice.device,
        dtype=torch.float64,
    )
    inverse_transform = torch.linalg.inv(transform)
    reduced_lattice = periodic.reduced_lattice.to(
        device=lattice.device,
        dtype=torch.float64,
    )
    reduced_inverse = torch.linalg.inv(reduced_lattice)
    reduced_deltas = deltas @ inverse_transform
    initial_shifts = -torch.round(reduced_deltas).to(torch.long)
    residuals = reduced_deltas + initial_shifts.to(torch.float64)
    upper_distances = torch.linalg.norm(residuals @ reduced_lattice, dim=-1)
    reciprocal_norms = torch.linalg.norm(reduced_inverse, dim=0)
    bounds = upper_distances[:, None] * reciprocal_norms[None, :] + 1.0e-12
    lows = torch.ceil(-residuals - bounds - 1.0e-12).to(torch.long)
    highs = torch.floor(-residuals + bounds + 1.0e-12).to(torch.long)
    output = torch.empty_like(upper_distances)
    groups: dict[tuple[int, ...], list[int]] = {}
    for index, (low, high) in enumerate(zip(lows.tolist(), highs.tolist())):
        groups.setdefault(tuple(low + high), []).append(index)

    for bounds_key, indices in groups.items():
        low = bounds_key[:3]
        high = bounds_key[3:]
        sizes = [int(high[axis] - low[axis] + 1) for axis in range(3)]
        candidate_count = math.prod(sizes)
        if candidate_count > int(max_shift_candidates):
            raise RuntimeError(
                "exact periodic symmetry search exceeds candidate budget: "
                f"{candidate_count} > {int(max_shift_candidates)}"
            )
        axes = [
            torch.arange(
                int(low[axis]),
                int(high[axis]) + 1,
                dtype=torch.long,
                device=lattice.device,
            )
            for axis in range(3)
        ]
        offsets = torch.cartesian_prod(*axes).reshape(-1, 3).to(torch.float64)
        group_indices = torch.tensor(
            indices,
            dtype=torch.long,
            device=lattice.device,
        )
        group_residuals = residuals.index_select(0, group_indices)
        candidate_cart = (
            group_residuals[:, None, :] + offsets[None, :, :]
        ) @ reduced_lattice
        output.index_copy_(
            0,
            group_indices,
            torch.linalg.norm(candidate_cart, dim=-1).amin(dim=-1),
        )
    return output


def _periodic_distance_matrix(
    left_frac: Tensor,
    right_frac: Tensor,
    lattice: Tensor,
    *,
    max_shift_candidates: int,
) -> Tensor:
    deltas = left_frac[:, None, :] - right_frac[None, :, :]
    return _exact_periodic_distances(
        deltas.reshape(-1, 3),
        lattice,
        max_shift_candidates=max_shift_candidates,
    ).reshape(left_frac.shape[0], right_frac.shape[0])


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(int(size)))
        self.rank = [0] * int(size)

    def find(self, value: int) -> int:
        current = int(value)
        while self.parent[current] != current:
            self.parent[current] = self.parent[self.parent[current]]
            current = self.parent[current]
        return current

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def _linear_assignment(cost: Tensor) -> tuple[Tensor, Tensor]:
    try:
        from scipy.optimize import linear_sum_assignment
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "scipy is required for one-to-one symmetry orbit assignment"
        ) from exc
    rows, columns = linear_sum_assignment(cost.detach().cpu().numpy())
    return (
        torch.as_tensor(rows, dtype=torch.long, device=cost.device),
        torch.as_tensor(columns, dtype=torch.long, device=cost.device),
    )


@dataclass(frozen=True)
class _CoordinateResiduals:
    operation_rms_A: tuple[float, ...]
    operation_max_A: tuple[float, ...]
    operation_permutations: tuple[tuple[int, ...], ...]
    orbit_multiplicities: tuple[int, ...]


@dataclass(frozen=True)
class SymmetryOperationMatches:
    """Chemistry-constrained action of affine operations on one full cell."""

    operation_rms_A: tuple[float, ...]
    operation_max_A: tuple[float, ...]
    operation_permutations: tuple[tuple[int, ...], ...]


def _unique_position_count(
    coordinates: Tensor,
    lattice: Tensor,
    *,
    tolerance_A: float,
    max_shift_candidates: int,
) -> int:
    if coordinates.shape[0] <= 1:
        return int(coordinates.shape[0])
    distances = _periodic_distance_matrix(
        coordinates,
        coordinates,
        lattice,
        max_shift_candidates=max_shift_candidates,
    )
    union = _UnionFind(int(coordinates.shape[0]))
    near = torch.nonzero(
        distances <= float(tolerance_A),
        as_tuple=False,
    )
    for left, right in near.detach().cpu().tolist():
        union.union(int(left), int(right))
    return len({union.find(index) for index in range(int(coordinates.shape[0]))})


def _typed_periodic_operation_residuals(
    frac_coords: Tensor,
    site_types: Tensor,
    lattice: Tensor,
    operations: Tensor,
    *,
    position_tolerance_A: float,
    max_shift_candidates: int,
) -> _CoordinateResiduals:
    """Match each transformed typed site bijectively back to the full cell."""

    union = _UnionFind(int(frac_coords.shape[0]))
    operation_rms: list[float] = []
    operation_max: list[float] = []
    operation_permutations: list[tuple[int, ...]] = []
    unique_types = torch.unique(site_types, sorted=True)
    for operation in operations:
        transformed = frac_coords @ operation[:3, :3].transpose(0, 1) + operation[:3, 3]
        assigned_distances: list[Tensor] = []
        permutation = torch.full(
            (frac_coords.shape[0],),
            -1,
            dtype=torch.long,
            device=frac_coords.device,
        )
        for site_type in unique_types:
            indices = torch.where(site_types == site_type)[0]
            observed = transformed.index_select(0, indices)
            expected = frac_coords.index_select(0, indices)
            cost = _periodic_distance_matrix(
                observed,
                expected,
                lattice,
                max_shift_candidates=max_shift_candidates,
            )
            rows, columns = _linear_assignment(cost)
            assigned_distances.append(cost[rows, columns])
            source_indices = indices.index_select(0, rows).detach().cpu().tolist()
            target_indices = indices.index_select(0, columns).detach().cpu().tolist()
            for source, target in zip(source_indices, target_indices):
                union.union(int(source), int(target))
                permutation[int(source)] = int(target)
        if bool((permutation < 0).any().item()):
            raise RuntimeError("symmetry operation assignment left unmatched sites")
        values = torch.cat(assigned_distances)
        operation_rms.append(math.sqrt(float(values.square().mean().item())))
        operation_max.append(float(values.max().item()))
        operation_permutations.append(
            tuple(int(value) for value in permutation.detach().cpu().tolist())
        )

    members: dict[int, list[int]] = {}
    for index in range(int(frac_coords.shape[0])):
        members.setdefault(union.find(index), []).append(index)
    multiplicities: list[int] = []
    for indices in members.values():
        local = frac_coords.index_select(
            0,
            torch.tensor(indices, dtype=torch.long, device=frac_coords.device),
        )
        multiplicities.append(
            _unique_position_count(
                local,
                lattice,
                tolerance_A=position_tolerance_A,
                max_shift_candidates=max_shift_candidates,
            )
        )
    return _CoordinateResiduals(
        operation_rms_A=tuple(operation_rms),
        operation_max_A=tuple(operation_max),
        operation_permutations=tuple(operation_permutations),
        orbit_multiplicities=tuple(sorted(multiplicities)),
    )


def match_symmetry_operations(
    lattice: Any,
    full_cell_frac_coords: Any,
    site_types: Any,
    symmetry_ops: Any,
    *,
    position_tolerance_A: float = 1.0e-3,
    periodic_max_shift_candidates: int = 250_000,
) -> SymmetryOperationMatches:
    """Return typed periodic residuals and induced site permutations.

 The returned permutations are invariant to operation ordering and can be
 compared across equivalent cell bases once both structures share an
 authoritative atom correspondence.
 """

    tolerance = float(position_tolerance_A)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("position_tolerance_A must be finite and positive")
    if int(periodic_max_shift_candidates) < 1:
        raise ValueError("periodic_max_shift_candidates must be positive")
    cell_lattice = _as_lattice(lattice)
    coordinates = _as_fractional_coordinates(full_cell_frac_coords).to(
        device=cell_lattice.device
    )
    encoded_types = _encode_site_types(
        site_types,
        num_sites=int(coordinates.shape[0]),
    ).to(device=coordinates.device)
    validation = validate_symmetry_operations(symmetry_ops)
    if not validation.valid:
        raise ValueError(
            "symmetry_ops must form a valid finite affine group: "
            + "; ".join(validation.errors)
        )
    operations = torch.as_tensor(
        symmetry_ops,
        dtype=torch.float64,
        device=coordinates.device,
    )
    result = _typed_periodic_operation_residuals(
        coordinates,
        encoded_types,
        cell_lattice,
        operations,
        position_tolerance_A=tolerance,
        max_shift_candidates=int(periodic_max_shift_candidates),
    )
    return SymmetryOperationMatches(
        operation_rms_A=result.operation_rms_A,
        operation_max_A=result.operation_max_A,
        operation_permutations=result.operation_permutations,
    )


@dataclass(frozen=True)
class SymmetryMetadataResult:
    declared_spacegroup_number: int | None
    declared_hall_number: int | None
    declared_n_symops: int | None
    operation_count_matches_declared: bool | None
    hall_check_supported: bool
    hall_operations_match: bool | None
    hall_spacegroup_match: bool | None
    inferred_spacegroup_number: int | None
    operations_spacegroup_match: bool | None
    compliant: bool | None
    status: str
    error: str | None


@dataclass(frozen=True)
class LatticeSymmetryResult:
    supported: bool
    residuals: tuple[float, ...] | None
    residual_rms: float | None
    residual_max: float | None
    tolerance: float
    compliant: bool | None
    error: str | None


@dataclass(frozen=True)
class CoordinateSymmetryResult:
    supported: bool
    full_cell_site_count: int
    operation_position_rms_A: tuple[float, ...] | None
    operation_position_max_A: tuple[float, ...] | None
    position_rms_A: float | None
    position_max_A: float | None
    typed_full_cell_closed: bool | None
    expected_general_position_multiplicity: int
    orbit_multiplicities: tuple[int, ...] | None
    minimum_orbit_multiplicity: int | None
    maximum_orbit_multiplicity: int | None
    full_cell_count_multiple_of_group_order: bool
    general_position: bool | None
    tolerance_A: float
    error: str | None


@dataclass(frozen=True)
class SpglibToleranceDetection:
    tolerance_A: float
    status: str
    error: str | None
    spacegroup_number: int | None
    standardized_hall_number: int | None
    international_symbol: str | None
    hall_symbol: str | None
    num_operations: int | None
    target_spacegroup_match: bool | None
    target_hall_number_equal: bool | None
    target_operations_subset_of_detected: bool | None = None
    detected_strict_supergroup: bool | None = None
    operation_relation_error: str | None = None


@dataclass(frozen=True)
class SpglibDetectionSweep:
    available: bool
    status: str
    error: str | None
    detections: tuple[SpglibToleranceDetection, ...]
    spacegroup_stable: bool | None
    spacegroup_consensus_number: int | None
    target_spacegroup_match_any: bool | None
    target_spacegroup_match_all: bool | None
    target_operations_subset_any: bool | None = None
    target_operations_subset_all: bool | None = None
    detected_strict_supergroup_any: bool | None = None
    detected_strict_supergroup_all: bool | None = None


def _load_spglib() -> tuple[Any | None, str | None]:
    try:
        return importlib.import_module("spglib"), None
    except (ImportError, ModuleNotFoundError) as exc:
        return None, f"spglib unavailable: {exc}"


def _dataset_value(dataset: Any, key: str, default: Any = None) -> Any:
    if hasattr(dataset, key):
        return getattr(dataset, key)
    try:
        return dataset[key]
    except (KeyError, TypeError):
        return default


def _affine_operations_from_spglib(
    rotations: Any,
    translations: Any,
) -> Tensor:
    rotation_values = torch.as_tensor(rotations, dtype=torch.float64)
    translation_values = torch.as_tensor(translations, dtype=torch.float64)
    if (
        rotation_values.ndim != 3
        or tuple(rotation_values.shape[1:]) != (3, 3)
        or rotation_values.shape[0] == 0
    ):
        raise ValueError("detected rotations must have non-empty shape [G, 3, 3]")
    if translation_values.shape != (rotation_values.shape[0], 3):
        raise ValueError("detected translations must have shape [G, 3]")
    if not bool(torch.isfinite(rotation_values).all().item()) or not bool(
        torch.isfinite(translation_values).all().item()
    ):
        raise ValueError("detected operations must contain only finite values")
    operations = torch.zeros(
        (rotation_values.shape[0], 4, 4),
        dtype=torch.float64,
    )
    operations[:, :3, :3] = rotation_values
    operations[:, :3, 3] = translation_values
    operations[:, 3, 3] = 1.0
    return operations


def _operation_set_relation(
    target_operations: Any,
    detected_rotations: Any,
    detected_translations: Any,
    lattice: Tensor,
    *,
    tolerance_A: float,
) -> tuple[bool | None, bool | None, str | None]:
    """Compare affine sets in the input cell's basis and origin.

 Operation order and integer lattice translations are ignored. No relation
 is inferred from International or Hall numbers: if either operation set is
 unavailable or malformed, both booleans are unknown with an explanation.
 """

    try:
        target = torch.as_tensor(target_operations, dtype=torch.float64)
        detected = _affine_operations_from_spglib(
            detected_rotations,
            detected_translations,
        )
    except Exception as exc:  # noqa: BLE001 - optional backend payloads vary
        return None, None, f"operation data unavailable or malformed: {exc}"
    target_validation = validate_symmetry_operations(target, tolerance=1.0e-6)
    detected_validation = validate_symmetry_operations(detected, tolerance=1.0e-6)
    if not target_validation.valid:
        return (
            None,
            None,
            "target operation set is invalid: " + "; ".join(target_validation.errors),
        )
    if not detected_validation.valid:
        return (
            None,
            None,
            "detected operation set is invalid: "
            + "; ".join(detected_validation.errors),
        )

    def grouped(operations: Tensor) -> dict[tuple[int, ...], list[Tensor]]:
        groups: dict[tuple[int, ...], list[Tensor]] = {}
        for operation in operations:
            rounded = torch.round(operation[:3, :3]).to(torch.int64)
            key = tuple(int(value) for value in rounded.reshape(-1).tolist())
            groups.setdefault(key, []).append(operation[:3, 3].to(torch.float64))
        return groups

    target_groups = grouped(target)
    detected_groups = grouped(detected)
    periodic = prepare_periodic_lattice(lattice)
    for rotation_key, target_translations in target_groups.items():
        detected_translations_for_rotation = detected_groups.get(rotation_key, [])
        if len(target_translations) > len(detected_translations_for_rotation):
            return False, False, None
        costs = torch.empty(
            (
                len(target_translations),
                len(detected_translations_for_rotation),
            ),
            dtype=torch.float64,
        )
        for row, target_translation in enumerate(target_translations):
            for column, detected_translation in enumerate(
                detected_translations_for_rotation
            ):
                costs[row, column] = closest_lattice_shift(
                    target_translation - detected_translation,
                    periodic,
                ).distance_A
        rows, columns = _linear_assignment(costs)
        if rows.numel() != len(target_translations):
            return False, False, None
        if float(costs[rows, columns].max().item()) > float(tolerance_A):
            return False, False, None

    target_is_subset = True
    strict_supergroup = (
        detected_validation.num_operations > target_validation.num_operations
    )
    return target_is_subset, strict_supergroup, None


def _three_valued_any(values: Sequence[bool | None]) -> bool | None:
    if any(value is True for value in values):
        return True
    if values and all(value is False for value in values):
        return False
    return None


def _three_valued_all(values: Sequence[bool | None]) -> bool | None:
    if any(value is False for value in values):
        return False
    if values and all(value is True for value in values):
        return True
    return None


def detect_spacegroup_tolerance_sweep(
    lattice: Any,
    full_cell_frac_coords: Any,
    site_types: Any,
    *,
    tolerances_A: Sequence[float] = DEFAULT_SPGLIB_TOLERANCES_A,
    target_spacegroup_number: int | None = None,
    target_hall_number: int | None = None,
    target_symmetry_ops: Any | None = None,
) -> SpglibDetectionSweep:
    """Detect symmetry and compare operations in the input basis and origin.

 ``target_symmetry_ops`` is optional for API compatibility. When omitted,
 operation-set containment and strict-supergroup fields are explicitly
 unknown rather than inferred from International space-group numbers.
 """

    cell_lattice = _as_lattice(lattice)
    coordinates = _as_fractional_coordinates(full_cell_frac_coords)
    encoded_types = _encode_site_types(
        site_types,
        num_sites=int(coordinates.shape[0]),
    )
    tolerances = tuple(float(value) for value in tolerances_A)
    if not tolerances:
        raise ValueError("tolerances_A must contain at least one tolerance")
    if any(not math.isfinite(value) or value <= 0.0 for value in tolerances):
        raise ValueError("all spglib tolerances must be finite and positive")

    spglib, import_error = _load_spglib()
    if spglib is None:
        detections = tuple(
            SpglibToleranceDetection(
                tolerance_A=tolerance,
                status="unsupported",
                error=import_error,
                spacegroup_number=None,
                standardized_hall_number=None,
                international_symbol=None,
                hall_symbol=None,
                num_operations=None,
                target_spacegroup_match=None,
                target_hall_number_equal=None,
                operation_relation_error=import_error,
            )
            for tolerance in tolerances
        )
        return SpglibDetectionSweep(
            available=False,
            status="unsupported",
            error=import_error,
            detections=detections,
            spacegroup_stable=None,
            spacegroup_consensus_number=None,
            target_spacegroup_match_any=None,
            target_spacegroup_match_all=None,
            target_operations_subset_any=None,
            target_operations_subset_all=None,
            detected_strict_supergroup_any=None,
            detected_strict_supergroup_all=None,
        )

    cell = (
        cell_lattice.detach().cpu().numpy(),
        torch.remainder(coordinates, 1.0).detach().cpu().numpy(),
        encoded_types.add(1).detach().cpu().numpy().astype(np.intc),
    )
    detections_list: list[SpglibToleranceDetection] = []
    for tolerance in tolerances:
        try:
            dataset = spglib.get_symmetry_dataset(cell, symprec=float(tolerance))
            if dataset is None:
                detections_list.append(
                    SpglibToleranceDetection(
                        tolerance_A=tolerance,
                        status="not_found",
                        error="spglib did not find a symmetry dataset",
                        spacegroup_number=None,
                        standardized_hall_number=None,
                        international_symbol=None,
                        hall_symbol=None,
                        num_operations=None,
                        target_spacegroup_match=None,
                        target_hall_number_equal=None,
                        operation_relation_error=(
                            "spglib did not return detected operations"
                        ),
                    )
                )
                continue
            spacegroup_number = int(_dataset_value(dataset, "number"))
            hall_number_value = _dataset_value(dataset, "hall_number")
            hall_number = (
                int(hall_number_value) if hall_number_value is not None else None
            )
            rotations = _dataset_value(dataset, "rotations")
            translations = _dataset_value(dataset, "translations")
            if (rotations is None or translations is None) and hasattr(
                spglib, "get_symmetry"
            ):
                detected_symmetry = spglib.get_symmetry(
                    cell,
                    symprec=float(tolerance),
                )
                if detected_symmetry is not None:
                    rotations = _dataset_value(detected_symmetry, "rotations")
                    translations = _dataset_value(detected_symmetry, "translations")
            num_operations = len(rotations) if rotations is not None else None
            if target_symmetry_ops is None:
                target_subset: bool | None = None
                strict_supergroup: bool | None = None
                relation_error = "target_symmetry_ops were not provided"
            elif rotations is None or translations is None:
                target_subset = None
                strict_supergroup = None
                relation_error = "spglib did not expose detected rotations/translations"
            else:
                target_subset, strict_supergroup, relation_error = (
                    _operation_set_relation(
                        target_symmetry_ops,
                        rotations,
                        translations,
                        cell_lattice,
                        tolerance_A=tolerance,
                    )
                )
            detections_list.append(
                SpglibToleranceDetection(
                    tolerance_A=tolerance,
                    status="ok",
                    error=None,
                    spacegroup_number=spacegroup_number,
                    standardized_hall_number=hall_number,
                    international_symbol=str(
                        _dataset_value(dataset, "international", "")
                    ),
                    hall_symbol=str(_dataset_value(dataset, "hall", "")),
                    num_operations=(
                        int(num_operations) if num_operations is not None else None
                    ),
                    target_spacegroup_match=(
                        spacegroup_number == int(target_spacegroup_number)
                        if target_spacegroup_number is not None
                        else None
                    ),
                    target_hall_number_equal=(
                        hall_number == int(target_hall_number)
                        if target_hall_number is not None and hall_number is not None
                        else None
                    ),
                    target_operations_subset_of_detected=target_subset,
                    detected_strict_supergroup=strict_supergroup,
                    operation_relation_error=relation_error,
                )
            )
        except Exception as exc:  # noqa: BLE001 - isolate each optional backend call
            detections_list.append(
                SpglibToleranceDetection(
                    tolerance_A=tolerance,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                    spacegroup_number=None,
                    standardized_hall_number=None,
                    international_symbol=None,
                    hall_symbol=None,
                    num_operations=None,
                    target_spacegroup_match=None,
                    target_hall_number_equal=None,
                    operation_relation_error=(
                        "spglib detection failed before operation-set comparison"
                    ),
                )
            )

    successful = [item for item in detections_list if item.status == "ok"]
    successful_numbers = [
        int(item.spacegroup_number)
        for item in successful
        if item.spacegroup_number is not None
    ]
    stable = len(set(successful_numbers)) == 1 if successful_numbers else None
    consensus = successful_numbers[0] if stable is True and successful_numbers else None
    target_matches = [
        bool(item.target_spacegroup_match)
        for item in successful
        if item.target_spacegroup_match is not None
    ]
    target_subset_values = [
        item.target_operations_subset_of_detected for item in detections_list
    ]
    strict_supergroup_values = [
        item.detected_strict_supergroup for item in detections_list
    ]
    if len(successful) == len(detections_list):
        status = "ok" if stable is not False else "unstable"
        error = (
            None
            if stable is not False
            else "detected space group changes across tolerances"
        )
    elif successful:
        status = "partial"
        error = "one or more spglib tolerances did not produce a result"
    elif any(item.status == "not_found" for item in detections_list):
        status = "not_found"
        error = "spglib did not find symmetry at any requested tolerance"
    else:
        status = "error"
        error = "spglib failed at all requested tolerances"
    return SpglibDetectionSweep(
        available=True,
        status=status,
        error=error,
        detections=tuple(detections_list),
        spacegroup_stable=stable,
        spacegroup_consensus_number=consensus,
        target_spacegroup_match_any=(any(target_matches) if target_matches else None),
        target_spacegroup_match_all=(all(target_matches) if target_matches else None),
        target_operations_subset_any=_three_valued_any(target_subset_values),
        target_operations_subset_all=_three_valued_all(target_subset_values),
        detected_strict_supergroup_any=_three_valued_any(strict_supergroup_values),
        detected_strict_supergroup_all=_three_valued_all(strict_supergroup_values),
    )


def _origin_invariant_hall_components_match(
    observed: Tensor,
    expected: Tensor,
    *,
    tolerance: float,
) -> bool:
    """Reject Hall settings that differ in origin-invariant translations.

 An origin shift changes an operation translation only inside the column
 space of ``I - R``. Components orthogonal to that space are invariant.
 Matching those components per rotation distinguishes screw/glide settings
 that the legacy rotation-plus-centering signature conflates. A positive
 result is deliberately not treated as a full common-origin proof.
 """

    def grouped(operations: Tensor) -> dict[tuple[int, ...], list[Tensor]]:
        result: dict[tuple[int, ...], list[Tensor]] = {}
        for operation in operations:
            rotation = torch.round(operation[:3, :3]).to(torch.int64)
            key = tuple(int(value) for value in rotation.reshape(-1).tolist())
            result.setdefault(key, []).append(
                torch.remainder(operation[:3, 3].to(torch.float64), 1.0)
            )
        return result

    observed_groups = grouped(observed)
    expected_groups = grouped(expected)
    if set(observed_groups) != set(expected_groups):
        return False
    integer_shifts = torch.cartesian_prod(
        torch.arange(-1, 2, dtype=torch.float64),
        torch.arange(-1, 2, dtype=torch.float64),
        torch.arange(-1, 2, dtype=torch.float64),
    ).reshape(-1, 3)
    identity = torch.eye(3, dtype=torch.float64)
    for rotation_key in observed_groups:
        observed_translations = observed_groups[rotation_key]
        expected_translations = expected_groups[rotation_key]
        if len(observed_translations) != len(expected_translations):
            return False
        rotation = torch.tensor(rotation_key, dtype=torch.float64).reshape(3, 3)
        origin_action = identity - rotation
        projector = identity - origin_action @ torch.linalg.pinv(origin_action)
        cost = torch.empty(
            (len(observed_translations), len(expected_translations)),
            dtype=torch.float64,
        )
        for row, left in enumerate(observed_translations):
            for column, right in enumerate(expected_translations):
                delta = left - right
                residual = (delta[None, :] + integer_shifts) @ projector.T
                cost[row, column] = torch.linalg.norm(residual, dim=-1).min()
        rows, columns = _linear_assignment(cost)
        if rows.numel() != len(observed_translations):
            return False
        if float(cost[rows, columns].max().item()) > float(tolerance):
            return False
    return True


def _metadata_result(
    operations: Tensor,
    validation: SymmetryOperationValidation,
    *,
    declared_spacegroup_number: int | None,
    declared_hall_number: int | None,
    declared_n_symops: int | None,
) -> SymmetryMetadataResult:
    count_match = (
        validation.num_operations == int(declared_n_symops)
        if declared_n_symops is not None
        else None
    )
    spglib, import_error = _load_spglib()
    hall_supported = spglib is not None
    hall_operations_match: bool | None = None
    hall_spacegroup_match: bool | None = None
    inferred_spacegroup: int | None = None
    operations_spacegroup_match: bool | None = None
    errors: list[str] = []

    if validation.valid and hall_supported:
        try:
            inferred_spacegroup = int(spacegroup_number_from_symmetry_ops(operations))
            if declared_spacegroup_number is not None:
                operations_spacegroup_match = inferred_spacegroup == int(
                    declared_spacegroup_number
                )
        except Exception as exc:  # noqa: BLE001 - optional spglib API variants
            errors.append(f"could not infer operation IT number: {exc}")
        if declared_hall_number is not None:
            try:
                expected_operations = torch.as_tensor(
                    get_sym_ops_from_hall(int(declared_hall_number)),
                    dtype=torch.float64,
                    device=operations.device,
                )
                observed_keys = {
                    _operation_key(operation, tolerance=1.0e-7)
                    for operation in operations
                }
                expected_keys = {
                    _operation_key(operation, tolerance=1.0e-7)
                    for operation in expected_operations
                }
                if observed_keys == expected_keys:
                    hall_operations_match = True
                elif not _origin_invariant_hall_components_match(
                    operations,
                    expected_operations,
                    tolerance=1.0e-7,
                ):
                    hall_operations_match = False
                else:
                    hall_operations_match = None
                    errors.append(
                        "Hall operation set differs from the standard origin; "
                        "a common-origin equivalence proof is unavailable"
                    )
                sg_type = spglib.get_spacegroup_type(int(declared_hall_number))
                if sg_type is None:
                    raise ValueError("spglib returned no Hall type")
                hall_spacegroup = int(
                    sg_type.number if hasattr(sg_type, "number") else sg_type["number"]
                )
                hall_spacegroup_match = (
                    hall_spacegroup == int(declared_spacegroup_number)
                    if declared_spacegroup_number is not None
                    else None
                )
            except Exception as exc:  # noqa: BLE001 - optional spglib API variants
                errors.append(f"could not validate declared Hall setting: {exc}")
    elif not hall_supported and (
        declared_hall_number is not None or declared_spacegroup_number is not None
    ):
        errors.append(import_error or "spglib is unavailable")

    required_checks: list[bool | None] = [validation.valid]
    if declared_n_symops is not None:
        required_checks.append(count_match)
    if declared_spacegroup_number is not None:
        required_checks.append(operations_spacegroup_match)
    if declared_hall_number is not None:
        required_checks.append(hall_operations_match)
    if declared_hall_number is not None and declared_spacegroup_number is not None:
        required_checks.append(hall_spacegroup_match)
    if any(value is False for value in required_checks):
        compliant: bool | None = False
    elif any(value is None for value in required_checks):
        compliant = None
    else:
        compliant = True
    if not validation.valid:
        status = "invalid_operations"
    elif compliant is False:
        status = "mismatch"
    elif compliant is None:
        status = "unsupported"
    else:
        status = "ok"
    return SymmetryMetadataResult(
        declared_spacegroup_number=declared_spacegroup_number,
        declared_hall_number=declared_hall_number,
        declared_n_symops=declared_n_symops,
        operation_count_matches_declared=count_match,
        hall_check_supported=hall_supported,
        hall_operations_match=hall_operations_match,
        hall_spacegroup_match=hall_spacegroup_match,
        inferred_spacegroup_number=inferred_spacegroup,
        operations_spacegroup_match=operations_spacegroup_match,
        compliant=compliant,
        status=status,
        error="; ".join(errors) if errors else None,
    )


@dataclass(frozen=True)
class SymmetryEvaluationResult:
    """Target-operation compliance plus optional independent detection."""

    algorithm_version: str
    status: str
    complete: bool
    operation_validation: SymmetryOperationValidation
    metadata: SymmetryMetadataResult
    lattice: LatticeSymmetryResult
    coordinates: CoordinateSymmetryResult
    target_operations_compliant: bool | None
    general_position_contract_compliant: bool | None
    symmetry_compliant: bool | None
    spglib: SpglibDetectionSweep

    def to_metrics(self, prefix: str = "symmetry") -> dict[str, Any]:
        values: dict[str, Any] = {
            "algorithm_version": self.algorithm_version,
            "status": self.status,
            "complete": self.complete,
            "target_operations_compliant": self.target_operations_compliant,
            "general_position_contract_compliant": (
                self.general_position_contract_compliant
            ),
            "symmetry_compliant": self.symmetry_compliant,
        }
        for name, value in self.operation_validation.__dict__.items():
            values[f"group.{name}"] = value
        for name, value in self.metadata.__dict__.items():
            values[f"metadata.{name}"] = value
        for name, value in self.lattice.__dict__.items():
            values[f"lattice.{name}"] = value
        for name, value in self.coordinates.__dict__.items():
            values[f"coordinates.{name}"] = value
        values.update(
            {
                "spglib.available": self.spglib.available,
                "spglib.status": self.spglib.status,
                "spglib.error": self.spglib.error,
                "spglib.spacegroup_stable": self.spglib.spacegroup_stable,
                "spglib.spacegroup_consensus_number": (
                    self.spglib.spacegroup_consensus_number
                ),
                "spglib.target_spacegroup_match_any": (
                    self.spglib.target_spacegroup_match_any
                ),
                "spglib.target_spacegroup_match_all": (
                    self.spglib.target_spacegroup_match_all
                ),
                "spglib.target_operations_subset_any": (
                    self.spglib.target_operations_subset_any
                ),
                "spglib.target_operations_subset_all": (
                    self.spglib.target_operations_subset_all
                ),
                "spglib.detected_strict_supergroup_any": (
                    self.spglib.detected_strict_supergroup_any
                ),
                "spglib.detected_strict_supergroup_all": (
                    self.spglib.detected_strict_supergroup_all
                ),
            }
        )
        for index, detection in enumerate(self.spglib.detections):
            for name, value in detection.__dict__.items():
                values[f"spglib.tolerance_{index}.{name}"] = value
        return {_metric_key(prefix, name): value for name, value in values.items()}

    def to_flat_dict(self, prefix: str = "symmetry") -> dict[str, Any]:
        return self.to_metrics(prefix=prefix)


def _disabled_spglib() -> SpglibDetectionSweep:
    return SpglibDetectionSweep(
        available=False,
        status="disabled",
        error="independent spglib detection was disabled by configuration",
        detections=(),
        spacegroup_stable=None,
        spacegroup_consensus_number=None,
        target_spacegroup_match_any=None,
        target_spacegroup_match_all=None,
        target_operations_subset_any=None,
        target_operations_subset_all=None,
        detected_strict_supergroup_any=None,
        detected_strict_supergroup_all=None,
    )


def evaluate_symmetry(
    lattice: Any,
    full_cell_frac_coords: Any,
    site_types: Any,
    symmetry_ops: Any,
    *,
    detection_site_types: Any | None = None,
    lattice_tolerance: float = 1.0e-5,
    position_tolerance_A: float = 1.0e-3,
    group_tolerance: float = 1.0e-6,
    run_spglib_detection: bool = True,
    spglib_tolerances_A: Sequence[float] = DEFAULT_SPGLIB_TOLERANCES_A,
    target_spacegroup_number: int | None = None,
    target_hall_number: int | None = None,
    declared_n_symops: int | None = None,
    periodic_max_shift_candidates: int = 250_000,
) -> SymmetryEvaluationResult:
    """Evaluate whether a typed full cell satisfies target affine operations.

 Composite site labels such as (component type, topology atom role, Z)
 prevent chemically distinct sites with the same element from being
 exchanged during periodic assignment. Independent spglib detection uses
 detection_site_types, normally atomic numbers.
 """

    lattice_tol = float(lattice_tolerance)
    position_tol = float(position_tolerance_A)
    if not math.isfinite(lattice_tol) or lattice_tol <= 0.0:
        raise ValueError("lattice_tolerance must be finite and positive")
    if not math.isfinite(position_tol) or position_tol <= 0.0:
        raise ValueError("position_tolerance_A must be finite and positive")
    if int(periodic_max_shift_candidates) < 1:
        raise ValueError("periodic_max_shift_candidates must be positive")

    cell_lattice = _as_lattice(lattice)
    coordinates = _as_fractional_coordinates(full_cell_frac_coords).to(
        device=cell_lattice.device
    )
    encoded_types = _encode_site_types(
        site_types,
        num_sites=int(coordinates.shape[0]),
    ).to(device=coordinates.device)
    validation = validate_symmetry_operations(
        symmetry_ops,
        tolerance=group_tolerance,
    )
    operations = (
        torch.as_tensor(
            symmetry_ops,
            dtype=torch.float64,
            device=coordinates.device,
        )
        if validation.shape_valid and validation.finite
        else torch.empty((0, 4, 4), dtype=torch.float64)
    )
    metadata = _metadata_result(
        operations,
        validation,
        declared_spacegroup_number=target_spacegroup_number,
        declared_hall_number=target_hall_number,
        declared_n_symops=declared_n_symops,
    )
    detection_types = (
        site_types if detection_site_types is None else detection_site_types
    )
    spglib_result = (
        detect_spacegroup_tolerance_sweep(
            cell_lattice,
            coordinates,
            detection_types,
            tolerances_A=spglib_tolerances_A,
            target_spacegroup_number=target_spacegroup_number,
            target_hall_number=target_hall_number,
            target_symmetry_ops=(operations if validation.valid else None),
        )
        if run_spglib_detection
        else _disabled_spglib()
    )

    if validation.shape_valid and validation.finite:
        try:
            lattice_values_tensor = lattice_invariance_residual(
                cell_lattice,
                operations[:, :3, :3],
            ).to(torch.float64)
            lattice_values = tuple(
                float(value) for value in lattice_values_tensor.detach().cpu().tolist()
            )
            lattice_rms = math.sqrt(
                sum(value * value for value in lattice_values) / len(lattice_values)
            )
            lattice_max = max(lattice_values)
            lattice_result = LatticeSymmetryResult(
                supported=True,
                residuals=lattice_values,
                residual_rms=lattice_rms,
                residual_max=lattice_max,
                tolerance=lattice_tol,
                compliant=lattice_max <= lattice_tol,
                error=None,
            )
        except Exception as exc:  # noqa: BLE001 - return typed incomplete result
            lattice_result = LatticeSymmetryResult(
                supported=False,
                residuals=None,
                residual_rms=None,
                residual_max=None,
                tolerance=lattice_tol,
                compliant=None,
                error=f"{type(exc).__name__}: {exc}",
            )
    else:
        lattice_result = LatticeSymmetryResult(
            supported=False,
            residuals=None,
            residual_rms=None,
            residual_max=None,
            tolerance=lattice_tol,
            compliant=None,
            error="invalid symmetry operation tensor",
        )

    operation_count = int(validation.num_operations)
    count_multiple = (
        operation_count > 0 and int(coordinates.shape[0]) % operation_count == 0
    )
    if validation.valid:
        try:
            residuals = _typed_periodic_operation_residuals(
                coordinates,
                encoded_types,
                cell_lattice,
                operations,
                position_tolerance_A=position_tol,
                max_shift_candidates=int(periodic_max_shift_candidates),
            )
            all_residuals = residuals.operation_rms_A
            position_rms = math.sqrt(
                sum(value * value for value in all_residuals) / len(all_residuals)
            )
            position_max = max(residuals.operation_max_A)
            closed = position_max <= position_tol
            multiplicities = residuals.orbit_multiplicities if closed else None
            general_position = (
                count_multiple
                and bool(multiplicities)
                and all(value == operation_count for value in multiplicities)
                if closed
                else None
            )
            coordinate_result = CoordinateSymmetryResult(
                supported=True,
                full_cell_site_count=int(coordinates.shape[0]),
                operation_position_rms_A=residuals.operation_rms_A,
                operation_position_max_A=residuals.operation_max_A,
                position_rms_A=position_rms,
                position_max_A=position_max,
                typed_full_cell_closed=closed,
                expected_general_position_multiplicity=operation_count,
                orbit_multiplicities=multiplicities,
                minimum_orbit_multiplicity=(
                    min(multiplicities) if multiplicities else None
                ),
                maximum_orbit_multiplicity=(
                    max(multiplicities) if multiplicities else None
                ),
                full_cell_count_multiple_of_group_order=count_multiple,
                general_position=general_position,
                tolerance_A=position_tol,
                error=None,
            )
        except Exception as exc:  # noqa: BLE001 - return typed incomplete result
            coordinate_result = CoordinateSymmetryResult(
                supported=False,
                full_cell_site_count=int(coordinates.shape[0]),
                operation_position_rms_A=None,
                operation_position_max_A=None,
                position_rms_A=None,
                position_max_A=None,
                typed_full_cell_closed=None,
                expected_general_position_multiplicity=operation_count,
                orbit_multiplicities=None,
                minimum_orbit_multiplicity=None,
                maximum_orbit_multiplicity=None,
                full_cell_count_multiple_of_group_order=count_multiple,
                general_position=None,
                tolerance_A=position_tol,
                error=f"{type(exc).__name__}: {exc}",
            )
    else:
        coordinate_result = CoordinateSymmetryResult(
            supported=False,
            full_cell_site_count=int(coordinates.shape[0]),
            operation_position_rms_A=None,
            operation_position_max_A=None,
            position_rms_A=None,
            position_max_A=None,
            typed_full_cell_closed=None,
            expected_general_position_multiplicity=operation_count,
            orbit_multiplicities=None,
            minimum_orbit_multiplicity=None,
            maximum_orbit_multiplicity=None,
            full_cell_count_multiple_of_group_order=count_multiple,
            general_position=None,
            tolerance_A=position_tol,
            error="operation set is not a valid finite affine group",
        )

    target_checks: tuple[bool | None, ...] = (
        validation.valid,
        lattice_result.compliant,
        coordinate_result.typed_full_cell_closed,
    )
    if any(value is False for value in target_checks):
        target_compliant: bool | None = False
    elif any(value is None for value in target_checks):
        target_compliant = None
    else:
        target_compliant = True
    general_position_contract = coordinate_result.general_position
    final_checks: tuple[bool | None, ...] = (
        target_compliant,
        metadata.compliant,
    )
    if any(value is False for value in final_checks):
        symmetry_compliant: bool | None = False
    elif any(value is None for value in final_checks):
        symmetry_compliant = None
    else:
        symmetry_compliant = True
    complete = (
        target_compliant is not None
        and metadata.compliant is not None
        and coordinate_result.supported
        and lattice_result.supported
    )
    if not validation.valid:
        status = "invalid_operations"
    elif not coordinate_result.supported or not lattice_result.supported:
        status = "incomplete"
    elif metadata.compliant is None:
        status = "unsupported_metadata_check"
    elif symmetry_compliant is False:
        status = "noncompliant"
    else:
        status = "ok"
    return SymmetryEvaluationResult(
        algorithm_version=SYMMETRY_ALGORITHM_VERSION,
        status=status,
        complete=complete,
        operation_validation=validation,
        metadata=metadata,
        lattice=lattice_result,
        coordinates=coordinate_result,
        target_operations_compliant=target_compliant,
        general_position_contract_compliant=general_position_contract,
        symmetry_compliant=symmetry_compliant,
        spglib=spglib_result,
    )


def _component_type_per_atom(asu: Any) -> Tensor:
    component_ids = torch.as_tensor(asu.component_id, dtype=torch.long)
    component_types = torch.as_tensor(asu.component_type_id, dtype=torch.long)
    if component_ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=component_ids.device)
    if int(component_ids.min().item()) < 0 or int(component_ids.max().item()) >= int(
        component_types.numel()
    ):
        raise ValueError("component_id cannot index component_type_id")
    return component_types.to(component_ids.device).index_select(0, component_ids)


def evaluate_asu_symmetry(
    asu: Any,
    *,
    lattice_tolerance: float = 1.0e-5,
    position_tolerance_A: float = 1.0e-3,
    group_tolerance: float = 1.0e-6,
    general_position_tolerance_fractional: float = 1.0e-5,
    run_spglib_detection: bool = True,
    spglib_tolerances_A: Sequence[float] = DEFAULT_SPGLIB_TOLERANCES_A,
    periodic_max_shift_candidates: int = 250_000,
) -> SymmetryEvaluationResult:
    """Expand one ASU with its explicit operations and evaluate the target group.

 The closure result is labelled by stable ASU atom identity, while the
 independent spglib sweep receives ordinary atomic numbers. This avoids
 exchanging chemically equivalent atoms during target-operation checks
 without artificially constraining independent space-group detection.
 """

    operations = extract_explicit_symmetry_ops(asu)
    if operations is None:
        raise ValueError("symmetry evaluation requires explicit symmetry_ops")
    frac = torch.as_tensor(asu.frac_coords_gt, dtype=torch.float64)
    operations = operations.to(device=frac.device, dtype=torch.float64)
    full = (
        torch.einsum("gij,nj->gni", operations[:, :3, :3], frac)
        + operations[:, None, :3, 3]
    )
    num_operations, num_atoms = full.shape[:2]
    full_frac = full.reshape(num_operations * num_atoms, 3)
    atomic_numbers = torch.as_tensor(
        asu.atom_types,
        dtype=torch.long,
        device=frac.device,
    )
    component_types = _component_type_per_atom(asu).to(device=frac.device)
    atom_roles = torch.arange(num_atoms, dtype=torch.long, device=frac.device)
    target_labels = torch.stack(
        (
            component_types,
            atom_roles,
            atomic_numbers,
        ),
        dim=-1,
    ).repeat(num_operations, 1)
    detection_types = atomic_numbers.repeat(num_operations)
    spacegroup = getattr(asu, "spacegroup", None)
    hall_number = getattr(asu, "hall_number", None)
    declared_operations = getattr(asu, "n_symops", None)

    def scalar(value: Any) -> int | None:
        if value is None:
            return None
        tensor = torch.as_tensor(value).reshape(-1)
        return int(tensor[0].item()) if tensor.numel() else None

    result = evaluate_symmetry(
        asu.lattice_gt,
        full_frac,
        target_labels,
        operations,
        detection_site_types=detection_types,
        lattice_tolerance=lattice_tolerance,
        position_tolerance_A=position_tolerance_A,
        group_tolerance=group_tolerance,
        run_spglib_detection=run_spglib_detection,
        spglib_tolerances_A=spglib_tolerances_A,
        target_spacegroup_number=scalar(spacegroup),
        target_hall_number=scalar(hall_number),
        declared_n_symops=scalar(declared_operations),
        periodic_max_shift_candidates=periodic_max_shift_candidates,
    )
    try:
        validate_general_position_orbits(
            frac,
            operations,
            tolerance=float(general_position_tolerance_fractional),
        )
        core_general_position: bool | None = True
        general_position_error = None
    except UnsupportedSpecialPositionError as exc:
        core_general_position = False
        general_position_error = str(exc)
    except Exception as exc:  # noqa: BLE001 - preserve malformed external input status
        core_general_position = None
        general_position_error = f"{type(exc).__name__}: {exc}"

    coordinates = replace(
        result.coordinates,
        general_position=core_general_position,
        error=(
            general_position_error
            if general_position_error is not None
            else result.coordinates.error
        ),
    )
    complete = result.complete and core_general_position is not None
    if core_general_position is False:
        status = "noncompliant_general_position"
    elif core_general_position is None:
        status = "incomplete"
    else:
        status = result.status
    return replace(
        result,
        status=status,
        complete=complete,
        coordinates=coordinates,
        general_position_contract_compliant=core_general_position,
    )


SymmetryEvaluation = SymmetryEvaluationResult


__all__ = [
    "DEFAULT_SPGLIB_TOLERANCES_A",
    "SYMMETRY_ALGORITHM_VERSION",
    "CoordinateSymmetryResult",
    "LatticeSymmetryResult",
    "SpglibDetectionSweep",
    "SpglibToleranceDetection",
    "SymmetryEvaluation",
    "SymmetryEvaluationResult",
    "SymmetryMetadataResult",
    "SymmetryOperationValidation",
    "detect_spacegroup_tolerance_sweep",
    "evaluate_asu_symmetry",
    "evaluate_symmetry",
    "validate_symmetry_operations",
]
