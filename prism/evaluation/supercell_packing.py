"""Strict whole-structure RMSD over a replicated crystallographic unit cell.

The atom correspondence is solved once in the canonical unit cell under an
element constraint and is then propagated unchanged to every supercell copy.
The expanded structure receives one global Kabsch overlay; replicas and atoms
are never rematched independently after expansion.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import product
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from prism.postprocess.geometry.context import GeometryEvaluationContext
from prism.postprocess.geometry.periodic import (
    closest_lattice_shift,
    prepare_periodic_lattice,
)

SUPERCELL_PACKING_ALGORITHM_VERSION = "whole-supercell-rmsd-v1"


@dataclass(frozen=True)
class SupercellPackingConfig:
    replication: tuple[int, int, int] = (2, 2, 2)
    max_origin_candidates: int = 512

    def __post_init__(self) -> None:
        replication = tuple(int(value) for value in self.replication)
        if len(replication) != 3 or any(value < 1 for value in replication):
            raise ValueError("replication must contain three positive integers")
        if self.max_origin_candidates < 1:
            raise ValueError("max_origin_candidates must be positive")
        object.__setattr__(self, "replication", replication)


@dataclass(frozen=True)
class SupercellPackingEvaluation:
    complete: bool
    failure_reason: str | None
    replication: tuple[int, int, int]
    atom_scope: str
    unit_cell_atom_count: int
    supercell_atom_count: int
    origin_candidates_evaluated: int
    origin_search_complete: bool
    rmsd_reference_lattice_A: float | None
    rmsd_cartesian_A: float | None
    inversion_allowed_rmsd_reference_lattice_A: float | None
    inversion_used: bool | None
    max_atom_displacement_reference_lattice_A: float | None
    p95_atom_displacement_reference_lattice_A: float | None
    origin_shift_fractional: tuple[float, float, float] | None
    global_rotation: tuple[tuple[float, ...], ...] | None
    global_translation_A: tuple[float, float, float] | None

    def to_metrics(
        self, prefix: str = "packing.supercell_2x2x2"
    ) -> dict[str, Any]:
        root = str(prefix).strip().rstrip(".")
        values = {
            "algorithm_version": SUPERCELL_PACKING_ALGORITHM_VERSION,
            **self.__dict__,
        }
        return {f"{root}.{name}": value for name, value in values.items()}


@dataclass(frozen=True)
class _AtomCloud:
    frac: Tensor
    atom_types: Tensor
    lattice: Tensor


@dataclass(frozen=True)
class _Alignment:
    mapping: Tensor
    predicted_frac: Tensor
    origin_shift: Tensor
    rmsd_A: float


def _unit_cell_atom_cloud(context: GeometryEvaluationContext) -> _AtomCloud:
    images = context.canonical.unit_components
    if not images:
        return _AtomCloud(
            frac=torch.empty((0, 3), dtype=torch.float64),
            atom_types=torch.empty((0,), dtype=torch.long),
            lattice=context.canonical.lattice.detach().cpu().to(torch.float64),
        )
    return _AtomCloud(
        frac=torch.cat(
            [image.frac_coords.detach().cpu().to(torch.float64) for image in images],
            dim=0,
        ),
        atom_types=torch.cat(
            [image.atom_types.detach().cpu().long() for image in images], dim=0
        ),
        lattice=context.canonical.lattice.detach().cpu().to(torch.float64),
    )


def _kabsch(
    moving: Tensor,
    fixed: Tensor,
    *,
    proper: bool,
) -> tuple[float, Tensor, Tensor, Tensor]:
    if moving.shape != fixed.shape or moving.ndim != 2 or moving.shape[1] != 3:
        raise ValueError("moving and fixed coordinates must both have shape [N, 3]")
    if moving.shape[0] == 0:
        raise ValueError("Kabsch alignment requires at least one atom")
    moving_center = moving.mean(dim=0)
    fixed_center = fixed.mean(dim=0)
    moving_zero = moving - moving_center
    fixed_zero = fixed - fixed_center
    u, _, vh = torch.linalg.svd(moving_zero.T @ fixed_zero)
    rotation = u @ vh
    if proper and float(torch.det(rotation).item()) < 0.0:
        u = u.clone()
        u[:, -1] *= -1.0
        rotation = u @ vh
    translation = fixed_center - moving_center @ rotation
    residual = moving @ rotation + translation - fixed
    distances = torch.linalg.norm(residual, dim=-1)
    rmsd = torch.sqrt(torch.mean(torch.sum(residual.square(), dim=-1)))
    return float(rmsd.item()), rotation, translation, distances


def _origin_candidates(
    reference: _AtomCloud,
    predicted: _AtomCloud,
    *,
    maximum: int,
) -> tuple[tuple[Tensor, ...], bool]:
    counts = Counter(int(value) for value in reference.atom_types.tolist())
    anchor_type = min(counts, key=lambda value: (counts[value], value))
    reference_indices = torch.where(reference.atom_types == anchor_type)[0]
    predicted_indices = torch.where(predicted.atom_types == anchor_type)[0]
    anchor_reference = int(reference_indices[0].item())
    candidates: list[Tensor] = [torch.zeros(3, dtype=torch.float64)]
    seen = {(0.0, 0.0, 0.0)}
    for predicted_index in predicted_indices.tolist():
        delta = reference.frac[anchor_reference] - predicted.frac[int(predicted_index)]
        delta = delta - torch.floor(delta + 0.5)
        key = tuple(round(float(value), 10) for value in delta.tolist())
        if key in seen:
            continue
        seen.add(key)
        candidates.append(delta)
    complete = len(candidates) <= maximum
    return tuple(candidates[:maximum]), complete


def _periodic_cost_matrix(
    reference_frac: Tensor,
    predicted_frac: Tensor,
    lattice: Tensor,
) -> Tensor:
    delta = predicted_frac.unsqueeze(0) - reference_frac.unsqueeze(1)
    wrapped = delta - torch.round(delta)
    return torch.linalg.norm(wrapped @ lattice, dim=-1)


def _element_constrained_assignment(
    reference: _AtomCloud,
    predicted: _AtomCloud,
    origin_shift: Tensor,
) -> Tensor:
    mapping = torch.full((reference.frac.shape[0],), -1, dtype=torch.long)
    shifted = predicted.frac + origin_shift
    for atomic_number in sorted(set(reference.atom_types.tolist())):
        reference_indices = torch.where(reference.atom_types == atomic_number)[0]
        predicted_indices = torch.where(predicted.atom_types == atomic_number)[0]
        cost = _periodic_cost_matrix(
            reference.frac.index_select(0, reference_indices),
            shifted.index_select(0, predicted_indices),
            reference.lattice,
        )
        rows, columns = linear_sum_assignment(cost.numpy())
        if len(rows) != len(reference_indices):
            raise RuntimeError("element-constrained assignment is incomplete")
        mapping[reference_indices[torch.as_tensor(rows)]] = predicted_indices[
            torch.as_tensor(columns)
        ]
    if bool((mapping < 0).any().item()):
        raise RuntimeError("atom assignment left unmatched reference atoms")
    return mapping


def _best_unit_cell_alignment(
    reference: _AtomCloud,
    predicted: _AtomCloud,
    config: SupercellPackingConfig,
) -> tuple[_Alignment | None, int, bool]:
    candidates, search_complete = _origin_candidates(
        reference,
        predicted,
        maximum=config.max_origin_candidates,
    )
    best: _Alignment | None = None
    periodic = prepare_periodic_lattice(reference.lattice)
    for origin_shift in candidates:
        mapping = _element_constrained_assignment(reference, predicted, origin_shift)
        ordered = predicted.frac.index_select(0, mapping) + origin_shift
        unwrapped = ordered.clone()
        for index in range(reference.frac.shape[0]):
            nearest = closest_lattice_shift(
                ordered[index] - reference.frac[index], periodic
            )
            unwrapped[index] += nearest.shift.to(torch.float64)
        rmsd, _, _, _ = _kabsch(
            unwrapped @ reference.lattice,
            reference.frac @ reference.lattice,
            proper=True,
        )
        candidate = _Alignment(
            mapping=mapping,
            predicted_frac=unwrapped,
            origin_shift=origin_shift,
            rmsd_A=rmsd,
        )
        if best is None or (candidate.rmsd_A, tuple(mapping.tolist())) < (
            best.rmsd_A,
            tuple(best.mapping.tolist()),
        ):
            best = candidate
    return best, len(candidates), search_complete


def _translations(replication: tuple[int, int, int]) -> Tensor:
    return torch.tensor(
        tuple(product(*(range(value) for value in replication))),
        dtype=torch.float64,
    )


def _expand(frac: Tensor, replication: tuple[int, int, int]) -> Tensor:
    translations = _translations(replication)
    return (frac.unsqueeze(0) + translations.unsqueeze(1)).reshape(-1, 3)


def _empty_result(
    *,
    config: SupercellPackingConfig,
    atom_scope: str,
    unit_cell_atom_count: int,
    failure_reason: str,
) -> SupercellPackingEvaluation:
    multiplier = math.prod(config.replication)
    return SupercellPackingEvaluation(
        complete=False,
        failure_reason=failure_reason,
        replication=config.replication,
        atom_scope=atom_scope,
        unit_cell_atom_count=unit_cell_atom_count,
        supercell_atom_count=unit_cell_atom_count * multiplier,
        origin_candidates_evaluated=0,
        origin_search_complete=False,
        rmsd_reference_lattice_A=None,
        rmsd_cartesian_A=None,
        inversion_allowed_rmsd_reference_lattice_A=None,
        inversion_used=None,
        max_atom_displacement_reference_lattice_A=None,
        p95_atom_displacement_reference_lattice_A=None,
        origin_shift_fractional=None,
        global_rotation=None,
        global_translation_A=None,
    )


def evaluate_supercell_packing(
    predicted_context: GeometryEvaluationContext,
    reference_context: GeometryEvaluationContext,
    config: SupercellPackingConfig | None = None,
) -> SupercellPackingEvaluation:
    """Evaluate an atom-complete whole-supercell RMSD."""

    resolved = config or SupercellPackingConfig()
    if predicted_context.atom_scope != reference_context.atom_scope:
        raise ValueError("predicted and reference atom scopes must match")
    predicted = _unit_cell_atom_cloud(predicted_context)
    reference = _unit_cell_atom_cloud(reference_context)
    atom_scope = reference_context.atom_scope
    if reference.frac.shape[0] == 0:
        return _empty_result(
            config=resolved,
            atom_scope=atom_scope,
            unit_cell_atom_count=0,
            failure_reason="reference unit cell contains no selected atoms",
        )
    if reference.frac.shape[0] != predicted.frac.shape[0]:
        return _empty_result(
            config=resolved,
            atom_scope=atom_scope,
            unit_cell_atom_count=int(reference.frac.shape[0]),
            failure_reason="generated/reference unit-cell atom counts differ",
        )
    if Counter(reference.atom_types.tolist()) != Counter(predicted.atom_types.tolist()):
        return _empty_result(
            config=resolved,
            atom_scope=atom_scope,
            unit_cell_atom_count=int(reference.frac.shape[0]),
            failure_reason="generated/reference unit-cell element counts differ",
        )

    alignment, evaluated, origin_complete = _best_unit_cell_alignment(
        reference,
        predicted,
        resolved,
    )
    if alignment is None:
        return _empty_result(
            config=resolved,
            atom_scope=atom_scope,
            unit_cell_atom_count=int(reference.frac.shape[0]),
            failure_reason="no complete element-constrained atom correspondence",
        )

    reference_super_frac = _expand(reference.frac, resolved.replication)
    predicted_super_frac = _expand(alignment.predicted_frac, resolved.replication)
    reference_cart = reference_super_frac @ reference.lattice
    predicted_reference_cart = predicted_super_frac @ reference.lattice
    predicted_cart = predicted_super_frac @ predicted.lattice

    reference_rmsd, rotation, translation, distances = _kabsch(
        predicted_reference_cart,
        reference_cart,
        proper=True,
    )
    cartesian_rmsd, _, _, _ = _kabsch(
        predicted_cart,
        reference_cart,
        proper=True,
    )
    inversion_rmsd, inversion_rotation, _, _ = _kabsch(
        predicted_reference_cart,
        reference_cart,
        proper=False,
    )
    inversion_used = float(torch.det(inversion_rotation).item()) < 0.0
    complete = bool(origin_complete)
    return SupercellPackingEvaluation(
        complete=complete,
        failure_reason=(None if complete else "origin-candidate budget exhausted"),
        replication=resolved.replication,
        atom_scope=atom_scope,
        unit_cell_atom_count=int(reference.frac.shape[0]),
        supercell_atom_count=int(reference_cart.shape[0]),
        origin_candidates_evaluated=evaluated,
        origin_search_complete=origin_complete,
        rmsd_reference_lattice_A=reference_rmsd,
        rmsd_cartesian_A=cartesian_rmsd,
        inversion_allowed_rmsd_reference_lattice_A=inversion_rmsd,
        inversion_used=inversion_used,
        max_atom_displacement_reference_lattice_A=float(distances.max().item()),
        p95_atom_displacement_reference_lattice_A=float(
            torch.quantile(distances, 0.95).item()
        ),
        origin_shift_fractional=tuple(
            float(value) for value in alignment.origin_shift.tolist()
        ),
        global_rotation=tuple(
            tuple(float(value) for value in row) for row in rotation.tolist()
        ),
        global_translation_A=tuple(float(value) for value in translation.tolist()),
    )


__all__ = [
    "SUPERCELL_PACKING_ALGORITHM_VERSION",
    "SupercellPackingConfig",
    "SupercellPackingEvaluation",
    "evaluate_supercell_packing",
]
