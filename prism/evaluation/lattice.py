"""Formal lattice-geometry metrics for reference-conditioned generation.

SALA conditions on a concrete Hall setting, so lattice rows are compared in
their declared order. Basis reduction or reindexing of external CIFs belongs
at the artifact-normalization boundary and is intentionally not performed by
this module.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

import torch
from torch import Tensor

from prism.core.lattice_manifold import lattice_invariance_residual

_MIN_DETERMINANT = 1.0e-12
_AMU_PER_A3_TO_G_PER_CM3 = 1.66053906660
LATTICE_ALGORITHM_VERSION = "fixed-hall-hencky-v1"


def _metric_key(prefix: str, name: str) -> str:
    root = str(prefix).strip().rstrip(".")
    return f"{root}.{name}" if root else name


def _as_lattice(value: Tensor, *, name: str) -> Tensor:
    lattice = torch.as_tensor(value, dtype=torch.float64)
    if lattice.shape != (3, 3):
        raise ValueError(f"{name} must have shape [3, 3], got {tuple(lattice.shape)}")
    if not bool(torch.isfinite(lattice).all().item()):
        raise ValueError(f"{name} must contain only finite values")
    determinant = float(torch.det(lattice).abs().item())
    if determinant <= _MIN_DETERMINANT:
        raise ValueError(f"{name} must be nonsingular")
    return lattice


def _cell_parameters(lattice: Tensor) -> tuple[Tensor, Tensor]:
    lengths = torch.linalg.norm(lattice, dim=-1)

    def angle(left: Tensor, right: Tensor) -> Tensor:
        cosine = torch.dot(left, right) / (
            torch.linalg.norm(left) * torch.linalg.norm(right)
        )
        return torch.rad2deg(torch.acos(torch.clamp(cosine, -1.0, 1.0)))

 # Conventional alpha=(b,c), beta=(a,c), gamma=(a,b).
    angles = torch.stack(
        (
            angle(lattice[1], lattice[2]),
            angle(lattice[0], lattice[2]),
            angle(lattice[0], lattice[1]),
        )
    )
    return lengths, angles


def _tuple3(value: Tensor) -> tuple[float, float, float]:
    flattened = value.detach().cpu().reshape(-1)
    if flattened.numel() != 3:
        raise ValueError("expected exactly three values")
    return tuple(float(item) for item in flattened.tolist())  # type: ignore[return-value]


def _volume_normalized_gram(lattice: Tensor) -> Tensor:
    volume = torch.det(lattice).abs()
    return (lattice @ lattice.transpose(-1, -2)) * volume.pow(-2.0 / 3.0)


def volume_normalized_hencky_shape_error(
    reference_lattice: Tensor,
    generated_lattice: Tensor,
) -> float:
    """Return RMS principal Hencky strain after removing isotropic volume.

 For SALA's row-vector convention the lattice metric is ``G = L L^T``.
 Normalizing it by ``V^(2/3)`` removes uniform scale. The returned value is
 therefore zero for any isotropic expansion/contraction while retaining the
 fixed Hall-basis correspondence.
 """

    reference = _as_lattice(reference_lattice, name="reference_lattice")
    generated = _as_lattice(generated_lattice, name="generated_lattice")
    reference_gram = _volume_normalized_gram(reference)
    generated_gram = _volume_normalized_gram(generated)

    eigenvalues, eigenvectors = torch.linalg.eigh(reference_gram)
    if bool((eigenvalues <= 0.0).any().item()):
        raise ValueError("reference lattice Gram matrix must be positive definite")
    inverse_sqrt = (
        eigenvectors @ torch.diag(eigenvalues.rsqrt()) @ eigenvectors.transpose(-1, -2)
    )
    relative_metric = inverse_sqrt @ generated_gram @ inverse_sqrt
    relative_metric = 0.5 * (relative_metric + relative_metric.transpose(-1, -2))
    relative_eigenvalues = torch.linalg.eigvalsh(relative_metric)
    if bool((relative_eigenvalues <= 0.0).any().item()):
        raise ValueError("relative lattice metric must be positive definite")

    principal_strains = 0.5 * torch.log(relative_eigenvalues)
    deviatoric = principal_strains - principal_strains.mean()
    return float(torch.sqrt(torch.mean(torch.square(deviatoric))).item())


def _rotation_part(symmetry_ops: Tensor | None) -> Tensor | None:
    if symmetry_ops is None:
        return None
    operations = torch.as_tensor(symmetry_ops, dtype=torch.float64)
    if operations.ndim != 3:
        raise ValueError("symmetry_ops must have shape [G, 3, 3] or [G, 4, 4]")
    if operations.shape[-2:] == (4, 4):
        rotations = operations[:, :3, :3]
    elif operations.shape[-2:] == (3, 3):
        rotations = operations
    else:
        raise ValueError("symmetry_ops must have shape [G, 3, 3] or [G, 4, 4]")
    if rotations.shape[0] == 0:
        raise ValueError("symmetry_ops must contain at least one operation")
    if not bool(torch.isfinite(rotations).all().item()):
        raise ValueError("symmetry_ops must contain only finite values")
    return rotations


def _invariance_summary(
    lattice: Tensor,
    rotations: Tensor | None,
) -> tuple[tuple[float, ...] | None, float | None, float | None]:
    if rotations is None:
        return None, None, None
    residual = lattice_invariance_residual(
        lattice.to(torch.float64),
        rotations.to(device=lattice.device, dtype=torch.float64),
    )
    values = tuple(float(item) for item in residual.detach().cpu().tolist())
    rms = float(torch.sqrt(torch.mean(torch.square(residual))).item())
    maximum = float(residual.max().item())
    return values, rms, maximum


def _normalize_composition(value: Any, *, name: str) -> tuple[tuple[str, int], ...]:
    if isinstance(value, Mapping):
        items = list(value.items())
    else:
        if torch.is_tensor(value):
            atoms = torch.as_tensor(value).detach().cpu().reshape(-1).tolist()
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            atoms = list(value)
        else:
            raise TypeError(
                f"{name} must be a mapping of species to counts or a species sequence"
            )
        items = list(Counter(atoms).items())

    normalized: list[tuple[str, int]] = []
    for species, raw_count in items:
        count = int(raw_count)
        if count < 0 or count != raw_count:
            raise ValueError(f"{name} contains an invalid count for {species!r}")
        if count:
            normalized.append((f"{type(species).__name__}:{species}", count))
    return tuple(sorted(normalized))


def _validate_composition(
    generated_composition: Any | None,
    reference_composition: Any | None,
) -> None:
    if generated_composition is None and reference_composition is None:
        return
    if generated_composition is None or reference_composition is None:
        raise ValueError(
            "generated_composition and reference_composition must be provided together"
        )
    generated = _normalize_composition(
        generated_composition, name="generated_composition"
    )
    reference = _normalize_composition(
        reference_composition, name="reference_composition"
    )
    if generated != reference:
        raise ValueError(
            "composition mismatch: density error requires identical full-cell composition"
        )


@dataclass(frozen=True)
class LatticeEvaluation:
    """Serializable fixed-Hall-setting lattice comparison for one crystal."""

    comparison_setting: str
    reference_lengths_A: tuple[float, float, float]
    generated_lengths_A: tuple[float, float, float]
    length_abs_error_A: tuple[float, float, float]
    length_relative_error: tuple[float, float, float]
    length_mae_A: float
    length_max_error_A: float
    reference_angles_deg: tuple[float, float, float]
    generated_angles_deg: tuple[float, float, float]
    angle_abs_error_deg: tuple[float, float, float]
    angle_mae_deg: float
    angle_max_error_deg: float
    reference_volume_A3: float
    generated_volume_A3: float
    volume_signed_relative_error: float
    volume_relative_error: float
    signed_log_volume_error: float
    abs_log_volume_error: float
    same_composition_density_signed_relative_error: float
    same_composition_density_relative_error: float
    n_heavy_atoms: int | None
    reference_heavy_atom_number_density_per_A3: float | None
    generated_heavy_atom_number_density_per_A3: float | None
    heavy_atom_number_density_relative_error: float | None
    cell_mass_amu: float | None
    reference_density_g_cm3: float | None
    generated_density_g_cm3: float | None
    shape_hencky_error: float
    reference_lattice_invariance_residuals: tuple[float, ...] | None
    reference_lattice_invariance_residual_rms: float | None
    reference_lattice_invariance_residual_max: float | None
    generated_lattice_invariance_residuals: tuple[float, ...] | None
    generated_lattice_invariance_residual_rms: float | None
    generated_lattice_invariance_residual_max: float | None

    def to_metrics(self, prefix: str = "lattice") -> dict[str, Any]:
        """Return a JSON-friendly mapping with stable, namespaced keys."""

        metrics = {
            _metric_key(prefix, name): value for name, value in asdict(self).items()
        }
        metrics[_metric_key(prefix, "algorithm_version")] = LATTICE_ALGORITHM_VERSION
        return metrics


def evaluate_lattice_geometry(
    *,
    generated_lattice: Tensor,
    reference_lattice: Tensor,
    n_heavy_atoms_full_cell: int | None = None,
    symmetry_ops: Tensor | None = None,
    comparison_setting: str = "fixed_hall",
    generated_composition: Any | None = None,
    reference_composition: Any | None = None,
    cell_mass_amu: float | None = None,
) -> LatticeEvaluation:
    """Compare two row-vector lattices in the conditioned Hall basis.

 Density ratios are valid only for identical full-cell composition. A
 caller may pass both composition descriptors to enforce that contract;
 supplying one without the other or supplying unequal compositions raises
 an explicit error. The optional cell mass additionally enables absolute
 mass densities in g/cm^3.
 """

    if comparison_setting != "fixed_hall":
        raise ValueError(
            "Only comparison_setting='fixed_hall' is supported; reduce or "
            "reindex external CIFs before calling this function"
        )
    _validate_composition(generated_composition, reference_composition)
    reference = _as_lattice(reference_lattice, name="reference_lattice")
    generated = _as_lattice(generated_lattice, name="generated_lattice")
    reference_lengths, reference_angles = _cell_parameters(reference)
    generated_lengths, generated_angles = _cell_parameters(generated)

    length_abs = (generated_lengths - reference_lengths).abs()
    length_relative = length_abs / reference_lengths
    angle_abs = (generated_angles - reference_angles).abs()

    reference_volume = torch.det(reference).abs()
    generated_volume = torch.det(generated).abs()
    volume_ratio = generated_volume / reference_volume
    volume_signed_relative = volume_ratio - 1.0
    signed_log_volume = torch.log(volume_ratio)
    density_signed_relative = reference_volume / generated_volume - 1.0

    heavy_count: int | None = None
    reference_number_density: float | None = None
    generated_number_density: float | None = None
    number_density_relative_error: float | None = None
    if n_heavy_atoms_full_cell is not None:
        heavy_count = int(n_heavy_atoms_full_cell)
        if heavy_count <= 0 or heavy_count != n_heavy_atoms_full_cell:
            raise ValueError(
                "n_heavy_atoms_full_cell must be a positive integer when provided"
            )
        reference_number_density = heavy_count / float(reference_volume.item())
        generated_number_density = heavy_count / float(generated_volume.item())
        number_density_relative_error = abs(
            generated_number_density / reference_number_density - 1.0
        )

    resolved_mass: float | None = None
    reference_density: float | None = None
    generated_density: float | None = None
    if cell_mass_amu is not None:
        resolved_mass = float(cell_mass_amu)
        if not isfinite(resolved_mass) or resolved_mass <= 0.0:
            raise ValueError("cell_mass_amu must be finite and positive when provided")
        reference_density = (
            resolved_mass * _AMU_PER_A3_TO_G_PER_CM3 / float(reference_volume.item())
        )
        generated_density = (
            resolved_mass * _AMU_PER_A3_TO_G_PER_CM3 / float(generated_volume.item())
        )

    rotations = _rotation_part(symmetry_ops)
    reference_inv, reference_inv_rms, reference_inv_max = _invariance_summary(
        reference, rotations
    )
    generated_inv, generated_inv_rms, generated_inv_max = _invariance_summary(
        generated, rotations
    )

    return LatticeEvaluation(
        comparison_setting=comparison_setting,
        reference_lengths_A=_tuple3(reference_lengths),
        generated_lengths_A=_tuple3(generated_lengths),
        length_abs_error_A=_tuple3(length_abs),
        length_relative_error=_tuple3(length_relative),
        length_mae_A=float(length_abs.mean().item()),
        length_max_error_A=float(length_abs.max().item()),
        reference_angles_deg=_tuple3(reference_angles),
        generated_angles_deg=_tuple3(generated_angles),
        angle_abs_error_deg=_tuple3(angle_abs),
        angle_mae_deg=float(angle_abs.mean().item()),
        angle_max_error_deg=float(angle_abs.max().item()),
        reference_volume_A3=float(reference_volume.item()),
        generated_volume_A3=float(generated_volume.item()),
        volume_signed_relative_error=float(volume_signed_relative.item()),
        volume_relative_error=abs(float(volume_signed_relative.item())),
        signed_log_volume_error=float(signed_log_volume.item()),
        abs_log_volume_error=abs(float(signed_log_volume.item())),
        same_composition_density_signed_relative_error=float(
            density_signed_relative.item()
        ),
        same_composition_density_relative_error=abs(
            float(density_signed_relative.item())
        ),
        n_heavy_atoms=heavy_count,
        reference_heavy_atom_number_density_per_A3=reference_number_density,
        generated_heavy_atom_number_density_per_A3=generated_number_density,
        heavy_atom_number_density_relative_error=number_density_relative_error,
        cell_mass_amu=resolved_mass,
        reference_density_g_cm3=reference_density,
        generated_density_g_cm3=generated_density,
        shape_hencky_error=volume_normalized_hencky_shape_error(reference, generated),
        reference_lattice_invariance_residuals=reference_inv,
        reference_lattice_invariance_residual_rms=reference_inv_rms,
        reference_lattice_invariance_residual_max=reference_inv_max,
        generated_lattice_invariance_residuals=generated_inv,
        generated_lattice_invariance_residual_rms=generated_inv_rms,
        generated_lattice_invariance_residual_max=generated_inv_max,
    )


evaluate_lattice = evaluate_lattice_geometry


__all__ = [
    "LATTICE_ALGORITHM_VERSION",
    "LatticeEvaluation",
    "evaluate_lattice",
    "evaluate_lattice_geometry",
    "volume_normalized_hencky_shape_error",
]
