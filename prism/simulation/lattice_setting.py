"""Public-operation lattice charts, shared by data targets and every decode.

Fractional coordinates, symmetry operations and periodic shifts stay in the
record setting. ``T`` is only a metric coordinate chart: G_chart=T G_raw T.T.
Its determinant is one, so the volume prior keeps its physical interpretation.
No observed/target coordinates or cell lengths determine this chart.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np
import torch
from torch import Tensor
from prism.core.lattice_manifold import lattice_to_q, q_to_lattice

LATTICE_SETTING_VERSION = "public-metric-chart-v1"
_CACHE_KEY = "pxrd_public_lattice_setting_v1"


def _metric_basis(template: int) -> np.ndarray:
    diagonal = np.asarray([np.diag(v) for v in np.eye(3)])
    off = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        value = np.zeros((3, 3))
        value[i, j] = value[j, i] = 1.
        off.append(value)
    if template == 0:
        return np.concatenate([diagonal, off])
    if template in (1, 7, 8):
        return np.concatenate([diagonal, [off[{1: 1, 7: 2, 8: 0}[template]]]])
    if template == 2:
        return diagonal
    if template == 3:
        return np.asarray([np.diag([1., 1., 0.]), diagonal[2]])
    if template in (4, 5):
        return np.asarray([np.diag([1., 1., 0.]) - .5 * off[0], diagonal[2]])
    if template == 6:
        return np.eye(3)[None]
    if template == 9:
        return np.asarray([np.eye(3), np.ones((3, 3)) - np.eye(3)])
    raise ValueError(f"unsupported lattice template {template}")


def _invariant(rot: np.ndarray, basis: np.ndarray) -> bool:
    transformed = np.einsum("gji,bjk,gkl->gbil", rot, basis, rot)
    residual = np.max(np.abs(transformed - basis[None]))
    return residual <= 2.e-9 * max(1., float(np.max(np.abs(basis))))


def _axis(matrix: np.ndarray) -> np.ndarray:
 # The nullspace of a proper rotation minus I is its (undirected) axis.
    _, _, vh = np.linalg.svd(matrix - np.eye(3))
    axis = vh[-1]
    axis /= np.linalg.norm(axis)
    largest = int(np.argmax(np.abs(axis)))
    return axis if axis[largest] >= 0 else -axis


def _frame(axis: np.ndarray) -> np.ndarray:
    seed = np.eye(3)[int(np.argmin(np.abs(axis)))]
    first = seed - np.dot(seed, axis) * axis
    first /= np.linalg.norm(first)
    return np.stack([first, np.cross(axis, first), axis])


@lru_cache(maxsize=4096)
def _public_lattice_chart_cached(key: tuple, template: int) -> np.ndarray:
    rot = np.asarray(key, dtype=np.float64).reshape(-1, 3, 3)
    basis = _metric_basis(template)
 # Check the *complete metric subspace*, not merely a rotation eigenaxis.
    all_symmetric = _metric_basis(0)
    equations = (np.einsum("gji,bjk,gkl->gbil", rot, all_symmetric, rot)
                 - all_symmetric[None]).transpose(0, 2, 3, 1).reshape(-1, 6)
    dimension = 6 - int(np.linalg.matrix_rank(equations, tol=1.e-8))
    if dimension != len(basis):
        raise ValueError(f"public rotations have {dimension} metric DOFs; template {template} requires {len(basis)}")
    if _invariant(rot, basis):
        return np.eye(3)

 # Reynolds-average metric uses public rotations only. Whitening makes the
 # representation orthogonal; no measured crystal metric is consulted.
    gram = np.mean(np.transpose(rot, (0, 2, 1)) @ rot, axis=0)
    if not _invariant(rot, gram[None]):
        raise ValueError("public rotations do not form a complete finite point group")
    lower = np.linalg.cholesky(gram)
    inverse = np.linalg.inv(lower)
    orthogonal = lower.T[None] @ rot @ inverse.T[None]
    proper = np.linalg.det(orthogonal)[:, None, None] * orthogonal
    nontrivial = [value for value in proper if not np.allclose(value, np.eye(3), atol=1.e-8)]
    frame = np.eye(3)
    if template in (1, 7, 8):
        if not nontrivial:
            raise ValueError("monoclinic chart needs a public twofold or mirror")
        axis = _axis(nontrivial[0])
        source = _frame(axis)
        destination = _frame(np.eye(3)[{1: 1, 7: 0, 8: 2}[template]])
        frame = destination.T @ source
    elif template == 2:
        axes = []
        for value in nontrivial:
            axis = _axis(value)
            if all(abs(np.dot(axis, old)) < 1. - 1.e-8 for old in axes):
                axes.append(axis)
        if len(axes) != 3 or not np.allclose(np.asarray(axes) @ np.asarray(axes).T, np.eye(3), atol=1.e-8):
            raise ValueError("orthorhombic chart needs three orthogonal public axes")
        frame = np.asarray(sorted(axes, key=lambda a: tuple(np.round(a, 10))))
        if np.linalg.det(frame) < 0:
            frame[0] *= -1
    elif template in (3, 4, 5, 9):
        candidates = [value for value in nontrivial if np.trace(value) > -.5]
        if not candidates:
            raise ValueError("axial chart needs a public threefold, fourfold or sixfold")
        frame = _frame(_axis(candidates[0]))
        if template == 9:
            frame = _frame(np.ones(3) / np.sqrt(3)).T @ frame
    elif template != 6:
        raise ValueError(f"no public metric chart for template {template}")
    chart = frame @ inverse
    if template in (4, 5):
        chart = np.linalg.cholesky(np.asarray([[1., -.5, 0.], [-.5, 1., 0.], [0., 0., 1.]])) @ chart
    chart /= np.cbrt(np.linalg.det(chart))
    inverse_chart = np.linalg.inv(chart)
    raw_basis = inverse_chart[None] @ basis @ inverse_chart.T[None]
    if not _invariant(rot, raw_basis):
        raise ValueError("public metric chart failed complete symmetry-subspace verification")
    return chart


def public_lattice_chart(rotations, template_id: int) -> np.ndarray:
    """Return deterministic, volume-preserving T from a complete public group.

 Operation order and centering-translation duplicates have no effect. The
 returned array is a copy so callers cannot corrupt the process-wide cache.
 """
    if isinstance(rotations, Tensor):
        rotations = rotations.detach().cpu().numpy()
    array = np.asarray(rotations)
    if array.ndim != 3 or array.shape[1:] != (3, 3) or not len(array):
        raise ValueError("public rotations must have shape [G,3,3], G>0")
    if not np.isfinite(array).all() or not np.equal(array, np.rint(array)).all():
        raise ValueError("public rotations must be finite integer matrices")
    array = np.unique(array.astype(np.int64).reshape(-1, 9), axis=0)
    if not np.allclose(np.abs(np.linalg.det(array.reshape(-1, 3, 3))), 1., atol=1.e-8):
        raise ValueError("public rotations must be unimodular")
    return _public_lattice_chart_cached(tuple(map(int, array.reshape(-1))), int(template_id)).copy()


def batch_lattice_charts(batch) -> tuple[Tensor, Tensor]:
    """Cache one public chart and a device index of changed rows per batch."""
    prepared = getattr(batch, "lattice_chart", None)
    prepared_indices = getattr(batch, "lattice_chart_nonstandard_indices", None)
    if prepared is not None and prepared_indices is not None:
        if prepared.shape != (batch.batch_size, 3, 3) or prepared.device != batch.sg.device:
            raise ValueError("prepared public lattice chart shape/device mismatch")
        return prepared, prepared_indices
    if _CACHE_KEY not in batch.cache:
        rotations = batch.rot.detach().cpu().numpy()
        counts = batch.n_ops.detach().cpu().tolist()
        templates = batch.template.detach().cpu().tolist()
        values = np.stack([public_lattice_chart(r[:n], t) for r, n, t in zip(rotations, counts, templates)])
        changed = np.flatnonzero(np.any(values != np.eye(3), axis=(1, 2)))
        batch.cache[_CACHE_KEY + "_rhombohedral"] = torch.as_tensor(
            np.flatnonzero(np.asarray(templates) == 9), dtype=torch.long, device=batch.sg.device)
        batch.cache[_CACHE_KEY] = (
            torch.as_tensor(values, dtype=torch.float64, device=batch.sg.device),
            torch.as_tensor(changed, dtype=torch.long, device=batch.sg.device),
        )
    return batch.cache[_CACHE_KEY]


def batch_rhombohedral_indices(batch) -> Tensor:
    prepared = getattr(batch, "lattice_chart_rhombohedral_indices", None)
    if prepared is not None:
        return prepared
    if _CACHE_KEY + "_rhombohedral" not in batch.cache:
        batch_lattice_charts(batch)
        if _CACHE_KEY + "_rhombohedral" not in batch.cache:
            templates = batch.template.detach().cpu().numpy()
            batch.cache[_CACHE_KEY + "_rhombohedral"] = torch.as_tensor(
                np.flatnonzero(templates == 9), dtype=torch.long, device=batch.sg.device)
    return batch.cache[_CACHE_KEY + "_rhombohedral"]


def _changed_rows(chart: Tensor, nonstandard_indices: Tensor | None) -> Tensor:
    if chart.ndim != 3 or chart.shape[-2:] != (3, 3):
        raise ValueError("metric chart must have shape [B,3,3]")
    if nonstandard_indices is not None:
        return nonstandard_indices
    return torch.nonzero((chart != torch.eye(3, device=chart.device, dtype=chart.dtype)).any(-1).any(-1)).flatten()


def setting_lattice_to_q(lattice: Tensor, *, spacegroup: Tensor,
                         lattice_template_id: Tensor, chart: Tensor,
                         nonstandard_indices: Tensor | None = None) -> Tensor:
    """Encode raw-setting metric into standard q using its public chart."""
    output_dtype = torch.float32 if lattice.dtype in (torch.float16, torch.bfloat16) else lattice.dtype
    indices = _changed_rows(chart, nonstandard_indices)
    if indices.numel():
        selected = chart.index_select(0, indices).double() @ lattice.index_select(0, indices).double()
 # lattice_to_q needs only the Gram; T L need not be triangular.
        lattice = lattice.double().index_copy(0, indices, selected)
    return lattice_to_q(lattice, spacegroup=spacegroup, lattice_template_id=lattice_template_id).to(
        dtype=output_dtype)


def setting_q_to_lattice(q: Tensor, *, spacegroup: Tensor,
                         lattice_template_id: Tensor, chart: Tensor,
                         nonstandard_indices: Tensor | None = None,
                         rhombohedral_indices: Tensor | None = None) -> Tensor:
    """Decode every noisy/clean/final q to one raw-setting physical metric.

 Standard non-rhombohedral paths remain bitwise identical to the SALA
 decoder. Rhombohedral Cholesky uses factored positive terms: independently
 clipping its determinant would destroy equal lengths near rho boundaries.
 """
    canonical = q_to_lattice(q, spacegroup=spacegroup, lattice_template_id=lattice_template_id)
    if rhombohedral_indices is None:
        rhombohedral_indices = torch.nonzero(lattice_template_id == 9).flatten()
    if rhombohedral_indices.numel():
        values = q.index_select(0, rhombohedral_indices).float().double()
        length = values[:, 0].clamp(-7., 7.).exp()
        rho = (-.5 + 1.5 * torch.sigmoid(values[:, 3])).clamp(-.5 + 1.e-5, 1. - 1.e-5)
        zero = torch.zeros_like(length)
        rows = torch.stack([
            torch.stack([length, zero, zero], dim=-1),
            torch.stack([length * rho, length * torch.sqrt((1. - rho) * (1. + rho)), zero], dim=-1),
            torch.stack([length * rho, length * rho * torch.sqrt((1. - rho) / (1. + rho)),
                         length * torch.sqrt((1. - rho) * (1. + 2. * rho) / (1. + rho))], dim=-1),
        ], dim=-2)
        canonical = canonical.index_copy(0, rhombohedral_indices, rows.to(canonical.dtype))
    indices = _changed_rows(chart, nonstandard_indices)
    if not indices.numel():
        return canonical
    inverse = torch.linalg.inv(chart.index_select(0, indices).double())
    raw = inverse @ canonical.index_select(0, indices).double()
 # float64 tiny matrix products avoid TF32 metric drift and keep gradients.
    gram = raw @ raw.transpose(-1, -2)
    physical = torch.linalg.cholesky(gram).to(canonical.dtype)
    return canonical.index_copy(0, indices, physical)
