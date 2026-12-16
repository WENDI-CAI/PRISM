"""Full-cell velocity metrics without allocating symmetry-image vectors."""

from __future__ import annotations

import torch
from torch import Tensor

from prism.manifold.data import PeriodicBatch
from prism.manifold.orbit import OrbitGeometry, fp32


@fp32
def fullcell_velocity_numerator(
    batch: PeriodicBatch,
    velocity_error: Tensor,
    source_geometry: OrbitGeometry,
    target_lattice: Tensor,
) -> Tensor:
    """Sum physical squared velocity errors in a common target-cell metric.

 The flow's free-coordinate velocity is expressed in C(L_t). Preserve its
 fractional tangent, delta_v C(L_t) L_t^-1, and embed that tangent in the
 supplied compatible lattice. Both prediction and target use this operator.
 Symmetry images are isometries in that lattice, so their full-cell sum is
 exactly the representative squared norm weighted by orbit multiplicity.

 The caller supplies physical units (including coord_scale). This function
 neither normalizes, wraps coordinates nor differentiates the lattice path.
 Gradients pass through target_lattice: shrinking that metric can lower the
 coordinate term, which must be considered alongside lattice supervision.
 """
    geo = source_geometry
    ob = batch.orbit_batch
    error = velocity_error.to(geo.dtype) * geo.dof_mask
    cartesian = (error.unsqueeze(1) @ geo.C).squeeze(1)
    fractional = (cartesian.unsqueeze(1) @ geo.inverse[ob]).squeeze(1)
    transported = (fractional.unsqueeze(1) @ target_lattice.to(geo.dtype)[ob]).squeeze(1)
    orbit_error = transported.square().sum(-1) * batch.orbit_mult.to(geo.dtype)
    return torch.zeros(batch.batch_size, device=error.device, dtype=geo.dtype).index_add(
        0, ob, orbit_error,
    )
