"""Exact 2x2x2 clean-endpoint MSE without materializing eight atom copies."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from prism.manifold.orbit import fp32


@fp32
def supercell_endpoint_mse(
    pred_cart: Tensor, true_cart: Tensor, pred_lattice: Tensor, true_lattice: Tensor,
    valid: Tensor, *, coord_scale: float = 8.0,
) -> Tensor:
    """Mean over matching atoms and k in {0,1}^3, divided by coord_scale^2.

 For dx = Xhat-X and dL = Lhat-L, E_k||dx+k dL||^2 equals
 ||dx+(.5,.5,.5)dL||^2 + .25||dL||_F^2. This preserves the exact
 unwrapped coordinates, origins and image correspondence of explicit
 supercell expansion. Fixed Wyckoff atoms count normally: changing the
 lattice moves their anchors and translated copies too.
 """
    if pred_cart.ndim != 3 or pred_cart.shape[-1] != 3 or true_cart.shape != pred_cart.shape:
        raise ValueError("endpoint coordinates must have matching [B,N,3] shapes")
    if valid.shape != pred_cart.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("endpoint validity must be Boolean [B,N]")
    if pred_lattice.shape != (pred_cart.shape[0], 3, 3) or true_lattice.shape != pred_lattice.shape:
        raise ValueError("endpoint lattices must have matching [B,3,3] shapes")
    if not math.isfinite(coord_scale) or coord_scale <= 0:
        raise ValueError("coord_scale must be finite and positive")
    dtype = torch.float64 if any(value.dtype == torch.float64 for value in
                                (pred_cart, true_cart, pred_lattice, true_lattice)) else torch.float32
    lattice_error = pred_lattice.to(dtype) - true_lattice.to(dtype)
    displacement = pred_cart.to(dtype) - true_cart.to(dtype)
    displacement = displacement + .5 * lattice_error.sum(-2)[:, None, :]
    displacement = torch.where(valid[..., None], displacement, torch.zeros_like(displacement))
    count = valid.sum(-1)
    mean_displacement = displacement.square().sum((1, 2)) / count.clamp_min(1)
    lattice_variance = .25 * lattice_error.square().sum((1, 2)) * (count > 0)
    return (mean_displacement + lattice_variance) / (3.0 * coord_scale**2)
