"""Wyckoff-orbit geometry: free orbit coordinates <-> full-cell Cartesian.

State of orbit r: ``w_r in R^dof_r`` (Å), Cartesian coordinates along an
orthonormal basis ``C_r(A)`` of the site's free directions in the *current*
lattice ``A``:

 f_rep,r = a_r + (w_r C_r(A)) A^-1, f_i = f_rep,orbit(i) R_i^T + t_i,

so the representative stays exactly on its symmetry element for any ``w`` and
any compatible lattice. General positions use ``a = 0`` and ``C = I``,
recovering SALA 1.0's Cartesian ASU state. Because symmetry operations are
isometries of a compatible lattice, pulling full-cell vectors back to the
representative frame, averaging over the ``mult_r`` images and projecting on
``C_r`` is the exact least-squares inverse of the expansion.
"""

from __future__ import annotations

import torch
from torch import Tensor

from prism.manifold.data import PeriodicBatch


def fp32(fn):
    """Run crystallographic geometry in full precision even under autocast."""

    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            return fn(*args, **kwargs)

    return wrapper


def _gram_schmidt_rows(m: Tensor, dof: Tensor) -> Tensor:
    """Orthonormalize the first ``dof`` rows of each ``[3,3]`` matrix."""

    rows = []
    for k in range(3):
        v = m[:, k]
        for prev in rows:
            v = v - (v * prev).sum(-1, keepdim=True) * prev
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        rows.append(v * (dof > k).unsqueeze(-1).to(v.dtype))
    return torch.stack(rows, dim=1)


class OrbitGeometry:
    """Per-forward geometric operators for a batch in a given lattice."""

    @fp32
    def __init__(self, batch: PeriodicBatch, lattice: Tensor):
        self.batch = batch
        lattice = lattice if lattice.dtype == torch.float64 else lattice.float()
        dtype = lattice.dtype
        self.dtype = dtype
        self.lattice = lattice
        self.inverse = torch.linalg.inv(lattice)
        ob = batch.orbit_batch
        self.dof = batch.orbit_dof
        self.valid = batch.atom_valid

        cache = getattr(batch, "cache", None)
        static_key = (
            "_orbit_static_v1",
            dtype,
            lattice.device,
            batch.rot.data_ptr(),
            batch.rot._version,
            batch.trans.data_ptr(),
            batch.trans._version,
            batch.atom_orbit.data_ptr(),
            batch.atom_orbit._version,
            batch.atom_op.data_ptr(),
            batch.atom_op._version,
            batch.atom_valid.data_ptr(),
            batch.atom_valid._version,
            batch.orbit_dof.data_ptr(),
            batch.orbit_dof._version,
            batch.orbit_anchor.data_ptr(),
            batch.orbit_anchor._version,
            batch.orbit_basis.data_ptr(),
            batch.orbit_basis._version,
        )
        static = cache.get(static_key) if isinstance(cache, dict) else None
        if static is None:
            rot = batch.rot.to(dtype)
            trans = batch.trans.to(dtype)
            rot_inv = torch.linalg.inv(rot)
            dof_mask = (
                torch.arange(3, device=lattice.device)[None, :] < self.dof[:, None]
            ).to(dtype)
            general = self.dof == 3
            anchor = batch.orbit_anchor.to(dtype)
            orbit_basis_cast = batch.orbit_basis.to(dtype)
            b_idx = torch.arange(batch.batch_size, device=lattice.device)[:, None]
            atom_rot = rot[b_idx, batch.atom_op]
            atom_rot_inv = rot_inv[b_idx, batch.atom_op]
            atom_trans = trans[b_idx, batch.atom_op]
            n_orbit = batch.orbit_z.shape[0]
            safe_orbit_flat = batch.atom_orbit.clamp(0, max(0, n_orbit - 1)).reshape(-1)
            counts = torch.zeros(n_orbit, device=lattice.device, dtype=dtype)
            if n_orbit > 0 and self.valid.numel() > 0:
                counts.index_add_(0, safe_orbit_flat, self.valid.reshape(-1).to(dtype))
            counts = counts.clamp_min(1.0)
            eye = torch.eye(3, device=lattice.device, dtype=dtype).expand(
                n_orbit, 3, 3
            )
            static = (
                rot,
                trans,
                rot_inv,
                dof_mask,
                general,
                anchor,
                orbit_basis_cast,
                atom_rot,
                atom_rot_inv,
                atom_trans,
                counts,
                safe_orbit_flat,
                eye,
            )
            if isinstance(cache, dict):
                cache[static_key] = static

        (
            self.rot,
            self.trans,
            self.rot_inv,
            self.dof_mask,
            general,
            self.anchor,
            orbit_basis_cast,
            self.atom_rot,
            self.atom_rot_inv,
            self.atom_trans,
            self.counts,
            self.safe_orbit_flat,
            eye,
        ) = static

        cart_basis = orbit_basis_cast @ lattice.index_select(0, ob)
        c = _gram_schmidt_rows(cart_basis, self.dof)
        self.C = torch.where(general[:, None, None], eye, c)

 # -- coordinates ---------------------------------------------------
    @fp32
    def rep_frac(self, w: Tensor) -> Tensor:
        disp = ((w.to(self.dtype) * self.dof_mask).unsqueeze(1) @ self.C).squeeze(1)
        inv_ob = self.inverse.index_select(0, self.batch.orbit_batch)
        return self.anchor + (disp.unsqueeze(1) @ inv_ob).squeeze(1)

    @fp32
    def expand(self, w: Tensor) -> tuple[Tensor, Tensor]:
        """Full-cell ``(frac, cart)`` [B,N,3] in the raw (unwrapped) convention."""

        rep = self.rep_frac(w)
        if rep.shape[0] > 0 and self.safe_orbit_flat.numel() > 0:
            f = rep.index_select(0, self.safe_orbit_flat).view(
                *self.batch.atom_orbit.shape, 3
            )
        else:
            f = rep.new_zeros((*self.batch.atom_orbit.shape, 3))
        frac = (f.unsqueeze(-2) @ self.atom_rot.transpose(-1, -2)).squeeze(-2) + self.atom_trans
        frac = frac * self.valid.unsqueeze(-1)
        cart = frac @ self.lattice
        return frac, cart

    @fp32
    def w_from_rep(self, rep_frac: Tensor) -> Tensor:
        """Free coordinates of given representatives (projected on the site)."""

        lat_ob = self.lattice.index_select(0, self.batch.orbit_batch)
        disp = ((rep_frac - self.anchor).unsqueeze(1) @ lat_ob).squeeze(1)
        return (disp.unsqueeze(1) @ self.C.transpose(-1, -2)).squeeze(1) * self.dof_mask

 # -- gauge (polar translations) -------------------------------------
    @fp32
    def center(self, v: Tensor) -> Tensor:
        """Remove the multiplicity-weighted mean along the polar directions.

 Translating every atom along a direction fixed by all rotations of the
 group (all directions in P1, the unique axis in P2_1, none in P2_1/c)
 leaves the crystal unchanged up to the choice of origin. ``v`` are
 free-coordinate vectors ``[O,3]``; the polar subspace lies inside every
 orbit's free subspace, so the projection is exact.
 """

        b = self.batch
        v = v.to(self.dtype)
        cart = ((v * self.dof_mask).unsqueeze(1) @ self.C).squeeze(1)  # [O,3]
        center_cache = getattr(self, "_center_cache", None)
        if center_cache is None:
            mult = b.orbit_mult.to(self.dtype)
            mult_denom = torch.zeros(b.batch_size, device=v.device, dtype=self.dtype).index_add_(
                0, b.orbit_batch, mult
            ).clamp_min(1.0)[:, None]
            polar = _gram_schmidt_rows(b.polar_basis.to(self.dtype) @ self.lattice, b.polar_dof)
            polar_proj = polar.transpose(-1, -2) @ polar
            center_cache = (mult[:, None], mult_denom, polar_proj)
            self._center_cache = center_cache
        mult_col, mult_denom, polar_proj = center_cache
        mean = torch.zeros(b.batch_size, 3, device=v.device, dtype=self.dtype).index_add_(
            0, b.orbit_batch, cart * mult_col
        ) / mult_denom
        drift = (mean.unsqueeze(1) @ polar_proj).squeeze(1)  # [B,3]
        drift_ob = drift.index_select(0, b.orbit_batch)
        correction = (drift_ob.unsqueeze(1) @ self.C.transpose(-1, -2)).squeeze(1) * self.dof_mask
        return v - correction

 # -- tangent vectors -----------------------------------------------
    @fp32
    def expand_vectors(self, dw: Tensor) -> Tensor:
        """Full-cell Cartesian images [B,N,3] of free-coordinate vectors."""

        d = ((dw.to(self.dtype) * self.dof_mask).unsqueeze(1) @ self.C).squeeze(1)
        inv_ob = self.inverse.index_select(0, self.batch.orbit_batch)
        d_frac = (d.unsqueeze(1) @ inv_ob).squeeze(1)
        if d_frac.shape[0] > 0 and self.safe_orbit_flat.numel() > 0:
            d_atom = d_frac.index_select(0, self.safe_orbit_flat).view(
                *self.batch.atom_orbit.shape, 3
            )
        else:
            d_atom = d_frac.new_zeros((*self.batch.atom_orbit.shape, 3))
        img = (d_atom.unsqueeze(-2) @ self.atom_rot.transpose(-1, -2)).squeeze(-2)
        return (img @ self.lattice) * self.valid.unsqueeze(-1)

    @fp32
    def pullback(self, v: Tensor) -> Tensor:
        """Least-squares free-coordinate vector [O,3] from full-cell vectors [B,N,3]."""

        v = v.to(self.dtype)
        v_frac = v @ self.inverse
        rep_frac = (v_frac.unsqueeze(-2) @ self.atom_rot_inv.transpose(-1, -2)).squeeze(-2)
        rep_cart = rep_frac @ self.lattice
        rep_cart = rep_cart * self.valid.unsqueeze(-1)
        total = torch.zeros(self.C.shape[0], 3, device=v.device, dtype=v.dtype)
        if self.C.shape[0] > 0 and rep_cart.numel() > 0:
            total.index_add_(0, self.safe_orbit_flat, rep_cart.reshape(-1, 3))
        mean = total / self.counts[:, None].to(v.dtype)
        return (mean.unsqueeze(1) @ self.C.transpose(-1, -2).to(v.dtype)).squeeze(1) * self.dof_mask.to(v.dtype)
