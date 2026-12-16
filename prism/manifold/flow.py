"""Rectified flow over Wyckoff-orbit free coordinates and constrained lattices.

State per crystal: ``y = (w / s_X, z)``, where ``w`` contains the free orbit
coordinates (Å, 0-3 per orbit). Volume-prior standardization depends only on
full-cell heavy-atom count; legacy PRISM and fitted modes may use category
calibration; ``lattice_prior_type="none"`` uses
raw constrained q directly as z. All modes retain a standard Gaussian flow
source on active coordinates, with clean data at t=0 and noise at t=1.

Logit-normal time sampling and Euler/Adams-Bashforth-2 integration support
velocity or JiT-style clean-state prediction with velocity loss and optional
self-conditioning. Coordinate supervision can use legacy orbit velocities,
equivalent full-cell orbit velocities in the current lattice, or full-cell
clean endpoints decoded in the predicted lattice. Explicit ``flow_design="manifold_velocity"``
restores the original normalized full-cell velocity, input-lattice endpoint,
contact/clash and high-noise model-geometry stabilization without polar centering.
The versioned ``endpoint_objective="clean_geometry_v1"`` instead supervises clean
geometry in the predicted clean lattice, normalizes coordinate velocity by
active dimensions, and supports degree-constrained periodic bond matching.
``supercell_endpoint`` instead projects raw coordinate velocities using the
predicted clean lattice and supervises the 2x2x2 coordinate/lattice endpoints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from prism.core.lattice_manifold import lattice_to_q, q_active_mask, q_to_lattice
from prism.flow_matching.lattice_prior import VOLUME_MEAN_COEFFICIENT, VolumeLatticePrior
from prism.flow_matching.path import sample_logit_normal_times
from prism.manifold.data import CATEGORIES, PeriodicBatch
from prism.manifold.model import PRISMDiT
from prism.manifold.lattice_prior import FittedLatticePrior, IdentityLatticeCoordinates
from prism.manifold.orbit import OrbitGeometry, fp32

# Median cell volume per full-cell heavy atom (Å^3). The molecular value is
# SALA 1.0's calibration; the others are refit from the processed corpus
# (scripts/data/fit_volume_priors.py) and override these defaults.
DEFAULT_VOLUME_PER_ATOM = {c: VOLUME_MEAN_COEFFICIENT for c in CATEGORIES}
DEFAULT_VOLUME_PER_ATOM.update({"mof": 30.0, "cof_2d": 25.0, "cof_3d": 35.0, "inorganic_framework": 14.0, "perovskite": 14.0})


@dataclass
class FlowConfig:
 # Explicit opt-in: omitted fields preserve historical PRISM checkpoints.
    flow_design: str = "prism"
    endpoint_objective: str = "legacy"  # versioned clean_geometry_v1 / supercell_endpoint
    full_cell_endpoint_weight: float = 0.25
    geometry_stabilization_start: float = 0.5
    geometry_latent_clip: float = 1.5
    coord_scale: float = 8.0
    prediction_type: str = "velocity"  # old checkpoints retain their output semantics
    coordinate_loss: str = "orbit_velocity"  # legacy default for checkpoint replay
    coordinate_loss_lattice: str = "current"  # or predicted_clean; retain historical replay
 # Explicit objective weight; None replays historical checkpoint scaling.
    coordinate_loss_weight: float | None = None
    t_eps: float = 0.05  # JiT denominator floor in SALA noise-at-one time
    time_mean: float = 0.0
    time_std: float = 1.0
    time_clamp: float = 1e-5
    self_condition_prob: float = 0.5
    contact_clash_weight: float = 0.10  # fallback for historical checkpoints
    contact_weight: float | None = None
    clash_weight: float | None = None
    contact_clash_t_max: float = 0.40
    contact_cutoff: float = 5.0
    contact_search: float = 6.0
    contact_huber_delta: float = 0.5
    compute_geometry_mode: str = "legacy"
    contact_block_size: int = 128
    active_contact_geometry: bool = False  # opt-in; preserve old checkpoint execution
 # covalent geometry on the predicted clean endpoint (SALA 1.0 calibration:
 # relative residual, Huber 0.10, weight 1.0, all noise levels)
    bond_weight: float = 1.0
    angle_weight: float = 0.5
    ring_planar_weight: float = 0.0
    bond_huber_delta: float = 0.10
    bond_t_max: float = 1.0
    bond_loss_mode: str = "partner_ports"
    lattice_loss_weight: float = 1.0
    velocity_loss_weight: float = 0.0
    lattice_velocity_weight: float | None = None
    detach_clash_lattice: bool = False
    com_velocity_weight: float = 0.0
 # Legacy audit names retain this numerical tail threshold. In manifold
 # mode it is diagnostic only, not an applied standardized-z clamp.
    geometry_z_clip: float = 3.0
    lattice_decode_mode: str = "legacy_clip"
    lattice_prior_type: str = "legacy_volume"
    lattice_prior_table: dict = field(default_factory=dict)
    lattice_prior_sha256: str = ""
    volume_per_atom: dict = field(default_factory=lambda: dict(DEFAULT_VOLUME_PER_ATOM))


def _vdw_table() -> Tensor:
    try:
        import gemmi

        values = [2.0] + [float(gemmi.Element(z).vdw_r) or 2.0 for z in range(1, 120)]
    except Exception:  # pragma: no cover
        values = [2.0] * 120
    return torch.tensor(values, dtype=torch.float32)


class ManifoldFlow(nn.Module):
    def __init__(self, model: PRISMDiT, cfg: FlowConfig | None = None):
        super().__init__()
        self.model = model
        self.cfg = cfg or FlowConfig()
        if self.cfg.flow_design not in {"prism", "manifold_velocity"}:
            raise ValueError("flow_design must be prism or manifold_velocity")
        if self.cfg.endpoint_objective not in {"legacy", "clean_geometry_v1", "supercell_endpoint"}:
            raise ValueError("endpoint_objective must be legacy, clean_geometry_v1 or supercell_endpoint")
        if self.cfg.endpoint_objective != "legacy" and self.cfg.flow_design != "manifold_velocity":
            raise ValueError(f"endpoint_objective={self.cfg.endpoint_objective} requires flow_design=manifold_velocity")
        supercell_endpoint = self.cfg.endpoint_objective == "supercell_endpoint"
        if supercell_endpoint and not getattr(model, "supports_full_velocity_output", False):
            raise ValueError("supercell_endpoint requires a model with raw full-cell velocity outputs")
        if self.cfg.flow_design == "manifold_velocity":
            required = {
                "prediction_type": "velocity",
                "coordinate_loss": "supercell_clean_endpoint" if supercell_endpoint else "fullcell_orbit_velocity",
                "coordinate_loss_lattice": "predicted_clean" if supercell_endpoint else "current",
                "lattice_prior_type": "volume_prior",
                "lattice_decode_mode": "manifold",
            }
            if self.cfg.bond_loss_mode != "direct_edges":
                required["angle_weight"] = 0.0
            elif not math.isfinite(self.cfg.angle_weight) or self.cfg.angle_weight < 0:
                raise ValueError("angle_weight must be finite and nonnegative")
            if self.cfg.bond_loss_mode != "direct_edges":
                required["ring_planar_weight"] = 0.0
            elif not math.isfinite(self.cfg.ring_planar_weight) or self.cfg.ring_planar_weight < 0:
                raise ValueError("ring_planar_weight must be finite and nonnegative")
            if supercell_endpoint:
                required["full_cell_endpoint_weight"] = 0.0  # no duplicate one-cell objective
            if self.cfg.endpoint_objective == "legacy":
                required["bond_weight"] = 0.0
            elif not math.isfinite(self.cfg.bond_weight) or self.cfg.bond_weight < 0:
                raise ValueError("bond_weight must be finite and nonnegative")
            elif not 0 < self.cfg.bond_t_max <= 1:
                raise ValueError("bond_t_max must be in (0, 1]")
            for name, expected in required.items():
                if getattr(self.cfg, name) != expected:
                    raise ValueError(f"flow_design=manifold_velocity requires {name}={expected!r}")
        for name in ("full_cell_endpoint_weight", "lattice_loss_weight", "velocity_loss_weight", "com_velocity_weight"):
            value = getattr(self.cfg, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.cfg.bond_loss_mode not in {"partner_ports", "direct_edges"}:
            raise ValueError("bond_loss_mode must be 'partner_ports' or 'direct_edges'")
        if not 0 <= self.cfg.geometry_stabilization_start < 1:
            raise ValueError("geometry_stabilization_start must be in [0, 1)")
        if not math.isfinite(self.cfg.geometry_latent_clip) or self.cfg.geometry_latent_clip <= 0:
            raise ValueError("geometry_latent_clip must be finite and positive")
        if self.cfg.prediction_type not in {"velocity", "x"}:
            raise ValueError("prediction_type must be velocity or x")
        if self.cfg.coordinate_loss not in {"orbit_velocity", "fullcell_orbit_velocity", "fullcell_clean_velocity", "supercell_clean_endpoint"}:
            raise ValueError("unsupported coordinate_loss")
        if self.cfg.coordinate_loss == "supercell_clean_endpoint" and not supercell_endpoint:
            raise ValueError("supercell_clean_endpoint requires endpoint_objective=supercell_endpoint")
        if self.cfg.coordinate_loss_lattice not in {"current", "predicted_clean"}:
            raise ValueError("coordinate_loss_lattice must be current or predicted_clean")
        if (self.cfg.coordinate_loss_lattice != "current"
                and self.cfg.coordinate_loss not in {"fullcell_orbit_velocity", "supercell_clean_endpoint"}):
            raise ValueError("coordinate_loss_lattice=predicted_clean requires a compatible full-cell objective")
        if self.cfg.coordinate_loss == "fullcell_clean_velocity" and self.cfg.prediction_type != "x":
            raise ValueError("fullcell_clean_velocity requires x prediction")
        if self.cfg.coordinate_loss == "fullcell_orbit_velocity" and self.cfg.prediction_type != "velocity":
            raise ValueError("fullcell_orbit_velocity requires velocity prediction")
        if getattr(model.cfg, "prediction_type", "velocity") != self.cfg.prediction_type:
            raise ValueError("model and flow prediction_type must agree; velocity checkpoints are not x predictors")
        if not math.isfinite(self.cfg.t_eps) or not 0 < self.cfg.t_eps < 1:
            raise ValueError("t_eps must be finite and in (0, 1)")
        if not math.isfinite(self.cfg.time_mean) or not math.isfinite(self.cfg.time_std) or self.cfg.time_std < 0:
            raise ValueError("time mean/std must be finite and std nonnegative")
        if not 0 < self.cfg.time_clamp < 0.5:
            raise ValueError("time_clamp must lie in (0, 0.5)")
        if self.cfg.compute_geometry_mode not in {"legacy", "optimized"}:
            raise ValueError("compute_geometry_mode must be legacy or optimized")
        if self.cfg.active_contact_geometry and self.cfg.compute_geometry_mode != "optimized":
            raise ValueError("active_contact_geometry requires optimized geometry")
        for name in ("contact_clash_weight", "contact_weight", "clash_weight"):
            value = getattr(self.cfg, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("contact_cutoff", "contact_search", "contact_huber_delta"):
            value = getattr(self.cfg, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.cfg.contact_search < self.cfg.contact_cutoff:
            raise ValueError("contact_search must cover contact_cutoff")
        if not isinstance(self.cfg.contact_block_size, int) or self.cfg.contact_block_size < 1:
            raise ValueError("contact_block_size must be a positive integer")
        if not math.isfinite(self.cfg.coord_scale) or self.cfg.coord_scale <= 0:
            raise ValueError("coord_scale must be finite and positive")
        if self.cfg.coordinate_loss_weight is not None and (
            not math.isfinite(self.cfg.coordinate_loss_weight) or self.cfg.coordinate_loss_weight < 0
        ):
            raise ValueError("coordinate_loss_weight must be finite and nonnegative")
        if self.cfg.coord_scale != getattr(model.cfg, "coord_scale", self.cfg.coord_scale):
            raise ValueError("model and flow coord_scale must agree")
        if self.cfg.lattice_decode_mode not in {"legacy_clip", "manifold"}:
            raise ValueError("lattice_decode_mode must be legacy_clip or manifold")
        if not math.isfinite(self.cfg.geometry_z_clip) or self.cfg.geometry_z_clip <= 0:
            raise ValueError("geometry_z_clip must be a finite positive diagnostic threshold")
        if self.cfg.lattice_prior_type == "none":
            if self.cfg.lattice_prior_table or self.cfg.lattice_prior_sha256:
                raise ValueError("none must not silently ignore a fitted prior table")
            if self.cfg.lattice_decode_mode != "manifold":
                raise ValueError("none requires consistent manifold decoding")
            self.prior = IdentityLatticeCoordinates()
        elif self.cfg.lattice_prior_type in {"legacy_volume", "volume_prior"}:
            if self.cfg.lattice_prior_table or self.cfg.lattice_prior_sha256:
                raise ValueError(f"{self.cfg.lattice_prior_type} must not silently ignore a fitted prior table")
            self.prior = VolumeLatticePrior()
        elif self.cfg.lattice_prior_type == "fitted_q_v1":
            if self.cfg.lattice_decode_mode != "manifold":
                raise ValueError("fitted_q_v1 requires consistent manifold decoding")
            self.prior = FittedLatticePrior(
                self.cfg.lattice_prior_table, self.cfg.lattice_prior_sha256)
        else:
            raise ValueError("lattice_prior_type must be none, legacy_volume, volume_prior or fitted_q_v1")
        coeff = torch.tensor([self.cfg.volume_per_atom.get(c, VOLUME_MEAN_COEFFICIENT) for c in CATEGORIES], dtype=torch.float32)
        self.register_buffer("volume_per_atom", coeff, persistent=False)
        vdw = None
        if self.clash_weight > 0:
            if self.cfg.flow_design == "manifold_velocity":
                from prism.postprocess.geometry.contact_statistics import (
                    element_vdw_radii,
                )

                vdw = torch.tensor(element_vdw_radii()[0], dtype=torch.float32)
            else:
                vdw = _vdw_table()
        self.register_buffer("vdw", vdw, persistent=False)

    @property
    def contact_weight(self) -> float:
        """Independent contact weight; absent fields replay the old joint weight."""
        return self.cfg.contact_clash_weight if self.cfg.contact_weight is None else self.cfg.contact_weight

    @property
    def clash_weight(self) -> float:
        return self.cfg.contact_clash_weight if self.cfg.clash_weight is None else self.cfg.clash_weight

    @property
    def coordinate_loss_weight(self) -> float:
        """Resolve old configs without coupling explicit weights to state units."""
        if self.cfg.coordinate_loss_weight is not None:
            return self.cfg.coordinate_loss_weight
        if self.cfg.flow_design == "manifold_velocity":
            return 1.0  # Original objective already uses normalized state velocities.
 # Full-cell objectives use physical coordinate units. The default
 # preserves normalized-state scaling; an explicit weight is independent
 # of coord_scale. Legacy orbit objectives already use normalized units.
        physical = self.cfg.coordinate_loss in {"fullcell_clean_velocity", "fullcell_orbit_velocity"}
        return self.cfg.coord_scale ** -2 if physical else 1.0

    def extra_losses(self, batch, y_hat, z_hat, t, stats, lattice0) -> dict:
        """Task losses on explicit clean endpoints: {name: (loss[B], weight)}.

 Each returned vector already includes any task-specific time mask.
 Its metrics use all structures as the denominator, including zeros.
 """
        return {}

 # ---------------------------------------------------------------- state
    @fp32
    def lattice_stats(self, batch: PeriodicBatch):
        if self.cfg.lattice_prior_type in {"none", "fitted_q_v1"}:
            return self.prior.stats(batch)
        n_eff = batch.n_atoms.float()
        if self.cfg.lattice_prior_type != "volume_prior":
            n_eff = n_eff * self.volume_per_atom[batch.category] / VOLUME_MEAN_COEFFICIENT
        return self.prior.stats(spacegroup=batch.sg, n_heavy_cell=n_eff, lattice_template_id=batch.template, device=batch.sg.device)

    def lattice_from_q(self, q: Tensor, batch: PeriodicBatch) -> Tensor:
        """Physical lattice codec hook, including the final unclipped endpoint."""
        return q_to_lattice(q, spacegroup=batch.sg, lattice_template_id=batch.template)

    def q_from_lattice(self, lattice: Tensor, batch: PeriodicBatch) -> Tensor:
        """Inverse physical lattice codec hook mapping [B, 3, 3] -> constrained q [B, 6]."""
        return lattice_to_q(lattice.float(), spacegroup=batch.sg, lattice_template_id=batch.template)

    @fp32
    def decode(self, z: Tensor, batch: PeriodicBatch, stats) -> Tensor:
        value = z.float()
        if self.cfg.lattice_decode_mode == "legacy_clip":
            value = value.clamp(-self.cfg.geometry_z_clip, self.cfg.geometry_z_clip)
 # Fitted and identity coordinates use the same z->q transform for
 # noisy inputs, auxiliary clean endpoints, and final generation.
        q = VolumeLatticePrior.unwhiten_with_stats(value, stats)
        return self.lattice_from_q(q, batch)

    @fp32
    def model_lattice(self, z: Tensor, batch: PeriodicBatch, stats, t: Tensor) -> Tensor:
        """Lattice used by model expand/pullback, never a replacement Flow state.

 PRISM smoothly clips only the model's geometric view of high-noise
 standardized lattice latents. Orbit coefficients keep their numerical
 chart values: at special sites the entire model uses C(L_geometry),
 while the independent original velocity objective uses C(L_t).
 """
        if self.cfg.flow_design != "manifold_velocity":
            return self.decode(z, batch, stats)
        blend = ((t.float() - self.cfg.geometry_stabilization_start)
                 / (1.0 - self.cfg.geometry_stabilization_start)).clamp(0.0, 1.0)
        blend = blend.square() * (3.0 - 2.0 * blend)
        geometry_z = torch.lerp(
            z.float(), z.float().clamp(-self.cfg.geometry_latent_clip,
                                      self.cfg.geometry_latent_clip),
            blend[:, None],
        ) * stats.mask.float()
        return self.decode(geometry_z, batch, stats)

    @fp32
    def clean_state(self, batch: PeriodicBatch, stats):
        q0 = lattice_to_q(batch.lattice.float(), spacegroup=batch.sg, lattice_template_id=batch.template)
        lattice0 = q_to_lattice(q0, spacegroup=batch.sg, lattice_template_id=batch.template)
        z0 = VolumeLatticePrior.whiten_with_stats(q0, stats)
        geo0 = OrbitGeometry(batch, lattice0)
        w0 = geo0.w_from_rep(batch.orbit_rep.float())
        return w0 / self.cfg.coord_scale, z0, lattice0, geo0

    def _predict_with_clean(
        self, batch, y_w, z, mask, t, stats, sc, *, return_raw_clean: bool = False,
    ):
        """Return velocities and their explicit clean endpoints.

 SALA uses noise at t=1, opposite to JiT's paper convention. In x mode
 both prediction and target use v=(state-clean)/max(t,t_eps). The clean
 head, not state-t*v below the denominator floor, drives auxiliary
 losses and self-conditioning. The optional final tensor exposes the
 raw clean-coordinate head before the noisy-lattice gauge adjustment.
 """
        lattice = self.decode(z, batch, stats)
        model_sc = sc
        clean_lattice_sc = self.cfg.flow_design != "manifold_velocity" and (
            self.cfg.prediction_type == "x"
            or self.cfg.coordinate_loss == "fullcell_orbit_velocity"
        )
        if clean_lattice_sc and sc is not None:
            dw, dz, present = sc
            model_sc = (dw, dz, present, self.decode(z + dz, batch, stats))
        geometry_lattice = self.model_lattice(z, batch, stats, t) if self.cfg.flow_design == "manifold_velocity" else lattice
        velocity_primary = (
            self.cfg.endpoint_objective == "supercell_endpoint"
            and self.coordinate_loss_weight == 0.0
            and self.cfg.lattice_loss_weight == 0.0
            and self.cfg.velocity_loss_weight > 0.0
        )
        if velocity_primary:
            if return_raw_clean:
                raise ValueError("velocity supervision retains direct velocity heads")
            pred_w, pred_z = self.model(
                batch, y_w * self.cfg.coord_scale, geometry_lattice, z, mask, t, model_sc,
            )
            geo = OrbitGeometry(batch, lattice)
            v_w = pred_w.float() * geo.dof_mask
            v_z = pred_z.float() * mask.float()
            clean_w = y_w.float() - t.float()[batch.orbit_batch, None] * v_w
            clean_z = z.float() - t.float()[:, None] * v_z
            return v_w, v_z, lattice, clean_w, clean_z
        if self.cfg.endpoint_objective == "supercell_endpoint":
            if return_raw_clean:
                raise ValueError("supercell endpoint supervision retains direct velocity heads")
            full_velocity, pred_z = self.model(
                batch, y_w * self.cfg.coord_scale, geometry_lattice, z, mask, t, model_sc,
                return_full_velocity=True,
            )
            if full_velocity.shape != (*batch.atom_valid.shape, 3) or pred_z.shape != z.shape:
                raise ValueError("raw velocity heads must return [B,N,3] coordinates and [B,6] lattice")
            v_z = pred_z.float() * mask.float()
            clean_z = z.float() - t.float()[:, None] * v_z
            clean_lattice = self.decode(clean_z, batch, stats)
            clean_geo = OrbitGeometry(batch, clean_lattice)
 # Only the output projection uses Lhat_0. The scalar orbit chart,
 # input noisy geometry and ODE state are unchanged. Keep the lattice
 # graph attached: coordinate supervision also trains its head.
            v_w = clean_geo.pullback(full_velocity.float())
            clean_w = y_w.float() - t.float()[batch.orbit_batch, None] * v_w
            return v_w, v_z, lattice, clean_w, clean_z
        pred_w, pred_z = self.model(batch, y_w * self.cfg.coord_scale, geometry_lattice, z, mask, t, model_sc)
        geo = OrbitGeometry(batch, lattice)
        t_orbit = t[batch.orbit_batch].unsqueeze(-1)
        if self.cfg.prediction_type == "velocity":
            if return_raw_clean:
                raise ValueError("raw clean-coordinate heads require x prediction")
            if self.cfg.flow_design == "manifold_velocity":
 # The model has already pulled back using C(L_geometry).
 # Keep those scalar chart velocities; do not recenter or
 # reinterpret the coefficients as Cartesian vectors in C(L_t).
                v_w = pred_w * geo.dof_mask.to(pred_w.dtype)
                v_z = pred_z * mask.to(pred_z.dtype)
                return v_w, v_z, lattice, y_w - t_orbit * v_w, z - t[:, None] * v_z
 # Project direct velocities at the current lattice; the target
 # receives the same dof/polar-gauge projection in training_loss.
            if self.cfg.coordinate_loss == "fullcell_orbit_velocity":
                v_w = (geo.center(pred_w * geo.dof_mask) * geo.dof_mask).to(pred_w.dtype)
            else:
 # Preserve the legacy velocity gauge and endpoint convention.
                v_w = geo.center(pred_w).to(pred_w.dtype)
            v_z = pred_z
            return v_w, v_z, lattice, y_w - t_orbit * v_w, z - t[:, None] * v_z

        denominator = t.float().clamp_min(self.cfg.t_eps)
 # Clean-coordinate heads represent normalized free coordinates.
 # Preserve the current origin along polar axes; supervise only the
 # quotient by the physically irrelevant global translation.
        residual_w = geo.center((y_w.float() - pred_w.float()) * geo.dof_mask)
        clean_w = (y_w.float() - residual_w) * geo.dof_mask
        clean_z = pred_z.float() * mask
        v_w = residual_w / denominator[batch.orbit_batch, None]
        v_z = (z.float() - clean_z) * mask / denominator[:, None]
        result = (v_w, v_z, lattice, clean_w, clean_z)
        if return_raw_clean:
            return (*result, pred_w.float() * geo.dof_mask)
        return result

    def _predict(self, batch, y_w, z, mask, t, stats, sc):
        """Compatibility API returning the integration velocity and lattice."""
        return self._predict_with_clean(batch, y_w, z, mask, t, stats, sc)[:3]

 # ----------------------------------------------------------------- loss
    def _sample_orbit_noise(
        self,
        batch: PeriodicBatch,
        dof_mask: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample orbit noise eps_w ~ N(0, I) with variance-preserving intramolecular covalent correlation."""
        device = dof_mask.device
        n_orbits = batch.orbit_z.shape[0]
        eps0 = torch.randn((n_orbits, 3), device=device, generator=generator) * dof_mask
        if self.cfg.bond_loss_mode != "direct_edges" or batch.edge_src.numel() == 0 or n_orbits <= 1:
            return eps0

        cache = getattr(batch, "cache", None)
        adj_key = (
            "_corr_noise_adj_v1",
            n_orbits,
            batch.edge_src.data_ptr(),
            batch.edge_src._version,
        )
        adj = cache.get(adj_key) if isinstance(cache, dict) else None
        if adj is None:
            with torch.no_grad():
                eb = batch.edge_batch.long()
                u = batch.edge_src.long()
                v = batch.edge_dst.long()
                sh = batch.edge_shift
                same_cell = sh.abs().sum(dim=-1) == 0
                if getattr(batch, "edge_bond_type", None) is not None:
                    same_cell = same_cell & (batch.edge_bond_type.long() != 8)
                n_max = batch.atom_valid.shape[1]
                u_flat = eb * n_max + u
                v_flat = eb * n_max + v
                op_flat = batch.atom_op.reshape(-1)
                orb_flat = batch.atom_orbit.reshape(-1)
                same_op = op_flat.index_select(0, u_flat) == op_flat.index_select(0, v_flat)
                ou = orb_flat.index_select(0, u_flat).clamp(0, n_orbits - 1)
                ov = orb_flat.index_select(0, v_flat).clamp(0, n_orbits - 1)
                gen_both = (batch.orbit_dof.index_select(0, ou) == 3) & (batch.orbit_dof.index_select(0, ov) == 3)
                valid_e = same_cell & same_op & gen_both & (ou != ov)
                keep_e = torch.nonzero(valid_e, as_tuple=False).squeeze(-1)
                if keep_e.numel() > 0:
                    ou_k = ou.index_select(0, keep_e)
                    ov_k = ov.index_select(0, keep_e)
                    dir_u = torch.cat((ou_k, ov_k), dim=0)
                    dir_v = torch.cat((ov_k, ou_k), dim=0)
                    keys = dir_u * n_orbits + dir_v
                    uniq_keys = torch.unique(keys)
                    src_o = torch.div(uniq_keys, n_orbits, rounding_mode="floor")
                    dst_o = uniq_keys % n_orbits
                    deg = torch.zeros((n_orbits, 1), device=device, dtype=torch.float32)
                    deg.index_add_(0, dst_o, torch.ones((dst_o.shape[0], 1), device=device, dtype=torch.float32))
                    alpha = 0.35
                    has_nbr = deg > 0.5
                    inv_deg = torch.where(has_nbr, deg.clamp_min(1.0).reciprocal(), torch.zeros_like(deg))
                    self_w = torch.where(has_nbr, torch.full_like(deg, 1.0 - alpha), torch.ones_like(deg))
                    nbr_w = alpha * inv_deg
                    var_scale = torch.where(
                        has_nbr,
                        torch.rsqrt((1.0 - alpha) ** 2 + (alpha ** 2) * inv_deg),
                        torch.ones_like(deg),
                    )
                    adj = (src_o, dst_o, self_w, nbr_w, var_scale)
                else:
                    adj = None
                if isinstance(cache, dict):
                    cache[adj_key] = adj

        if adj is None:
            return eps0
        src_o, dst_o, self_w, nbr_w, var_scale = adj
        nbr_sum = torch.zeros_like(eps0)
        nbr_sum.index_add_(0, dst_o, eps0.index_select(0, src_o))
        eps_corr = (self_w * eps0 + nbr_w * nbr_sum) * var_scale
        return eps_corr * dof_mask

    def training_loss(
        self, batch: PeriodicBatch, generator: torch.Generator | None = None,
        *, return_metric_totals: bool = False,
    ) -> dict:
        device = batch.sg.device
        b = batch.batch_size
        stats = self.lattice_stats(batch)
        mask = stats.mask.float()
        y0, z0, lattice0, geo0 = self.clean_state(batch, stats)
        dof_mask = geo0.dof_mask
        if generator is None:
            t = sample_logit_normal_times(b, mean=self.cfg.time_mean, std=self.cfg.time_std, clamp=self.cfg.time_clamp, device=device, dtype=torch.float32)
        else:
 # Validation noise and time must use the same explicit RNG stream.
            logits = torch.randn(b, device=device, generator=generator)
            t = (logits * self.cfg.time_std + self.cfg.time_mean).sigmoid()
            t = t.clamp(self.cfg.time_clamp, 1 - self.cfg.time_clamp)
        t_orbit = t[batch.orbit_batch].unsqueeze(-1)
        eps_w = self._sample_orbit_noise(batch, dof_mask, generator=generator)
        eps_z = torch.randn(z0.shape, device=device, generator=generator) * mask
        y_t = (1 - t_orbit) * y0 + t_orbit * eps_w
        z_t = (1 - t[:, None]) * z0 + t[:, None] * eps_z
        if self.cfg.prediction_type == "x":
            denominator = t.clamp_min(self.cfg.t_eps)
            target_w = (y_t - y0) * dof_mask / denominator[batch.orbit_batch, None]
            target_z = (z_t - z0) * mask / denominator[:, None]
        else:
            target_w = (eps_w - y0) * dof_mask
            target_z = (eps_z - z0) * mask
        batch.cache["state_version"] = object()  # pre-pass and main pass share geometry

        sc = None
        if self.model.cfg.self_conditioning and self.cfg.self_condition_prob > 0:
            present = torch.rand(b, device=device, generator=generator) < self.cfg.self_condition_prob
            if bool(present.any()):
 # autocast caches bf16 weight casts made under no_grad; reusing
 # them in the main pass would silently cut every gradient
                autocast_on = torch.is_autocast_enabled("cuda") if device.type == "cuda" else False
                autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_on else torch.bfloat16
                with torch.no_grad(), torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_on, cache_enabled=False):
                    v_w0, v_z0, _, clean_w0, clean_z0 = self._predict_with_clean(batch, y_t, z_t, mask, t, stats, None)
                torch.clear_autocast_cache()
                if self.cfg.prediction_type == "x":
                    dw = (clean_w0 - y_t).detach() * dof_mask
                    dz = (clean_z0 - z_t).detach() * mask
                else:
                    dw = (-t_orbit * v_w0).detach() * dof_mask
                    dz = (-t[:, None] * v_z0).detach() * mask
                sc = (dw, dz, present)
        fullcell_loss = self.cfg.coordinate_loss == "fullcell_clean_velocity"
        if fullcell_loss:
            v_w, v_z, lattice_t, clean_w, clean_z, raw_clean_w = self._predict_with_clean(
                batch, y_t, z_t, mask, t, stats, sc, return_raw_clean=True,
            )
        else:
            v_w, v_z, lattice_t, clean_w, clean_z = self._predict_with_clean(
                batch, y_t, z_t, mask, t, stats, sc,
            )
        if self.cfg.flow_design == "manifold_velocity":
            return self._sala1_training_losses(
                batch, y0, lattice0, lattice_t, v_w, v_z, target_w, target_z,
                clean_w, mask, t, return_metric_totals=return_metric_totals,
                clean_z=clean_z, stats=stats, target_z0=z0,
            )
        geo_t = OrbitGeometry(batch, lattice_t)
        target_w = geo_t.center(target_w) * dof_mask

 # Multiplicity weighting is internal to one crystal. The trainer sums
 # these per-crystal means across ranks and accumulation microbatches.
        mult = batch.orbit_mult.float()
        err_w = ((v_w - target_w) ** 2 * dof_mask).sum(-1) * mult
        denom_w = torch.zeros(b, device=device).index_add_(0, batch.orbit_batch, (dof_mask.sum(-1) * mult))
        num_w = torch.zeros(b, device=device).index_add_(0, batch.orbit_batch, err_w)
        orbit_loss_w = num_w / denom_w.clamp_min(1.0)
        fullcell_orbit_loss = self.cfg.coordinate_loss == "fullcell_orbit_velocity"
        if fullcell_loss:
            unweighted_loss_w = self.fullcell_coordinate_loss(
                batch, raw_clean_w, clean_z, stats, lattice0, denominator,
            )
        elif fullcell_orbit_loss:
            physical_num_w = self.cfg.coord_scale ** 2 * num_w
            if self.cfg.coordinate_loss_lattice == "predicted_clean":
                from prism.manifold.coordinate_velocity import fullcell_velocity_numerator

 # Preserve the L_t fractional tangent, then use the predicted
 # clean lattice as the common Cartesian metric for both fields.
 # This includes gradients to the lattice head, but no dL/dt.
                physical_num_w = fullcell_velocity_numerator(
                    batch, self.cfg.coord_scale * (v_w - target_w), geo_t,
                    self.decode(clean_z, batch, stats),
                )
                unweighted_loss_w = physical_num_w / denom_w.clamp_min(1.0)
            else:
 # Preserve the historical arithmetic order in the current-cell
 # isometric reduction; no full-cell vector allocation is needed.
                unweighted_loss_w = self.cfg.coord_scale ** 2 * orbit_loss_w
        else:
            unweighted_loss_w = orbit_loss_w
        loss_w = self.coordinate_loss_weight * unweighted_loss_w
        n_active = mask.sum(-1)
        loss_z = ((v_z - target_z) ** 2 * mask).sum(-1) / n_active.clamp_min(1.0)
        total = loss_w + loss_z

 # Preserve loss_w as the contribution to total; report full-cell
 # physical errors separately so weight changes cannot hide errors.
        stats_out = {"loss_w": loss_w.mean().detach(), "loss_z": loss_z.mean().detach()}
        count = loss_w.new_tensor(b)
        metric_totals = {
            "loss_w": (loss_w.sum().detach(), count),
            "loss_z": (loss_z.sum().detach(), count),
        }
        if fullcell_loss:
            for key, values in (
                ("loss_w_physical", unweighted_loss_w),
                ("loss_x_w_physical", unweighted_loss_w * denominator.square()),
            ):
                stats_out[key] = values.mean().detach()
                metric_totals[key] = (values.sum().detach(), count)
            stats_out["loss_w_orbit"] = orbit_loss_w.mean().detach()
            metric_totals["loss_w_orbit"] = (orbit_loss_w.sum().detach(), count)
            orbit_x_error = orbit_loss_w * denominator.square()
            stats_out["loss_x_w_orbit"] = orbit_x_error.mean().detach()
            metric_totals["loss_x_w_orbit"] = (orbit_x_error.sum().detach(), count)
        if fullcell_orbit_loss:
            n_atoms = batch.atom_valid.sum(-1).to(num_w.dtype).clamp_min(1.0)
            cartesian_loss_w = physical_num_w / (3.0 * n_atoms)
            for key, values in (
                ("loss_w_orbit", orbit_loss_w),
                ("loss_v_w_fullcell", unweighted_loss_w),
                ("loss_v_w_cartesian", cartesian_loss_w),
            ):
                stats_out[key] = values.mean().detach()
                metric_totals[key] = (values.sum().detach(), count)
        if self.cfg.prediction_type == "x" or fullcell_orbit_loss:
 # Diagnostics only: t^2 times the per-crystal velocity metric.
 # In predicted_clean mode this retains the transported metric;
 # it is not an error between decoded clean Cartesian endpoints.
 # Direct velocity prediction uses actual t, without the JiT floor.
            endpoint_factor = denominator.square() if self.cfg.prediction_type == "x" else t.square()
            for key, values in (("loss_x_w", loss_w * endpoint_factor), ("loss_x_z", loss_z * endpoint_factor)):
                stats_out[key] = values.mean().detach()
                metric_totals[key] = (values.sum().detach(), count)
        if self.contact_weight > 0 or self.clash_weight > 0:
            late = t <= self.cfg.contact_clash_t_max
            if bool(late.any()):
                contact, clash = self.contact_clash(
                    batch, clean_w, clean_z, stats, lattice0,
                    active_graphs=late if self.cfg.active_contact_geometry else None,
                )
 # Retain historical joint-weight arithmetic exactly when both
 # weights agree; new recipes can independently remove a term.
                if self.contact_weight == self.clash_weight:
                    total = total + self.contact_weight * ((contact + clash) * late)
                else:
                    total = total + (self.contact_weight * contact + self.clash_weight * clash) * late
                for key, values, weight in (
                    ("loss_contact", contact, self.contact_weight),
                    ("loss_clash", clash, self.clash_weight),
                ):
                    if weight > 0:
                        value_sum = (values * late).sum().detach()
                        stats_out[key] = value_sum / late.sum()
                        metric_totals[key] = (value_sum, late.sum().detach())
        if (self.cfg.bond_weight > 0 or self.cfg.angle_weight > 0) and batch.edge_src.numel():
            active = (t <= self.cfg.bond_t_max).float()
            bond, angle, diag = self.covalent_geometry(
                batch, clean_w, clean_z, stats, lattice0,
                return_metric_totals=return_metric_totals,
            )
            total = total + (self.cfg.bond_weight * bond + self.cfg.angle_weight * angle) * active
            stats_out["loss_bond"] = bond.mean().detach()
            stats_out["loss_angle"] = angle.mean().detach()
            metric_totals["loss_bond"] = (bond.sum().detach(), count)
            metric_totals["loss_angle"] = (angle.sum().detach(), count)
            metric_totals.update(diag.pop("_metric_totals", {}))
            stats_out.update({k: v.detach() for k, v in diag.items()})
        elif return_metric_totals and (self.cfg.bond_weight > 0 or self.cfg.angle_weight > 0):
 # Empty-graph crystals still contribute zero to the per-crystal
 # mean, regardless of which microbatch happens to contain them.
            zero = loss_w.new_zeros(())
            for key in ("loss_bond", "loss_angle"):
                stats_out[key] = zero
                metric_totals[key] = (zero, count)
        for name, (loss_g, weight) in self.extra_losses(
            batch, clean_w, clean_z, t, stats, lattice0,
        ).items():
            total = total + weight * loss_g
            stats_out[name] = loss_g.mean().detach()
            metric_totals[name] = (loss_g.sum().detach(), count)
        stats_out["loss"] = total.mean()
        if return_metric_totals:
            metric_totals["loss"] = (total.sum().detach(), count)
            stats_out["_metric_totals"] = metric_totals
        return stats_out

    @fp32
    def _sala1_training_losses(
        self, batch: PeriodicBatch, y0: Tensor, lattice0: Tensor, lattice_t: Tensor,
        v_w: Tensor, v_z: Tensor, target_w: Tensor, target_z: Tensor,
        clean_w: Tensor, mask: Tensor, t: Tensor, *, return_metric_totals: bool,
        clean_z: Tensor | None = None, stats=None, target_z0: Tensor | None = None,
    ) -> dict:
        """Versioned PRISM velocity and clean-endpoint objectives.

 Legacy retains its original 3N velocity normalization and input-lattice
 endpoint. clean_geometry_v1 uses multiplicity-weighted active velocity
 dimensions; endpoint/contact/bond prediction uses the predicted clean
 lattice while references use L0. Endpoint always keeps 3N normalization,
 including lattice-induced displacement of fixed Wyckoff anchors.
 supercell_endpoint replaces both main velocity terms with clean
 coordinate/lattice endpoints; the one-cell endpoint remains diagnostic.
 """
        valid = batch.atom_valid
        count_atoms = valid.sum(-1).clamp_min(1)
        supercell_endpoint = self.cfg.endpoint_objective == "supercell_endpoint"
        velocity_primary = (
            supercell_endpoint
            and self.coordinate_loss_weight == 0.0
            and self.cfg.lattice_loss_weight == 0.0
            and self.cfg.velocity_loss_weight > 0.0
        )
        clean_geometry = self.cfg.endpoint_objective in {"clean_geometry_v1", "supercell_endpoint"}
        lattice_velocity = ((v_z.float() - target_z.float()).square() * mask.float()).sum(-1)
        lattice_velocity = lattice_velocity / mask.sum(-1).clamp_min(1.0)

        if velocity_primary:
            geo_t = OrbitGeometry(batch, lattice_t)
            dof_mask = geo_t.dof_mask
            mult = batch.orbit_mult.float()
            target_w_c = geo_t.center(target_w.float()) * dof_mask
            err_vw = ((v_w.float() - target_w_c).square() * dof_mask).sum(-1) * mult
            denom_vw = lattice_velocity.new_zeros(batch.batch_size).index_add_(
                0, batch.orbit_batch, dof_mask.sum(-1) * mult
            ).clamp_min(1.0)
            orbit_vel_chart = lattice_velocity.new_zeros(batch.batch_size).index_add_(
                0, batch.orbit_batch, err_vw
            ) / denom_vw

            endpoint_lattice_vel = None
            if clean_z is not None:
                if stats is None:
                    stats = self.lattice_stats(batch)
                t_lat = t.float()[:, None].clamp_min(0.25)
                clean_z_geom = clean_z.float().detach() + (1.0 / t_lat) * (
                    clean_z.float() - clean_z.float().detach()
                )
                endpoint_lattice_vel = self.decode(clean_z_geom, batch, stats)

            if endpoint_lattice_vel is not None and self.cfg.coordinate_loss_lattice == "predicted_clean":
                ob = batch.orbit_batch
                d_lat_ob = (endpoint_lattice_vel - lattice0.float()).index_select(0, ob) / self.cfg.coord_scale
                f_rep_centered = (batch.orbit_rep.float() - 0.5).unsqueeze(1)  # [O, 1, 3]
                v_lat_cart = torch.bmm(f_rep_centered, d_lat_ob).squeeze(1)  # [O, 3]
                v_lat_chart = torch.bmm(v_lat_cart.unsqueeze(1), geo_t.C.transpose(-1, -2)).squeeze(1) * dof_mask
                dv_joint = (v_w.float() - target_w_c) * dof_mask + 0.25 * v_lat_chart
                err_coupled = (dv_joint.square() * dof_mask).sum(-1) * mult
                coupled_vel_mse = lattice_velocity.new_zeros(batch.batch_size).index_add_(
                    0, ob, err_coupled
                ) / denom_vw
                orbit_vel_mse = 0.85 * orbit_vel_chart + 0.15 * coupled_vel_mse
                lattice_velocity = 0.88 * lattice_velocity + 0.12 * coupled_vel_mse
            else:
                orbit_vel_mse = orbit_vel_chart

            lat_vel_weight = (
                self.cfg.velocity_loss_weight
                if self.cfg.lattice_velocity_weight is None
                else float(self.cfg.lattice_velocity_weight)
            )
            loss_w = self.cfg.velocity_loss_weight * orbit_vel_mse
            loss_z = self.cfg.velocity_loss_weight * lattice_velocity
            total = loss_w + lat_vel_weight * lattice_velocity
            values = {
                "loss_w": loss_w,
                "loss_z": loss_z,
                "loss_velocity_w": orbit_vel_mse,
                "loss_lattice_velocity": lattice_velocity,
            }
            need_edge_vel = (
                self.cfg.bond_loss_mode == "direct_edges"
                and self.cfg.bond_weight > 0
                and batch.edge_src.numel() > 0
            )
            need_com_vel = self.cfg.com_velocity_weight > 0
            pred_full_v = target_full_v = None
            if need_edge_vel or need_com_vel:
                pred_full_v = geo_t.expand_vectors(v_w.float())
                with torch.no_grad():
                    target_full_v = geo_t.expand_vectors(target_w_c.float())
            if need_edge_vel:
                from prism.manifold.periodic_ports import direct_edge_velocity_loss

                rel_edge_vel = direct_edge_velocity_loss(
                    batch, v_w, target_w_c, lattice_t,
                    pred_full_v=pred_full_v, target_full_v=target_full_v,
                    ref_lattice=lattice0,
                    pred_lattice=endpoint_lattice_vel,
                )
                total = total + self.cfg.bond_weight * rel_edge_vel
                values["loss_bond_velocity"] = rel_edge_vel
            if need_com_vel:
                from prism.manifold.periodic_ports import direct_component_com_velocity_loss

                com_vel = direct_component_com_velocity_loss(
                    batch, v_w, target_w_c, lattice_t,
                    pred_full_v=pred_full_v, target_full_v=target_full_v,
                )
                total = total + self.cfg.com_velocity_weight * com_vel
                values["loss_com_velocity"] = com_vel
            if self.contact_weight > 0 or self.clash_weight > 0 or self.cfg.bond_weight > 0:
                if clean_z is None:
                    raise ValueError(f"{self.cfg.endpoint_objective} requires the predicted clean lattice state")
                if stats is None:
                    stats = self.lattice_stats(batch)
                if self.contact_weight > 0 or self.clash_weight > 0:
                    if getattr(self.cfg, "detach_clash_lattice", False):
                        endpoint_lattice = self.decode(clean_z.detach(), batch, stats)
                    else:
                        endpoint_lattice = (
                            endpoint_lattice_vel
                            if endpoint_lattice_vel is not None
                            else self.decode(clean_z, batch, stats)
                        )
                    endpoint_geo = OrbitGeometry(batch, endpoint_lattice)
 # Bounded unit-Jacobian compensation for clean_w = y_w - t * v_w (never > 4x)
                    t_orb = t.float()[batch.orbit_batch, None].clamp_min(0.25)
                    geom_grad_scale = 1.0 / t_orb
                    clean_w_geom = clean_w.float().detach() + geom_grad_scale * (
                        clean_w.float() - clean_w.float().detach()
                    )
                    pred_frac, _ = endpoint_geo.expand(clean_w_geom * self.cfg.coord_scale)
                else:
                    with torch.no_grad():
                        endpoint_lattice = (
                            endpoint_lattice_vel.detach()
                            if endpoint_lattice_vel is not None
                            else self.decode(clean_z.detach(), batch, stats)
                        )
                        endpoint_geo = OrbitGeometry(batch, endpoint_lattice)
                        pred_frac, _ = endpoint_geo.expand(clean_w.detach().float() * self.cfg.coord_scale)
            else:
                endpoint_lattice = lattice_t
                pred_frac = batch.ref_frac
        else:
            if clean_geometry:
                if clean_z is None:
                    raise ValueError(f"{self.cfg.endpoint_objective} requires the predicted clean lattice state")
                if stats is None:
                    stats = self.lattice_stats(batch)
                endpoint_lattice = self.decode(clean_z, batch, stats)
                endpoint_geo = OrbitGeometry(batch, endpoint_lattice)
            else:
                endpoint_lattice = lattice_t
                endpoint_geo = OrbitGeometry(batch, lattice_t)
            pred_frac, pred_cart = endpoint_geo.expand(clean_w.float() * self.cfg.coord_scale)
            _, true_cart = OrbitGeometry(batch, lattice0).expand(y0.float() * self.cfg.coord_scale)
            endpoint = ((pred_cart - true_cart).square().sum(-1) * valid).sum(-1)
            endpoint = endpoint / (3 * count_atoms * self.cfg.coord_scale**2)
            if supercell_endpoint:
                from prism.manifold.supercell_endpoint import supercell_endpoint_mse

                if target_z0 is None:
                    raise ValueError("supercell_endpoint requires the reference clean lattice state")
                coordinate_endpoint = supercell_endpoint_mse(
                    pred_cart, true_cart, endpoint_lattice, lattice0, valid,
                    coord_scale=self.cfg.coord_scale,
                )
                lattice_endpoint = ((clean_z.float() - target_z0.float()).square() * mask.float()).sum(-1)
                lattice_endpoint = lattice_endpoint / mask.sum(-1).clamp_min(1.0)
                loss_w = self.coordinate_loss_weight * coordinate_endpoint
                loss_z_weighted = self.cfg.lattice_loss_weight * lattice_endpoint
                total = loss_w + loss_z_weighted
                values = {
                    "loss_w": loss_w, "loss_z": lattice_endpoint,
                    "loss_supercell_endpoint": coordinate_endpoint,
                    "loss_lattice_endpoint": lattice_endpoint,
                    "loss_full_cell_endpoint": endpoint,  # diagnostic, never added again
                    "loss_lattice_matrix_A2": (endpoint_lattice - lattice0).square().mean((1, 2)),
                    "loss_lattice_velocity": lattice_velocity,
 # Versioned aliases are the actual endpoints, with no extra t^2.
                    "loss_x_w": loss_w, "loss_x_z": lattice_endpoint,
                }
                if self.cfg.velocity_loss_weight > 0.0:
                    dof_mask = endpoint_geo.dof_mask
                    mult = batch.orbit_mult.float()
                    err_vw = ((v_w.float() - target_w.float()).square() * dof_mask).sum(-1) * mult
                    denom_vw = loss_w.new_zeros(batch.batch_size).index_add_(
                        0, batch.orbit_batch, dof_mask.sum(-1) * mult
                    ).clamp_min(1.0)
                    orbit_vel_mse = loss_w.new_zeros(batch.batch_size).index_add_(
                        0, batch.orbit_batch, err_vw
                    ) / denom_vw
                    total = total + self.cfg.velocity_loss_weight * (orbit_vel_mse + lattice_velocity)
                    values["loss_velocity_w"] = orbit_vel_mse
        if not supercell_endpoint:
            geo_t = endpoint_geo if not clean_geometry else OrbitGeometry(batch, lattice_t)
            pred_full_v = geo_t.expand_vectors(v_w.float())
            target_full_v = geo_t.expand_vectors(target_w.float())
            velocity_numerator = ((pred_full_v - target_full_v).square().sum(-1) * valid).sum(-1)
            cartesian_velocity = velocity_numerator / (3 * count_atoms)
            if clean_geometry:
                dimensions = velocity_numerator.new_zeros(batch.batch_size).index_add_(
                    0, batch.orbit_batch, (batch.orbit_mult * batch.orbit_dof).float(),
                )
                velocity = velocity_numerator / dimensions.clamp_min(1)
            else:
                velocity = cartesian_velocity
            loss_w = self.coordinate_loss_weight * velocity
            total = loss_w + lattice_velocity + self.cfg.full_cell_endpoint_weight * endpoint
            values = {
                "loss_w": loss_w,
                "loss_z": lattice_velocity,
                "loss_full_cell_endpoint": endpoint,
 # Historical diagnostics retain their original velocity proxy.
                "loss_x_w": t.square() * loss_w,
                "loss_x_z": t.square() * lattice_velocity,
                "loss_v_w_fullcell": self.cfg.coord_scale**2 * velocity,
                "loss_v_w_cartesian": self.cfg.coord_scale**2 * cartesian_velocity,
            }
        n_graphs = torch.full((), batch.batch_size, device=loss_w.device, dtype=loss_w.dtype)
        out = {name: value.mean().detach() for name, value in values.items()}
        totals = {name: (value.sum().detach(), n_graphs) for name, value in values.items()}
        contact_active = t <= self.cfg.contact_clash_t_max
        bond_active = (contact_active if self.cfg.bond_t_max >= self.cfg.contact_clash_t_max
                       else t <= self.cfg.bond_t_max)
        connection_geometry = None
        if (clean_geometry and self.cfg.bond_weight > 0
                and self.cfg.bond_loss_mode != "direct_edges"
                and (self.contact_weight > 0 or self.clash_weight > 0)
                and bool(contact_active.any())):
            from prism.manifold.periodic_ports import prepare_connection_geometry

 # Contact only reads discrete selected images; bond loss reuses
 # their live differentiable distances in the same clean geometry.
            connection_geometry = prepare_connection_geometry(
                batch, pred_frac, endpoint_lattice, lattice0,
                active_graphs=contact_active, cutoff=self.cfg.contact_cutoff,
            )
        shared_geometry = ({"connection_geometry": connection_geometry}
                           if connection_geometry is not None else {})
        if self.contact_weight > 0 or self.clash_weight > 0:
            active = contact_active
            contact = clash = loss_w.new_zeros(batch.batch_size)
            fast_direct_clash = (
                clean_geometry and self.cfg.bond_loss_mode == "direct_edges" and self.contact_weight == 0.0
            )
            if fast_direct_clash or bool(active.any()):
                if fast_direct_clash:
                    from prism.manifold.periodic_ports import direct_nonbonded_clash_loss
                    if self.vdw is None:
                        from prism.manifold.flow import _vdw_table
                        self.vdw = _vdw_table().to(pred_frac.device)
                    clash = direct_nonbonded_clash_loss(
                        batch, pred_frac, endpoint_lattice, lattice0,
                        active_graphs=active, vdw_table=self.vdw,
                    )
                else:
                    if clean_geometry:
                        from prism.manifold.port_contacts import port_contact_clash as contact_clash
                    else:
                        from prism.manifold.sala1_contacts import sala1_contact_clash as contact_clash
                    contact, clash = contact_clash(
                        batch, pred_frac, endpoint_lattice, lattice0,
                        cutoff=self.cfg.contact_cutoff, search=self.cfg.contact_search,
                        huber_delta=self.cfg.contact_huber_delta, vdw=self.vdw,
                        active_graphs=active, block_size=self.cfg.contact_block_size, **shared_geometry,
                    )
            total = total + (self.contact_weight * contact + self.clash_weight * clash) * active
 # Original PRISM reports the gated losses over all crystals,
 # including zero contribution from high-noise inactive examples.
            for name, value, weight in (("loss_contact", contact, self.contact_weight),
                                        ("loss_clash", clash, self.clash_weight)):
                if weight > 0:
                    numerator = (value * active).sum().detach()
                    out[name] = numerator / n_graphs
                    totals[name] = (numerator, n_graphs)
        if clean_geometry and self.cfg.bond_weight > 0:
            from prism.manifold.periodic_ports import direct_edge_bond_loss, periodic_port_bond_loss

 # In velocity_primary + direct_edges mode, covalent geometry is supervised
 # purely in tangent space via loss_bond_velocity; endpoint bond metrics are
 # evaluated under no_grad as diagnostics without adding endpoint loss to total.
            active = bond_active
            if velocity_primary and self.cfg.bond_loss_mode == "direct_edges":
                with torch.no_grad():
                    _, diagnostics = direct_edge_bond_loss(
                        batch, pred_frac.detach(), endpoint_lattice.detach(), lattice0,
                        active_graphs=active, huber_delta=self.cfg.bond_huber_delta,
                    )
            else:
                if self.cfg.bond_loss_mode == "direct_edges":
                    bond, diagnostics = direct_edge_bond_loss(
                        batch, pred_frac, endpoint_lattice, lattice0,
                        active_graphs=active, huber_delta=self.cfg.bond_huber_delta,
                    )
                else:
                    bond, diagnostics = periodic_port_bond_loss(
                        batch, pred_frac, endpoint_lattice, lattice0,
                        active_graphs=active, huber_delta=self.cfg.bond_huber_delta,
                        cutoff=self.cfg.contact_cutoff, **shared_geometry,
                    )
                bond = bond * active
                total = total + self.cfg.bond_weight * bond
                out["loss_bond"] = bond.mean().detach()
                totals["loss_bond"] = (bond.sum().detach(), n_graphs)
            for name in ("bond_count", "bond_match_fallback_count",
                         "periodic_bond_count", "finite_bond_count"):
                numerator = (diagnostics[name] * active).sum().detach()
                out[name] = numerator / n_graphs
                totals[name] = (numerator, n_graphs)
            for name, numerator_key, count_key in (
                ("bond_relerr", "bond_relerr_sum", "bond_count"),
                ("bond_relerr_periodic", "periodic_bond_relerr_sum", "periodic_bond_count"),
                ("bond_relerr_incell", "finite_bond_relerr_sum", "finite_bond_count"),
            ):
                numerator = (diagnostics[numerator_key] * active).sum().detach()
                denominator = (diagnostics[count_key] * active).sum().detach()
                out[name] = numerator / denominator.clamp_min(1)
                totals[name] = (numerator, denominator)
        if clean_geometry and self.cfg.angle_weight > 0 and self.cfg.bond_loss_mode == "direct_edges":
            from prism.manifold.periodic_ports import direct_angle_distance_loss

            active = bond_active
            angle, angle_diag = direct_angle_distance_loss(
                batch, pred_frac, endpoint_lattice, lattice0,
                active_graphs=active, huber_delta=self.cfg.bond_huber_delta,
            )
            angle = angle * active
            total = total + self.cfg.angle_weight * angle
            out["loss_angle"] = angle.mean().detach()
            totals["loss_angle"] = (angle.sum().detach(), n_graphs)
            a_num = (angle_diag["angle_relerr_sum"] * active).sum().detach()
            a_den = (angle_diag["angle_count"] * active).sum().detach()
            out["angle_relerr"] = a_num / a_den.clamp_min(1.0)
            totals["angle_relerr"] = (a_num, a_den)
        if clean_geometry and self.cfg.ring_planar_weight > 0 and self.cfg.bond_loss_mode == "direct_edges":
            from prism.manifold.periodic_ports import direct_ring_planarity_loss

            active = bond_active
            ring_plan, rp_diag = direct_ring_planarity_loss(
                batch, pred_frac, endpoint_lattice, lattice0,
                active_graphs=active, huber_delta=self.cfg.bond_huber_delta,
            )
            ring_plan = ring_plan * active
            total = total + self.cfg.ring_planar_weight * ring_plan
            out["loss_ring_planar"] = ring_plan.mean().detach()
            totals["loss_ring_planar"] = (ring_plan.sum().detach(), n_graphs)
            rp_num = (rp_diag["ring_para_relerr_sum"] * active).sum().detach()
            rp_den = (rp_diag["ring_para_count"] * active).sum().detach()
            out["ring_para_relerr"] = rp_num / rp_den.clamp_min(1.0)
            totals["ring_para_relerr"] = (rp_num, rp_den)
            oop_num = (rp_diag["planar_oop_err_sum"] * active).sum().detach()
            oop_den = (rp_diag["planar_oop_count"] * active).sum().detach()
            out["planar_oop_err"] = oop_num / oop_den.clamp_min(1.0)
            totals["planar_oop_err"] = (oop_num, oop_den)
 # Task adapters supervise the same explicit clean endpoint. Keep this
 # hook in the PRISM branch as well as the historical PRISM branch.
        for name, (loss_g, weight) in self.extra_losses(
            batch, clean_w, clean_z, t, stats, lattice0,
        ).items():
            total = total + weight * loss_g
            out[name] = loss_g.mean().detach()
            totals[name] = (loss_g.sum().detach(), n_graphs)
        out["loss"] = total.mean()
        if return_metric_totals:
            totals["loss"] = (total.sum().detach(), n_graphs)
            out["_metric_totals"] = totals
        return out

    @fp32
    def fullcell_coordinate_loss(
        self, batch: PeriodicBatch, y_hat: Tensor, z_hat: Tensor,
        stats, lattice0: Tensor, denominator: Tensor,
    ) -> Tensor:
        """Unweighted per-crystal full-cell velocity MSE in Å² / flow-time².

 The independent objective weight is applied in training_loss. State
 scaling is used only to decode the normalized coordinate head.

 Both endpoint velocities share the same noisy Cartesian state, so it
 cancels from their difference. Use the raw clean-coordinate head here:
 the legacy noisy-lattice gauge correction need not remain a common
 Cartesian translation when decoded in the predicted clean lattice.
 """
        lattice = self.decode(z_hat, batch, stats)
        frac, _ = OrbitGeometry(batch, lattice).expand(y_hat.float() * self.cfg.coord_scale)
        valid = batch.atom_valid.unsqueeze(-1)
        reference = torch.where(valid, batch.ref_frac.float(), 0.0)
 # Compare the exact unwrapped endpoints in their own lattices. A
 # reference-derived integer shift would change this physical residual
 # whenever the predicted and reference lattices differ. Periodic image
 # selection belongs to pair distances, never to coordinate states.
        predicted = torch.where(valid, frac, 0.0) @ lattice
        target = reference @ lattice0.float()
        error = torch.where(valid, predicted - target, 0.0)
        n_atoms = batch.atom_valid.sum(-1).to(error.dtype).clamp_min(1.0)
        drift = error.sum(1, keepdim=True) / n_atoms[:, None, None]
        error = torch.where(valid, error - drift, 0.0)
        time_scale = denominator.float().clamp_min(self.cfg.t_eps)
        velocity_error = error / time_scale[:, None, None]
        return velocity_error.square().sum((1, 2)) / (3.0 * n_atoms)

    @fp32
    def covalent_geometry(self, batch: PeriodicBatch, y_hat: Tensor, z_hat: Tensor, stats, lattice0: Tensor, *, return_metric_totals: bool = False):
        """Relative Huber error of 1-2 (bond) and 1-3 distances on the clean endpoint.

 Distances use the predicted lattice, so bonds across cell faces
 (non-zero image shift) see coordinate and lattice errors together.
 Returns per-graph losses and mean |relative error| for periodic and
 in-cell bonds as diagnostics.
 """

        lattice = self.decode(z_hat, batch, stats)
        frac, _ = OrbitGeometry(batch, lattice).expand(y_hat.float() * self.cfg.coord_scale)
        b = batch.batch_size
        delta = self.cfg.bond_huber_delta

        def rel_error(gb, src, dst, shift):
            d_hat = torch.einsum("ek,ekl->el", frac[gb, dst] + shift - frac[gb, src], lattice[gb]).norm(dim=-1)
            d_ref = torch.einsum("ek,ekl->el", batch.ref_frac[gb, dst] + shift - batch.ref_frac[gb, src], lattice0[gb]).norm(dim=-1)
            return (d_hat - d_ref) / d_ref.clamp_min(0.5)

        def per_graph(gb, err):
            loss = F.huber_loss(err, torch.zeros_like(err), delta=delta, reduction="none")
            num = torch.zeros(b, device=err.device).index_add_(0, gb, loss)
            cnt = torch.zeros(b, device=err.device).index_add_(0, gb, torch.ones_like(loss))
            return num / cnt.clamp_min(1.0)

        rel = rel_error(batch.edge_batch, batch.edge_src, batch.edge_dst, batch.edge_shift)
        bond = per_graph(batch.edge_batch, rel)
        periodic = batch.edge_shift.abs().sum(-1) > 0
        diag = {
            "bond_relerr_periodic": rel[periodic].abs().mean() if bool(periodic.any()) else rel.new_zeros(()),
            "bond_relerr_incell": rel[~periodic].abs().mean() if bool((~periodic).any()) else rel.new_zeros(()),
        }
        if return_metric_totals:
            diag["_metric_totals"] = {
                "bond_relerr_periodic": (rel[periodic].abs().sum().detach(), periodic.sum().detach()),
                "bond_relerr_incell": (rel[~periodic].abs().sum().detach(), (~periodic).sum().detach()),
            }
        if batch.angle_src.numel():
            angle = per_graph(batch.angle_batch, rel_error(batch.angle_batch, batch.angle_src, batch.angle_dst, batch.angle_shift))
        else:
            angle = torch.zeros(b, device=rel.device)
        return bond, angle, diag

    @fp32
    def reference_contacts(self, batch: PeriodicBatch, lattice0: Tensor, *, active_graphs: Tensor | None = None):
        """Closest-image reference pairs within the contact search radius.

 Optimized mode stores sparse selected pairs; legacy mode preserves the
 dense return contract. Both exclude quotient-graph distances <=2.
 """
        if self.cfg.compute_geometry_mode == "optimized":
            from prism.manifold.contacts import sparse_reference_contacts

            key = ("sparse_contacts", self.cfg.contact_search, self.cfg.contact_block_size,
                   lattice0.data_ptr(), lattice0._version,
                   batch.ref_frac.data_ptr(), batch.ref_frac._version,
                   None if active_graphs is None else (active_graphs.data_ptr(), active_graphs._version))
            cached = batch.cache.get("sparse_contacts")
            if cached is None or cached[0] != key:
                pairs = sparse_reference_contacts(
                    batch, lattice0, self.cfg.contact_search,
                    block_size=self.cfg.contact_block_size, max_images=125, active_graphs=active_graphs,
                )
 # Retain the mask so its data pointer cannot be recycled
 # while its cache entry remains live. Mutation changes _version.
                cached = (key, pairs, active_graphs)
                batch.cache["sparse_contacts"] = cached
            return cached[1]

        if active_graphs is not None:
            raise ValueError("active contact selection requires optimized geometry")
        cached = batch.cache.get("contacts")
        if cached is not None:
            return cached
        from prism.manifold.model import graph_hops, multi_image_rbf

        _, d_ref, delta = multi_image_rbf(batch.ref_frac.float(), lattice0.float(), batch.atom_valid, None, self.cfg.contact_search, 125)
 # integer image of the closest pair, in the raw convention
        raw_delta = batch.ref_frac[:, None, :, :] - batch.ref_frac[:, :, None, :]
        shift = torch.round(delta - raw_delta)
        hops = graph_hops(batch)
        valid = batch.atom_valid[:, :, None] & batch.atom_valid[:, None, :]
        mask = valid & (hops >= 3) & (d_ref < self.cfg.contact_search)
        mask = torch.triu(mask, diagonal=0)
        out = (mask, d_ref, shift)
        batch.cache["contacts"] = out
        return out

    @fp32
    def contact_clash(
        self, batch: PeriodicBatch, y_hat: Tensor, z_hat: Tensor, stats, lattice0: Tensor,
        *, active_graphs: Tensor | None = None,
    ):
        """Per-crystal enabled contact/clash terms; disabled terms return zeros.

 Keep the pair return contract for checkpoint-era callers, but do not
 build vdW floors or execute clash kernels when its weight is zero.
 Both historical terms use the close-contact count as denominator.
 """
        contact_enabled, clash_enabled = self.contact_weight > 0, self.clash_weight > 0
        zero = y_hat.new_zeros(batch.batch_size, dtype=torch.float32)
        if not contact_enabled and not clash_enabled:
            return zero, zero
        pairs = self.reference_contacts(batch, lattice0, active_graphs=active_graphs)
        lattice = self.decode(z_hat, batch, stats)
 # Preserve the existing full-cell expansion arithmetic (including
 # TF32 backward behavior for special sites); only pair geometry is sparse.
        frac, _ = OrbitGeometry(batch, lattice).expand(y_hat.float() * self.cfg.coord_scale)
        if clash_enabled and self.vdw is None:
 # Permit explicit diagnostic callers that enable a term after
 # construction; ordinary contact-only training never takes this path.
            self.vdw = _vdw_table().to(y_hat.device)
        if self.cfg.compute_geometry_mode == "optimized":
            graph, source, destination = pairs.graph, pairs.source, pairs.destination
            d_ref = pairs.distance
            delta = frac[graph, destination] - frac[graph, source] + pairs.shift
            d_hat = torch.einsum("ek,ekl->el", delta, lattice[graph]).norm(dim=-1)
            close = (d_ref <= self.cfg.contact_cutoff).float()

            def per_graph(values):
                return torch.zeros(batch.batch_size, device=values.device, dtype=values.dtype).index_add_(0, graph, values)

            count = per_graph(close).clamp_min(1.0)
            contact, clash = zero, zero
            if contact_enabled:
                residual = F.huber_loss(d_hat, d_ref, delta=self.cfg.contact_huber_delta, reduction="none") * close
                contact = per_graph(residual) / count
            if clash_enabled:
                source_vdw = self.vdw[batch.atom_z[graph, source].clamp(0, 119)]
                destination_vdw = self.vdw[batch.atom_z[graph, destination].clamp(0, 119)]
                floor = torch.minimum(d_ref, (source_vdw + destination_vdw - 1.0).clamp_min(0.0))
                clash = per_graph(F.relu(floor - d_hat).square()) / count
            return contact, clash

        mask, d_ref, shift = pairs
        delta = frac[:, None, :, :] - frac[:, :, None, :] + shift
        d_hat = torch.einsum("bijk,bkl->bijl", delta, lattice).norm(dim=-1)
        m = mask.float()
        close = m * (d_ref <= self.cfg.contact_cutoff).float()
        count = close.sum((1, 2)).clamp_min(1.0)
        contact, clash = zero, zero
        if contact_enabled:
            residual = F.huber_loss(d_hat, d_ref, delta=self.cfg.contact_huber_delta, reduction="none") * close
            contact = residual.sum((1, 2)) / count
        if clash_enabled:
            z = batch.atom_z.clamp(0, 119)
            vdw = self.vdw[z]
            floor = torch.minimum(d_ref, (vdw[:, :, None] + vdw[:, None, :] - 1.0).clamp_min(0.0))
            clash = (F.relu(floor - d_hat).square() * m).sum((1, 2)) / count
        return contact, clash

 # -------------------------------------------------------------- sampling
    @torch.no_grad()
    def sample(
        self,
        batch: PeriodicBatch,
        steps: int = 24,
        generator: torch.Generator | None = None,
        coord_temperature: float = 1.0,
        lattice_temperature: float = 1.0,
        return_trajectory: bool = False,
        *,
        anchor_lattice: Tensor | None = None,
        anchor_strength: float = 0.0,
        fixed_lattice: Tensor | None = None,
        init_w: Tensor | None = None,
        init_lattice: Tensor | None = None,
        t_start: float = 1.0,
        middle_projection: bool | None = None,
    ) -> dict:
        if steps < 1:
            raise ValueError("steps must be positive")
        t0 = float(t_start)
        if not (0.0 < t0 <= 1.0):
            raise ValueError("t_start must be in (0, 1]")
        device = batch.sg.device
        stats = self.lattice_stats(batch)
        mask = stats.mask.float()
        dof_mask = (torch.arange(3, device=device)[None, :] < batch.orbit_dof[:, None]).float()
        eps_w = self._sample_orbit_noise(batch, dof_mask, generator=generator) * coord_temperature
        eps_z = torch.randn((batch.batch_size, 6), device=device, generator=generator) * mask * lattice_temperature

        fixed_lat = None
        z_fixed = None
        if fixed_lattice is not None:
            fixed_lat = fixed_lattice.to(device=device, dtype=torch.float32)
            if fixed_lat.ndim == 2:
                fixed_lat = fixed_lat.unsqueeze(0).expand(batch.batch_size, -1, -1)
            if fixed_lat.shape != (batch.batch_size, 3, 3) or not torch.isfinite(fixed_lat).all():
                raise ValueError("fixed_lattice must be finite [B,3,3] or [3,3]")
            if (torch.linalg.det(fixed_lat).abs() <= 1.0e-6).any():
                raise ValueError("fixed_lattice must be nonsingular")
            q_fixed = self.q_from_lattice(fixed_lat, batch)
            z_fixed = VolumeLatticePrior.whiten_with_stats(q_fixed, stats).float() * mask

        z_anchor = None
        eta_anchor = float(max(0.0, min(1.0, anchor_strength)))
        if fixed_lat is not None:
            eta_anchor = 0.0
        if anchor_lattice is not None and eta_anchor > 0.0:
            anc_lat = anchor_lattice.to(device=device, dtype=torch.float32)
            if anc_lat.ndim == 2:
                anc_lat = anc_lat.unsqueeze(0).expand(batch.batch_size, -1, -1)
            q_anc = self.q_from_lattice(anc_lat, batch)
            z_anchor = VolumeLatticePrior.whiten_with_stats(q_anc, stats).float() * mask

        if init_w is not None and t0 < 1.0:
            y0_init = (init_w.to(device=device, dtype=torch.float32) / self.cfg.coord_scale) * dof_mask
            y = (1.0 - t0) * y0_init + t0 * eps_w
        else:
            y = eps_w

        z0_init = None
        if init_lattice is not None and t0 < 1.0:
            ini_lat = init_lattice.to(device=device, dtype=torch.float32)
            if ini_lat.ndim == 2:
                ini_lat = ini_lat.unsqueeze(0).expand(batch.batch_size, -1, -1)
            q_ini = self.q_from_lattice(ini_lat, batch)
            z0_init = VolumeLatticePrior.whiten_with_stats(q_ini, stats).float() * mask
        elif z_anchor is not None and t0 < 1.0:
            z0_init = z_anchor

        if z0_init is not None and t0 < 1.0:
            z = (1.0 - t0) * z0_init + t0 * eps_z
        else:
            z = eps_z

        if z_fixed is not None:
            z = z_fixed.clone()

        times = torch.linspace(t0, 0.0, steps + 1, device=device)
        prev = None
        sc = None
        traj = []
        use_mid = (steps >= 6 and batch.batch_size < 50) if middle_projection is None else (bool(middle_projection) and steps >= 6)
        mid_guide_step = max(1, steps - 3) if use_mid else -1
        batch.cache["ode_total_steps"] = int(steps)
        times_cpu = [float(x) for x in torch.linspace(t0, 0.0, steps + 1).tolist()]
        for k in range(steps):
            t_now, t_next = times[k], times[k + 1]
            t_vec = t_now.expand(batch.batch_size)
            batch.cache["state_version"] = object()
            batch.cache["_ode_t_now"] = times_cpu[k]
            v_w, v_z, _, clean_w, clean_z = self._predict_with_clean(batch, y, z, mask, t_vec, stats, sc)
            if z_anchor is not None and eta_anchor > 0.0:
                clean_z_pred = z - t_now * v_z if self.cfg.prediction_type == "velocity" else clean_z
                clean_z_guided = ((1.0 - eta_anchor) * clean_z_pred + eta_anchor * z_anchor) * mask
                v_z = ((z - clean_z_guided) / t_now.clamp_min(1.0e-4)) * mask
                clean_z = clean_z_guided
            if z_fixed is not None:
                v_z = torch.zeros_like(v_z)
                clean_z = z_fixed
            dt = t_next - t_now
            if prev is None:
                y_new = y + dt * v_w
                z_new = z + dt * v_z
            else:
                y_new = y + dt * (1.5 * v_w - 0.5 * prev[0])
                z_new = z + dt * (1.5 * v_z - 0.5 * prev[1])
            if self.cfg.prediction_type == "velocity":
                clean_w = y - t_now * v_w
                clean_z = z - t_now * v_z
            prev = (v_w, v_z)
            y, z = y_new * dof_mask, z_new * mask
            if z_fixed is not None:
                z = z_fixed.clone()
            if (
                k == mid_guide_step
                and self.cfg.bond_loss_mode == "direct_edges"
                and self.cfg.bond_weight > 0
                and batch.edge_src.numel() > 0
            ):
                from prism.manifold.periodic_ports import project_covalent_geometry

                lat_k = fixed_lat if fixed_lat is not None else self.decode(z, batch, stats)
                w_guided = project_covalent_geometry(
                    batch,
                    y * self.cfg.coord_scale,
                    lat_k,
                    steps_a=12,
                    steps_harm=0,
                    steps_b=0,
                )
                y = (w_guided / self.cfg.coord_scale) * dof_mask
                prev = None
            if self.model.cfg.self_conditioning:
                present = torch.ones(batch.batch_size, dtype=torch.bool, device=device)
                sc = ((clean_w - y) * dof_mask, (clean_z - z) * mask, present)
            if return_trajectory:
                traj.append((clean_w.clone(), clean_z.clone()))
        q = VolumeLatticePrior.unwhiten_with_stats(z, stats)
        lattice = fixed_lat if fixed_lat is not None else self.lattice_from_q(q, batch)
        geo = OrbitGeometry(batch, lattice)
        w = y * self.cfg.coord_scale
        if self.cfg.bond_loss_mode == "direct_edges" and self.cfg.bond_weight > 0 and batch.edge_src.numel() > 0:
            from prism.manifold.periodic_ports import project_covalent_geometry

            w = project_covalent_geometry(batch, w, lattice)
        if getattr(self.model, "token_layout", getattr(getattr(self.model, "crystal", None), "token_layout", "")) == "full_cell_expanded":
            from prism.manifold.model_standard_dit import (
                canonicalize_asu_orbits,
                canonicalize_full_cell_components,
            )

            w = canonicalize_asu_orbits(batch, w, lattice)
            frac, cart = geo.expand(w)
            frac_cell, cart_cell, atom_cell_shift = canonicalize_full_cell_components(batch, frac, lattice)
            out = {
                "w": w,
                "q": q,
                "lattice": lattice,
                "rep_frac": geo.rep_frac(w),
                "frac": frac,
                "cart": cart,
                "frac_cell": frac_cell,
                "cart_cell": cart_cell,
                "atom_cell_shift": atom_cell_shift,
            }
        else:
            frac, cart = geo.expand(w)
            out = {"w": w, "q": q, "lattice": lattice, "rep_frac": geo.rep_frac(w), "frac": frac, "cart": cart}
        if return_trajectory:
            out["trajectory"] = traj
        return out


def q_mask_for(batch: PeriodicBatch) -> Tensor:
    return q_active_mask(spacegroup=batch.sg, lattice_template_id=batch.template)
