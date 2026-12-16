"""Flow matching for PXRD-SALA: condition synthesis, consistency loss, guided sampling."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from prism.core.lattice_manifold import lattice_to_q, q_to_lattice
from prism.manifold.flow import FlowConfig, ManifoldFlow
from prism.manifold.orbit import OrbitGeometry, fp32

from prism.simulation.simulate import N_BINS, Q_MAX, Q_MIN, Sticks, render, render_clean, sample_params, structure_f2


@dataclass
class PXRDFlowConfig:
    pattern_dropout: float = 0.15
    consistency_weight: float = 0.2
    consistency_t_max: float = 0.5
    consistency_q_max: float = 3.6
    peak_pos_weight: float = 0.0
    candidate_max_cell_length_A: float = 200.0
    candidate_max_index: int = 96
    candidate_max_candidates: int = 2000000
    candidate_max_reflections: int = 200000
    strain_log_length: float = 0.01  # relative length strain (1 sigma) at severity 1
    strain_angle: float = 0.005  # q angle-slot strain at severity 1
    curriculum_steps: int = 10000
    min_severity: float = 0.0
    max_severity: float = 1.0
    spectral_jitter: float = 0.0
    spectral_cutout_prob: float = 0.0
    spectral_cutout_frac: float = 0.06
    clean_passthrough_prob: float = 0.0


def cosine_misfit(a: Tensor, b: Tensor, mask: Tensor) -> Tensor:
    a, b = a * mask, b * mask
    return 1 - (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-8)


class PXRDFlow(ManifoldFlow):
    def __init__(self, model, cfg: FlowConfig | None = None, pcfg: PXRDFlowConfig | None = None):
        super().__init__(model, cfg)
        self.pcfg = pcfg or PXRDFlowConfig()
        import math
        if not math.isfinite(self.pcfg.candidate_max_cell_length_A) or self.pcfg.candidate_max_cell_length_A <= 0:
            raise ValueError("candidate cell budget must be finite and positive")
        for key in ("candidate_max_index", "candidate_max_candidates", "candidate_max_reflections"):
            value = getattr(self.pcfg, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("candidate reflection budgets must be positive integers")
        self.step = 0

 # ---------------------------------------------------------------- condition
    def severity(self, b: int, device, generator=None) -> Tensor:
        ramp = min(1.0, self.step / max(1, self.pcfg.curriculum_steps))
        hi = self.pcfg.min_severity + (self.pcfg.max_severity - self.pcfg.min_severity) * ramp
        return torch.rand(b, device=device, generator=generator) * hi

    @fp32
    def strained_lattice(self, batch, severity: Tensor, generator=None) -> Tensor:
        q0 = lattice_to_q(batch.lattice.float(), spacegroup=batch.sg, lattice_template_id=batch.template)
        stats = self.lattice_stats(batch)
        noise = torch.randn(q0.shape, device=q0.device, generator=generator)
        scale = torch.tensor([self.pcfg.strain_log_length] * 3 + [self.pcfg.strain_angle] * 3, device=q0.device)
        q = q0 + noise * scale * severity[:, None] * stats.mask
        return q_to_lattice(q, spacegroup=batch.sg, lattice_template_id=batch.template)

    def attach(self, batch, sticks: Sticks, obs: Tensor | None, mask: Tensor | None, present: Tensor) -> None:
        stats = self.lattice_stats(batch)
        batch.cache["sticks"] = sticks
        b = batch.batch_size
        if obs is None:
            obs = torch.zeros(b, N_BINS, device=present.device)
            mask = torch.zeros_like(obs)
        batch.cache["pxrd_obs"] = obs
        batch.cache["pxrd_mask"] = mask
        batch.cache["pxrd_present"] = present
        batch.cache["decode_z"] = lambda z: self.decode(z, batch, stats)

    @torch.no_grad()
    def synthesize(self, batch, sticks: Sticks, *, severity=None, generator=None, params=None):
        b = batch.batch_size
        device = batch.sg.device
        sev = self.severity(b, device, generator) if severity is None else torch.as_tensor(severity, device=device, dtype=torch.float32).expand(b).clone()
        lattice_obs = self.strained_lattice(batch, sev, generator)
        p = params or sample_params(b, severity=sev, device=device, generator=generator)
        obs, mask, _ = render(sticks, lattice_obs, batch.rot, p, generator=generator)
        return obs, mask, p

 # ---------------------------------------------------------------- training
    def training_loss(
        self, batch, sticks: Sticks | None = None, generator=None,
        *, return_metric_totals: bool = False,
    ) -> dict:
        if sticks is None:
            sticks = batch.cache["sticks"]
        obs, mask, _ = self.synthesize(batch, sticks, generator=generator)
        present = torch.rand(batch.batch_size, device=obs.device, generator=generator) >= self.pcfg.pattern_dropout
        self.attach(batch, sticks, obs, mask, present)
        return super().training_loss(
            batch, generator=generator, return_metric_totals=return_metric_totals,
        )

    @fp32
    def reference_render(self, batch, lattice0: Tensor, sigma: float) -> Tensor:
        key = ("ref_render", sigma)
        if key in batch.cache:
            return batch.cache[key]
        sticks = batch.cache["sticks"]
        nh = torch.where(batch.atom_nh <= 4, batch.atom_nh, torch.zeros_like(batch.atom_nh))
        f2 = structure_f2(sticks, batch.ref_frac.float(), batch.atom_z, nh, batch.atom_valid, lattice0.float())
        out = render_clean(sticks, lattice0.float(), batch.batch_size, sigma_q=sigma, intensities=f2)
        batch.cache[key] = out
        return out

    @fp32
    def extra_losses(self, batch, y_hat, z_hat, t, stats, lattice0) -> dict:
        w = self.pcfg.consistency_weight
        if w <= 0:
            return {}
        active = (t <= self.pcfg.consistency_t_max).float()
        if not bool(active.any()):
 # Keep zero-contribution structures in the metric denominator.
            return {"loss_pattern": (y_hat.new_zeros(batch.batch_size), w)}
        sticks = batch.cache["sticks"]
        lattice = self.decode(z_hat, batch, stats)
        frac, _ = OrbitGeometry(batch, lattice).expand(y_hat.float() * self.cfg.coord_scale)
        nh = torch.where(batch.atom_nh <= 4, batch.atom_nh, torch.zeros_like(batch.atom_nh))
        f2 = structure_f2(sticks, frac, batch.atom_z, nh, batch.atom_valid, lattice)
        grid = torch.linspace(Q_MIN, Q_MAX, N_BINS, device=lattice.device)
        qmask = (grid <= self.pcfg.consistency_q_max).float()[None]
        loss = 0.0
        for sigma in (0.006, 0.03):
            pred = render_clean(sticks, lattice, batch.batch_size, sigma_q=sigma, intensities=f2)
            ref = self.reference_render(batch, lattice0, sigma)
            loss = loss + cosine_misfit(pred, ref, qmask)
        return {"loss_pattern": (loss * active, w)}

 # ---------------------------------------------------------------- sampling
    def _predict_with_clean(
        self, batch, y_w, z, mask, t, stats, sc, *, return_raw_clean: bool = False,
    ):
        """Guide both integration velocities and their clean endpoints.

 The core trainer and sampler call this API directly. In x mode the
 endpoint is the direct head output even below t_eps; state - t*v is
 not that endpoint when the velocity denominator has been floored.
 """
        options = {"return_raw_clean": True} if return_raw_clean else {}
        scale = batch.cache.get("cfg_scale", 1.0)
        cfg_t_max = batch.cache.get("cfg_t_max", 0.68)
        if self.training or scale == 1.0 or (not self.training and float(t.flatten()[0].item()) > cfg_t_max):
            return super()._predict_with_clean(batch, y_w, z, mask, t, stats, sc, **options)
        velocity_primary = (
            self.cfg.endpoint_objective == "supercell_endpoint"
            and self.coordinate_loss_weight == 0.0
            and self.cfg.lattice_loss_weight == 0.0
            and self.cfg.velocity_loss_weight > 0.0
        )
        if self.cfg.endpoint_objective == "supercell_endpoint" and not velocity_primary:
            if return_raw_clean:
                raise ValueError("supercell endpoint supervision retains direct velocity heads")
 # Guide raw full-cell and lattice heads before the single output
 # pullback. Combining already projected orbit vectors would use
 # two different predicted-clean lattice metrics at special sites.
            lattice = self.decode(z, batch, stats)
            geometry = self.model_lattice(z, batch, stats, t)
            conditional_full, conditional_z = self.model(
                batch, y_w * self.cfg.coord_scale, geometry, z, mask, t, sc,
                return_full_velocity=True,
            )
            present = batch.cache["pxrd_present"]
            try:
                batch.cache["pxrd_present"] = torch.zeros_like(present)
                unconditional_full, unconditional_z = self.model(
                    batch, y_w * self.cfg.coord_scale, geometry, z, mask, t, sc,
                    return_full_velocity=True,
                )
            finally:
                batch.cache["pxrd_present"] = present
            full = unconditional_full.float() + scale * (
                conditional_full.float() - unconditional_full.float())
            v_z = (unconditional_z.float() + scale * (
                conditional_z.float() - unconditional_z.float())) * mask.float()
            if full.shape != (*batch.atom_valid.shape, 3) or v_z.shape != z.shape:
                raise ValueError("guided raw velocity heads have incompatible shapes")
            clean_z = z.float() - t.float()[:, None] * v_z
            clean_lattice = self.decode(clean_z, batch, stats)
            v_w = OrbitGeometry(batch, clean_lattice).pullback(full)
            clean_w = y_w.float() - t.float()[batch.orbit_batch, None] * v_w
            return v_w, v_z, lattice, clean_w, clean_z
        conditional = super()._predict_with_clean(batch, y_w, z, mask, t, stats, sc, **options)
        present = batch.cache["pxrd_present"]
        try:
            batch.cache["pxrd_present"] = torch.zeros_like(present)
            unconditional = super()._predict_with_clean(batch, y_w, z, mask, t, stats, sc, **options)
        finally:
            batch.cache["pxrd_present"] = present
        v_w = unconditional[0] + scale * (conditional[0] - unconditional[0])
        v_z = unconditional[1] + scale * (conditional[1] - unconditional[1])
        if self.cfg.prediction_type == "velocity":
 # Preserve the legacy sampler's arithmetic and endpoint semantics.
            clean_w = y_w - t[batch.orbit_batch, None] * v_w
            clean_z = z - t[:, None] * v_z
        else:
            clean_w = unconditional[3] + scale * (conditional[3] - unconditional[3])
            clean_z = unconditional[4] + scale * (conditional[4] - unconditional[4])
        result = (v_w, v_z, conditional[2], clean_w, clean_z)
        if return_raw_clean:
            raw_clean_w = unconditional[5] + scale * (conditional[5] - unconditional[5])
            return (*result, raw_clean_w)
        return result

    @torch.no_grad()
    def sample_conditioned(self, batch, sticks: Sticks, obs: Tensor | None, mask: Tensor | None, *, steps: int = 24, cfg_scale: float = 1.0, generator=None, **kw):
        present = torch.ones(batch.batch_size, dtype=torch.bool, device=batch.sg.device) if obs is not None else torch.zeros(batch.batch_size, dtype=torch.bool, device=batch.sg.device)
        self.attach(batch, sticks, obs, mask, present)
        batch.cache["cfg_scale"] = cfg_scale
        return self.sample(batch, steps=steps, generator=generator, **kw)


@torch.no_grad()
def pattern_fit(flow: PXRDFlow, batch, sticks: Sticks, frac: Tensor, lattice: Tensor, obs: Tensor, mask: Tensor) -> Tensor:
    """Profile Rwp of candidates against the observation after nuisance fitting (ranking score)."""

    from prism.simulation.fitness import profile_rwp

    nh = torch.where(batch.atom_nh <= 4, batch.atom_nh, torch.zeros_like(batch.atom_nh))
    f2 = structure_f2(sticks, frac.float(), batch.atom_z, nh, batch.atom_valid, lattice.float())
    return profile_rwp(sticks, lattice.float(), f2, obs.float(), mask.float())


def build_pxrd_flow(model, cfg=None, pcfg=None, simulation=None):
    """Dispatch by explicit model input semantics; legacy callers remain ."""
    from prism.simulation.runtime import validate_simulation_config
    pc = getattr(model, "pcfg", None)
    semantics = validate_simulation_config({
        "simulation_version": getattr(pc, "simulation_version", None),
        "q_adapter": getattr(pc, "q_adapter", None),
    })
    if semantics == "pxrd-simulation-v1":
        if simulation:
            raise ValueError("simulation settings require a model")
        return PXRDFlow(model, cfg, pcfg)
    from prism.simulation.flow_adapter import PRISMFlow
    return PRISMFlow(model, cfg, pcfg, simulation=simulation)
