""" flow integration: private synthesis stays outside model-visible caches."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from prism.manifold.flow import ManifoldFlow
from prism.flow_matching.lattice_prior import VolumeLatticePrior
from prism.manifold.orbit import OrbitGeometry, fp32
from prism.simulation.pxrd_flow import PXRDFlow, cosine_misfit
from prism.simulation.simulate import Sticks
from .contracts import GridSpec, ModelObservation, Observation, SimulationResult, SIMULATION_VERSION
from .pattern_encoder import (
    PUBLIC_OBSERVATION_KEY, HYPOTHESIS_KEY, periodic_candidate_render,
    public_contexts, validate_model_observation, prepare_periodic_candidate,
    render_prepared_candidate, candidate_feedback_scope, _selected_render_batch,
    training_candidate_comb_scope, training_candidate_comb_state,
)

from .lattice_setting import (batch_lattice_charts, batch_rhombohedral_indices,
                              setting_lattice_to_q, setting_q_to_lattice)

PUBLIC_FIT_KEY = "pxrd_public_fit"


def _selected_orbit_render_batch(batch, indices, active):
    """Select only geometry/composition needed for active PXRD loss rows."""
    orbit_indices = torch.nonzero(active[batch.orbit_batch], as_tuple=False).flatten()
    rows = torch.zeros(batch.batch_size, device=indices.device, dtype=torch.long)
    rows[indices] = torch.arange(indices.numel(), device=indices.device)
    orbits = torch.zeros_like(batch.orbit_batch)
    orbits[orbit_indices] = torch.arange(orbit_indices.numel(), device=indices.device)
    selected = _selected_render_batch(batch, indices)
    selected.batch_size = indices.numel()
    for name in ("rot", "trans", "op_valid", "n_ops", "atom_op"):
        setattr(selected, name, getattr(batch, name).index_select(0, indices))
    for name in ("orbit_z", "orbit_dof", "orbit_basis", "orbit_anchor"):
        setattr(selected, name, getattr(batch, name).index_select(0, orbit_indices))
    selected.orbit_batch = rows[batch.orbit_batch.index_select(0, orbit_indices)]
    selected.atom_orbit = orbits[batch.atom_orbit.index_select(0, indices)]
    return selected, orbit_indices


class PRISMFlow(PXRDFlow):
    simulation_version = SIMULATION_VERSION

    def __init__(self, model, cfg=None, pcfg=None, simulation=None):
        super().__init__(model, cfg, pcfg)
        self.simulation = simulation if simulation is not None else {}
        self.grid = GridSpec()

    def lattice_from_q(self, q: Tensor, batch) -> Tensor:
        chart, indices = batch_lattice_charts(batch)
        return setting_q_to_lattice(q, spacegroup=batch.sg, lattice_template_id=batch.template,
                                    chart=chart, nonstandard_indices=indices,
                                    rhombohedral_indices=batch_rhombohedral_indices(batch))

    def q_from_lattice(self, lattice: Tensor, batch) -> Tensor:
        chart, indices = batch_lattice_charts(batch)
        return setting_lattice_to_q(lattice.float(), spacegroup=batch.sg,
                                    lattice_template_id=batch.template, chart=chart,
                                    nonstandard_indices=indices)

    @fp32
    def decode(self, z: Tensor, batch, stats) -> Tensor:
        value = z.float()
        if self.cfg.lattice_decode_mode == "legacy_clip":
            value = value.clamp(-self.cfg.geometry_z_clip, self.cfg.geometry_z_clip)
        q = VolumeLatticePrior.unwhiten_with_stats(value, stats)
        return self.lattice_from_q(q, batch)

    @fp32
    def clean_state(self, batch, stats):
        chart, indices = batch_lattice_charts(batch)
        q0 = setting_lattice_to_q(batch.lattice.float(), spacegroup=batch.sg,
                                  lattice_template_id=batch.template, chart=chart,
                                  nonstandard_indices=indices)
        lattice0 = setting_q_to_lattice(q0, spacegroup=batch.sg, lattice_template_id=batch.template,
                                        chart=chart, nonstandard_indices=indices,
                                        rhombohedral_indices=batch_rhombohedral_indices(batch))
        z0 = VolumeLatticePrior.whiten_with_stats(q0, stats)
        geo0 = OrbitGeometry(batch, lattice0)
        w0 = geo0.w_from_rep(batch.orbit_rep.float())
        return w0 / self.cfg.coord_scale, z0, lattice0, geo0

    def attach(self, *args, **kwargs):
        raise TypeError(" uses attach_observations; legacy truth Sticks are forbidden")

    def synthesize(self, *args, **kwargs):
        raise TypeError(" synthesis uses simulation.engine.generate_observation")

    def attach_observations(self, batch, observations=None, contexts=None, present=None):
        b, device = batch.batch_size, batch.sg.device
        if isinstance(observations, (Observation, ModelObservation)):
            observations = [observations]
        if observations is None:
            observations = [None] * b
        if len(observations) != b:
            raise ValueError("one public Observation is required per structure")
        models = []
        observed = []
        for observation in observations:
            observed.append(observation is not None)
            if observation is None:
                zero = torch.zeros(self.grid.n_bins, device=device)
                model_obs = ModelObservation(torch.stack([zero] * 4), self.grid, zero,
                                             zero, zero, zero, 1.0)
            else:
                if isinstance(observation, ModelObservation):
                    model_obs = observation
                else:
                    from .observation import adapt_observation
                    model_obs = adapt_observation(observation, self.grid)
                validate_model_observation(model_obs, self.grid)
                model_obs = model_obs.to(device)
            models.append(model_obs)
        contexts = public_contexts(
            batch, max_cell_length_A=self.pcfg.candidate_max_cell_length_A,
            max_index=self.pcfg.candidate_max_index,
            max_candidates=self.pcfg.candidate_max_candidates,
            max_reflections=self.pcfg.candidate_max_reflections,
        ) if contexts is None else tuple(contexts)
        spacegroups = batch.sg.detach().cpu().tolist()
        if len(contexts) != b or any(c.spacegroup != spacegroups[i] for i, c in enumerate(contexts)):
            raise ValueError("public hypothesis spacegroup/batch mismatch")
        if present is None:
            present = torch.tensor(observed, device=device, dtype=torch.bool)
        else:
            present = torch.as_tensor(present, device=device, dtype=torch.bool)
            if present.shape != (b,):
                raise ValueError("observation presence must have shape [B]")
            present = present & torch.tensor(observed, device=device, dtype=torch.bool)
        batch.cache[PUBLIC_OBSERVATION_KEY] = torch.stack([m.channels for m in models]).detach()
        batch.cache[PUBLIC_FIT_KEY] = tuple(models)
        batch.cache[HYPOTHESIS_KEY] = contexts
        batch.cache["pxrd_present"] = present
        batch.cache["cfg_scale"] = 1.0
        stats = self.lattice_stats(batch)
        batch.cache["decode_z"] = lambda z: self.decode(z, batch, stats)

    def bind_observation_bank(self, bank, *, seed, selection_seed_protocol):
        """Bind a validated immutable reader to this training flow only."""
        from .observation_bank import ObservationBank, SELECTION_SEED_PROTOCOL
        if not isinstance(bank, ObservationBank):
            raise TypeError("training requires a validated ObservationBank reader")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("observation bank selection seed must be nonnegative")
        if selection_seed_protocol != SELECTION_SEED_PROTOCOL:
            raise ValueError("unsupported observation bank selection seed protocol")
        self.observation_bank = bank
        self.observation_bank_seed = seed
        self.observation_bank_seed_protocol = selection_seed_protocol

    def attach_cached_training_observations(self, batch, cached, metadata, contexts, present):
        """Accept only reader-validated public channels for their bound targets.

 Identity receipts and public scales remain outside model-visible caches.
 Sampling, nominal fitting and refinement retain their Observation API.
 """
        from .contracts import SceneBatchMetadata
        from .observation_bank import ValidatedTrainingObservationBatch
        bank = getattr(self, "observation_bank", None)
        if bank is None or not isinstance(cached, ValidatedTrainingObservationBatch):
            raise TypeError("cached training observations require a bound validated bank")
        if not isinstance(metadata, SceneBatchMetadata):
            raise TypeError("cached training observations require target identity metadata")
        cached.validate_binding(
            batch.ids, metadata.record_digests, metadata.splits, family_ids=metadata.family_ids,
            expected_manifest_sha256=bank.manifest_sha256,
            expected_selection_seed_protocol=self.observation_bank_seed_protocol, grid=self.grid,
        )
        if contexts is None:
            contexts = public_contexts(
                batch, max_cell_length_A=self.pcfg.candidate_max_cell_length_A,
                max_index=self.pcfg.candidate_max_index,
                max_candidates=self.pcfg.candidate_max_candidates,
                max_reflections=self.pcfg.candidate_max_reflections,
            )
        else:
            contexts = tuple(contexts)
            spacegroups = batch.sg.detach().cpu().tolist()
            if len(contexts) != batch.batch_size or any(
                value.spacegroup != spacegroups[i] for i, value in enumerate(contexts)
            ):
                raise ValueError("public hypothesis spacegroup/batch mismatch")
        if present.shape != (batch.batch_size,):
            raise ValueError("observation presence must have shape [B]")
        pub_ch = cached.channels.to(batch.sg.device, non_blocking=True).detach()
        if self.training:
            jit = float(getattr(self.pcfg, "spectral_jitter", 0.0) or 0.0)
            p_cut = float(getattr(self.pcfg, "spectral_cutout_prob", 0.0) or 0.0)
            p_clean = float(getattr(self.pcfg, "clean_passthrough_prob", 0.0) or 0.0)
            if jit > 0.0 or p_cut > 0.0:
                pub_ch = pub_ch.clone()
                bsz, _, n_bins = pub_ch.shape
                dev = pub_ch.device
                perturb_mask = (torch.rand((bsz, 1), device=dev) >= p_clean) if p_clean > 0.0 else torch.ones((bsz, 1), device=dev, dtype=torch.bool)
                if p_clean > 0.0:
                    clean_mask = ~perturb_mask
                    if bool(clean_mask.any()):
 # Sharpen clean passthrough spectra by suppressing baseline continuum noise floor
                        ch0 = pub_ch[:, 0]
                        bg_est = ch0.view(bsz, 64, n_bins // 64).amin(dim=-1, keepdim=True).expand(bsz, 64, n_bins // 64).reshape(bsz, n_bins)
                        sharp_ch0 = F.relu(ch0 - 0.85 * bg_est) * (pub_ch[:, 3] > 0.0).to(pub_ch.dtype)
                        peak_max = ch0.amax(dim=-1, keepdim=True).clamp_min(1.0e-6)
                        sharp_max = sharp_ch0.amax(dim=-1, keepdim=True).clamp_min(1.0e-6)
                        sharp_ch0 = sharp_ch0 * (peak_max / sharp_max)
                        pub_ch[:, 0] = torch.where(clean_mask, sharp_ch0, ch0)
                if jit > 0.0 and bool(perturb_mask.any()):
                    scale = 1.0 + jit * (2.0 * torch.rand((bsz, 1), device=dev, dtype=pub_ch.dtype) - 1.0)
                    q_lin = torch.linspace(-1.0, 1.0, n_bins, device=dev, dtype=pub_ch.dtype).unsqueeze(0)
                    tilt = 1.0 + (0.6 * jit) * (2.0 * torch.rand((bsz, 1), device=dev, dtype=pub_ch.dtype) - 1.0) * q_lin
                    active_bin = (pub_ch[:, 0] > 0.02).to(pub_ch.dtype)
                    noise = (0.20 * jit) * torch.randn((bsz, n_bins), device=dev, dtype=pub_ch.dtype) * active_bin
                    valid_win = (pub_ch[:, 3] > 0.0).to(pub_ch.dtype)
                    pert_ch0 = (pub_ch[:, 0] * scale * tilt + noise).clamp_min(0.0) * valid_win
                    pub_ch[:, 0] = torch.where(perturb_mask, pert_ch0, pub_ch[:, 0])
                if p_cut > 0.0:
                    f_cut = float(getattr(self.pcfg, "spectral_cutout_frac", 0.06) or 0.06)
                    w_half = max(16, int(round(0.25 * f_cut * n_bins)))
                    do_cut = (torch.rand((bsz, 1), device=dev) < p_cut) & perturb_mask
                    if bool(do_cut.any()):
                        bins_idx = torch.arange(n_bins, device=dev).unsqueeze(0)
                        c1 = torch.randint(0, n_bins, (bsz, 1), device=dev)
                        c2 = torch.randint(0, n_bins, (bsz, 1), device=dev)
                        cut_mask = do_cut & (((bins_idx - c1).abs() <= w_half) | ((bins_idx - c2).abs() <= w_half))
                        keep_f = (~cut_mask).to(pub_ch.dtype).unsqueeze(1)
                        pub_ch = pub_ch * keep_f
        batch.cache[PUBLIC_OBSERVATION_KEY] = pub_ch
        batch.cache.pop(PUBLIC_FIT_KEY, None)
        batch.cache[HYPOTHESIS_KEY] = contexts
        batch.cache["pxrd_present"] = present
        batch.cache["cfg_scale"] = 1.0
        stats = self.lattice_stats(batch)
        batch.cache["decode_z"] = lambda z: self.decode(z, batch, stats)

    @torch.no_grad()
    def prepare_training_observations(self, batch, batch_info=None, *, device=None, generator=None):
        """Synthesize on the selected device from one original CPU/GPU batch.

 The trainer may call this before transferring the neural batch. Keeping
 the batch and its associated metadata together preserves scene seeds,
 impurity partners and label checks; independent structure lists are not
 accepted. Private simulation results never enter model-visible caches.
 """
        from .engine import generate_observation
        results = generate_observation(
            batch, simulation=self.simulation, step=self.step,
            generator=generator, batch_info=batch_info,
            device=batch.sg.device if device is None else device,
        )
        if isinstance(results, SimulationResult):
            results = [results]
        if len(results) != batch.batch_size or not all(isinstance(r, SimulationResult) for r in results):
            raise TypeError(" engine must return one SimulationResult per structure")
        for result in results:
            target = result.target
            if not target.label_valid or not target.target_present or target.ambiguous:
                raise ValueError("ordinary flow training requires valid, present, unambiguous targets")
        return [r.observation for r in results]

    def training_loss(self, batch, sticks=None, generator=None, *,
                      observations=None, contexts=None, return_metric_totals=False,
                      cached_observations=None):
        if isinstance(sticks, Sticks):
            raise TypeError(" training cannot consume truth Sticks")
        if cached_observations is not None and observations is not None:
            raise ValueError("supply either online observations or a validated bank batch")
        if getattr(self, "observation_bank", None) is not None and cached_observations is None:
            raise ValueError("bank-bound training requires a validated cached observation batch")
        if cached_observations is None and observations is None:
            observations = self.prepare_training_observations(batch, sticks, generator=generator)
        present = torch.rand(batch.batch_size, device=batch.sg.device, generator=generator) >= self.pcfg.pattern_dropout
        if cached_observations is None:
            self.attach_observations(batch, observations, contexts, present)
        else:
            self.attach_cached_training_observations(batch, cached_observations, sticks, contexts, present)
        with training_candidate_comb_scope(batch):
            return ManifoldFlow.training_loss(self, batch, generator=generator,
                                          return_metric_totals=return_metric_totals)

    @fp32
    def reference_render(self, batch, lattice0: Tensor, sigma: float) -> Tensor:
        with torch.no_grad():
            return periodic_candidate_render(
                batch, lattice0, batch.ref_frac, batch.cache[HYPOTHESIS_KEY],
                sigma=sigma, grid=self.grid,
            )

    @fp32
    def extra_losses(self, batch, y_hat, z_hat, t, stats, lattice0):
        weight = self.pcfg.consistency_weight
        if weight <= 0:
            return {}
        active = t <= self.pcfg.consistency_t_max
        indices = torch.nonzero(active, as_tuple=False).flatten()
        if not indices.numel():
            return {"loss_pattern": (y_hat.new_zeros(batch.batch_size), weight)}
        lattice = self.decode(z_hat, batch, stats)
        contexts = batch.cache[HYPOTHESIS_KEY]
        is_gpu_fast = getattr(self.model, "comb_mode", None) == "gpu_fast"
        if indices.numel() == batch.batch_size:
            selected_batch, selected_y, selected_contexts = batch, y_hat, contexts
            selected_lattice0, selected_reference = lattice0, batch.ref_frac
        else:
            selected_batch, orbit_indices = _selected_orbit_render_batch(batch, indices, active)
            selected_y = y_hat.index_select(0, orbit_indices)
            lattice = lattice.index_select(0, indices)
            selected_lattice0 = lattice0.index_select(0, indices)
            selected_reference = batch.ref_frac.index_select(0, indices)
            selected_contexts = None if is_gpu_fast else tuple(contexts[i] for i in indices.tolist())
            if is_gpu_fast and isinstance(getattr(batch, "cache", None), dict):
                if not hasattr(selected_batch, "cache") or selected_batch.cache is None:
                    selected_batch.cache = {}
                src_rot_id = (batch.rot.data_ptr(), batch.rot._version)
                dst_rot_id = (selected_batch.rot.data_ptr(), selected_batch.rot._version)
                for key_prefix in ("gpu_fast_extinction_weights", "gpu_fast_sf_allowed_weights"):
                    val6 = batch.cache.get((key_prefix, 6, *src_rot_id))
                    if val6 is not None:
                        selected_batch.cache[(key_prefix, 6, *dst_rot_id)] = val6.index_select(0, indices)
        frac, _ = OrbitGeometry(selected_batch, lattice).expand(
            selected_y.float() * self.cfg.coord_scale,
        )
        qmask = (self.grid.centers(device=lattice.device, dtype=torch.float32)
                 <= self.pcfg.consistency_q_max).float()[None]
        peak_pos_loss = None
        if getattr(self.model, "comb_mode", None) == "gpu_fast":
            from .orbit_dit_adapter import gpu_differentiable_bragg_comb, gpu_fast_structure_factor_pattern
            pred = gpu_fast_structure_factor_pattern(
                selected_batch, lattice, frac, self.grid, max_h=6, sigma=0.008,
            )
            with torch.no_grad():
                reference = gpu_fast_structure_factor_pattern(
                    selected_batch, selected_lattice0, selected_reference,
                    self.grid, max_h=6, sigma=0.008,
                )
            loss = cosine_misfit(pred, reference, qmask)
            if getattr(self.pcfg, "peak_pos_weight", 0.0) > 0:
                t_full = t.float().clamp_min(0.10)[:, None]
                z_full = z_hat.float()
                z_st = z_full.detach() + (1.0 / t_full) * (z_full - z_full.detach())
                lattice_st = self.decode(z_st, batch, stats)
                if indices.numel() != batch.batch_size:
                    lattice_st = lattice_st.index_select(0, indices)
                comb_pred = gpu_differentiable_bragg_comb(
                    selected_batch, lattice_st, self.grid, max_h=6, sigma=0.015,
                )
                with torch.no_grad():
                    comb_ref = gpu_differentiable_bragg_comb(
                        selected_batch, selected_lattice0, self.grid, max_h=6, sigma=0.015,
                    )
                peak_pos_loss = cosine_misfit(comb_pred, comb_ref, qmask)
        else:
            predicted = prepare_periodic_candidate(
                selected_batch, lattice, frac, selected_contexts, grid=self.grid,
            )
            with torch.no_grad():
                reference_terms = prepare_periodic_candidate(
                    selected_batch, selected_lattice0, selected_reference,
                    selected_contexts, grid=self.grid,
                )
            loss = 0.0
            for sigma in (0.006, 0.03):
                pred = render_prepared_candidate(predicted, sigma=sigma)
                reference = render_prepared_candidate(reference_terms, sigma=sigma)
                loss = loss + cosine_misfit(pred, reference, qmask)
 # The caller retains its original B/global-batch denominator. Never
 # average over the selected rows, which would change the objective.
        out_losses = {"loss_pattern": (loss.new_zeros(batch.batch_size).index_copy(0, indices, loss), weight)}
        if peak_pos_loss is not None:
            out_losses["loss_peak_pos"] = (
                peak_pos_loss.new_zeros(batch.batch_size).index_copy(0, indices, peak_pos_loss),
                float(self.pcfg.peak_pos_weight),
            )
        return out_losses

    def _candidate_comb_state(self, batch, z, stats, t=None):
        chart, indices = batch_lattice_charts(batch)
        tensors = (z, stats.mean, stats.std, stats.mask, stats.bias, batch.sg,
                   batch.template, chart, indices, batch_rhombohedral_indices(batch))
        if self.cfg.flow_design == "manifold_velocity":
            if t is None:
                raise ValueError("PRISM candidate geometry cache requires its time state")
            tensors = (*tensors, t)
        return tensors, (self.cfg.lattice_decode_mode, self.cfg.geometry_z_clip,
                         self.cfg.flow_design, self.cfg.geometry_stabilization_start,
                         self.cfg.geometry_latent_clip)

    def _predict_with_clean(
        self, batch, y_w, z, mask, t, stats, sc, *, return_raw_clean=False,
    ):
        options = {"return_raw_clean": True} if return_raw_clean else {}
 # Bind original decoder inputs, rather than the newly decoded lattice
 # object. Only a surrounding training_loss enables SC/main comb reuse.
        with training_candidate_comb_state(batch, lambda: self._candidate_comb_state(batch, z, stats, t)):
 # The complete physical-feedback scope still lasts for exactly the
 # two CFG branches. Sampling and SC spectra keep their old boundary.
            if not self.training and batch.cache.get("cfg_scale", 1.0) != 1.0:
                with candidate_feedback_scope(batch):
                    return super()._predict_with_clean(batch, y_w, z, mask, t, stats, sc, **options)
            return super()._predict_with_clean(batch, y_w, z, mask, t, stats, sc, **options)

    @torch.no_grad()
    def sample_conditioned(self, batch, observations=None, contexts=None, *,
                           steps=24, cfg_scale=1.0, generator=None, **kw):
        if isinstance(observations, Sticks):
            raise TypeError(" sampling cannot consume truth Sticks")
        self.attach_observations(batch, observations, contexts)
        batch.cache["cfg_scale"] = cfg_scale
        return self.sample(batch, steps=steps, generator=generator, **kw)

    @torch.no_grad()
    def pattern_fit(self, batch, frac, lattice, observations=None, contexts=None):
        """Public-observation nominal Bragg ranking, with nonnegative scale only.

 Saturated/missing bins are excluded. This deliberately bounded fit is
 not a calibrated disordered-observation likelihood or a refinement.
 """
        if observations is not None or PUBLIC_FIT_KEY not in batch.cache:
            self.attach_observations(batch, observations, contexts)
        from .refinement import nominal_public_misfit
        models = batch.cache[PUBLIC_FIT_KEY]
        selected_contexts = batch.cache[HYPOTHESIS_KEY] if contexts is None else tuple(contexts)
        return nominal_public_misfit(batch, frac, lattice, models, selected_contexts)
