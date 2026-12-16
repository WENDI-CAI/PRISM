"""Multi-Stage GPU-Batched Differentiable PXRD Refinement Engine .

Stage 1 (`refine_lattice_pawley`):
 - 3-stage coarse-to-medium-to-fine analytical-window Pawley / Le Bail peak-position,
 volume-prior, & systematic-extinction refinement over active lattice manifold
 coordinates q in R^6 and zero-point Q-shift delta_q, driven by `gpu_differentiable_bragg_comb`.
 - Initializes `best_loss` at the exact input lattice (`dq=0, shift=0`) on the target
 evaluation stencil so refinement is strictly non-degrading (elitist).
 - Supports optional volume-prior anchor regularization (`pred_volume_A3`).

Stage 2 (`refine_full_rietveld`):
 - Multi-cycle coarse-to-fine joint structure + profile refinement over Wyckoff orbit
 coordinates `w`, lattice manifold coordinates `q`, and `delta_q`, minimizing:
 L_PXRD(Rwp + Cosine) + w_cov * L_covalent(1-2, 1-3, 1-4 para, sp2/ring planarity)
 + w_clash * L_clash(3x3x3) + w_trust * L_trust
 - Interleaves full 3-stage Wyckoff-subspace stereochemical projection
 (`project_covalent_geometry` with Stage A unfolding + Stage B1 harmonic untangling
 + Stage B2 3x3x3 supercell de-clashing) across refinement cycles, with strict
 per-candidate elitist state tracking.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from prism.core.lattice_manifold import q_active_mask
from prism.periodic.deterministic_chemistry import extract_deterministic_chemistry
from prism.manifold.data import PeriodicBatch
from prism.manifold.flow import _vdw_table
from prism.manifold.model_standard_dit import canonicalize_asu_orbits, canonicalize_full_cell_components
from prism.manifold.orbit import OrbitGeometry
from prism.manifold.periodic_ports import direct_nonbonded_clash_loss, project_covalent_geometry

from .contracts import GridSpec
from .lattice_setting import (
    batch_lattice_charts,
    batch_rhombohedral_indices,
    setting_lattice_to_q,
    setting_q_to_lattice,
)
from .contracts import ModelObservation, Observation
from .pattern_encoder import validate_model_observation

class UninformativeObservationError(ValueError):
    """No usable public observation exists for the requested nominal score."""


def prepare_public_observations(observations, bsz: int, device, *, q_max=4.60):
    if isinstance(observations, (Observation, ModelObservation)):
        observations = [observations]
    if observations is None or len(observations) != bsz:
        raise UninformativeObservationError("PXRD fit requires one public observation per candidate")
    grid = GridSpec()
    models = []
    for observation in observations:
        if not isinstance(observation, ModelObservation):
            if not isinstance(observation, Observation):
                raise TypeError("nominal fit accepts only public Observation/ModelObservation")
            from .observation import adapt_observation
            observation = adapt_observation(observation, grid)
        validate_model_observation(observation, grid)
        models.append(observation.to(device))
    intensity = torch.stack([m.intensity for m in models]).float().detach()
    valid = torch.stack([m.valid_fraction for m in models]).float().detach()
    valid = valid * (grid.centers(device=device, dtype=valid.dtype) <= q_max)[None]
    if bool((valid.sum(-1) <= 0).any()):
        raise UninformativeObservationError("PXRD ranking requires valid unsaturated observations")
    if bool(((valid * intensity.square()).sum(-1) <= 1e-20).any()):
        raise UninformativeObservationError("zero-energy observations cannot rank candidates")
    return intensity, valid

from .orbit_dit_adapter import dynamic_max_h_for_lattice, gpu_differentiable_bragg_comb, gpu_fast_structure_factor_pattern
from .diffraction_metrics import blind_severe_clash_loss, multiscale_diffraction_metrics, prepare_obs_profile


@dataclass(frozen=True)
class PawleyRefineConfig:
    steps_coarse: int = 14
    steps_mid: int = 14
    steps_fine: int = 14
    sigma_coarse: float = 0.025
    sigma_mid: float = 0.013
    sigma_fine: float = 0.007
    lr_q: float = 0.012
    lr_shift: float = 0.001
    max_q_delta: float = 0.085
    max_q_shift: float = 0.020
    trust_weight: float = 0.008
    vol_prior_weight: float = 0.05
    q_max: float = 3.60
    eval_win_size: int = 32
    dynamic_max_h: bool = False
    max_h_cap: int = 12


@dataclass(frozen=True)
class RietveldConfig:
    steps: int = 24
    n_cycles: int = 1
    lr_w: float = 0.014
    lr_q: float = 0.0028
    lr_shift: float = 0.0005
    max_coord_delta_A: float = 0.55
    max_q_delta: float = 0.045
    max_q_shift: float = 0.020
    sigma_q: float = 0.0075
    sigma_q_coarse: float = 0.0105
    q_max: float = 3.60
    covalent_weight: float = 0.32
    clash_weight: float = 0.18
    trust_weight: float = 0.012
    project_after: bool = True
    proj_steps_a: int = 24
    proj_steps_harm: int = 14
    proj_steps_b: int = 22
    fixed_lattice: bool = False
    use_linear_intensity: bool = False
    dynamic_max_h: bool = False
    max_h_cap: int = 12
    vol_prior_weight: float = 0.0
    use_multiscale: bool = False
    is_molecular_0d: bool = True


def _extract_obs_and_valid(
    observations, bsz: int, device: torch.device, *, q_max: float = 3.60
) -> tuple[Tensor, Tensor]:
    grid = GridSpec()
    q_centers = grid.centers(device=device, dtype=torch.float32)
    q_win = (q_centers <= float(q_max)).float().unsqueeze(0)
    if isinstance(observations, Tensor):
        if observations.ndim == 3 and observations.shape[1] >= 4:
            obs = observations[:, 0, :].to(device=device, dtype=torch.float32).clamp_min(0.0)
            valid = (observations[:, 1, :].to(device=device, dtype=torch.float32) > 0.05).float() * q_win
            return obs, valid
        if observations.ndim == 2:
            obs = observations.to(device=device, dtype=torch.float32).clamp_min(0.0)
            return obs, q_win.expand(bsz, -1)
    obs, valid = prepare_public_observations(observations, bsz, device, q_max=q_max)
    return torch.asinh(obs.clamp_min(0.0)), valid


def _shift_spectrum_1d(spec: Tensor, delta_q: Tensor, grid: GridSpec) -> Tensor:
    """Differentiable 1D linear interpolation shift spec(Q - delta_q) on uniform Q grid."""
    bsz, n_bins = spec.shape
    dq_bins = delta_q.view(bsz, 1) * float(n_bins) / float(grid.q_max - grid.q_min)
    base = torch.arange(n_bins, device=spec.device, dtype=spec.dtype).unsqueeze(0) - dq_bins
    idx0 = torch.floor(base).long().clamp(0, n_bins - 1)
    idx1 = (idx0 + 1).clamp(0, n_bins - 1)
    w1 = (base - idx0.to(spec.dtype)).clamp(0.0, 1.0)
    v0 = torch.gather(spec, 1, idx0)
    v1 = torch.gather(spec, 1, idx1)
    return (1.0 - w1) * v0 + w1 * v1


def _cosine_and_rwp(pred: Tensor, obs: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    p = pred * valid
    o = obs * valid
    dot = (p * o).sum(dim=-1)
    p_norm2 = p.square().sum(dim=-1)
    o_norm2 = o.square().sum(dim=-1)
    no_info = o_norm2 <= 1.0e-12
    p_safe = p_norm2.clamp_min(1.0e-12)
    o_safe = o_norm2.clamp_min(1.0e-12)
    cos_sim = (dot / (p_safe.sqrt() * o_safe.sqrt())).clamp(0.0, 1.0)
    scale = (dot / p_safe).clamp_min(0.0)
    resid2 = (valid * (o - scale[:, None] * p).square()).sum(dim=-1)
    rwp = torch.sqrt((resid2 / o_safe).clamp_min(0.0))
 # Strict blind-spectrum guard: never emit artificial rwp=0.0 when observed signal is zero
    cos_sim = torch.where(no_info, torch.zeros_like(cos_sim), cos_sim)
    rwp = torch.where(no_info, torch.ones_like(rwp), rwp)
    return 1.0 - cos_sim, rwp, cos_sim


def linear_diffraction_metrics(
    pred_asinh: Tensor, obs_asinh: Tensor, valid: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute Exp-3-aligned linear-intensity diffraction metrics (cos_misfit, rwp_lin, cos_lin, no_info)."""
    pred_lin = torch.sinh(pred_asinh.float().clamp(-12.0, 12.0)).clamp_min(0.0)
    obs_lin = torch.sinh(obs_asinh.float().clamp(-12.0, 12.0)).clamp_min(0.0)
    o_energy2 = (obs_lin * valid).square().sum(dim=-1)
    no_info = o_energy2 <= 1.0e-12
    cos_misfit, rwp_lin, cos_lin = _cosine_and_rwp(pred_lin, obs_lin, valid)
    return cos_misfit, rwp_lin, cos_lin, no_info


_COV_RADII_TABLE: Tensor | None = None


def _covalent_radii_table(device: torch.device) -> Tensor:
    global _COV_RADII_TABLE
    if _COV_RADII_TABLE is None:
        import gemmi
        radii = np.full(120, 1.5, dtype=np.float32)
        for z in range(1, 119):
            try:
                r = float(gemmi.Element(z).covalent_r)
                if math.isfinite(r) and r > 0.1:
                    radii[z] = r
            except Exception:
                pass
        _COV_RADII_TABLE = torch.from_numpy(radii)
    return _COV_RADII_TABLE.to(device=device)


@torch.no_grad()
def compute_abnormal_bond_rate(
    batch: PeriodicBatch, frac: Tensor, lattice: Tensor
) -> Tensor:
    """Fraction of covalent bonds with abnormal lengths matching Exp-3 scoring protocol."""
    bsz, n_max = batch.atom_valid.shape
    device = frac.device
    if batch.edge_src.numel() == 0:
        return torch.zeros(bsz, device=device, dtype=torch.float32)
    eb = batch.edge_batch
    u = batch.edge_src
    v = batch.edge_dst
    sh = batch.edge_shift.float()
    btype = getattr(batch, "edge_bond_type", None)
    if btype is not None and btype.numel() == eb.numel():
        cov_mask = (btype == 1) | (btype == 2) | (btype == 3) | (btype == 7)
        if not bool(cov_mask.any()):
            return torch.zeros(bsz, device=device, dtype=torch.float32)
        eb = eb[cov_mask]
        u = u[cov_mask]
        v = v[cov_mask]
        sh = sh[cov_mask]
    frac_flat = frac.float().reshape(bsz * n_max, 3)
    z_flat = batch.atom_z.long().clamp(0, 119).reshape(bsz * n_max)
    radii_tbl = _covalent_radii_table(device)
    u_flat = eb * n_max + u
    v_flat = eb * n_max + v
    rs = radii_tbl.index_select(0, z_flat.index_select(0, u_flat)) + radii_tbl.index_select(
        0, z_flat.index_select(0, v_flat)
    )
    df = frac_flat.index_select(0, v_flat) + sh - frac_flat.index_select(0, u_flat)
    dist = torch.bmm(df.unsqueeze(1), lattice.float().index_select(0, eb)).squeeze(1).norm(dim=-1)
    abn = ((dist < 0.30) | (dist > torch.maximum(1.65 * rs, rs + 0.80))).float()
    num = torch.zeros(bsz, device=device, dtype=torch.float32).index_add_(0, eb, abn)
    cnt = torch.zeros(bsz, device=device, dtype=torch.float32).index_add_(0, eb, torch.ones_like(abn))
    return num / cnt.clamp_min(1.0)


def _pawley_window_fit(
    comb: Tensor, obs: Tensor, valid: Tensor, *, win_size: int = 32
) -> tuple[Tensor, Tensor, Tensor]:
    """Analytical local-window Pawley / Le Bail intensity projection onto Bragg comb."""
    bsz, n_bins = comb.shape
    n_win = n_bins // win_size
    c_w = (comb * valid).view(bsz, n_win, win_size)
    o_w = (obs * valid).view(bsz, n_win, win_size)
    dot_w = (o_w * c_w).sum(dim=-1, keepdim=True)
    norm2_w = c_w.square().sum(dim=-1, keepdim=True) + 1.0e-4
    amp_w = (dot_w / norm2_w).clamp_min(0.0)
    fitted = (amp_w * c_w).view(bsz, n_bins)
    cos_misfit, rwp_pawley, _ = _cosine_and_rwp(fitted, obs, valid)
    return cos_misfit, rwp_pawley, fitted


def _intramolecular_restraint_loss(
    batch: PeriodicBatch, frac: Tensor, lattice: Tensor
) -> Tensor:
    """Differentiable 1-2 bond, 1-3 VSEPR angle, 6-ring para, and sp2/aromatic planarity restraint."""
    bsz, n_max = batch.atom_valid.shape
    if batch.edge_src.numel() == 0:
        return frac.new_zeros(bsz)
    chem = extract_deterministic_chemistry(batch)
    eb = chem.edge_graph
    u = chem.edge_src
    v = chem.edge_dst
    sh = chem.edge_shift.float()
    frac_flat = frac.reshape(bsz * n_max, 3)
    u_flat = eb * n_max + u
    v_flat = eb * n_max + v
    df = frac_flat.index_select(0, v_flat) + sh - frac_flat.index_select(0, u_flat)
    d_cart = torch.bmm(df.unsqueeze(1), lattice.index_select(0, eb)).squeeze(1).norm(dim=-1)
    d0 = chem.edge_ideal_dist.to(d_cart.dtype).clamp_min(0.8)
    rel_err = (d_cart - d0) / d0
    loss_e = F.huber_loss(rel_err, torch.zeros_like(rel_err), delta=0.04, reduction="none")
    num = frac.new_zeros(bsz).index_add_(0, eb, loss_e)
    cnt = frac.new_zeros(bsz).index_add_(0, eb, torch.ones_like(loss_e)).clamp_min(1.0)
    bond_strain = num / cnt

    if getattr(chem, "ang13_u", None) is not None and chem.ang13_u.numel() > 0:
        ab = chem.ang13_batch
        aa = chem.ang13_a_flat if getattr(chem, "ang13_a_flat", None) is not None else (ab * n_max + chem.ang13_a)
        ac = chem.ang13_c_flat if getattr(chem, "ang13_c_flat", None) is not None else (ab * n_max + chem.ang13_c)
        df_ac = (frac_flat.index_select(0, ac) + chem.ang13_sc.float()) - (frac_flat.index_select(0, aa) + chem.ang13_sa.float())
        d_ac = torch.bmm(df_ac.unsqueeze(1), lattice.index_select(0, ab)).squeeze(1).norm(dim=-1)
        d13_0 = chem.ang13_ideal_dist.to(d_ac.dtype).clamp_min(1.2)
        ang_err = F.huber_loss((d_ac - d13_0) / d13_0, torch.zeros_like(d_ac), delta=0.05, reduction="none")
        a_num = frac.new_zeros(bsz).index_add_(0, ab, ang_err)
        a_cnt = frac.new_zeros(bsz).index_add_(0, ab, torch.ones_like(ang_err)).clamp_min(1.0)
        bond_strain = bond_strain + 0.55 * (a_num / a_cnt)

    if getattr(chem, "ring6_para_batch", None) is not None and chem.ring6_para_batch.numel() > 0 and chem.ring6_para_ideal_dist is not None:
        pb = chem.ring6_para_batch
        pu = pb * n_max + chem.ring6_para_src
        pd = pb * n_max + chem.ring6_para_dst
        df_p = frac_flat.index_select(0, pd) + chem.ring6_para_shift.float() - frac_flat.index_select(0, pu)
        d_p = torch.bmm(df_p.unsqueeze(1), lattice.index_select(0, pb)).squeeze(1).norm(dim=-1)
        dp0 = chem.ring6_para_ideal_dist.to(d_p.dtype).clamp_min(1.8)
        p_err = F.huber_loss((d_p - dp0) / dp0, torch.zeros_like(d_p), delta=0.04, reduction="none")
        p_num = frac.new_zeros(bsz).index_add_(0, pb, p_err)
        p_cnt = frac.new_zeros(bsz).index_add_(0, pb, torch.ones_like(p_err)).clamp_min(1.0)
        bond_strain = bond_strain + 0.35 * (p_num / p_cnt)

    if getattr(chem, "planar_batch", None) is not None and chem.planar_batch.numel() > 0:
        qb = chem.planar_batch
        qu = qb * n_max + chem.planar_u
        qa = qb * n_max + chem.planar_a
        qb_i = qb * n_max + chem.planar_b
        qc = qb * n_max + chem.planar_c
        lat_q = lattice.index_select(0, qb)
        f_qu = frac_flat.index_select(0, qu)
        r1 = torch.bmm((frac_flat.index_select(0, qa) + chem.planar_sa.float() - f_qu).unsqueeze(1), lat_q).squeeze(1)
        r2 = torch.bmm((frac_flat.index_select(0, qb_i) + chem.planar_sb.float() - f_qu).unsqueeze(1), lat_q).squeeze(1)
        r3 = torch.bmm((frac_flat.index_select(0, qc) + chem.planar_sc.float() - f_qu).unsqueeze(1), lat_q).squeeze(1)
        n_vec = torch.cross(r1, r2, dim=-1)
        h_oop = (r3 * n_vec).sum(dim=-1) / (n_vec.norm(dim=-1) + 0.05)
        q_num = frac.new_zeros(bsz).index_add_(0, qb, h_oop.square())
        q_cnt = frac.new_zeros(bsz).index_add_(0, qb, torch.ones_like(h_oop)).clamp_min(1.0)
        bond_strain = bond_strain + 0.40 * (q_num / q_cnt)

    return bond_strain


def refine_lattice_pawley(
    batch: PeriodicBatch,
    lattice0: Tensor,
    observations,
    cfg: PawleyRefineConfig | None = None,
    *,
    pred_volume_A3: float | Tensor | None = None,
) -> dict[str, Tensor]:
    """Stage 1: GPU-batched 3-stage coarse-to-fine analytical-window Pawley lattice refinement."""
    cfg = cfg or PawleyRefineConfig()
    bsz = batch.batch_size
    device = lattice0.device
    grid = GridSpec()
    obs, valid = _extract_obs_and_valid(observations, bsz, device, q_max=cfg.q_max)
    obs_norm = obs / obs.amax(dim=-1, keepdim=True).clamp_min(1.0e-8)

    q_mask = q_active_mask(spacegroup=batch.sg, lattice_template_id=batch.template).float()
    chart, chart_indices = batch_lattice_charts(batch)
    rhomb_indices = batch_rhombohedral_indices(batch)
    initial_q = setting_lattice_to_q(
        lattice0.detach().float(),
        spacegroup=batch.sg,
        lattice_template_id=batch.template,
        chart=chart,
        nonstandard_indices=chart_indices,
    )
    initial_q = torch.nan_to_num(initial_q, nan=0.0, posinf=2.0, neginf=-2.0) * q_mask

    dq_param = torch.zeros_like(initial_q, requires_grad=True)
    q_shift = torch.zeros(bsz, device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam(
        [
            {"params": [dq_param], "lr": cfg.lr_q},
            {"params": [q_shift], "lr": cfg.lr_shift},
        ]
    )

    def decode_lat(dq_val: Tensor) -> Tensor:
        dq_clean = torch.nan_to_num(dq_val, nan=0.0, posinf=cfg.max_q_delta, neginf=-cfg.max_q_delta)
        dq_clamped = dq_clean.clamp(-cfg.max_q_delta, cfg.max_q_delta) * q_mask
        q_cur = torch.nan_to_num(initial_q + dq_clamped, nan=0.0, posinf=2.5, neginf=-2.5)
        return setting_q_to_lattice(
            q_cur,
            spacegroup=batch.sg,
            lattice_template_id=batch.template,
            chart=chart,
            nonstandard_indices=chart_indices,
            rhombohedral_indices=rhomb_indices,
        )

    def eval_fine_objective(lat_t: Tensor, shift_t: Tensor, dq_t: Tensor) -> Tensor:
        comb_f = gpu_differentiable_bragg_comb(batch, lat_t, grid, max_h=6, sigma=cfg.sigma_fine)
        comb_f = _shift_spectrum_1d(comb_f, shift_t, grid)
        cos_m, rwp_f, _ = _pawley_window_fit(comb_f, obs_norm, valid, win_size=cfg.eval_win_size)
        q_reg_f = (dq_t * q_mask).square().sum(dim=-1) / q_mask.sum(dim=-1).clamp_min(1.0)
        obj_f = 0.5 * (cos_m + rwp_f) + cfg.trust_weight * q_reg_f
        if pred_volume_A3 is not None:
            vol_cur = torch.linalg.det(lat_t).abs().clamp_min(1.0)
            v_tgt = torch.as_tensor(pred_volume_A3, device=device, dtype=torch.float32).expand_as(vol_cur).clamp_min(1.0)
            vol_pen = F.huber_loss((vol_cur - v_tgt) / v_tgt, torch.zeros_like(vol_cur), delta=0.06, reduction="none")
            obj_f = obj_f + cfg.vol_prior_weight * vol_pen
        return obj_f

    best_q = initial_q.clone()
    best_shift = torch.zeros(bsz, device=device)
    with torch.no_grad():
        lat_init = decode_lat(dq_param)
        best_loss = eval_fine_objective(lat_init, best_shift, torch.zeros_like(initial_q))
        best_loss = torch.where(torch.isfinite(best_loss), best_loss, torch.full_like(best_loss, float("inf")))

    schedule = [
        (cfg.steps_coarse, cfg.sigma_coarse, 64),
        (cfg.steps_mid, cfg.sigma_mid, 32),
        (cfg.steps_fine, cfg.sigma_fine, 16),
    ]
    with torch.enable_grad():
        for n_steps, sigma, win_sz in schedule:
            if n_steps <= 0:
                continue
            for step_i in range(n_steps):
                opt.zero_grad(set_to_none=True)
                lat = decode_lat(dq_param)
                comb = gpu_differentiable_bragg_comb(batch, lat, grid, max_h=6, sigma=sigma)
                sh_clean = torch.nan_to_num(q_shift, nan=0.0, posinf=cfg.max_q_shift, neginf=-cfg.max_q_shift)
                sh_clamped = sh_clean.clamp(-cfg.max_q_shift, cfg.max_q_shift)
                comb_shifted = _shift_spectrum_1d(comb, sh_clamped, grid)
                cos_misfit, rwp_p, _ = _pawley_window_fit(
                    comb_shifted, obs_norm, valid, win_size=win_sz
                )
                q_reg = (dq_param * q_mask).square().sum(dim=-1) / q_mask.sum(dim=-1).clamp_min(1.0)
                loss_vec = 0.5 * (cos_misfit + rwp_p) + cfg.trust_weight * q_reg
                if pred_volume_A3 is not None:
                    vol_cur = torch.linalg.det(lat).abs().clamp_min(1.0)
                    v_tgt = torch.as_tensor(pred_volume_A3, device=device, dtype=torch.float32).expand_as(vol_cur).clamp_min(1.0)
                    vol_pen = F.huber_loss((vol_cur - v_tgt) / v_tgt, torch.zeros_like(vol_cur), delta=0.06, reduction="none")
                    loss_vec = loss_vec + cfg.vol_prior_weight * vol_pen

                if win_sz <= 32 and (step_i % 2 == 0 or step_i == n_steps - 1):
                    with torch.no_grad():
                        dq_det = torch.nan_to_num(dq_param.detach(), nan=0.0, posinf=cfg.max_q_delta, neginf=-cfg.max_q_delta).clamp(-cfg.max_q_delta, cfg.max_q_delta) * q_mask
                        eval_obj = loss_vec.detach() if (win_sz == 32 and abs(sigma - cfg.sigma_fine) < 1e-4) else eval_fine_objective(lat.detach(), sh_clamped.detach(), dq_det)
                        improved = torch.isfinite(eval_obj) & (eval_obj < best_loss)
                        if bool(improved.any()):
                            best_loss = torch.where(improved, eval_obj, best_loss)
                            cur_q = torch.nan_to_num(initial_q + dq_det, nan=0.0, posinf=2.5, neginf=-2.5)
                            best_q = torch.where(improved[:, None], cur_q, best_q)
                            best_shift = torch.where(improved, sh_clamped.detach(), best_shift)

                loss_finite = torch.where(torch.isfinite(loss_vec), loss_vec, torch.zeros_like(loss_vec))
                loss_finite.sum().backward()
                for _p in (dq_param, q_shift):
                    if _p.grad is not None:
                        _p.grad.nan_to_num_(0.0, 0.0, 0.0)
                opt.step()
                with torch.no_grad():
                    dq_param.nan_to_num_(0.0, 0.0, 0.0)
                    q_shift.nan_to_num_(0.0, 0.0, 0.0)

    with torch.no_grad():
        best_q = torch.nan_to_num(best_q, nan=0.0, posinf=2.5, neginf=-2.5)
        best_shift = torch.nan_to_num(best_shift, nan=0.0, posinf=cfg.max_q_shift, neginf=-cfg.max_q_shift)
        final_lattice = setting_q_to_lattice(
            best_q,
            spacegroup=batch.sg,
            lattice_template_id=batch.template,
            chart=chart,
            nonstandard_indices=chart_indices,
            rhombohedral_indices=rhomb_indices,
        )
        comb_final = gpu_differentiable_bragg_comb(batch, final_lattice, grid, max_h=6, sigma=cfg.sigma_fine)
        comb_final = _shift_spectrum_1d(comb_final, best_shift, grid)
        r_pos, _, _ = _pawley_window_fit(comb_final, obs_norm, valid, win_size=cfg.eval_win_size)
        comb_cov = (comb_final > 0.025).float()
        strong_obs = F.relu(obs_norm - 0.12) * valid
        uncovered_energy = (strong_obs * (1.0 - comb_cov)).sum(dim=-1) / strong_obs.sum(dim=-1).clamp_min(1.0e-6)

    return {
        "q": best_q,
        "lattice": final_lattice,
        "q_shift": best_shift,
        "r_pos": torch.nan_to_num(r_pos, nan=1.0),
        "extinction_violation": torch.nan_to_num(uncovered_energy, nan=0.0),
    }


def refine_full_rietveld(
    batch: PeriodicBatch,
    w0: Tensor,
    lattice0: Tensor,
    observations,
    cfg: RietveldConfig | None = None,
    *,
    init_q_shift: Tensor | float | None = None,
    pred_volume_A3: Tensor | float | None = None,
    obs_profile: dict | None = None,
) -> dict[str, Tensor]:
    """Stage 2: Multi-cycle coarse-to-fine GPU-batched joint Rietveld + full stereochemical projection."""
    cfg = cfg or RietveldConfig()
    bsz = batch.batch_size
    device = lattice0.device
    grid = GridSpec()
    obs, valid = _extract_obs_and_valid(observations, bsz, device, q_max=cfg.q_max)

 # Preserve symmetry-active q_mask_sym for initial_q reconstruction; freeze ONLY dq updates when fixed_lattice=True.
    q_mask_sym = q_active_mask(spacegroup=batch.sg, lattice_template_id=batch.template).float()
    q_mask = torch.zeros_like(q_mask_sym) if cfg.fixed_lattice else q_mask_sym
    fixed_lat_tensor = lattice0.detach().float().clone() if cfg.fixed_lattice else None
    dof_mask = (torch.arange(3, device=device)[None, :] < batch.orbit_dof[:, None]).float()
    chart, chart_indices = batch_lattice_charts(batch)
    rhomb_indices = batch_rhombohedral_indices(batch)

    initial_w = torch.nan_to_num(w0.detach().float().clone(), nan=0.0, posinf=0.0, neginf=0.0) * dof_mask
    initial_q = setting_lattice_to_q(
        lattice0.detach().float(),
        spacegroup=batch.sg,
        lattice_template_id=batch.template,
        chart=chart,
        nonstandard_indices=chart_indices,
    )
    initial_q = torch.nan_to_num(initial_q, nan=0.0, posinf=2.0, neginf=-2.0) * q_mask_sym
    eff_max_h = (
        dynamic_max_h_for_lattice(lattice0, q_max=cfg.q_max, min_h=6, max_h_cap=cfg.max_h_cap)
        if cfg.dynamic_max_h
        else 6
    )
    vol_target_t = (
        torch.as_tensor(pred_volume_A3, device=device, dtype=torch.float32).expand(bsz).clamp_min(10.0)
        if (pred_volume_A3 is not None and float(cfg.vol_prior_weight) > 0.0)
        else None
    )

    vdw_table = _vdw_table().to(device)
    active_all = torch.ones(bsz, device=device, dtype=torch.bool)
    obs_prof = obs_profile
    if cfg.use_multiscale and obs_prof is None:
        raw_ch0 = observations[0, 0, :] if (isinstance(observations, Tensor) and observations.ndim == 3 and observations.shape[1] >= 4) else None
        obs_prof = prepare_obs_profile(obs[0], valid[0], raw_ch0_1d=raw_ch0, grid=grid)
    eff_sigma_q = float(obs_prof["sigma_est"]) if (cfg.use_multiscale and obs_prof is not None) else float(cfg.sigma_q)
    eff_sigma_coarse = max(float(cfg.sigma_q_coarse), eff_sigma_q * 1.35) if cfg.use_multiscale else float(cfg.sigma_q_coarse)
 # Noise/truncation-adaptive coordinate trust radius (prevents overfitting noisy/degraded/COD spectra!)
    eff_max_w_delta = float(cfg.max_coord_delta_A)
    eff_lr_w = float(cfg.lr_w)
    if cfg.use_multiscale and obs_prof is not None:
        q_eff = float(obs_prof.get("q_eff_max", 3.6))
        neg_n = float(obs_prof.get("neg_noise", 0.0))
        bg_r = float(obs_prof.get("bg_ratio", 0.0))
        if cfg.fixed_lattice:
 # Fixed-lattice mode must optimize internal coordinates freely with exact cell locked
            eff_max_w_delta = min(eff_max_w_delta, 0.28)
            eff_lr_w = min(eff_lr_w, 0.010)
        elif obs_prof.get("no_info", False) or q_eff < 2.5 or neg_n >= 0.030 or bg_r >= 0.010 or eff_sigma_q > 0.0085:
 # Real COD (background/texture) & degraded/noisy spectra: pure Stage 4a cell+shift (ZERO coord overfit!)
            eff_max_w_delta = 0.0
            eff_lr_w = 0.0
        else:
 # Clean high-resolution spectra: damped 0.22 A coordinate polish after 16-step Stage 4a cell+shift!
            eff_max_w_delta = min(eff_max_w_delta, 0.22)
            eff_lr_w = min(eff_lr_w, 0.011)
    mult = batch.orbit_mult.float()
    w_reg_den = torch.zeros(bsz, device=device).index_add_(
        0, batch.orbit_batch, dof_mask.sum(-1) * mult
    ).clamp_min(1.0)
    q_reg_den = q_mask.sum(-1).clamp_min(1.0)

    def evaluate_state_obj(w_eval: Tensor, q_eval: Tensor, sh_eval: Tensor, sigma_eval: float) -> tuple[Tensor, Tensor, Tensor]:
        if fixed_lat_tensor is not None:
            lat_eval = fixed_lat_tensor
        else:
            lat_eval = setting_q_to_lattice(
                q_eval,
                spacegroup=batch.sg,
                lattice_template_id=batch.template,
                chart=chart,
                nonstandard_indices=chart_indices,
                rhombohedral_indices=rhomb_indices,
            )
        geo_eval = OrbitGeometry(batch, lat_eval)
        frac_eval, _ = geo_eval.expand(w_eval)
        pred_spec = gpu_fast_structure_factor_pattern(
            batch, lat_eval, frac_eval, grid, max_h=eff_max_h, sigma=sigma_eval, q_cutoff=cfg.q_max
        )
        pred_shifted = _shift_spectrum_1d(pred_spec, sh_eval, grid)
        if cfg.use_multiscale and obs_prof is not None:
            ms = multiscale_diffraction_metrics(pred_shifted, obs_prof, grid=grid, allow_shift_search=False)
            if eff_max_w_delta <= 1.0e-6:
                pat_loss = (
                    0.48 * ms["rwp_broad_sqrt"]
                    + 0.24 * ms["rwp_broad_lin"]
                    + 0.18 * ms["rwp_lin_bg"]
                    + 0.10 * (1.0 - ms["cos_broad_sqrt"])
                )
            else:
                pat_loss = (
                    0.35 * ms["rwp_asinh_bg"]
                    + 0.30 * ms["rwp_lin_bg"]
                    + 0.25 * ms["rwp_broad_sqrt"]
                    + 0.10 * (1.0 - ms["cos_broad_sqrt"])
                )
            cov_loss = _intramolecular_restraint_loss(batch, frac_eval, lat_eval) if cfg.is_molecular_0d else frac_eval.new_zeros(bsz)
            clash_loss = blind_severe_clash_loss(batch, frac_eval, lat_eval, vdw_table=vdw_table)
        elif cfg.use_linear_intensity:
            cos_misfit, rwp, _, _ = linear_diffraction_metrics(pred_shifted, obs, valid)
            pat_loss = 0.70 * rwp + 0.30 * cos_misfit
            cov_loss = _intramolecular_restraint_loss(batch, frac_eval, lat_eval)
            clash_loss = direct_nonbonded_clash_loss(
                batch, frac_eval, lat_eval, lat_eval.detach(), active_graphs=active_all, vdw_table=vdw_table
            )
        else:
            cos_misfit, rwp, _ = _cosine_and_rwp(pred_shifted, obs, valid)
            pat_loss = 0.5 * rwp + 0.5 * cos_misfit
            cov_loss = _intramolecular_restraint_loss(batch, frac_eval, lat_eval)
            clash_loss = direct_nonbonded_clash_loss(
                batch, frac_eval, lat_eval, lat_eval.detach(), active_graphs=active_all, vdw_table=vdw_table
            )
        w_reg_num = torch.zeros(bsz, device=device).index_add_(
            0, batch.orbit_batch, ((w_eval - initial_w).square() * dof_mask).sum(-1) * mult
        )
        q_reg = ((q_eval - initial_q).square() * q_mask).sum(-1) / q_reg_den
        trust_loss = (w_reg_num / w_reg_den) + q_reg
        vol_loss = torch.zeros(bsz, device=device, dtype=torch.float32)
        if vol_target_t is not None and not cfg.fixed_lattice:
            cur_vol = torch.linalg.det(lat_eval.float()).abs().clamp_min(1.0)
            vol_loss = torch.log(cur_vol / vol_target_t).square()
        obj = (
            pat_loss
            + cfg.covalent_weight * cov_loss
            + cfg.clash_weight * clash_loss
            + cfg.trust_weight * trust_loss
            + float(cfg.vol_prior_weight) * vol_loss
        )
        return obj, lat_eval, frac_eval

    best_w = initial_w.clone()
    best_q = initial_q.clone()
    if init_q_shift is not None:
        best_shift = (
            torch.as_tensor(init_q_shift, device=device, dtype=torch.float32)
            .expand(bsz)
            .clone()
            .clamp(-cfg.max_q_shift, cfg.max_q_shift)
        )
    else:
        best_shift = torch.zeros(bsz, device=device)
    with torch.no_grad():
        best_obj, _, _ = evaluate_state_obj(best_w, best_q, best_shift, eff_sigma_q)
        best_obj = torch.where(torch.isfinite(best_obj), best_obj, torch.full_like(best_obj, float("inf")))

    n_cycles = max(1, int(cfg.n_cycles))
    steps_per_cycle = max(4, int(cfg.steps) // n_cycles)

 # Stage 4a: Decoupled cell + zero-point shift optimization (16 steps, coords frozen!)
    s4a_steps = 16 if (cfg.use_multiscale and not cfg.fixed_lattice and steps_per_cycle >= 16) else 8
    if cfg.use_multiscale and not cfg.fixed_lattice and steps_per_cycle >= 8:
        dq_a = torch.zeros_like(best_q, requires_grad=True)
        sh_a = best_shift.detach().clone().requires_grad_(True)
        opt_a = torch.optim.Adam([
            {"params": [dq_a], "lr": max(cfg.lr_q, 0.0032)},
            {"params": [sh_a], "lr": max(cfg.lr_shift, 0.0007)},
        ])
        with torch.enable_grad():
            for _ in range(s4a_steps):
                opt_a.zero_grad(set_to_none=True)
                dq_cl = torch.nan_to_num(dq_a, 0.0, 0.0, 0.0).clamp(-cfg.max_q_delta, cfg.max_q_delta) * q_mask
                q_cur_a = torch.nan_to_num(initial_q + dq_cl, 0.0, 2.5, -2.5)
                sh_cur_a = torch.nan_to_num(sh_a, 0.0, 0.0, 0.0).clamp(-cfg.max_q_shift, cfg.max_q_shift)
                obj_a, _, _ = evaluate_state_obj(best_w, q_cur_a, sh_cur_a, eff_sigma_q)
                with torch.no_grad():
                    imp_a = torch.isfinite(obj_a) & (obj_a < best_obj)
                    if bool(imp_a.any()):
                        best_obj = torch.where(imp_a, obj_a.detach(), best_obj)
                        best_q = torch.where(imp_a[:, None], q_cur_a.detach(), best_q)
                        best_shift = torch.where(imp_a, sh_cur_a.detach(), best_shift)
                torch.where(torch.isfinite(obj_a), obj_a, torch.zeros_like(obj_a)).sum().backward()
                for _p in (dq_a, sh_a):
                    if _p.grad is not None:
                        _p.grad.nan_to_num_(0.0, 0.0, 0.0)
                opt_a.step()

    steps_joint = max(0, steps_per_cycle - s4a_steps) if (cfg.use_multiscale and not cfg.fixed_lattice and steps_per_cycle >= 8) else steps_per_cycle
    if cfg.use_multiscale and eff_max_w_delta <= 1.0e-6:
        steps_joint = 0

    for cyc in range(n_cycles):
        if steps_joint <= 0:
            break
        anchor_w_cyc = best_w.detach().clone()
        anchor_q_cyc = best_q.detach().clone()
        dw_param = torch.zeros_like(anchor_w_cyc, requires_grad=True)
        dq_param = torch.zeros_like(anchor_q_cyc, requires_grad=True)
        q_shift = best_shift.detach().clone().requires_grad_(True)
        lr_scale = 0.72 ** cyc
        opt = torch.optim.Adam(
            [
                {"params": [dw_param], "lr": eff_lr_w * lr_scale},
                {"params": [dq_param], "lr": cfg.lr_q * lr_scale},
                {"params": [q_shift], "lr": cfg.lr_shift * lr_scale},
            ]
        )

        with torch.enable_grad():
            for stp in range(steps_joint):
                opt.zero_grad(set_to_none=True)
                prog = (cyc * steps_joint + stp) / max(1, n_cycles * steps_joint - 1)
                sigma_cur = eff_sigma_coarse * (1.0 - prog) + eff_sigma_q * prog if (not cfg.use_multiscale and (n_cycles > 1 or steps_joint >= 12)) else eff_sigma_q

                dw_clean = torch.nan_to_num(dw_param, 0.0, 0.0, 0.0).clamp(-eff_max_w_delta, eff_max_w_delta) * dof_mask
                dq_clean = torch.nan_to_num(dq_param, 0.0, 0.0, 0.0).clamp(-cfg.max_q_delta, cfg.max_q_delta) * q_mask
                w_cur = torch.nan_to_num(anchor_w_cyc + dw_clean, 0.0, 0.0, 0.0)
                q_cur = torch.nan_to_num(anchor_q_cyc + dq_clean, 0.0, 2.5, -2.5)
                sh_clamped = torch.nan_to_num(q_shift, 0.0, 0.0, 0.0).clamp(-cfg.max_q_shift, cfg.max_q_shift)

                obj, _, _ = evaluate_state_obj(w_cur, q_cur, sh_clamped, sigma_cur)
                with torch.no_grad():
                    eval_fine = obj.detach() if abs(sigma_cur - eff_sigma_q) < 1e-4 else evaluate_state_obj(w_cur.detach(), q_cur.detach(), sh_clamped.detach(), eff_sigma_q)[0]
                    improved = torch.isfinite(eval_fine) & (eval_fine < best_obj)
                    if bool(improved.any()):
                        best_obj = torch.where(improved, eval_fine, best_obj)
                        best_q = torch.where(improved[:, None], q_cur.detach(), best_q)
                        best_shift = torch.where(improved, sh_clamped.detach(), best_shift)
                        best_w = torch.where(improved[batch.orbit_batch, None], w_cur.detach(), best_w)

                torch.where(torch.isfinite(obj), obj, torch.zeros_like(obj)).sum().backward()
                for _p in (dw_param, dq_param, q_shift):
                    if _p.grad is not None:
                        _p.grad.nan_to_num_(0.0, 0.0, 0.0)
                opt.step()
                with torch.no_grad():
                    dw_param.nan_to_num_(0.0, 0.0, 0.0)
                    dq_param.nan_to_num_(0.0, 0.0, 0.0)
                    q_shift.nan_to_num_(0.0, 0.0, 0.0)

        if cfg.project_after and batch.edge_src.numel() > 0 and cyc < n_cycles - 1:
            with torch.no_grad():
                lat_mid = (
                    fixed_lat_tensor
                    if fixed_lat_tensor is not None
                    else setting_q_to_lattice(
                        best_q,
                        spacegroup=batch.sg,
                        lattice_template_id=batch.template,
                        chart=chart,
                        nonstandard_indices=chart_indices,
                        rhombohedral_indices=rhomb_indices,
                    )
                )
            w_proj_mid = project_covalent_geometry(
                batch,
                best_w,
                lat_mid,
                steps_a=max(16, cfg.proj_steps_a // 2),
                steps_harm=max(8, cfg.proj_steps_harm // 2),
                steps_b=max(12, cfg.proj_steps_b // 2),
            )
            with torch.no_grad():
                w_proj_mid = canonicalize_asu_orbits(batch, w_proj_mid, lat_mid)
                obj_mid, _, _ = evaluate_state_obj(w_proj_mid, best_q, best_shift, eff_sigma_q)
 # Guard: accept projection per-graph ONLY if it does not destroy diffraction/objective
 # (prevents organic VSEPR projection from tearing apart inorganic/MOF coordination nets!)
                accept_mid = torch.isfinite(obj_mid) & (obj_mid <= best_obj + 0.02)
                if bool(accept_mid.any()):
                    best_w = torch.where(accept_mid[batch.orbit_batch, None], w_proj_mid.detach(), best_w)
                    best_obj = torch.where(accept_mid, obj_mid, best_obj)

    with torch.no_grad():
        best_q = torch.nan_to_num(best_q, nan=0.0, posinf=2.5, neginf=-2.5)
        best_w = torch.nan_to_num(best_w, nan=0.0, posinf=0.0, neginf=0.0)
        best_shift = torch.nan_to_num(best_shift, nan=0.0, posinf=cfg.max_q_shift, neginf=-cfg.max_q_shift)
        final_lattice = (
            fixed_lat_tensor
            if fixed_lat_tensor is not None
            else setting_q_to_lattice(
                best_q,
                spacegroup=batch.sg,
                lattice_template_id=batch.template,
                chart=chart,
                nonstandard_indices=chart_indices,
                rhombohedral_indices=rhomb_indices,
            )
        )
        final_w = canonicalize_asu_orbits(batch, best_w, final_lattice)
        if cfg.project_after and batch.edge_src.numel() > 0:
            w_proj_fin = project_covalent_geometry(
                batch,
                final_w,
                final_lattice,
                steps_a=cfg.proj_steps_a,
                steps_harm=cfg.proj_steps_harm,
                steps_b=cfg.proj_steps_b,
            )
            w_proj_fin = canonicalize_asu_orbits(batch, w_proj_fin, final_lattice)
            obj_pre, _, _ = evaluate_state_obj(final_w, best_q, best_shift, eff_sigma_q)
            obj_post, _, _ = evaluate_state_obj(w_proj_fin, best_q, best_shift, eff_sigma_q)
            accept_fin = torch.isfinite(obj_post) & (obj_post <= obj_pre + 0.02)
            if bool(accept_fin.any()):
                final_w = torch.where(accept_fin[batch.orbit_batch, None], w_proj_fin, final_w)
        geo = OrbitGeometry(batch, final_lattice)
        final_frac, final_cart = geo.expand(final_w)
        frac_cell, cart_cell, _ = canonicalize_full_cell_components(batch, final_frac, final_lattice)

        pred_final = gpu_fast_structure_factor_pattern(
            batch, final_lattice, final_frac, grid, max_h=eff_max_h, sigma=eff_sigma_q, q_cutoff=cfg.q_max
        )
        pred_final = _shift_spectrum_1d(pred_final, best_shift, grid)
        cos_misfit, rwp, cos_sim = _cosine_and_rwp(pred_final, obs, valid)
        _, rwp_lin, cos_lin, _ = linear_diffraction_metrics(pred_final, obs, valid)
        cov_strain = _intramolecular_restraint_loss(batch, final_frac, final_lattice)
        abn_bond = compute_abnormal_bond_rate(batch, final_frac, final_lattice)
        clash_score = (
            blind_severe_clash_loss(batch, final_frac, final_lattice, vdw_table=vdw_table)
            if cfg.use_multiscale
            else direct_nonbonded_clash_loss(
                batch, final_frac, final_lattice, final_lattice, active_graphs=active_all, vdw_table=vdw_table
            )
        )
 # RMS Cartesian displacement from initial state & volume drift (for Occam anti-overfit gate)
        geo_init = OrbitGeometry(batch, lattice0.detach().float())
        _, cart_init = geo_init.expand(initial_w)
        diff_c = (final_cart.float() - cart_init.float()).square().sum(dim=-1) * batch.atom_valid.float()
        rms_disp_A = torch.sqrt(diff_c.sum(dim=-1) / batch.atom_valid.float().sum(dim=-1).clamp_min(1.0))
        v_init = torch.linalg.det(lattice0.detach().float()).abs().clamp_min(1.0)
        v_fin = torch.linalg.det(final_lattice.float()).abs().clamp_min(1.0)
        vol_drift = torch.log(v_fin / v_init).abs()
        ms_metrics = (
            multiscale_diffraction_metrics(pred_final, obs_prof, grid=grid, allow_shift_search=False)
            if (cfg.use_multiscale and obs_prof is not None)
            else None
        )
        comb_final = gpu_differentiable_bragg_comb(
            batch, final_lattice, grid, max_h=eff_max_h, sigma=eff_sigma_q, q_cutoff=cfg.q_max
        )
        comb_final = _shift_spectrum_1d(comb_final, best_shift, grid)
        obs_norm = obs / obs.amax(dim=-1, keepdim=True).clamp_min(1.0e-8)
        r_pos, _, _ = _pawley_window_fit(comb_final, obs_norm, valid, win_size=32)

    out_dict = {
        "w": final_w,
        "q": best_q,
        "lattice": final_lattice,
        "q_shift": best_shift,
        "frac": final_frac,
        "cart": final_cart,
        "frac_cell": frac_cell,
        "cart_cell": cart_cell,
        "rwp": torch.nan_to_num(rwp, nan=1.0),
        "cosine_q36": torch.nan_to_num(cos_sim, nan=0.0),
        "rwp_linear": torch.nan_to_num(rwp_lin, nan=1.0),
        "cosine_linear": torch.nan_to_num(cos_lin, nan=0.0),
        "r_pos": torch.nan_to_num(r_pos, nan=1.0),
        "bond_strain": torch.nan_to_num(cov_strain, nan=0.0),
        "abn_bond_rate": torch.nan_to_num(abn_bond, nan=0.0),
        "clash_score": torch.nan_to_num(clash_score, nan=0.0),
        "rms_coord_delta_A": torch.nan_to_num(rms_disp_A, nan=0.0),
        "vol_drift": torch.nan_to_num(vol_drift, nan=0.0),
    }
    if ms_metrics is not None:
        out_dict["rwp_broad_sqrt"] = torch.nan_to_num(ms_metrics["rwp_broad_sqrt"], nan=1.0)
        out_dict["rwp_broad_lin"] = torch.nan_to_num(ms_metrics["rwp_broad_lin"], nan=1.0)
        out_dict["rwp_lin_bg"] = torch.nan_to_num(ms_metrics["rwp_lin_bg"], nan=1.0)
        out_dict["rwp_asinh_bg"] = torch.nan_to_num(ms_metrics["rwp_asinh_bg"], nan=1.0)
    return out_dict


def _get_cached_asu_torsion_topology(batch: PeriodicBatch) -> dict:
    """Extract and cache static ASU rotatable-bond subtrees & orbit mappings for `batch`."""
    cache = getattr(batch, "cache", None)
    cache_key = ("asu_torsion_topology", int(batch.batch_size), int(batch.atom_valid.shape[1]))
    if isinstance(cache, dict) and cache_key in cache:
        return cache[cache_key]

    bsz, _ = batch.atom_valid.shape
    chem = extract_deterministic_chemistry(batch)
    eb_np = chem.edge_graph.cpu().numpy()
    eu_np = chem.edge_src.cpu().numpy()
    ev_np = chem.edge_dst.cpu().numpy()
    esh_np = chem.edge_shift.cpu().numpy()
    et_np = chem.edge_type.cpu().numpy()
    eres_np = chem.edge_resonance_type.cpu().numpy()
    ering_np = chem.edge_ring_flags.cpu().numpy()
    aop_np = batch.atom_op.cpu().numpy()
    ao_np = batch.atom_orbit.cpu().numpy()
    acomp_np = batch.atom_component.cpu().numpy()
    valid_np = batch.atom_valid.cpu().numpy()
    dof_np = batch.orbit_dof.cpu().numpy()

    per_graph: list[dict] = []
    for b in range(bsz):
        n_b = int(valid_np[b].sum())
        if n_b <= 2:
            per_graph.append({"n_b": n_b, "rot_subtrees": [], "asu_dof3": [], "asu_orbit_pairs": []})
            continue
        adj: dict[int, list[int]] = {i: [] for i in range(n_b) if aop_np[b, i] == 0}
        raw_rot_edges: list[tuple[int, int]] = []
        deg_full = np.zeros(n_b, dtype=np.int64)
        for e_i in range(len(eb_np)):
            if int(eb_np[e_i]) != b:
                continue
            u_i, v_i = int(eu_np[e_i]), int(ev_np[e_i])
            if u_i < n_b and v_i < n_b:
                deg_full[u_i] += 1
            if (
                u_i < n_b
                and v_i < n_b
                and aop_np[b, u_i] == 0
                and aop_np[b, v_i] == 0
                and not np.any(esh_np[e_i] != 0)
            ):
                adj.setdefault(u_i, []).append(v_i)
                if u_i < v_i:
                    in_ring = bool(ering_np[e_i].sum() > 0.5)
                    is_single = int(et_np[e_i]) == 0 and int(eres_np[e_i]) == 0
                    if (not in_ring) and is_single:
                        raw_rot_edges.append((u_i, v_i))

        rot_edges = [
            (u_i, v_i)
            for (u_i, v_i) in raw_rot_edges
            if deg_full[u_i] >= 2 and deg_full[v_i] >= 2
        ]

        rot_subtrees: list[tuple[int, int, list[int], list[int]]] = []
        for u_r, v_r in rot_edges:
            visited = {v_r}
            queue = [v_r]
            while queue:
                curr = queue.pop(0)
                for nb in adj.get(curr, ()):
                    if (curr == v_r and nb == u_r) or (curr == u_r and nb == v_r):
                        continue
                    if nb not in visited:
                        visited.add(nb)
                        queue.append(nb)
            if u_r in visited:
                continue
            comp_atoms = [a for a in adj if acomp_np[b, a] == acomp_np[b, u_r]]
            u_piv, v_piv = u_r, v_r
            if len(visited) > len(comp_atoms) // 2:
                other = [a for a in comp_atoms if a not in visited]
                if other:
                    visited = set(other)
                    u_piv, v_piv = v_r, u_r
            sub_atoms = sorted(visited)
            if sub_atoms and all(int(dof_np[int(ao_np[b, a])]) >= 3 for a in sub_atoms):
                rot_subtrees.append((u_piv, v_piv, sub_atoms, comp_atoms))

        asu_dof3 = [i for i in range(n_b) if aop_np[b, i] == 0 and int(dof_np[int(ao_np[b, i])]) == 3]
        asu_orbit_pairs = [(i, int(ao_np[b, i])) for i in asu_dof3]
        per_graph.append(
            {
                "n_b": n_b,
                "rot_subtrees": rot_subtrees,
                "asu_dof3": asu_dof3,
                "asu_orbit_pairs": asu_orbit_pairs,
            }
        )

    topo_info = {"per_graph": per_graph}
    if isinstance(cache, dict):
        cache[cache_key] = topo_info
    return topo_info


@torch.no_grad()
def torsional_basin_hop_w(
    batch: PeriodicBatch,
    w0: Tensor,
    lattice: Tensor,
    *,
    seed: int = 0,
    step_scale: float = 1.0,
    project: bool = True,
) -> Tensor:
    """Wyckoff-subspace conformational torsional & rigid-fragment orientation basin-hopping operator."""
    bsz, n_max = batch.atom_valid.shape
    device = w0.device
    geo = OrbitGeometry(batch, lattice.float())
    dof_mask = geo.dof_mask
    w_base = torch.nan_to_num(w0.detach().float().clone(), 0.0, 0.0, 0.0) * dof_mask
    if bsz == 0 or n_max <= 2:
        return w_base

    _, cart_full = geo.expand(w_base)
    topo_info = _get_cached_asu_torsion_topology(batch)
    per_graph = topo_info["per_graph"]

    cart_t = cart_full.detach().to(dtype=torch.float64).clone()
    angles_deg = (120.0, -120.0, 180.0, 65.0, -65.0, 95.0, -95.0, 145.0)

    for b in range(bsz):
        g_info = per_graph[b]
        if g_info["n_b"] <= 2:
            continue
        rot_subtrees = g_info["rot_subtrees"]
        did_torsion = False
        if rot_subtrees:
            n_hops = 2 if (len(rot_subtrees) >= 3 and (b + seed) % 2 == 1) else 1
            for h_idx in range(n_hops):
                u_r, v_r, sub_atoms, comp_atoms = rot_subtrees[(b * 3 + seed + h_idx * 2) % len(rot_subtrees)]
                axis = cart_t[b, v_r] - cart_t[b, u_r]
                norm_ax = float(torch.linalg.norm(axis).item())
                if norm_ax < 1.0e-4:
                    continue
                axis = axis / norm_ax
                phi = math.radians(angles_deg[(b + seed + h_idx * 3) % len(angles_deg)] * float(step_scale))
                c_p, s_p = math.cos(phi), math.sin(phi)
                ux, uy, uz = float(axis[0].item()), float(axis[1].item()), float(axis[2].item())
                K_mat = torch.tensor(
                    [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]],
                    device=device,
                    dtype=torch.float64,
                )
                R_rot = torch.eye(3, device=device, dtype=torch.float64) + s_p * K_mat + (1.0 - c_p) * (K_mat @ K_mat)
                com_before = cart_t[b, comp_atoms].mean(dim=0).clone()
                pivot = cart_t[b, u_r].clone()
                rel = cart_t[b, sub_atoms] - pivot.unsqueeze(0)
                cart_t[b, sub_atoms] = (rel @ R_rot.T) + pivot.unsqueeze(0)
                com_after = cart_t[b, comp_atoms].mean(dim=0)
                cart_t[b, comp_atoms] = cart_t[b, comp_atoms] + (com_before - com_after).unsqueeze(0)
                did_torsion = True

        if (not did_torsion) or ((b + seed) % 3 == 0):
            asu_atoms = g_info["asu_dof3"]
            if len(asu_atoms) >= 3:
                com = cart_t[b, asu_atoms].mean(dim=0)
                ang_rb = math.radians((12.0 if not did_torsion else 6.0) * float(step_scale) * (1.0 if (b % 2 == 0) else -1.0))
                ax_idx = (b + seed) % 3
                ax_vec = [0.0, 0.0, 0.0]
                ax_vec[ax_idx] = 1.0
                ux, uy, uz = ax_vec
                K_rb = torch.tensor(
                    [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]],
                    device=device,
                    dtype=torch.float64,
                )
                R_rb = torch.eye(3, device=device, dtype=torch.float64) + math.sin(ang_rb) * K_rb + (1.0 - math.cos(ang_rb)) * (K_rb @ K_rb)
                trans_hop = torch.tensor(
                    [0.12 if (b % 2 == 0) else -0.12, -0.08, 0.09],
                    device=device,
                    dtype=torch.float64,
                ) * float(step_scale)
                cart_t[b, asu_atoms] = ((cart_t[b, asu_atoms] - com.unsqueeze(0)) @ R_rb.T) + com.unsqueeze(0) + trans_hop.unsqueeze(0)

    inv_lat = torch.linalg.inv(lattice.detach().to(dtype=torch.float64))
    frac_updated = torch.bmm(cart_t, inv_lat).to(dtype=torch.float32)
    rep_t = geo.rep_frac(w_base).detach().float().clone()
    for b in range(bsz):
        pairs = per_graph[b]["asu_orbit_pairs"]
        if pairs:
            atom_idxs = [p[0] for p in pairs]
            orb_idxs = [p[1] for p in pairs]
            rep_t[orb_idxs] = frac_updated[b, atom_idxs]

    w_hop = (geo.w_from_rep(rep_t) * dof_mask).to(w0.dtype)
    if project and batch.edge_src.numel() > 0:
        w_hop = project_covalent_geometry(
            batch, w_hop, lattice, steps_a=12, steps_harm=0, steps_b=8
        )
        w_hop = canonicalize_asu_orbits(batch, w_hop, lattice)
    return w_hop


_SUPERCELL_SHIFTS_27 = np.asarray(
    [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=np.float64,
)
_VDW_RADIUS_MAP = {
    1: 1.20, 3: 1.82, 5: 1.80, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    11: 2.27, 12: 1.73, 13: 1.84, 14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75,
    19: 2.75, 20: 2.31, 26: 2.00, 29: 1.40, 30: 1.39, 35: 1.85, 53: 1.98,
}
_FP_QUANTILES_32 = np.linspace(0.02, 0.98, 32)
_FP_RATIO_QUANTILES_3 = np.asarray([0.15, 0.50, 0.85], dtype=np.float64)


def compute_structure_packing_fingerprint(
    frac: np.ndarray,
    lattice: np.ndarray,
    atom_z: np.ndarray,
    *,
    max_sample_atoms: int = 160,
) -> tuple[np.ndarray, float]:
    """Compute 36-dim intensive 3x3x3 supercell packing fingerprint & vdW contact quality.

 Strictly invariant to:
 - arbitrary 3D translation (via exact pairwise fractional difference before rounding),
 - arbitrary rigid 3D rotation/reflection O(3),
 - atom permutation,
 - unit-cell setting / subgroup / supercell Z-multiples (uses intensive per-atom
 3x3x3 Euclidean shell distances in [2.35, 8.50] A, vdW ratios, and (V/N)^(1/3)).
 """
    n_total = len(atom_z)
    if n_total == 0:
        return np.zeros(36, dtype=np.float64), 0.5
    f_all = np.asarray(frac[:n_total], dtype=np.float64)
    l_mat = np.asarray(lattice, dtype=np.float64)
    z_all = np.asarray(atom_z[:n_total], dtype=np.int64)
    r_vdw_all = np.asarray([_VDW_RADIUS_MAP.get(int(z), 1.85) for z in z_all], dtype=np.float64)

 # Deterministic strided subsampling only for very large cells (>160 atoms) to keep O(N^2) < 2ms
    if n_total > max_sample_atoms:
        order_z = np.argsort(z_all, kind="mergesort")
        pick_idx = order_z[np.linspace(0, n_total - 1, max_sample_atoms, dtype=np.int64)]
        f_src = f_all[pick_idx]
        r_src = r_vdw_all[pick_idx]
    else:
        pick_idx = np.arange(n_total, dtype=np.int64)
        f_src = f_all
        r_src = r_vdw_all

    m_src = len(f_src)
 # Pairwise fractional offset reduced to [-0.5, 0.5]^3, then expanded over 27 lattice shifts
    df0 = f_src[:, None, :] - f_all[None, :, :]
    df0 = df0 - np.round(df0)  # [M, N, 3] — exact translation cancellation
    cart0 = df0 @ l_mat  # [M, N, 3]
    shift_cart = _SUPERCELL_SHIFTS_27 @ l_mat  # [27, 3]
    d_27 = np.linalg.norm(cart0[:, :, None, :] + shift_cart[None, None, :, :], axis=-1)  # [M, N, 27]

 # Mask only the exact zero-shift self image (shift index 13 == [0, 0, 0])
    d_27[np.arange(m_src), pick_idx, 13] = 1.0e6

 # Mask intramolecular covalent bonds (< 2.35 A) to isolate intermolecular/non-bonded packing
    d_pack = np.where(d_27 < 2.35, 1.0e6, d_27)
    d_flat = d_pack.reshape(m_src, -1)  # [M, 27*N]
    min_flat_idx = np.argmin(d_flat, axis=-1)
    min_d_per_atom = d_flat[np.arange(m_src), min_flat_idx]
    partner_j = min_flat_idx // 27
    ideal_vdw = r_src + r_vdw_all[partner_j]
    ratio = np.where(min_d_per_atom < 50.0, min_d_per_atom / np.maximum(ideal_vdw, 2.0), 1.10)

    clash_pen = np.maximum(0.0, 0.90 - ratio) * 4.0
    void_pen = np.maximum(0.0, ratio - 1.28) * 1.2
    vdw_score = float(np.exp(-np.mean(clash_pen ** 2 + void_pen ** 2)))

    valid_d = d_pack[d_pack < 8.50]
    if len(valid_d) >= 8:
        q_d = np.quantile(valid_d, _FP_QUANTILES_32)
    else:
        fallback_d = np.sort(d_27.reshape(-1))[:32]
        if len(fallback_d) < 32:
            fallback_d = np.pad(fallback_d, (0, 32 - len(fallback_d)), constant_values=5.0)
        q_d = np.clip(fallback_d, 0.0, 12.0)

    q_ratio = np.quantile(ratio, _FP_RATIO_QUANTILES_3) * 3.0
    vpa_cbrt = float((abs(np.linalg.det(l_mat)) / float(max(1, n_total))) ** (1.0 / 3.0))

    fp = np.zeros(36, dtype=np.float64)
    fp[:32] = q_d
    fp[32:35] = q_ratio
    fp[35] = vpa_cbrt
    return fp, vdw_score


def compute_cross_hypothesis_consensus(
    structures: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    rwp_pool: np.ndarray | list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cross-hypothesis 36-dim KDE structural basin consensus & vdW scores across heterogeneous candidates.

 `structures`: list of `(frac_i, lattice_i, atom_z_i)` tuples (may have different SG, Z, or N_atoms).
 """
    k_cnt = len(structures)
    if k_cnt == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    fingerprints = np.zeros((k_cnt, 36), dtype=np.float64)
    vdw_scores = np.zeros(k_cnt, dtype=np.float64)
    for k, (f_k, l_k, z_k) in enumerate(structures):
        fingerprints[k], vdw_scores[k] = compute_structure_packing_fingerprint(f_k, l_k, z_k)

    if k_cnt == 1:
        return np.zeros(1, dtype=np.float64), vdw_scores

    diff_fp = fingerprints[:, None, :] - fingerprints[None, :, :]
    dist_fp = np.sqrt(np.mean(diff_fp ** 2, axis=-1))
    off_diag_mask = ~np.eye(k_cnt, dtype=bool)
    off_diag_dists = dist_fp[off_diag_mask]
    med_dist = float(np.median(off_diag_dists)) if len(off_diag_dists) > 0 else 0.30
    sigma_fp = float(np.clip(med_dist * 0.75, 0.20, 0.50))
    sim_mat = np.exp(-0.5 * (dist_fp / sigma_fp) ** 2)
    np.fill_diagonal(sim_mat, 0.0)

    if rwp_pool is not None and len(rwp_pool) == k_cnt:
        rwp_arr = np.asarray(rwp_pool, dtype=np.float64)
        finite_rwp = np.where(np.isfinite(rwp_arr), rwp_arr, 2.0)
        rwp_min = float(np.min(finite_rwp))
        w_qual = np.exp(-3.5 * np.maximum(0.0, finite_rwp - rwp_min))
    else:
        w_qual = np.ones(k_cnt, dtype=np.float64)

    peer_w_sum = np.maximum(np.sum(w_qual) - w_qual, 1.0e-6)
    sample_factor = float(k_cnt - 1) / float(k_cnt + 1)
    consensus = ((sim_mat @ w_qual) / peer_w_sum) * sample_factor
    consensus = np.clip(consensus, 0.0, 1.0)
    return consensus, vdw_scores


def compute_pool_structural_consensus(
    frac_pool: np.ndarray,
    lat_pool: np.ndarray,
    atom_z: np.ndarray,
    rwp_pool: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute translation-, rotation-, permutation-, and supercell-invariant structural consensus & vdW score."""
    k_cnt = len(frac_pool)
    n = len(atom_z)
    if k_cnt == 0 or n == 0:
        return np.zeros(k_cnt, dtype=np.float64), np.zeros(k_cnt, dtype=np.float64)
    z_arr = np.asarray(atom_z, dtype=np.int64)
    structures = [(frac_pool[k, :n], lat_pool[k], z_arr) for k in range(k_cnt)]
    return compute_cross_hypothesis_consensus(structures, rwp_pool=rwp_pool)
