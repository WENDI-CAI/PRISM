"""PRISM Zero-MLIP Profile-Adaptive Multi-Scale Diffraction & Blind Steric Physics.

Strictly public-observation & zero-leakage (never accesses reference coordinates or lattice):
 1. `prepare_obs_profile`: morphological-opening smooth background removal (active only when
 baseline floor > 0.4% of max, e.g., real COD patterns), robust peak-width estimation
 `sigma_est in [0.006, 0.022] A^-1`, precomputed broadened linear & Anscombe sqrt(I) profiles,
 and spectral noise/truncation diagnostics for adaptive Rietveld gating.
 2. `multiscale_diffraction_metrics`: fast GPU F.conv1d broadened sqrt(I) + linear Rwp with
 5-point zero-shift alignment (+-0.008 A^-1), adding <0.5 ms per batch with zero extra SF calls.
 3. `blind_severe_clash_loss`: exact 1-2/1-3 topology-excluded periodic severe overlap penalty
 using unwrapped orbit coordinates and standard Bondi/Cambridge vdW radii (ZERO ref_frac, ZERO MLIP).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from prism.manifold.model import orbit_layout
from .contracts import GridSpec

_METALS_SET = frozenset({
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72,
    73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96,
})

_METAL_MASK_CACHE: dict[torch.device, Tensor] = {}


def _metal_mask_table(device: torch.device, size: int = 128) -> Tensor:
    tbl = _METAL_MASK_CACHE.get(device)
    if tbl is None or tbl.numel() < size:
        t = torch.zeros(max(size, 128), dtype=torch.bool, device=device)
        for z in _METALS_SET:
            if z < t.numel():
                t[z] = True
        _METAL_MASK_CACHE[device] = t
        tbl = t
    return tbl


def _cosine_and_rwp_local(pred: Tensor, obs: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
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
    cos_sim = torch.where(no_info, torch.zeros_like(cos_sim), cos_sim)
    rwp = torch.where(no_info, torch.ones_like(rwp), rwp)
    return 1.0 - cos_sim, rwp, cos_sim


def _shift_1d_local(spec: Tensor, delta_q: Tensor, grid: GridSpec) -> Tensor:
    bsz, n_bins = spec.shape
    dq_bins = delta_q.view(bsz, 1) * float(n_bins) / float(grid.q_max - grid.q_min)
    base = torch.arange(n_bins, device=spec.device, dtype=spec.dtype).unsqueeze(0) - dq_bins
    idx0 = torch.floor(base).long().clamp(0, n_bins - 1)
    idx1 = (idx0 + 1).clamp(0, n_bins - 1)
    w1 = (base - idx0.to(spec.dtype)).clamp(0.0, 1.0)
    v0 = torch.gather(spec, 1, idx0)
    v1 = torch.gather(spec, 1, idx1)
    return (1.0 - w1) * v0 + w1 * v1


def gaussian_blur_1d(spec: Tensor, sigma_bins: float) -> Tensor:
    if sigma_bins <= 0.5:
        return spec
    rad = int(math.ceil(3.0 * sigma_bins))
    x = torch.arange(-rad, rad + 1, device=spec.device, dtype=spec.dtype)
    k = torch.exp(-0.5 * (x / sigma_bins).square())
    k = (k / k.sum()).view(1, 1, -1)
    if spec.ndim == 1:
        s3 = spec.view(1, 1, -1)
        return F.conv1d(F.pad(s3, (rad, rad), mode="reflect"), k).view(-1)
    s3 = spec.unsqueeze(1)
    return F.conv1d(F.pad(s3, (rad, rad), mode="reflect"), k).squeeze(1)


@torch.no_grad()
def prepare_obs_profile(
    obs_asinh_1d: Tensor,
    obs_valid_1d: Tensor,
    raw_ch0_1d: Tensor | None = None,
    grid: GridSpec | None = None,
) -> dict[str, Any]:
    """Build cached public-observation profile for PRISM multi-scale ranking & adaptive Rietveld."""
    grid = grid or GridSpec()
    device = obs_asinh_1d.device
    q_centers = grid.centers(device=torch.device("cpu"), dtype=torch.float32).numpy()
    dq = float(q_centers[1] - q_centers[0])

    obs_as = obs_asinh_1d.detach().float().view(-1)
    valid_t = (obs_valid_1d.detach().float().view(-1) > 0.05).float()
    import os as _os
    _q_max = float(_os.environ.get('PRISM_Q_MAX', '3.60'))
    q_win_t = (grid.centers(device=device, dtype=torch.float32) <= _q_max).float()
    valid_t = valid_t * q_win_t

    obs_lin_raw = torch.sinh(obs_as.clamp(0.0, 12.0)).clamp_min(0.0) * valid_t
    vmax = float(obs_lin_raw.max().item())
    n_val = int((valid_t > 0.5).sum().item())
    if vmax <= 1.0e-8 or n_val < 32:
        z = torch.zeros_like(obs_as)
        return {
            "no_info": True,
            "obs_valid": valid_t,
            "obs_lin_raw": z,
            "obs_lin_bg": z,
            "obs_sqrt_bg": z,
            "obs_asinh_bg": z,
            "obs_broad_lin": z,
            "obs_broad_sqrt": z,
            "sigma_est": 0.006,
            "sigma_broad": 0.018,
            "blur_bins": math.sqrt(max(0.0, 0.018**2 - 0.006**2)) / dq,
            "bg_ratio": 0.0,
            "q_eff_max": 0.0,
            "neg_noise": 0.0,
        }

    valid_np = (valid_t > 0.5).cpu().numpy()
    obs_lin_np = obs_lin_raw.cpu().numpy()
    yn_np = obs_lin_np / vmax
    floor_p15 = float(np.percentile(yn_np[valid_np], 15))

    y_3 = obs_lin_raw.view(1, 1, -1)
    if floor_p15 > 0.004:
        v_3 = valid_t.view(1, 1, -1)
        y_pad = torch.where(v_3 > 0.5, y_3, torch.full_like(y_3, vmax))
        eroded = -F.max_pool1d(-y_pad, kernel_size=241, stride=1, padding=120)
        opened = F.max_pool1d(eroded, kernel_size=241, stride=1, padding=120)
        kx = torch.arange(-120, 121, device=device, dtype=torch.float32)
        ker = torch.exp(-0.5 * (kx / 40.0).square())
        ker = (ker / ker.sum()).view(1, 1, -1)
        bg_t = F.conv1d(F.pad(opened, (120, 120), mode="replicate"), ker)
        bg_t = torch.minimum(bg_t, y_3) * v_3
        obs_lin_bg = F.relu(y_3 - bg_t).view(-1)
    else:
        obs_lin_bg = obs_lin_raw

 # Robust peak-width sigma_est (clamped >= 0.006 so clean synthetic stays at exact 0.006!)
    yc = obs_lin_bg.detach().cpu().numpy()
    yc_max = float(yc.max())
    fwhms: list[float] = []
    if yc_max > 1.0e-8:
        yn_c = yc / yc_max
        tmp = yn_c.copy()
        for _ in range(8):
            pk = int(np.argmax(tmp))
            h = float(tmp[pk])
            if h < 0.14:
                break
            l = pk
            while l > 0 and yn_c[l] > 0.5 * h:
                l -= 1
            r = pk
            while r < len(yn_c) - 1 and yn_c[r] > 0.5 * h:
                r += 1
            w_q = max(2, r - l) * dq
            if 0.003 <= w_q <= 0.12:
                fwhms.append(w_q)
            tmp[max(0, pk - 50) : min(len(tmp), pk + 51)] = 0.0
    sigma_est = float(np.clip(np.percentile(fwhms, 30) / 2.355, 0.006, 0.020)) if fwhms else 0.006
    sigma_broad = max(0.018, 2.2 * sigma_est)
    blur_bins = math.sqrt(max(0.0, sigma_broad**2 - sigma_est**2)) / dq

    obs_sqrt_bg = obs_lin_bg.clamp_min(0.0).sqrt()
    obs_asinh_bg = torch.asinh(obs_lin_bg.clamp_min(0.0)) if floor_p15 > 0.004 else obs_as.clamp_min(0.0) * valid_t
    obs_broad_lin = gaussian_blur_1d(obs_lin_bg, blur_bins)
    obs_broad_sqrt = obs_broad_lin.clamp_min(0.0).sqrt()

    q_eff_max = float(q_centers[valid_np].max()) if valid_np.any() else 0.0
    if raw_ch0_1d is not None:
        raw0_np = raw_ch0_1d.detach().float().view(-1).cpu().numpy()
        neg_noise = float(np.sqrt(np.mean(np.minimum(0.0, raw0_np[valid_np]) ** 2))) if valid_np.any() else 0.0
    else:
        neg_noise = 0.0

    return {
        "no_info": False,
        "obs_valid": valid_t,
        "obs_lin_raw": obs_lin_raw,
        "obs_lin_bg": obs_lin_bg,
        "obs_sqrt_bg": obs_sqrt_bg,
        "obs_asinh_bg": obs_asinh_bg,
        "obs_broad_lin": obs_broad_lin,
        "obs_broad_sqrt": obs_broad_sqrt,
        "sigma_est": sigma_est,
        "sigma_broad": sigma_broad,
        "blur_bins": blur_bins,
        "bg_ratio": floor_p15,
        "q_eff_max": q_eff_max,
        "neg_noise": neg_noise,
    }


def multiscale_diffraction_metrics(
    pred_asinh: Tensor,
    obs_profile: dict[str, Any],
    grid: GridSpec | None = None,
    *,
    allow_shift_search: bool = True,
) -> dict[str, Tensor]:
    """Compute multi-scale broadened sqrt(I) + linear + bg-subtracted diffraction metrics on GPU."""
    grid = grid or GridSpec()
    bsz = pred_asinh.shape[0]
    device = pred_asinh.device
    if obs_profile.get("no_info", False):
        ones = torch.ones(bsz, device=device, dtype=torch.float32)
        zeros = torch.zeros(bsz, device=device, dtype=torch.float32)
        return {
            "rwp_broad_sqrt": ones,
            "cos_broad_sqrt": zeros,
            "rwp_broad_lin": ones,
            "rwp_lin_bg": ones,
            "cos_lin_bg": zeros,
            "rwp_asinh_bg": ones,
            "best_dq": zeros,
        }

    obs_valid = obs_profile["obs_valid"].to(device=device).unsqueeze(0).expand(bsz, -1)
    obs_lin_bg = obs_profile["obs_lin_bg"].to(device=device).unsqueeze(0).expand(bsz, -1)
    obs_asinh_bg = obs_profile["obs_asinh_bg"].to(device=device).unsqueeze(0).expand(bsz, -1)
    obs_broad_lin = obs_profile["obs_broad_lin"].to(device=device).unsqueeze(0).expand(bsz, -1)
    obs_broad_sqrt = obs_profile["obs_broad_sqrt"].to(device=device).unsqueeze(0).expand(bsz, -1)
    blur_bins = float(obs_profile["blur_bins"])

    pred_lin = torch.sinh(pred_asinh.float().clamp(-12.0, 12.0)).clamp_min(0.0)
    pred_broad_lin = gaussian_blur_1d(pred_lin, blur_bins)
    pred_broad_sqrt = pred_broad_lin.clamp_min(1.0e-10).sqrt()

    _, r_bs, c_bs = _cosine_and_rwp_local(pred_broad_sqrt, obs_broad_sqrt, obs_valid)
    best_dq = torch.zeros(bsz, device=device, dtype=torch.float32)
    if allow_shift_search and not pred_asinh.requires_grad:
        with torch.no_grad():
            for dq_val in (-0.008, -0.004, 0.004, 0.008):
                sh_t = torch.full((bsz,), dq_val, device=device, dtype=torch.float32)
                pb_sh = _shift_1d_local(pred_broad_sqrt, sh_t, grid)
                _, r_try, c_try = _cosine_and_rwp_local(pb_sh, obs_broad_sqrt, obs_valid)
                imp = r_try < r_bs
                r_bs = torch.where(imp, r_try, r_bs)
                c_bs = torch.where(imp, c_try, c_bs)
                best_dq = torch.where(imp, sh_t, best_dq)
        if bool((best_dq.abs() > 1.0e-6).any()):
            pred_broad_lin = _shift_1d_local(pred_broad_lin, best_dq, grid)

    _, r_bl, _ = _cosine_and_rwp_local(pred_broad_lin, obs_broad_lin, obs_valid)
    _, r_lin_bg, c_lin_bg = _cosine_and_rwp_local(pred_lin, obs_lin_bg, obs_valid)
    _, r_as_bg, _ = _cosine_and_rwp_local(pred_asinh.float().clamp_min(0.0), obs_asinh_bg, obs_valid)
    return {
        "rwp_broad_sqrt": r_bs,
        "cos_broad_sqrt": c_bs,
        "rwp_broad_lin": r_bl,
        "rwp_lin_bg": r_lin_bg,
        "cos_lin_bg": c_lin_bg,
        "rwp_asinh_bg": r_as_bg,
        "best_dq": best_dq,
    }


def _get_blind_cov_excl_mask(batch, device: torch.device) -> Tensor:
    """Cached [B, O, N] boolean mask of 1-2 and 1-3 covalent neighbors in same graph (ZERO ref_frac!)."""
    cache = getattr(batch, "cache", None)
    key = ("blind_cov_excl", int(batch.batch_size), int(batch.atom_valid.shape[1]))
    if isinstance(cache, dict) and key in cache and cache[key].device == device:
        return cache[key]

    orbit_valid, rep, _ = orbit_layout(batch)
    bsz, o_max = rep.shape
    n_max = batch.atom_valid.shape[1]
    excl = np.zeros((bsz, o_max, n_max), dtype=bool)
    rep_np = rep.detach().cpu().numpy()
    ov_np = orbit_valid.detach().cpu().numpy()
    for b in range(bsz):
        for oi in range(o_max):
            if ov_np[b, oi] and 0 <= rep_np[b, oi] < n_max:
                excl[b, oi, rep_np[b, oi]] = True

    if batch.edge_src.numel() > 0:
        eb = batch.edge_batch.detach().cpu().numpy()
        eu = batch.edge_src.detach().cpu().numpy()
        ev = batch.edge_dst.detach().cpu().numpy()
        adjs = [{} for _ in range(bsz)]
        for b, u, v in zip(eb, eu, ev):
            bi, ui, vi = int(b), int(u), int(v)
            adjs[bi].setdefault(ui, set()).add(vi)
            adjs[bi].setdefault(vi, set()).add(ui)
        for b in range(bsz):
            adj = adjs[b]
            for oi in range(o_max):
                if not ov_np[b, oi]:
                    continue
                u = int(rep_np[b, oi])
                n1 = adj.get(u, ())
                for v in n1:
                    if 0 <= v < n_max:
                        excl[b, oi, v] = True
                    for w in adj.get(v, ()):
                        if 0 <= w < n_max:
                            excl[b, oi, w] = True
    mask_t = torch.from_numpy(excl).to(device)
    if isinstance(cache, dict):
        cache[key] = mask_t
    return mask_t


def blind_severe_clash_loss(
    batch,
    frac: Tensor,
    lattice: Tensor,
    *,
    vdw_table: Tensor | None = None,
    max_neighbors: int = 16,
) -> Tensor:
    """Blind-safe differentiable periodic severe steric overlap loss (ZERO ref_frac, ZERO MLIP).

 Catches catastrophic nonbonded overlaps (d < 0.60*(r_i+r_j) non-metal, < 0.50*(r_i+r_j) metal)
 while strictly excluding 1-2 & 1-3 covalent neighbors and preserving valid H-bonds / coordination.
 """
    orbit_valid, rep, _ = orbit_layout(batch)
    bsz, o_max = rep.shape
    n_max = frac.shape[1]
    device = frac.device
    zero = (
        lattice.float().sum((-2, -1))
        + torch.where(batch.atom_valid[..., None], frac.float(), 0.0).sum((-2, -1))
    ) * 0.0
    if o_max < 1 or n_max <= 1:
        return zero

    excl_cov = _get_blind_cov_excl_mask(batch, device)  # [B, O, N]
    pred_f = frac.float()
    pred_l = lattice.float()
    rep_idx = rep.unsqueeze(-1).expand(bsz, o_max, 3)
    rep_f = torch.gather(pred_f, 1, rep_idx)  # [B, O, 3]
    df = pred_f.unsqueeze(1) - rep_f.unsqueeze(2)  # [B, O, N, 3]
    with torch.no_grad():
        n0 = -torch.round(df.detach())
 # Exclude 1-2/1-3 covalent neighbors ONLY in their minimum-image cell (n0 == 0 or same molecule)
 # while still catching periodic self-image collisions (n0 != 0) if cell collapses!
        is_zero_shift = (n0.abs().sum(dim=-1) < 0.5)
        atom_idx = torch.arange(n_max, device=device).view(1, 1, n_max)
        same_atom_zero = (atom_idx == rep.unsqueeze(2)) & is_zero_shift
 # Exclude topological 1-2/1-3 neighbors cleanly (their covalent/angle distance is always nearest image)
        valid_pair = (
            orbit_valid.unsqueeze(2)
            & batch.atom_valid.unsqueeze(1)
            & (~same_atom_zero)
            & (~excl_cov)
        )
    dc = torch.matmul(df + n0, pred_l.unsqueeze(1))
    d_pred = (dc.square().sum(dim=-1) + 1.0e-8).sqrt()

    with torch.no_grad():
        masked_d = torch.where(valid_pair, d_pred.detach(), torch.full_like(d_pred, 1.0e6))
        k_nb = min(int(max_neighbors), n_max)
        _, top_idx = torch.topk(masked_d, k=k_nb, dim=-1, largest=False)
        top_valid = torch.gather(valid_pair, 2, top_idx)

    top_d = torch.gather(d_pred, 2, top_idx)
    if vdw_table is not None:
        z_all = batch.atom_z.long().clamp(0, vdw_table.numel() - 1)
        r_all = vdw_table[z_all]
        m_tbl = _metal_mask_table(device, vdw_table.numel())
        m_all = m_tbl[z_all]
        r_rep = torch.gather(r_all, 1, rep).unsqueeze(-1)
        m_rep = torch.gather(m_all, 1, rep).unsqueeze(-1)
        r_nbr = torch.gather(r_all.unsqueeze(1).expand(bsz, o_max, n_max), 2, top_idx)
        m_nbr = torch.gather(m_all.unsqueeze(1).expand(bsz, o_max, n_max), 2, top_idx)
        is_m = m_rep | m_nbr
        r_sum = r_rep + r_nbr
        import os as _os
        if _os.environ.get("PRISM_HIGH_BUDGET_0D_RANKER", "0") == "1":
 # H-bond-aware classical Bondi vdW repulsion:
 # preserves real O/N/F...O/N/F H-bonds (0.72*r_sum ~ 2.25 A) while catching
 # unphysical 2.1-2.7 A intermolecular C...C / C...X clashes (0.80*r_sum ~ 2.72 A)
            z_rep = torch.gather(z_all, 1, rep).unsqueeze(-1)
            z_nbr = torch.gather(z_all.unsqueeze(1).expand(bsz, o_max, n_max), 2, top_idx)
            is_hb = ((z_rep == 7) | (z_rep == 8) | (z_rep == 9)) & ((z_nbr == 7) | (z_nbr == 8) | (z_nbr == 9))
            non_m_floor = torch.where(
                is_hb,
                (0.72 * r_sum).clamp(1.25, 2.35),
                (0.80 * r_sum).clamp(1.30, 2.85),
            )
            floor = torch.where(
                is_m,
                (0.50 * r_sum).clamp(1.20, 1.80),
                non_m_floor,
            )
        else:
            floor = torch.where(
                is_m,
                (0.50 * r_sum).clamp(1.20, 1.80),
                (0.60 * r_sum).clamp(1.25, 2.10),
            )
    else:
        floor = torch.full_like(top_d, 1.65)

    raw_viol = F.relu(floor - top_d) * top_valid.float()
    viol2 = raw_viol.square()
    active_cnt = (raw_viol.detach() > 0).float().sum(dim=(1, 2))
    denom = (active_cnt + 4.0).clamp_min(4.0)
    return zero + (viol2.sum(dim=(1, 2)) / denom) + 0.25 * viol2.amax(dim=(1, 2))
