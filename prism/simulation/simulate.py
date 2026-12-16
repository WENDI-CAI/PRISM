"""GPU powder-pattern synthesis with experimental perturbations.

Patterns are produced on a fixed momentum-transfer grid (the model input),
``Q in [Q_MIN, Q_MAX]`` with ``N_BINS`` points, so the wavelength only decides
which part of the grid was measured. The physics is evaluated in each
sample's own 2θ coordinates (wavelength, zero shift, displacement, Caglioti
widths, Lorentz-polarisation), then read out at the grid's 2θ positions.

Perturbation families (all sampled per pattern, see ``sample_params``):
wavelength incl. Kα1/Kα2 doublets and synchrotron; measured 2θ window and
step; zero shift and sample displacement; lattice strain (applied by the
caller to the lattice); TCH pseudo-Voigt profile from Caglioti U,V,W,
crystallite size and microstrain; low-angle asymmetry; monochromator
polarisation; overall Debye–Waller B; March–Dollase preferred orientation
(averaged over symmetry-equivalent reflections); per-peak intensity errors
and dropped weak peaks; Chebyshev background, amorphous halo and low-angle
air scatter; impurity phase; spurious peaks; Poisson counting noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

Q_MIN, Q_MAX, N_BINS = 0.35, 4.60, 4096
STENCIL = 160  # bins rendered around each peak (≈ ±0.08 Å^-1, > 10 FWHM for lab data)
LN2 = math.log(2.0)

# (Kα1, Kα2 or None, Kα2/Kα1 ratio)
SOURCES = {
    "Cu": (1.540598, 1.544426, 0.5),
    "Mo": (0.709317, 0.713607, 0.5),
    "Co": (1.788965, 1.792850, 0.5),
}


def q_grid(device=None, dtype=torch.float32) -> Tensor:
    return torch.linspace(Q_MIN, Q_MAX, N_BINS, device=device, dtype=dtype)


@dataclass
class Sticks:
    """Flat reflection lists of a batch."""

    batch: Tensor  # [R] long
    hkl: Tensor  # [R,3] float
    mult: Tensor  # [R] float
    f2: Tensor  # [R] float

    def to(self, device):
        return Sticks(*(getattr(self, k).to(device, non_blocking=True) for k in ("batch", "hkl", "mult", "f2")))

    def pin_memory(self):
        return Sticks(*(getattr(self, k).pin_memory() for k in ("batch", "hkl", "mult", "f2")))


def reflection_q(sticks: Sticks, lattice: Tensor) -> Tensor:
    recip = torch.linalg.inv(lattice).transpose(-1, -2)  # rows = reciprocal vectors
    g = torch.einsum("rk,rkl->rl", sticks.hkl, recip[sticks.batch])
    return 2 * math.pi * g.norm(dim=-1), g


# ---------------------------------------------------------------------------
# parameter sampling
# ---------------------------------------------------------------------------


def _u(b, lo, hi, gen, device):
    return lo + (hi - lo) * torch.rand(b, generator=gen, device=device)


def _logu(b, lo, hi, gen, device):
    return torch.exp(_u(b, math.log(lo), math.log(hi), gen, device))


PRESETS = {
 # name: severity in [0, 1] for every perturbation family, source mix
    "clean": 0.0,
    "lab_good": 0.35,
    "lab_typical": 0.6,
    "lab_poor": 1.0,
}


def sample_params(b: int, *, severity: float | Tensor = 1.0, device="cpu", generator=None, synchrotron_frac: float = 0.15, force_source: str | None = None) -> dict:
    """Random instrument / sample parameters; ``severity`` scales every perturbation."""

    g = generator
    sev = torch.as_tensor(severity, device=device, dtype=torch.float32).expand(b) if not torch.is_tensor(severity) or severity.dim() == 0 else severity.to(device)
    p: dict[str, Tensor] = {}
    choice = torch.rand(b, generator=g, device=device)
 # source: 0 Cu, 1 Mo, 2 Co, 3 synchrotron
    if force_source is not None:
        src = torch.full((b,), {"Cu": 0, "Mo": 1, "Co": 2, "sync": 3}[force_source], device=device)
    else:
        src = torch.where(choice < synchrotron_frac, 3, torch.where(choice < synchrotron_frac + 0.65, 0, torch.where(choice < synchrotron_frac + 0.75, 2, 1)))
    lam1 = torch.tensor([SOURCES["Cu"][0], SOURCES["Mo"][0], SOURCES["Co"][0], 1.0], device=device)[src]
    lam2 = torch.tensor([SOURCES["Cu"][1], SOURCES["Mo"][1], SOURCES["Co"][1], 1.0], device=device)[src]
    sync_lam = _u(b, 0.4, 1.6, g, device)
    lam1 = torch.where(src == 3, sync_lam, lam1)
 # Kα2 present unless monochromated (lab) ; never for synchrotron
    doublet = (src < 3) & (torch.rand(b, generator=g, device=device) < 0.6)
    p.update(src=src, lam1=lam1, lam2=torch.where(src == 3, sync_lam, lam2), k2_ratio=doublet.float() * 0.5)
    lab = src < 3
 # measured window (degrees 2θ)
    p["tth_lo"] = torch.where(lab, _u(b, 2.0, 6.0, g, device), _u(b, 1.0, 4.0, g, device))
    hi_lab = _u(b, 30.0, 70.0, g, device) * torch.where(src == 1, 0.5, 1.0)  # Mo reaches the same Q at half the angle
    p["tth_hi"] = torch.where(lab, hi_lab, _u(b, 20.0, 50.0, g, device))
    p["step"] = torch.where(lab, _u(b, 0.005, 0.04, g, device), _u(b, 0.002, 0.01, g, device))
 # geometry errors
    p["zero"] = torch.randn(b, generator=g, device=device).clamp(-3, 3) * 0.03 * sev
    p["displacement"] = (2 * torch.rand(b, generator=g, device=device) - 1) * 5e-4 * sev
 # profile (degrees^2 for U,V,W); synchrotron 10x narrower instrument function
    scale = torch.where(lab, 1.0, 0.01)
    p["U"] = _u(b, 0.0, 0.02, g, device) * (0.3 + sev) * scale
    p["V"] = -_u(b, 0.0, 0.01, g, device) * (0.3 + sev) * scale
    p["W"] = _u(b, 0.0005, 0.006, g, device) * (0.5 + sev) * scale + 1e-5
    p["size"] = _logu(b, 200.0, 10000.0, g, device)  # Å
    p["size"] = torch.where(torch.rand(b, generator=g, device=device) < 0.5 * sev, p["size"], torch.full_like(p["size"], 1e5))
    p["microstrain"] = _logu(b, 1e-4, 3e-3, g, device) * sev
    p["asym"] = _u(b, 0.0, 0.02, g, device) * sev
    p["mono"] = torch.where(lab & (torch.rand(b, generator=g, device=device) < 0.5), math.radians(26.6), 0.0)
 # sample
    p["biso"] = _u(b, 1.0, 3.0, g, device) + _u(b, 0.0, 5.0, g, device) * sev
    p["po_r"] = torch.where(torch.rand(b, generator=g, device=device) < 0.5 * sev, _logu(b, 0.6, 1.5, g, device), torch.ones(b, device=device))
    axis = torch.randint(1, 8, (b,), generator=g, device=device)
    p["po_axis"] = torch.stack([(axis >> k) & 1 for k in range(3)], -1).float()  # low-index direction (hkl in {0,1}^3)
    p["peak_noise"] = _u(b, 0.0, 0.2, g, device) * sev
    p["drop_weak"] = _u(b, 0.0, 0.05, g, device) * sev
 # background / extra phases
    p["bg_level"] = _logu(b, 0.003, 0.15, g, device) * (0.2 + sev)
    p["bg_coeff"] = torch.randn(b, 6, generator=g, device=device) * 0.3
    p["halo"] = _u(b, 0.0, 0.3, g, device) * sev * (torch.rand(b, generator=g, device=device) < 0.5)
    p["halo_q"] = _u(b, 1.0, 2.0, g, device)
    p["halo_w"] = _u(b, 0.15, 0.5, g, device)
    p["air"] = _u(b, 0.0, 0.5, g, device) * sev * lab
    p["air_tau"] = _u(b, 1.0, 4.0, g, device)
    p["impurity"] = _u(b, 0.0, 0.15, g, device) * sev * (torch.rand(b, generator=g, device=device) < 0.2)
    p["spurious"] = (torch.rand(b, generator=g, device=device) < 0.2 * sev).float()
 # peak counts: 1e2 (fast scan) .. 1e5; essentially noise-free at severity 0
    p["counts"] = torch.where(sev > 0, _logu(b, 1e2, 1e5, g, device), torch.full_like(sev, 1e7))
    p["severity"] = sev
    return p


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def _pseudo_voigt(x: Tensor, fwhm: Tensor, eta: Tensor) -> Tensor:
    g = (2.0 / fwhm) * math.sqrt(LN2 / math.pi) * torch.exp(-4 * LN2 * (x / fwhm) ** 2)
    lor = (2.0 / (math.pi * fwhm)) / (1 + 4 * (x / fwhm) ** 2)
    return eta * lor + (1 - eta) * g


def _tch(gamma_g: Tensor, gamma_l: Tensor):
    gg, gl = gamma_g, gamma_l
    f = (gg**5 + 2.69269 * gg**4 * gl + 2.42843 * gg**3 * gl**2 + 4.47163 * gg**2 * gl**3 + 0.07842 * gg * gl**4 + gl**5) ** 0.2
    q = gl / f
    eta = (1.36603 * q - 0.47719 * q**2 + 0.11116 * q**3).clamp(0, 1)
    return f, eta


def preferred_orientation(g: Tensor, sticks: Sticks, lattice: Tensor, rot: Tensor, r: Tensor, axis_hkl: Tensor) -> Tensor:
    """March–Dollase factor averaged over the Laue-equivalent reflections."""

    b = sticks.batch
    recip = torch.linalg.inv(lattice).transpose(-1, -2)
    u = torch.einsum("bk,bkl->bl", axis_hkl, recip)
    u = u / u.norm(dim=-1, keepdim=True)
 # images h R_g of each reflection for all ops of its crystal
    images = torch.einsum("rk,rgkj->rgj", sticks.hkl, rot[b])  # [R,G,3]
    gi = torch.einsum("rgk,rkl->rgl", images, recip[b])
    cos = (gi * u[b][:, None, :]).sum(-1) / gi.norm(dim=-1).clamp_min(1e-9)
    rr = r[b][:, None]
    md = (rr**2 * cos**2 + (1 - cos**2) / rr).clamp_min(1e-6) ** -1.5
    return md.mean(-1)


def render(sticks: Sticks, lattice: Tensor, rot: Tensor, params: dict, *, generator=None, chunk: int = 4096) -> tuple[Tensor, Tensor, dict]:
    """Return ``(pattern [B,K] normalised to max 1 in the window, mask [B,K], info)``."""

    device = lattice.device
    bsz = lattice.shape[0]
    grid = q_grid(device)
    q_r, g_r = reflection_q(sticks, lattice)
    rb = sticks.batch
    p = params
    s2 = (q_r / (4 * math.pi)) ** 2
    base = sticks.mult * sticks.f2 * torch.exp(-2 * p["biso"][rb] * s2)
    base = base * preferred_orientation(g_r, sticks, lattice, rot, p["po_r"], p["po_axis"])
 # per-peak errors and dropped weak peaks
    noise = torch.exp(torch.randn(base.shape, generator=generator, device=device) * p["peak_noise"][rb])
    base = base * noise
    rel = base / torch.zeros(bsz, device=device).scatter_reduce(0, rb, base, "amax", include_self=False).clamp_min(1e-12)[rb]
    drop = (torch.rand(base.shape, generator=generator, device=device) < p["drop_weak"][rb] * 10) & (rel < 0.02)
    base = torch.where(drop, torch.zeros_like(base), base)

 # grid in each sample's 2θ (degrees)
    lam1 = p["lam1"]
    sin_grid = grid[None, :] * lam1[:, None] / (4 * math.pi)
    valid_grid = sin_grid < 1
    tth_grid = torch.rad2deg(2 * torch.asin(sin_grid.clamp(max=1 - 1e-7)))
    mask = valid_grid & (tth_grid >= p["tth_lo"][:, None]) & (tth_grid <= p["tth_hi"][:, None])
 # local grid spacing in 2θ, used to keep peaks resolved
    dtth = torch.diff(tth_grid, dim=1, append=tth_grid[:, -1:] + (tth_grid[:, -1:] - tth_grid[:, -2:-1]))

    density = torch.zeros(bsz, N_BINS, device=device)
    for lam, weight in ((lam1, torch.ones(bsz, device=device)), (p["lam2"], p["k2_ratio"])):
        sin_t = q_r * lam[rb] / (4 * math.pi)
        ok = (sin_t < 0.999) & (weight[rb] > 0)
        theta = torch.asin(sin_t.clamp(max=0.999))
        cos_t, tan_t = torch.cos(theta), torch.tan(theta)
        c2m = torch.cos(p["mono"][rb]) ** 2
        lp = (1 + torch.cos(2 * theta) ** 2 * c2m) / (torch.sin(theta) ** 2 * cos_t * (1 + c2m))
        inten = base * lp * weight[rb] * ok
        centre = torch.rad2deg(2 * theta) + p["zero"][rb] - torch.rad2deg(2 * p["displacement"][rb] * cos_t)
        gamma_g = torch.sqrt((p["U"][rb] * tan_t**2 + p["V"][rb] * tan_t + p["W"][rb]).clamp_min(1e-6))
        gamma_l = torch.rad2deg(0.9 * lam[rb] / (p["size"][rb] * cos_t) + 4 * p["microstrain"][rb] * tan_t)
        fwhm, eta = _tch(gamma_g, gamma_l)
        asym = (p["asym"][rb] / tan_t.clamp_min(0.02)).clamp(0, 0.5)
 # local stencil of STENCIL bins around each peak (grid is uniform in Q)
        dq = (Q_MAX - Q_MIN) / (N_BINS - 1)
        centre_q = 4 * math.pi * torch.sin(torch.deg2rad(centre) / 2) / lam[rb]
        c_idx = torch.round((centre_q - Q_MIN) / dq).long()
        offs = torch.arange(-STENCIL // 2, STENCIL // 2, device=device)
        flat = density.view(-1)
        for start in range(0, len(q_r), chunk * 8):
            sl = slice(start, start + chunk * 8)
            b_idx = rb[sl]
            idx = (c_idx[sl, None] + offs[None, :]).clamp(0, N_BINS - 1)  # [c,S]
            x = torch.gather(tth_grid[b_idx], 1, idx) - centre[sl, None]
            w = torch.maximum(fwhm[sl, None], 1.5 * torch.gather(dtth[b_idx], 1, idx))
            w = torch.where(x < 0, w * (1 + asym[sl, None]), w)
            prof = _pseudo_voigt(x, w, eta[sl, None]) * inten[sl, None]
            inside = (c_idx[sl, None] + offs[None, :] >= 0) & (c_idx[sl, None] + offs[None, :] < N_BINS)
            flat.index_add_(0, (b_idx[:, None] * N_BINS + idx).reshape(-1), (prof * inside).reshape(-1))
    density = density * valid_grid
    peak_max = (density * mask).amax(-1, keepdim=True).clamp_min(1e-12)
    density = density / peak_max

 # impurity phase (another crystal of the batch, same Q grid) and spurious peaks
    if bsz > 1:
        density = density + p["impurity"][:, None] * torch.roll(density, 1, 0)
    n_sp = 3
    sp_q = Q_MIN + (Q_MAX - Q_MIN) * torch.rand(bsz, n_sp, generator=generator, device=device)
    sp_a = 0.1 * torch.rand(bsz, n_sp, generator=generator, device=device) * p["spurious"][:, None]
    density = density + (sp_a[:, :, None] * torch.exp(-0.5 * ((grid[None, None, :] - sp_q[:, :, None]) / 0.004) ** 2)).sum(1)

 # background in normalised 2θ over the window
    lo, hi = p["tth_lo"][:, None], p["tth_hi"][:, None]
    xn = ((tth_grid - lo) / (hi - lo).clamp_min(1e-3) * 2 - 1).clamp(-1, 1)
    cheb = [torch.ones_like(xn), xn]
    for _ in range(4):
        cheb.append(2 * xn * cheb[-1] - cheb[-2])
    poly = sum(p["bg_coeff"][:, k : k + 1] * cheb[k] for k in range(6))
    bg = p["bg_level"][:, None] * (1 + poly).clamp_min(0.05)
    bg = bg + p["halo"][:, None] * torch.exp(-0.5 * ((grid[None, :] - p["halo_q"][:, None]) / p["halo_w"][:, None]) ** 2)
    bg = bg + p["air"][:, None] * torch.exp(-(tth_grid - lo) / p["air_tau"][:, None])
    signal = (density + bg) * mask

 # counting statistics at the measured step: counts per step ~ density * step
    counts = p["counts"][:, None] * signal * (p["step"][:, None] / dtth.clamp_min(1e-6)).clamp(max=50.0)
    noisy = torch.poisson(counts.clamp_min(0), generator=generator)
    noisy = noisy / (p["step"][:, None] / dtth.clamp_min(1e-6)).clamp(max=50.0)
    out = noisy * mask
    out = out / out.amax(-1, keepdim=True).clamp_min(1e-12)
    return out, mask.float(), {"tth_grid": tth_grid}


def _stencil_gaussians(q_r: Tensor, weight: Tensor, batch: Tensor, bsz: int, sigma_q: float, dtype) -> Tensor:
    """Sum of unit-height Gaussians on the Q grid, rendered on local stencils."""

    dq = (Q_MAX - Q_MIN) / (N_BINS - 1)
    half = int(math.ceil(5 * sigma_q / dq))
    offs = torch.arange(-half, half + 1, device=q_r.device)
    grid = q_grid(q_r.device, dtype)
    c_idx = torch.round((q_r - Q_MIN) / dq).long()
    raw = c_idx[:, None] + offs[None, :]
    inside = (raw >= 0) & (raw < N_BINS)
    idx = raw.clamp(0, N_BINS - 1)
    prof = torch.exp(-0.5 * ((grid[idx] - q_r[:, None]) / sigma_q) ** 2) * weight[:, None] * inside
    out = torch.zeros(bsz * N_BINS, device=q_r.device, dtype=prof.dtype)
    out = out.index_add(0, (batch[:, None] * N_BINS + idx).reshape(-1), prof.reshape(-1))
    return out.view(bsz, N_BINS)


def render_clean(sticks: Sticks, lattice: Tensor, bsz: int, *, sigma_q: float = 0.006, biso: float = 2.0, intensities: Tensor | None = None, normalize: bool = True) -> Tensor:
    """Fixed-resolution, perturbation-free pattern on the Q grid.

 Used for the pattern-consistency loss and the self-conditioning feedback.
 Lorentz factor of a Q-scan ~ 1/Q^2; Gaussian peaks of width ``sigma_q``.
 Differentiable in the lattice and in ``intensities`` (|F|^2 per stick).
 """

    q_r, _ = reflection_q(sticks, lattice)
    f2 = sticks.f2 if intensities is None else intensities
    inten = sticks.mult * f2 * torch.exp(-2 * biso * (q_r / (4 * math.pi)) ** 2) / q_r.clamp_min(0.1) ** 2
    out = _stencil_gaussians(q_r, inten, sticks.batch, bsz, sigma_q, lattice.dtype)
    if normalize:
        out = out / out.amax(-1, keepdim=True).clamp_min(1e-12)
    return out


def lattice_comb(sticks: Sticks, lattice: Tensor, bsz: int, *, sigma_q: float = 0.004) -> Tensor:
    """Allowed reflection positions of a lattice (weights log multiplicity)."""

    with torch.no_grad():
        q_r, _ = reflection_q(sticks, lattice)
        out = _stencil_gaussians(q_r, torch.log1p(sticks.mult), sticks.batch, bsz, sigma_q, lattice.dtype)
        return (out / out.amax(-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)


_IT92_CACHE: dict = {}


def structure_f2(sticks: Sticks, frac: Tensor, z: Tensor, nh: Tensor, valid: Tensor, lattice: Tensor, chunk: int = 2048) -> Tensor:
    """Differentiable |F(h)|^2 of heavy-atom full cells (H as extra electrons).

 ``frac [B,N,3]`` raw fractional coordinates, ``z [B,N]``, ``nh [B,N]``
 hydrogen counts (unknown counts should be passed as 0), ``valid [B,N]``.
 Returns ``[R]`` aligned with ``sticks``.
 """

    from prism.simulation.physics import torch_form_factor, torch_it92

    key = (lattice.device, lattice.dtype)
    if key not in _IT92_CACHE:
        _IT92_CACHE[key] = torch_it92(*key)
    table = _IT92_CACHE[key]
    q_r, _ = reflection_q(sticks, lattice)
    s2 = (q_r / (4 * math.pi)) ** 2
    out = []
    zc = z.clamp(0, 119).long()
    for start in range(0, len(q_r), chunk):
        sl = slice(start, start + chunk)
        b = sticks.batch[sl]
        f = torch_form_factor(table, zc[b], s2[sl, None].expand(-1, z.shape[1]))
        f = f + nh[b].to(f.dtype) * torch_form_factor(table, torch.ones_like(zc[b]), s2[sl, None].expand(-1, z.shape[1]))
        f = f * valid[b].to(f.dtype)
        phase = 2 * math.pi * (sticks.hkl[sl, None, :] * frac[b]).sum(-1)
        re = (f * torch.cos(phase)).sum(-1)
        im = (f * torch.sin(phase)).sum(-1)
        out.append(re * re + im * im)
    return torch.cat(out) if out else q_r.new_zeros(0)
