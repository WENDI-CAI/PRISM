"""Profile agreement between a candidate structure and a measured pattern.

Comparing an idealised simulated pattern with a measurement directly mixes
the structure error with nuisance effects (peak width and shape, Kα2, Lorentz
-polarisation and Debye–Waller fall-off, scale, background). As in powder
structure-solution codes, those are fitted away first. For each candidate
the observation is modelled as

 obs(Q) ≈ Σ_k a_k Q^k · P_σ(Q) + b · P_σ(Q λ1/λ2) + Σ_m c_m Q^m

with P_σ the candidate's simulated pattern at Gaussian width σ (grid of
widths, the best one is kept). The coefficients follow from linear least
squares (differentiable), and the score is the weighted profile R factor

 Rwp = sqrt( Σ w (obs - fit)^2 / Σ w obs^2 ), w = mask / (obs + ε).

Only the structure (positions of atoms and lattice) can lower Rwp beyond
what these smooth, structure-independent terms allow.
"""

from __future__ import annotations

import torch

from prism.simulation.simulate import N_BINS, Q_MAX, Q_MIN, Sticks, render_clean

WIDTHS = (0.0012, 0.0025, 0.005, 0.01, 0.02)
KA2_RATIO = 1.002485  # λ(Kα2)/λ(Kα1) for Cu; Mo 1.00605, Co 1.00217


SHIFTS = tuple(range(-5, 6))  # global peak-position offsets in grid bins (zero shift, displacement)


def profile_rwp(sticks: Sticks, lattice: torch.Tensor, f2: torch.Tensor, obs: torch.Tensor, mask: torch.Tensor, *, q_max: float = 3.8, widths=WIDTHS, shifts=SHIFTS, ka2_ratio: float | None = KA2_RATIO, envelope_order: int = 3, background_order: int = 8, eps: float = 0.05, return_fit: bool = False):
    """Rwp per pattern ``[B]`` after least-squares nuisance fitting (min over widths and offsets)."""

    b = lattice.shape[0]
    grid = torch.linspace(Q_MIN, Q_MAX, N_BINS, device=lattice.device, dtype=lattice.dtype)
    m_all = mask.to(lattice.dtype) * (grid <= q_max).to(lattice.dtype)[None]
    obs_all = obs.to(lattice.dtype) / obs.amax(-1, keepdim=True).clamp_min(1e-12)
    qn = (grid - Q_MIN) / (Q_MAX - Q_MIN)
    powers = torch.stack([qn**k for k in range(envelope_order + 1)])  # [K,N]
    x = 2 * qn - 1
    cheb = [torch.ones_like(x), x]
    for _ in range(background_order - 1):
        cheb.append(2 * x * cheb[-1] - cheb[-2])
    first = (mask > 0).float().argmax(-1)  # start of the measured window
    q0 = grid[first][:, None]
    air = [torch.exp(-(grid[None] - q0).clamp_min(0) / tau) for tau in (0.05, 0.15)]
    bg = torch.stack(cheb[: background_order + 1])
    best, best_fit = None, None
    for sigma in widths:
        pats = [render_clean(sticks, lattice, b, sigma_q=sigma, intensities=f2, normalize=True)]
        if ka2_ratio is not None:
 # on a Kα1 grid, Kα2 peaks appear at Q·λ2/λ1, i.e. from a lattice shrunk by λ1/λ2
            pats.append(render_clean(sticks, lattice / ka2_ratio, b, sigma_q=sigma, intensities=f2, normalize=True))
        tails = render_clean(sticks, lattice, b, sigma_q=3 * sigma, intensities=f2, normalize=True)
        cols = [pats[0][:, None, :] * powers[None], tails[:, None, :] * powers[None, :2]]
        if len(pats) > 1:
            cols.append(pats[1][:, None, :])
        cols.append(bg[None].expand(b, -1, -1))
        cols.append(torch.stack(air, 1))
        design = torch.cat(cols, 1)  # [B,P,N]
        for shift in shifts:
 # shifting the observation by -shift bins aligns it with the model
            target = torch.roll(obs_all, -shift, dims=-1)
            m = torch.roll(m_all, -shift, dims=-1)
            w = m / (target + eps)
            sw = w.sqrt()
            a = (design * sw[:, None, :]).transpose(1, 2)  # [B,N,P]
            y = (target * sw)[..., None]
            reg = 1e-6 * torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
            coef = torch.linalg.solve(a.transpose(1, 2) @ a + reg, a.transpose(1, 2) @ y)  # [B,P,1]
            fit = (design.transpose(1, 2) @ coef).squeeze(-1)
            rwp = torch.sqrt((w * (target - fit) ** 2).sum(-1) / (w * target**2).sum(-1).clamp_min(1e-12))
            if best is None:
                best, best_fit = rwp, fit
            else:
                better = rwp < best
                best = torch.where(better, rwp, best)
                best_fit = torch.where(better[:, None], fit, best_fit)
    return (best, best_fit) if return_fit else best
