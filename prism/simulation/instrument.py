"""Area-preserving native-bin instrument integration.

Peak areas are already powder/Q weighted in scattering.py. This module applies
only source fractions, polarization, geometric calibration, resolution and
sample photon scale. It never adds a second Lorentz/Q**2 factor.
Flux and sample_mass are effective calibration scales: the shared omitted
Thomson cross-section, detector solid angle and absolute efficiency are not
calibrated here. Relative per-mass phase scaling is preserved; counts are
conditional expectations under this effective scale, not an absolute g-to-photon
prediction.

Gaussian and Cauchy profile bin integrals include the complete analytic tails.
Mixed widths use the Thompson-Cox-Hastings pseudo-Voigt approximation, with an
explicit area-normalized two-piece empirical asymmetry (not FCJ). Intrinsic Q
widths are mapped by the local derivative, an approximation for very wide peaks.
Dense scattering uses two-point Gauss quadrature per Q interval when resolution
is nonzero; this quadrature must be convergence-tested for a chosen native grid.
"""
from __future__ import annotations
import math
from functools import lru_cache
import torch
from torch import Tensor
from .contracts import InstrumentSpec, ScatteringOutput

_FWHM_SIGMA = 2 * math.sqrt(2 * math.log(2))


def _delta_interval(left, right, center):
    return ((left <= center) & (center < right)).to(left.dtype)


def _normal_interval(left, right, center, sigma):
    safe = sigma.clamp_min(torch.finfo(left.dtype).tiny)
    a = (left - center) / (safe * math.sqrt(2))
    b = (right - center) / (safe * math.sqrt(2))
 # erf(b)-erf(a) loses both far tails to cancellation; use erfc there.
    tail_a, tail_b = torch.erfc(a.abs()), torch.erfc(b.abs())
    out = torch.where(a >= 0, .5 * (tail_a - tail_b),
          torch.where(b <= 0, .5 * (tail_b - tail_a),
                      .5 * (torch.erf(b) - torch.erf(a))))
    return torch.where(sigma > 0, out.clamp_min(0), _delta_interval(left, right, center))


def _lorentz_interval(left, right, center, gamma):
    a, b = left - center, right - center
 # atan2 preserves the narrow positive tail and the correct branch at center.
    out = torch.atan2(gamma * (right-left), gamma.square() + a*b) / math.pi
    return torch.where(gamma > 0, out.clamp_min(0), _delta_interval(left, right, center))


def gaussian_bin_integrals(edges: Tensor, centers: Tensor, sigma: Tensor | float) -> Tensor:
    """Return [peaks, bins] Gaussian probabilities without window renormalization."""
    centers = torch.as_tensor(centers, device=edges.device, dtype=edges.dtype).reshape(-1, 1)
    sigma = torch.as_tensor(sigma, device=edges.device, dtype=edges.dtype).reshape(-1, 1)
    if bool((sigma < 0).any()): raise ValueError('negative Gaussian width')
    return _normal_interval(edges[:-1][None], edges[1:][None], centers, sigma)


def lorentz_bin_integrals(edges: Tensor, centers: Tensor, hwhm: Tensor | float) -> Tensor:
    """Return [peaks, bins] Cauchy probabilities including uncropped Lorentz tails."""
    centers = torch.as_tensor(centers, device=edges.device, dtype=edges.dtype).reshape(-1, 1)
    gamma = torch.as_tensor(hwhm, device=edges.device, dtype=edges.dtype).reshape(-1, 1)
    if bool((gamma < 0).any()): raise ValueError('negative Lorentz width')
    return _lorentz_interval(edges[:-1][None], edges[1:][None], centers, gamma)


def _profile_interval(left, right, center, sigma, gamma, asymmetry, *, force_two_piece=False):
    g, l = _FWHM_SIGMA*sigma, 2*gamma
    f = (g**5 + 2.69269*g**4*l + 2.42843*g**3*l**2
         + 4.47163*g**2*l**3 + .07842*g*l**4 + l**5).clamp_min(0)**.2
    ratio = torch.where(f > 0, l/f.clamp_min(1e-300), torch.zeros_like(f))
    eta = (1.36603*ratio - .47719*ratio**2 + .11116*ratio**3).clamp(0, 1)
    gs, lh = f/_FWHM_SIGMA, f/2

    def interval(a, b, scale):
        return ((1-eta)*_normal_interval(a, b, center, gs*scale)
                + eta*_lorentz_interval(a, b, center, lh*scale))
    if not force_two_piece and asymmetry == 0:
        return interval(left, right, 1.)
    sl, sr = 1+asymmetry, 1-asymmetry
 # Each half has mass sl/2 or sr/2. Boundaries at the mode remain continuous.
    a = sl*interval(left, torch.minimum(right, center).maximum(left), sl)
    b = sr*interval(torch.maximum(left, center).minimum(right), right, sr)
    return torch.where(f > 0, a+b, _delta_interval(left, right, center))


def _profile_weighted_sum(left, right, center, sigma, gamma, weight, asymmetry):
    """One full-support tile, fused on CUDA without materializing its profile."""
    response = _profile_interval(
        left[None], right[None], center[:, None], sigma[:, None], gamma[:, None],
        asymmetry, force_two_piece=True,
    )
    return (weight[:, None] * response).sum(0)


@lru_cache(maxsize=1)
def _cuda_profile_reducer():
 # Keep asymmetry a scalar Tensor: each random scene can reuse the compiled
 # kernel. Dynamic peak counts also cover the final partial tile. Compilation
 # is per process and leaves every bin, analytic tail and float64 operation
 # in the physical integrator; it is not an approximation or a new profile.
    return torch.compile(_profile_weighted_sum, fullgraph=True, dynamic=True)


def _calibrate(tth, spec):
    return (tth + spec.zero_shift_deg
            - 2*spec.displacement_ratio*torch.cos(torch.deg2rad(tth/2))*180/math.pi
            + spec.quadratic_shift_deg*(tth/90)**2)


def _uncalibrate(tth, spec):
    lo, hi = torch.zeros_like(tth), torch.full_like(tth, 180.)
    for _ in range(54):
        mid = (lo+hi)/2
        left = _calibrate(mid, spec) < tth
        lo, hi = torch.where(left, mid, lo), torch.where(left, hi, mid)
    return (lo+hi)/2


def _validate_spec(spec, edges):
    if edges.ndim != 1 or len(edges) < 2 or not torch.isfinite(edges).all() or not bool((edges[1:] > edges[:-1]).all()):
        raise ValueError('native edges must be finite and increasing')
    if float(edges[0]) < -20 or float(edges[-1]) > 200:
        raise ValueError('native detector angles outside supported calibration range')
    vals = (spec.exposure, spec.flux, spec.sample_mass, spec.transmission,
            spec.caglioti_U, spec.caglioti_W, spec.lorentz_fwhm_deg)
    if any(not math.isfinite(x) or x < 0 for x in vals): raise ValueError('invalid intensity/resolution parameter')
    if not (math.isfinite(spec.true_wavelength_A) and spec.true_wavelength_A > 0):
        raise ValueError('true wavelength must be positive')
    if not (0 <= spec.polarization <= 1 and abs(spec.asymmetry) < .95):
        raise ValueError('invalid polarization or empirical asymmetry')
    if spec.secondary_ratio < 0 or not math.isfinite(spec.secondary_ratio):
        raise ValueError('invalid secondary source fraction')
    if spec.secondary_ratio and (spec.secondary_wavelength_A is None or spec.secondary_wavelength_A <= 0):
        raise ValueError('secondary wavelength is required')
    angle = torch.linspace(0, 180, 181, device=edges.device, dtype=edges.dtype)
    mapped = _calibrate(angle, spec)
    if not torch.isfinite(mapped).all() or not bool((mapped[1:] > mapped[:-1]).all()):
        raise ValueError('calibration mapping must be finite and monotone')


def _source_components(spec):
    if spec.secondary_ratio:
        r = spec.secondary_ratio
        return ((spec.true_wavelength_A, 1/(1+r)), (spec.secondary_wavelength_A, r/(1+r)))
    return ((spec.true_wavelength_A, 1.),)


def _integrate_nodes(q, area, sigma_q, gamma_q, edges, spec, wavelength):
    out = torch.zeros(len(edges)-1, dtype=edges.dtype, device=edges.device)
    allowed = (q >= 0) & (q*wavelength/(4*math.pi) < 1)
    q, area, sigma_q, gamma_q = (v[allowed] for v in (q, area, sigma_q, gamma_q))
 # Compute/validate source parameters once. Per-chunk scalar CUDA checks
 # otherwise synchronize hundreds of times for a dense quadrature.
    tth = torch.rad2deg(2*torch.asin(q*wavelength/(4*math.pi)))
    theta = torch.deg2rad(tth/2)
    derivative = (2*math.pi/wavelength)*torch.cos(theta)*math.pi/180
    map_deriv = 1 + spec.displacement_ratio*torch.sin(theta) + 2*spec.quadratic_shift_deg*tth/90**2
    native_deriv = derivative / map_deriv
    g2 = spec.caglioti_U*torch.tan(theta)**2 + spec.caglioti_V*torch.tan(theta) + spec.caglioti_W
    if bool((g2 < -1e-12).any()): raise ValueError('Caglioti variance becomes negative')
    sigma = torch.sqrt((sigma_q/native_deriv)**2 + g2.clamp_min(0)/_FWHM_SIGMA**2)
    gamma = gamma_q/native_deriv + spec.lorentz_fwhm_deg/2
    center = _calibrate(tth, spec)
    efficiency = 1-spec.polarization*torch.sin(torch.deg2rad(tth))**2
 # Full native support remains evaluated; batching never clips tails.
 # CUDA fuses analytic profile evaluation and its peak reduction so the
 # large [peaks,bins] response and repeated elementwise temporaries are not
 # materialized. CPU retains the eager, bounded 32-peak path.
    is_cuda = q.device.type == 'cuda'
    chunk = 256 if is_cuda else 32
    reducer = _cuda_profile_reducer() if is_cuda else None
    asymmetry = q.new_tensor(spec.asymmetry) if is_cuda else spec.asymmetry
    weight = area * efficiency
    for start in range(0, len(q), chunk):
        sl = slice(start, start+chunk)
        if reducer is None:
            response = _profile_interval(edges[:-1][None], edges[1:][None],
                                         center[sl,None], sigma[sl,None], gamma[sl,None], asymmetry)
            out += (weight[sl,None]*response).sum(0)
        else:
            out += reducer(edges[:-1], edges[1:], center[sl], sigma[sl], gamma[sl], weight[sl], asymmetry)
    return out


def _linear_primitive(q, density, x):
    """Exact antiderivative of a piecewise-linear density, zero outside q support."""
    dx = q[1:]-q[:-1]
    cumulative = torch.cat((density.new_zeros(1), torch.cumsum(dx*(density[1:]+density[:-1])/2, 0)))
    clipped = x.clamp(float(q[0]), float(q[-1]))
    i = (torch.searchsorted(q, clipped, right=True)-1).clamp(0, len(q)-2)
    d = clipped-q[i]
    return cumulative[i] + density[i]*d + .5*(density[i+1]-density[i])/dx[i]*d*d


def _integrate_continuum(q, density, edges, spec, wavelength):
    if not bool((density != 0).any()): return torch.zeros_like(edges[:-1])
    if (spec.caglioti_U == spec.caglioti_V == spec.caglioti_W == spec.lorentz_fwhm_deg == 0):
        theta_edges = _uncalibrate(edges, spec)
        qe = 4*math.pi/wavelength*torch.sin(torch.deg2rad(theta_edges/2))
 # For zero resolution the Q integral is exact for this piecewise-linear
 # polarized density. The polarization interpolation is the only approximation.
        arg = (q*wavelength/(4*math.pi)).clamp(0, 1)
        angle = 2*torch.asin(arg)
        effective = density*(1-spec.polarization*torch.sin(angle)**2)*(q*wavelength < 4*math.pi)
        primitive = _linear_primitive(q, effective, qe)
        return (primitive[1:]-primitive[:-1]).clamp_min(0)
 # A continuum quadrature, not another microstructure convolution: the dense
 # Debye result already contains all finite-size/disorder contributions.
    d = q[1:]-q[:-1]
    f = q.new_tensor((.5-.5/math.sqrt(3), .5+.5/math.sqrt(3)))
    nodes = (q[:-1,None]+d[:,None]*f).flatten()
    values = (density[:-1,None]+(density[1:]-density[:-1])[:,None]*f).flatten()
    areas = (d[:,None].expand(-1,2)/2).flatten()*values
    z = torch.zeros_like(nodes)
    return _integrate_nodes(nodes, areas, z, z, edges, spec, wavelength)


def integrate_signal(signal: ScatteringOutput, spec: InstrumentSpec) -> Tensor:
    """Native expected sample counts; includes flux*exposure*mass*transmission."""
    q = signal.q.to(dtype=torch.float64)
    edges = spec.edges(device=q.device, dtype=q.dtype)
    _validate_spec(spec, edges)
    if q.ndim != 1 or len(q) < 2 or not torch.isfinite(q).all() or not bool((q[1:]>q[:-1]).all()):
        raise ValueError('scattering Q must be finite, increasing and have >=2 points')
    out = torch.zeros(len(edges)-1, device=q.device, dtype=q.dtype)
    scale = spec.flux*spec.exposure*spec.sample_mass*spec.transmission
    if scale == 0: return out
    if signal.peak_q is not None:
        if signal.peak_area is None: raise ValueError('peak areas missing')
        pq, pa = (v.to(device=q.device,dtype=q.dtype).reshape(-1) for v in (signal.peak_q,signal.peak_area))
        if len(pq) != len(pa) or not torch.isfinite(pq).all() or not torch.isfinite(pa).all() or bool((pa<0).any()):
            raise ValueError('invalid peak representation')
        sig = torch.zeros_like(pq) if signal.gaussian_sigma_q is None else signal.gaussian_sigma_q.to(pq).expand_as(pq)
        gam = torch.zeros_like(pq) if signal.lorentz_hwhm_q is None else signal.lorentz_hwhm_q.to(pq).expand_as(pq)
        if not torch.isfinite(sig).all() or not torch.isfinite(gam).all() or bool((sig<0).any()|(gam<0).any()):
            raise ValueError('invalid intrinsic widths')
        for wavelength, fraction in _source_components(spec):
            out += fraction*_integrate_nodes(pq, pa, sig, gam, edges, spec, wavelength)
 # Sampled Bragg density is the SAME contribution, never add it twice.
        dense = signal.continuum_density
    else:
        dense = signal.density
        if dense is None: raise ValueError('dense scattering without Bragg peaks requires density')
        if signal.continuum_density is not None: raise ValueError('dense total may not have a second continuum')
    if dense is not None:
        dense = dense.to(q)
        if dense.shape != q.shape or not torch.isfinite(dense).all() or bool((dense < -1e-10).any()):
            raise ValueError('invalid continuum density')
        for wavelength, fraction in _source_components(spec):
            out += fraction*_integrate_continuum(q, dense.clamp_min(0), edges, spec, wavelength)
    return out*scale


def expected_background_counts(spec: InstrumentSpec, device=None, dtype=torch.float64) -> Tensor:
    """Independent empirical background photons/bin, before dark/electronics.

 Baseline coefficients describe a nonnegative rectified polynomial in native
 angle. Halo/air components are empirical background, never claimed as sample
 disorder. Flux/exposure apply; sample mass and sample transmission do not.
 """
    edges = spec.edges(device=device, dtype=dtype)
    _validate_spec(spec, edges)
    if any(not math.isfinite(x) or x < 0 for x in (spec.background_level,spec.halo_amplitude,spec.air_amplitude)):
        raise ValueError('negative/nonfinite background')
    if spec.halo_sigma_q <= 0 or spec.air_decay_deg <= 0: raise ValueError('invalid background scale')
    f = edges.new_tensor((.5-math.sqrt(3/5)/2, .5, .5+math.sqrt(3/5)/2))
    w = edges.new_tensor((5/18, 4/9, 5/18))
    widths = edges[1:]-edges[:-1]
    tth = edges[:-1,None]+widths[:,None]*f
    x = 2*(tth-edges[0])/(edges[-1]-edges[0])-1
    p = torch.zeros_like(x)
    for c in reversed(spec.background_coefficients): p = p*x+c
    q = 4*math.pi/spec.true_wavelength_A*torch.sin(torch.deg2rad(tth/2))
    bg = (spec.background_level*p.clamp_min(0)
          + spec.halo_amplitude*torch.exp(-.5*((q-spec.halo_q)/spec.halo_sigma_q)**2)
          + spec.air_amplitude*torch.exp(-tth.clamp_min(0)/spec.air_decay_deg))
    if not torch.isfinite(bg).all(): raise ValueError('nonfinite background expectation')
    return widths*(bg*w).sum(-1)*spec.flux*spec.exposure
