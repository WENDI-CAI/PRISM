"""Bounded approximate native integration for opt-in predictor training.

The reference in :mod:`instrument` remains authoritative. This module uses a
fine uniform lattice, cubic interpolation of peak centers and log FWHM, and
full-tail Gaussian/Lorentz linear FFT convolutions. TCH mixing, asymmetric
two-piece profiles, true wavelengths, native bins, physical intensity scale,
and the reference two-point continuum quadrature are retained.

It changes numerical integration, not the sampled physical scene. It is not
bitwise equivalent to the reference. Accuracy is governed by explicit options
and checked separately against reference spectra. No peak tails are cropped
or renormalized at the observation window. Unsupported geometries, gradients,
or bounded resource overflows use the reference with observable diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Mapping

import torch
from torch import Tensor

from . import instrument as reference

FAST_INSTRUMENT_VERSION = "native-cubic-logfwhm-fulltail-fft-v1"


@dataclass(frozen=True)
class FastInstrumentConfig:
    min_fft_nodes: int = 4096
    oversample: int = 4
    min_samples_per_fwhm: float = 8.0
    max_oversample: int = 32
    log_width_step: float = 0.08
    max_width_groups: int = 192
    max_fft_bins: int = 1_048_576
    max_workspace_bytes: int = 2 * 1024**3


def resolve_fast_options(options=None) -> FastInstrumentConfig:
    if options is None:
        cfg = FastInstrumentConfig()
    elif isinstance(options, FastInstrumentConfig):
        cfg = options
    elif isinstance(options, Mapping):
        unknown = set(options) - {field.name for field in fields(FastInstrumentConfig)}
        if unknown:
            raise ValueError(f"unknown fast instrument options: {sorted(unknown)}")
        cfg = FastInstrumentConfig(**dict(options))
    else:
        raise TypeError("fast instrument options must be a mapping or FastInstrumentConfig")
    if isinstance(cfg.min_fft_nodes, bool) or not isinstance(cfg.min_fft_nodes, int) or cfg.min_fft_nodes < 0:
        raise ValueError("min_fft_nodes must be a nonnegative integer")
    for name in ("oversample", "max_oversample", "max_width_groups",
                 "max_fft_bins", "max_workspace_bytes"):
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("oversample", "max_oversample", "max_fft_bins"):
        value = getattr(cfg, name)
        if value & (value - 1):
            raise ValueError(f"{name} must be a power of two")
    if cfg.oversample > cfg.max_oversample:
        raise ValueError("oversample exceeds max_oversample")
    for name in ("min_samples_per_fwhm", "log_width_step"):
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if cfg.log_width_step > 0.25:
        raise ValueError("log_width_step exceeds the reviewed cubic interpolation range")
    return cfg


def _cubic_weights(t: Tensor) -> Tensor:
    """Cardinal cubic Lagrange weights on nodes -1, 0, 1, 2; sum is one."""
    return torch.stack((-t * (t - 1) * (t - 2) / 6,
                        (t + 1) * (t - 1) * (t - 2) / 2,
                        -(t + 1) * t * (t - 2) / 2,
                        (t + 1) * t * (t - 1) / 6), -1)


def _kernel_components(offsets, widths, h, asymmetry):
    """Exact fine-bin kernels at every possible source/output displacement."""
    left = offsets[None] * h
    right = left + h
    sigma = widths[:, None] / reference._FWHM_SIGMA
    gamma = widths[:, None] / 2
    sl, sr = 1 + asymmetry, 1 - asymmetry
    zero = torch.zeros((), device=left.device, dtype=left.dtype)
    left_stop = torch.minimum(right, zero).maximum(left)
    right_start = torch.maximum(left, zero).minimum(right)
    gaussian = (sl * reference._normal_interval(left, left_stop, zero, sigma * sl)
                + sr * reference._normal_interval(right_start, right, zero, sigma * sr))
    lorentz = (sl * reference._lorentz_interval(left, left_stop, zero, gamma * sl)
               + sr * reference._lorentz_interval(right_start, right, zero, gamma * sr))
    return torch.cat((gaussian, lorentz), 0)


def _integrate_fast_nodes(q, area, sigma_q, gamma_q, edges, spec, wavelength, cfg):
    out = torch.zeros_like(edges[:-1])
    allowed = (q >= 0) & (q * wavelength / (4 * math.pi) < 1) & (area != 0)
    q, area, sigma_q, gamma_q = (value[allowed] for value in (q, area, sigma_q, gamma_q))
    if not len(q):
        return out, {"method": "empty", "nodes": 0}

    def fallback(reason):
        return reference._integrate_nodes(q, area, sigma_q, gamma_q, edges, spec, wavelength), {
            "method": "reference", "fallback_reason": reason, "nodes": len(q)}

 # Fixed FFT setup dominates small peak lists; zero forces FFT for validation.
    if len(q) < cfg.min_fft_nodes:
        return fallback("small_workload")

 # Keep the exact reference geometric and instrument transformations.
    tth = torch.rad2deg(2 * torch.asin(q * wavelength / (4 * math.pi)))
    theta = torch.deg2rad(tth / 2)
    derivative = (2 * math.pi / wavelength) * torch.cos(theta) * math.pi / 180
    map_deriv = 1 + spec.displacement_ratio * torch.sin(theta) + 2 * spec.quadratic_shift_deg * tth / 90**2
    native_deriv = derivative / map_deriv
    g2 = spec.caglioti_U * torch.tan(theta)**2 + spec.caglioti_V * torch.tan(theta) + spec.caglioti_W
    if bool((g2 < -1e-12).any()):
        raise ValueError("Caglioti variance becomes negative")
    sigma = torch.sqrt((sigma_q / native_deriv)**2 + g2.clamp_min(0) / reference._FWHM_SIGMA**2)
    gamma = gamma_q / native_deriv + spec.lorentz_fwhm_deg / 2
    center = reference._calibrate(tth, spec)
    weight = area * (1 - spec.polarization * torch.sin(torch.deg2rad(tth))**2)
    g, l = reference._FWHM_SIGMA * sigma, 2 * gamma
    width = (g**5 + 2.69269*g**4*l + 2.42843*g**3*l**2
             + 4.47163*g**2*l**3 + .07842*g*l**4 + l**5).clamp_min(0)**.2
    ratio = torch.where(width > 0, l / width.clamp_min(1e-300), torch.zeros_like(width))
    eta = (1.36603*ratio - .47719*ratio**2 + .11116*ratio**3).clamp(0, 1)
    if not bool(torch.isfinite(width).all() & torch.isfinite(center).all() & torch.isfinite(weight).all()):
        return fallback("nonfinite_mapped_nodes")

 # Zero-width contributions are exact native-bin deltas, with half-open edges.
    delta = width == 0
    ndelta = int(delta.sum())
    if ndelta:
        pos = torch.searchsorted(edges, center[delta], right=True) - 1
        valid = (pos >= 0) & (pos < len(out))
        out.index_add_(0, pos[valid], weight[delta][valid])
    center, weight, width, eta = (value[~delta] for value in (center, weight, width, eta))
    if not len(center):
        return out, {"method": "exact_delta", "nodes": len(q), "deltas": ndelta}

    bin_h = float((edges[-1] - edges[0]) / len(out))
    min_f, max_f = float(width.min()), float(width.max())
 # Two-piece asymmetry compresses one half of every profile. Resolve that
 # narrow half, including when its center lies next to a native-bin edge.
    min_half_f = min_f * (1 - abs(spec.asymmetry))
    needed = max(cfg.oversample, math.ceil(cfg.min_samples_per_fwhm * bin_h / min_half_f))
    oversample = 1 << (needed - 1).bit_length()
    if oversample > cfg.max_oversample:
        value, audit = fallback("too_narrow")
        audit.update(min_fwhm=min_f, min_half_fwhm=min_half_f,
                     required_oversample=oversample)
        return value, audit
    h = bin_h / oversample

 # Both the source-center lattice and the entire output window fit in span.
 # nfft >= 2*span means every source/output displacement lies in the explicit
 # signed kernel. Circular aliases therefore cannot enter the output window.
    center_t = (center - edges[0]) / h
    grid_lo = min(math.floor(float(center_t.min())) - 1, 0)
    grid_hi = max(math.ceil(float(center_t.max())) + 2, len(out) * oversample)
    span = grid_hi - grid_lo + 1
    nfft = 1 << (2 * span - 1).bit_length()
    log_base = math.floor(math.log(min_f) / cfg.log_width_step) * cfg.log_width_step - cfg.log_width_step
    nwidth = math.ceil((math.log(max_f) - log_base) / cfg.log_width_step) + 3
    workspace = 192 * nwidth * nfft + 256 * len(center)
    if nfft > cfg.max_fft_bins:
        return fallback("fft_budget")
    if nwidth > cfg.max_width_groups:
        return fallback("width_budget")
    if workspace > cfg.max_workspace_bytes:
        return fallback("memory_budget")

    center_t = center_t - grid_lo
    ci = torch.floor(center_t).long()
    cw = _cubic_weights(center_t - ci)
    wt = (torch.log(width) - log_base) / cfg.log_width_step
    wi = torch.floor(wt).long()
    ww = _cubic_weights(wt - wi)
    histogram = torch.zeros((2 * nwidth, nfft), device=q.device, dtype=q.dtype)
    flat = histogram.reshape(-1)
    base_weights = torch.stack((weight * (1 - eta), weight * eta), 0)
 # Sixteen local interpolation combinations, independent of native-bin count.
    for j, offset_w in enumerate((-1, 0, 1, 2)):
        row = wi + offset_w
        for k, offset_c in enumerate((-1, 0, 1, 2)):
            column = ci + offset_c
            index = row * nfft + column
            value = base_weights * (ww[:, j] * cw[:, k])[None]
            flat.index_add_(0, index, value[0])
            flat.index_add_(0, index + nwidth * nfft, value[1])
    widths = torch.exp(log_base + torch.arange(nwidth, device=q.device, dtype=q.dtype) * cfg.log_width_step)
    offsets = torch.arange(nfft, device=q.device, dtype=q.dtype)
    offsets = torch.where(offsets < nfft // 2, offsets, offsets - nfft)
    kernels = _kernel_components(offsets, widths, h, spec.asymmetry)
    transformed = torch.fft.rfft(histogram) * torch.fft.rfft(kernels)
    combined = torch.fft.irfft(transformed.sum(0), n=nfft)
    start = -grid_lo
    fine = combined[start:start + len(out) * oversample]
    result = out + fine.reshape(len(out), oversample).sum(-1)
    if not bool(torch.isfinite(result).all()):
        return fallback("nonfinite_fft")
    min_value = float(result.min())
    magnitude = max(float(result.abs().max()), 1e-300)
    negative_mass = float((-result.clamp_max(0)).sum())
    positive_mass = max(float(result.clamp_min(0).sum()), 1e-300)
 # Clipping is limited to insignificant numerical undershoot. Material
 # negativity is a failed approximation and uses the exact integrator.
    if min_value < -2e-10 * magnitude or negative_mass > 2e-10 * positive_mass:
        return fallback("negative_fft")
    result = result.clamp_min(0)
    return result, {"method": "cubic_fft", "nodes": len(q), "deltas": ndelta,
        "oversample": oversample, "width_groups": nwidth, "fft_bins": nfft,
        "min_fwhm": min_f, "max_fwhm": max_f, "min_half_fwhm": min_half_f,
        "estimated_workspace_bytes": workspace, "minimum_before_clamp": min_value,
        "clipped_negative_mass": negative_mass}


def integrate_signal_fast(signal, spec, *, options=None, diagnostics=None):
    """Return native expected counts; diagnostics is an optional mutable dict.

 Numerical settings are explicit through FastInstrumentConfig. This function
 never modifies the signal, specification, or sampled random state.
 """
    cfg = resolve_fast_options(options)
    if diagnostics is not None:
        if not isinstance(diagnostics, dict):
            raise TypeError("diagnostics must be a dict")
        diagnostics.clear()
        diagnostics.update(version=FAST_INSTRUMENT_VERSION, options={
            field.name: getattr(cfg, field.name) for field in fields(cfg)})

    def finish(value, audit):
        if diagnostics is not None:
            diagnostics.update(audit)
        return value

    def fallback(reason):
        return finish(reference.integrate_signal(signal, spec), {
            "algorithm": "reference", "fallback_reason": reason,
            "fallback_count": 1, "fast_source_count": 0})

    if torch.is_grad_enabled() and any(
        torch.is_tensor(value) and value.requires_grad for value in signal.__dict__.values()
    ):
        return fallback("requires_grad")
    if torch.is_grad_enabled() and any(
        torch.is_tensor(value) and value.requires_grad for value in spec.__dict__.values()
    ):
        return fallback("requires_grad_spec")
    q = signal.q.to(dtype=torch.float64)
    edges = spec.edges(device=q.device, dtype=q.dtype)
    if torch.is_grad_enabled() and edges.requires_grad:
        return fallback("requires_grad_edges")
    reference._validate_spec(spec, edges)
    if q.ndim != 1 or len(q) < 2 or not bool(torch.isfinite(q).all()) or not bool((q[1:] > q[:-1]).all()):
        raise ValueError("scattering Q must be finite, increasing and have >=2 points")
    increments = edges[1:] - edges[:-1]
    if not torch.allclose(increments, increments[:1].expand_as(increments), rtol=1e-9, atol=1e-12):
        return fallback("nonuniform_edges")
    out = torch.zeros_like(edges[:-1])
    scale = spec.flux * spec.exposure * spec.sample_mass * spec.transmission
    if scale == 0:
        return finish(out, {"algorithm": "zero_scale", "sources": [],
                            "fallback_count": 0, "fast_source_count": 0})
    qs, areas, sigmas, gammas = [], [], [], []
    if signal.peak_q is not None:
        if signal.peak_area is None:
            raise ValueError("peak areas missing")
        pq, pa = (value.to(device=q.device, dtype=q.dtype).reshape(-1)
                  for value in (signal.peak_q, signal.peak_area))
        if len(pq) != len(pa) or not bool(torch.isfinite(pq).all() & torch.isfinite(pa).all()) or bool((pa < 0).any()):
            raise ValueError("invalid peak representation")
        sigma = torch.zeros_like(pq) if signal.gaussian_sigma_q is None else signal.gaussian_sigma_q.to(pq).expand_as(pq)
        gamma = torch.zeros_like(pq) if signal.lorentz_hwhm_q is None else signal.lorentz_hwhm_q.to(pq).expand_as(pq)
        if not bool(torch.isfinite(sigma).all() & torch.isfinite(gamma).all()) or bool((sigma < 0).any() | (gamma < 0).any()):
            raise ValueError("invalid intrinsic widths")
        qs.append(pq); areas.append(pa); sigmas.append(sigma); gammas.append(gamma)
        dense = signal.continuum_density
    else:
        dense = signal.density
        if dense is None:
            raise ValueError("dense scattering without Bragg peaks requires density")
        if signal.continuum_density is not None:
            raise ValueError("dense total may not have a second continuum")
    dense_exact = False
    if dense is not None:
        dense = dense.to(q)
        if dense.shape != q.shape or not bool(torch.isfinite(dense).all()) or bool((dense < -1e-10).any()):
            raise ValueError("invalid continuum density")
        dense = dense.clamp_min(0)
        if bool((dense != 0).any()):
            dense_exact = (spec.caglioti_U == spec.caglioti_V == spec.caglioti_W == spec.lorentz_fwhm_deg == 0)
            if not dense_exact:
                d = q[1:] - q[:-1]
                f = q.new_tensor((.5 - .5 / math.sqrt(3), .5 + .5 / math.sqrt(3)))
                nodes = (q[:-1, None] + d[:, None] * f).flatten()
                values = (dense[:-1, None] + (dense[1:] - dense[:-1])[:, None] * f).flatten()
                area = (d[:, None].expand(-1, 2) / 2).flatten() * values
                qs.append(nodes); areas.append(area)
                sigmas.append(torch.zeros_like(nodes)); gammas.append(torch.zeros_like(nodes))
    audits = []
    for wavelength, fraction in reference._source_components(spec):
        if qs:
            joined = (torch.cat(qs), torch.cat(areas), torch.cat(sigmas), torch.cat(gammas))
            allocation_failed = False
            try:
                value, audit = _integrate_fast_nodes(*joined, edges, spec, wavelength, cfg)
            except torch.cuda.OutOfMemoryError:
                allocation_failed = True
            if allocation_failed:
 # The failed call's temporaries have unwound before reference
 # execution; the source tensors remain unchanged.
                value = reference._integrate_nodes(*joined, edges, spec, wavelength)
                audit = {"method": "reference", "fallback_reason": "cuda_oom", "nodes": len(joined[0])}
            out += fraction * value
            audit["wavelength_A"] = wavelength
            audits.append(audit)
        if dense_exact:
            out += fraction * reference._integrate_continuum(q, dense, edges, spec, wavelength)
    return finish(out * scale, {
        "algorithm": FAST_INSTRUMENT_VERSION, "sources": audits,
        "native_bin_count": len(out), "dtype": "float64",
        "fallback_count": sum(row["method"] == "reference" for row in audits),
        "fast_source_count": sum(row["method"] == "cubic_fft" for row in audits),
        "tail_policy": "all source-output displacements; no window renormalization",
    })
