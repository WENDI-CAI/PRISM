"""Photon counting, detector censoring and measured preprocessing.

Nonparalyzable dead time is represented by a mean-rate approximation followed by
Poisson counting, NOT an exact renewal-process count variance. Background
subtraction uses an independent simulated blank scan, preserving negative values.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import Tensor
from .contracts import InstrumentSpec, Observation


def _smooth_valid_runs(values, valid, bins):
    if bins == 1: return values
    result = values.clone()
 # Each contiguous valid segment is smoothed independently. Missing/saturated
 # bins never bridge otherwise disconnected measured regions.
    padded = torch.cat((valid.new_zeros(1), valid, valid.new_zeros(1))).to(torch.int8)
    changes = torch.diff(padded)
    starts = torch.nonzero(changes == 1).flatten().tolist()
    stops = torch.nonzero(changes == -1).flatten().tolist()
    kernel = values.new_ones(1,1,bins)
    for start, stop in zip(starts, stops):
        segment = values[start:stop][None,None]
        numerator = F.conv1d(segment,kernel,padding=bins//2)
        denominator = F.conv1d(torch.ones_like(segment),kernel,padding=bins//2)
        result[start:stop] = (numerator/denominator).flatten()
    return result


def observe(expected_signal_counts: Tensor, spec: InstrumentSpec,
            generator: torch.Generator | None,
            expected_background_counts: Tensor | None = None) -> Observation:
    """Observe already exposure-integrated sample/background photon expectations.

 An exposure of zero denotes no measurement: all bins are missing and no
 readout is synthesized. Positive-exposure readouts include dark and read noise.
 """
    mu = expected_signal_counts.to(dtype=torch.float64)
    edges = spec.edges(device=mu.device,dtype=mu.dtype)
    if mu.ndim != 1 or len(edges) != len(mu)+1 or not torch.isfinite(mu).all() or bool((mu<0).any()):
        raise ValueError('invalid expected sample photon counts')
    background = torch.zeros_like(mu) if expected_background_counts is None else expected_background_counts.to(mu)
    if background.shape != mu.shape or not torch.isfinite(background).all() or bool((background<0).any()):
        raise ValueError('invalid background photon counts')
    vals = (spec.exposure,spec.dark_rate,spec.read_noise_std,spec.dead_time_s,
            spec.spike_counts,spec.background_estimate_fraction)
    if any(not math.isfinite(x) or x < 0 for x in vals) or not math.isfinite(spec.gain) or spec.gain<=0:
        raise ValueError('invalid detector parameters')
    if not 0 <= spec.spike_probability <= 1: raise ValueError('invalid spike probability')
    if math.isnan(spec.saturation_counts) or spec.saturation_counts < 0: raise ValueError('invalid saturation')
    if int(spec.smoothing_bins) != spec.smoothing_bins or spec.smoothing_bins < 1 or spec.smoothing_bins % 2 != 1:
        raise ValueError('smoothing_bins must be positive and odd')
    processing = ['native_bin_poisson']
    if spec.dead_time_s: processing.append('nonparalyzable_mean_rate_poisson_approximation')
    if spec.read_noise_std: processing.append('independent_gaussian_read_noise')
    if spec.exposure == 0:
        z = torch.zeros_like(mu)
        missing = torch.ones_like(mu,dtype=torch.bool)
        public = spec.public_metadata()
        public['preprocessing'] = ('no_exposure',)
        return Observation(edges,z,~missing,missing,~missing,public,z.clone(),('no_exposure',)).validate()

    def electronics(expectation, spikes=False):
        expectation = expectation + spec.dark_rate*spec.exposure
        if spec.dead_time_s:
            expectation = expectation/(1+expectation*spec.dead_time_s/spec.exposure)
        value = torch.poisson(expectation,generator=generator)*spec.gain
        if spec.read_noise_std:
            value = value + spec.read_noise_std*torch.randn(mu.shape,device=mu.device,dtype=mu.dtype,generator=generator)
        if spikes and spec.spike_probability:
            hit = torch.rand(mu.shape,device=mu.device,dtype=mu.dtype,generator=generator) < spec.spike_probability
            value = value + hit*spec.spike_counts
        saturated = value >= spec.saturation_counts
        return value.clamp_max(spec.saturation_counts), saturated

    measured, saturated = electronics(mu+background, spikes=True)
    missing = torch.zeros_like(mu,dtype=torch.bool)
    for lo, hi in spec.missing_intervals_deg:
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError('invalid missing interval')
        missing |= (edges[:-1]<hi)&(edges[1:]>lo)
    raw = measured.clone()
    if spec.background_subtract:
        blank, blank_saturated = electronics(background)
        measured = measured-spec.background_estimate_fraction*blank
 # A censored blank cannot yield an ordinary background-subtracted value.
        missing |= blank_saturated
        processing.append('independent_blank_subtraction')
    saturated &= ~missing
    valid = ~(missing | saturated)
    if spec.smoothing_bins > 1:
        measured = _smooth_valid_runs(measured,valid,int(spec.smoothing_bins))
        processing.append('valid_segment_box_smoothing_correlated_noise')
    measured = torch.where(missing, torch.zeros_like(measured), measured)
    raw = torch.where(missing,torch.zeros_like(raw),raw)
    public = spec.public_metadata()
    public['preprocessing'] = tuple(processing)
    return Observation(edges,measured,valid,missing,saturated,public,raw,tuple(processing)).validate()
