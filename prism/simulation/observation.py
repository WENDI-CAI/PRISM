"""Public-only conservative native-counts to Q adapter.

A source bin is a uniform density over its REPORTED Q interval. Exact overlap
fractions redistribute its integrated counts without filling missing gaps or
renormalizing partial coverage. This is conservative rebinning; splitting bins
correlates neighboring Q values. No deconvolution or true-wavelength correction
is implied. Intensity is counts/(A^-1); the encoder channel is signed asinh.
"""
from __future__ import annotations
import math
import torch
from torch import Tensor
from .contracts import GridSpec, ModelObservation, Observation


def conservative_rebin(source_edges: Tensor, target_edges: Tensor, counts: Tensor):
    """Return target integrated counts plus an overlap ledger (src,dst,width)."""
    source_edges = source_edges.to(dtype=torch.float64)
    target_edges = target_edges.to(device=source_edges.device,dtype=source_edges.dtype)
    counts = counts.to(source_edges)
    if source_edges.ndim != 1 or target_edges.ndim != 1 or len(source_edges)!=len(counts)+1:
        raise ValueError('invalid rebin shape')
    if not torch.isfinite(source_edges).all() or not torch.isfinite(target_edges).all() or not torch.isfinite(counts).all():
        raise ValueError('nonfinite rebin input')
    if not bool((source_edges[1:] > source_edges[:-1]).all()) or not bool((target_edges[1:] > target_edges[:-1]).all()):
        raise ValueError('rebin edges must increase')
    merged = torch.sort(torch.cat((source_edges,target_edges))).values
    widths = merged[1:]-merged[:-1]
    mid = (merged[1:]+merged[:-1])/2
    source = torch.searchsorted(source_edges,mid,right=True)-1
    target = torch.searchsorted(target_edges,mid,right=True)-1
    keep = (widths>0)&(source>=0)&(source<len(counts))&(target>=0)&(target<len(target_edges)-1)
    source,target,widths = source[keep],target[keep],widths[keep]
    output = counts.new_zeros(len(target_edges)-1)
    output.scatter_add_(0,target,counts[source]*widths/(source_edges[1:]-source_edges[:-1])[source])
    return output,(source,target,widths)


def adapt_observation(obs: Observation, grid: GridSpec) -> ModelObservation:
    obs.validate()
    if obs.public_metadata.get('coordinate') != 'two_theta_deg':
        raise ValueError('only public native two-theta coordinates are supported')
    if obs.public_metadata.get('intensity_kind') != 'bin_counts':
        raise ValueError('adapter requires integrated native bin_counts')
    wavelength = obs.public_metadata.get('wavelength_A')
    if not isinstance(wavelength,(float,int)) or not math.isfinite(wavelength) or wavelength <= 0:
        raise ValueError('positive reported wavelength is required')
    angles = obs.native_bin_edges.to(dtype=torch.float64)
    if float(angles[0]) < 0 or float(angles[-1]) > 180:
        raise ValueError('reported detector bins must lie in [0,180] degrees')
    source_edges = 4*math.pi/wavelength*torch.sin(torch.deg2rad(angles/2))
    target_edges = grid.edges(device=angles.device,dtype=angles.dtype)
    usable = obs.valid | obs.saturated
    source_counts = torch.where(usable,obs.intensity,torch.zeros_like(obs.intensity)).to(angles)
    counts,(source,target,widths) = conservative_rebin(source_edges,target_edges,source_counts)
    target_width = target_edges[1:]-target_edges[:-1]

    def fraction(mask):
        value = target_width.new_zeros(len(target_width))
        value.scatter_add_(0,target,widths*mask[source].to(widths))
        return (value/target_width).clamp(0,1)
    coverage = fraction(torch.ones_like(obs.valid))
    valid = fraction(obs.valid)
    saturated = fraction(obs.saturated)
    density = counts/target_width
 # Scale may only use visible valid, noncensored observations. Latent means,
 # raw_counts, target contribution, true wavelength and private SNR are unused.
    intersects = (source_edges[:-1]<target_edges[-1])&(source_edges[1:]>target_edges[0])
    scale_values = (obs.intensity.to(angles)/(source_edges[1:]-source_edges[:-1])).abs()[obs.valid&intersects]
    scale = float(torch.quantile(scale_values,.75)) if scale_values.numel() else 1.
    if not math.isfinite(scale) or scale <= 0: scale = 1.
    encoded = torch.asinh(density/scale)
    channels = torch.stack((encoded,valid,saturated,coverage)).float()
    if not torch.isfinite(channels).all(): raise ValueError('nonfinite model observation')
    return ModelObservation(channels,grid,density,coverage,valid,saturated,scale)
