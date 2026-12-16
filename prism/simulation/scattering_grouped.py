"""Exact species grouping of independent thermal/site-occupancy continuum.

Only atoms with identical (neutral element, exact implicit H count) amplitudes
share a group. This rearranges the original finite sum without changing its
physical terms. It introduces no approximation, cutoff or persistent cache.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch


@dataclass(frozen=True)
class ContinuumSpecies:
    atomic_numbers: np.ndarray
    hydrogen_counts: np.ndarray
    static_weight: np.ndarray
    thermal_weight: np.ndarray
    atom_count: int

    @property
    def species_count(self):
        return len(self.atomic_numbers)


def _host_array(value, dtype):
    if torch.is_tensor(value):
        return value.detach().to(device='cpu', dtype=dtype).contiguous().numpy()
    return torch.as_tensor(value, dtype=dtype).numpy()


def prepare_continuum_species(structure, dtype=torch.float64):
    """Group exact target-dtype amplitudes; input geometry/IDs are irrelevant."""
    if dtype not in (torch.float32,torch.float64):
        raise ValueError('grouped continuum supports float32/float64 physics')
    raw_z=_host_array(structure.atomic_numbers,torch.float64)
    if raw_z.ndim!=1 or len(raw_z)==0 or not np.isfinite(raw_z).all() or not np.equal(raw_z,np.round(raw_z)).all() or np.any((raw_z<1)|(raw_z>118)):
        raise ValueError('invalid atomic numbers')
    z=raw_z.astype(np.int64)
    nh=(np.zeros(len(z),dtype=np.float32 if dtype==torch.float32 else np.float64)
        if structure.hydrogen_counts is None else _host_array(structure.hydrogen_counts,dtype))
    p=(np.ones(len(z),dtype=np.float32 if dtype==torch.float32 else np.float64)
       if structure.occupancy is None else _host_array(structure.occupancy,dtype))
    if nh.shape!=z.shape or not np.isfinite(nh).all() or np.any(nh<0):
        raise ValueError('invalid implicit hydrogen counts')
    if p.shape!=z.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('invalid occupancy')
 # Structured keys retain exact floating-point NH values. In particular,
 # noninteger/H>4 values are never rounded or assigned model embedding bins.
    keys=np.empty(len(z),dtype=[('z','<i8'),('nh',nh.dtype)])
    keys['z']=z;keys['nh']=nh
    groups,inverse=np.unique(keys,return_inverse=True)
 # p-p²*DW == p*(1-p)+p²*(1-DW). Compute DW with the original exp,
 # so fully occupied sites remain exactly zero when exp rounds to one.
    static=np.bincount(inverse,weights=p*(1-p),minlength=len(groups))
    thermal=np.bincount(inverse,weights=p*p,minlength=len(groups))
    return ContinuumSpecies(groups['z'].copy(),groups['nh'].copy(),static,thermal,len(z))


def dense_bragg_continuum(structure,q,biso_A2,mass):
    """The original expression, retained for differentiable p/NH inputs."""
    from .scattering import atomic_form_factors
    z=structure.atomic_numbers
    nh=structure.hydrogen_counts
    p=(torch.ones(len(z),device=q.device,dtype=q.dtype) if structure.occupancy is None
       else structure.occupancy.to(device=q.device,dtype=q.dtype))
    factors=atomic_form_factors(z,q,nh)
    dw=torch.exp(-2*biso_A2*(q/(4*math.pi)).square())
    return (factors.square()*(p[None]-p[None].square()*dw[:,None])).sum(-1)/mass


def grouped_bragg_continuum(structure,q,biso_A2,mass):
    """Return the original continuum with Q×species amplitude evaluation.

 Original CPU physical inputs avoid device-to-host grouping copies.
 Occupancy/NH gradients use the unchanged dense formula; Q and Biso gradients
 remain available on the grouped path because grouping does not depend on Q/B.
 No expm1 substitution is made, including at extremely small Biso.
 """
    from .scattering import atomic_form_factors
    if q.ndim!=1 or q.dtype not in (torch.float32,torch.float64):
        raise ValueError('invalid grouped-continuum Q vector')
    if torch.is_grad_enabled() and any(torch.is_tensor(value) and value.requires_grad
            for value in (structure.occupancy,structure.hydrogen_counts)):
        return dense_bragg_continuum(structure,q,biso_A2,mass)
    groups=prepare_continuum_species(structure,q.dtype)
    z=torch.as_tensor(groups.atomic_numbers,device=q.device,dtype=torch.long)
    nh=torch.as_tensor(groups.hydrogen_counts,device=q.device,dtype=q.dtype)
    static=torch.as_tensor(groups.static_weight,device=q.device,dtype=q.dtype)
    thermal=torch.as_tensor(groups.thermal_weight,device=q.device,dtype=q.dtype)
    factors=atomic_form_factors(z,q,nh)
    dw=torch.exp(-2*biso_A2*(q/(4*math.pi)).square())
    weights=static[None]+thermal[None]*(1-dw[:,None])
    return (factors.square()*weights).sum(-1)/mass
