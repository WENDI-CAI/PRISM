"""Bounded exact reuse of private periodic-structure scattering invariants.

This cache belongs to observation simulation, never to differentiable candidate
feedback. It stores no broadened spectrum, instrument response, detector noise,
Biso attenuation or continuum: those depend on the current scene/Q grid.
Actual geometry/composition bytes, not a record ID, define identity. Mean strain,
coordinate/occupancy/H changes consequently cannot reuse stale structure factors.
Reflection membership/order and the scattering formula are preserved; changing
the support/chunk grouping can still change final floating-point rounding.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass,fields,replace
import hashlib,math
import numpy as np
import torch

CACHE_VERSION='private-bragg-invariants-v1'


@dataclass(frozen=True)
class PreparedBragg:
    lattice:torch.Tensor
    frac:torch.Tensor
    z:torch.Tensor
    occupancy:torch.Tensor
    nh_values:torch.Tensor
    coefficients:torch.Tensor
    hydrogen_coefficients:torch.Tensor
    reciprocal:torch.Tensor
    axes:torch.Tensor
    volume:torch.Tensor
    mass:float
    hkl:np.ndarray
    mult:np.ndarray
    enum_q:np.ndarray
    h:torch.Tensor
    multiplicity:torch.Tensor
    g:torch.Tensor
    qh:torch.Tensor
    f2:torch.Tensor
    support_q_max:float
    cache_status:str='uncached'
    computed_reflections:int=0
    reused_reflections:int=0

    def select(self,mask,q_max,status='hit'):
        index=np.flatnonzero(mask)
        if len(index)==len(self.hkl):
            return replace(self,support_q_max=float(q_max),cache_status=status,
                           computed_reflections=0,reused_reflections=len(index))
        take=torch.as_tensor(index,device=self.h.device,dtype=torch.long)
        changes={name:getattr(self,name).index_select(0,take) for name in ('h','multiplicity','g','qh','f2')}
        changes.update({name:np.ascontiguousarray(getattr(self,name)[index]) for name in ('hkl','mult','enum_q')})
        for name in ('hkl','mult','enum_q'):changes[name].setflags(write=False)
        return replace(self,**changes,support_q_max=float(q_max),cache_status=status,
                       computed_reflections=0,reused_reflections=len(index))

    @property
    def nbytes(self):
 # Conservative accounting; shared storage may be counted twice.
        return sum(value.numel()*value.element_size() if torch.is_tensor(value)
                   else value.nbytes if isinstance(value,np.ndarray) else 0
                   for value in (getattr(self,f.name) for f in fields(self)))


def _tensor_versions(prepared):
    return tuple((f.name,getattr(prepared,f.name)._version) for f in fields(prepared)
                 if torch.is_tensor(getattr(prepared,f.name)))


def _content_key(structure,device,dtype,config,namespace):
    digest=hashlib.sha256()
    digest.update(repr((CACHE_VERSION,namespace,str(device),str(dtype),
        int(config.max_index),int(config.max_candidate_hkl),int(config.max_reflections),int(config.q_chunk))).encode())
    for name in ('lattice','frac','atomic_numbers','hydrogen_counts','occupancy'):
        value=getattr(structure,name)
        digest.update(name.encode()+b':')
        if value is None:digest.update(b'none;');continue
        if not torch.is_tensor(value):raise TypeError('structure cache requires tensor physical fields')
        v=value.detach().to('cpu').contiguous()
        digest.update(repr((str(v.dtype),tuple(v.shape))).encode())
        digest.update(v.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _request_bounds(structure,q_max,config):
    from .scene import _numpy
    q_max=float(q_max)
    if not math.isfinite(q_max) or q_max<=0:raise ValueError('invalid Bragg cache Q support')
    if min(config.max_index,config.max_candidate_hkl,config.max_reflections,config.q_chunk)<1:
        raise ValueError('invalid Bragg cache computation budget')
    a=_numpy(structure.lattice,np.float64)
    if a.shape!=(3,3) or not np.isfinite(a).all() or np.linalg.det(a)<=0:
        raise ValueError('invalid Bragg cache lattice')
    limits=np.floor(q_max/(2*math.pi)*np.linalg.norm(a,axis=1))
    if np.any(limits>config.max_index):raise ValueError('candidate exceeds declared Miller-index budget')
    hmax=limits.astype(np.int64)
    box=math.prod(int(2*h+1) for h in hmax)
    if box>config.max_candidate_hkl:raise ValueError(f'candidate reflection box {box} exceeds budget {config.max_candidate_hkl}')
    return np.array(a,copy=True),hmax


def _codes(hkl,hmax):
 # This is the validated request box, not max_index cubed. Its size has
 # already passed the caller's bounding-box budget, so IDs remain bounded.
    sizes=2*hmax+1
    return ((hkl[:,0]+hmax[0])*int(sizes[1])*int(sizes[2])
            +(hkl[:,1]+hmax[1])*int(sizes[2])+hkl[:,2]+hmax[2])


def _build(structure,q_max,config,device,dtype,a_numpy,hmax,old=None,store_safe=False):
 # Lazy imports avoid a cycle when scattering.py integrates this module.
    from .scattering import (candidate_reflections,_prepare_bragg_coefficients,
                             _bragg_structure_factor_sq,_cuda_structure_factor_reducer)
    from .scene import mass_amu
    hkl,mult=candidate_reflections(structure.lattice,1,0.,float(q_max),
        config.max_reflections,config.max_index,max_cell_length_A=float('inf'),
        rotations=np.eye(3,dtype=np.int64)[None],translations24=np.zeros((1,3)),
        max_candidates=config.max_candidate_hkl)
    if old is None:
        a=structure.lattice.to(device=device,dtype=dtype)
        x=structure.frac.to(device=device,dtype=dtype)
        z=torch.as_tensor(structure.atomic_numbers,device=device,dtype=torch.long)
        occupancy=(torch.ones(len(z),device=device,dtype=dtype) if structure.occupancy is None
                   else structure.occupancy.to(device=device,dtype=dtype))
        nh=None if structure.hydrogen_counts is None else structure.hydrogen_counts.to(device=device,dtype=dtype)
        mass=mass_amu(z,nh,occupancy)
        if mass<=0:raise ValueError('phase contains no scattering mass')
        coeff,hcoeff,nh_values=_prepare_bragg_coefficients(z,torch.empty(0,device=device,dtype=dtype),nh)
        reciprocal=torch.linalg.inv(a).T;axes=torch.linalg.qr(a.T).Q.T;volume=torch.det(a)
    else:
        a,x,z,occupancy=old.lattice,old.frac,old.z,old.occupancy
        mass,coeff,hcoeff,nh_values=old.mass,old.coefficients,old.hydrogen_coefficients,old.nh_values
        reciprocal,axes,volume=old.reciprocal,old.axes,old.volume
    h=torch.as_tensor(hkl,device=device,dtype=dtype)
    g=h@reciprocal;qh=2*math.pi*g.norm(dim=-1)
    reducer=_cuda_structure_factor_reducer() if device.type=='cuda' else _bragg_structure_factor_sq
    known=np.zeros(len(hkl),dtype=bool);positions=np.zeros(len(hkl),dtype=np.int64)
    if old is not None and len(old.hkl) and len(hkl):
        old_codes=_codes(old.hkl,hmax);new_codes=_codes(hkl,hmax)
        positions=np.searchsorted(old_codes,new_codes)
        inside=positions<len(old_codes)
        known[inside]=old_codes[positions[inside]]==new_codes[inside]
    missing=np.flatnonzero(~known);reuse=np.flatnonzero(known)
    if old is None or not len(reuse):
        parts=[reducer(h[start:start+config.q_chunk],qh[start:start+config.q_chunk],x,occupancy,
                       coeff,hcoeff,nh_values) for start in range(0,len(h),config.q_chunk)]
        f2=torch.cat(parts) if parts else qh.new_zeros(0)
    else:
        missing_tensor=torch.as_tensor(missing,device=device,dtype=torch.long)
        mh=h.index_select(0,missing_tensor);mq=qh.index_select(0,missing_tensor)
        parts=[reducer(mh[start:start+config.q_chunk],mq[start:start+config.q_chunk],x,occupancy,
                       coeff,hcoeff,nh_values) for start in range(0,len(mh),config.q_chunk)]
        f2=qh.new_empty(len(qh))
        if parts:f2.index_copy_(0,missing_tensor,torch.cat(parts))
        destination=torch.as_tensor(reuse,device=device,dtype=torch.long)
        source=torch.as_tensor(positions[reuse],device=device,dtype=torch.long)
        f2.index_copy_(0,destination,old.f2.index_select(0,source))
    enum_q=2*np.pi*np.linalg.norm(hkl@np.linalg.inv(a_numpy).T,axis=1)
    values=dict(lattice=a,frac=x,z=z,occupancy=occupancy,nh_values=nh_values,
        coefficients=coeff,hydrogen_coefficients=hcoeff,reciprocal=reciprocal,
        axes=axes,volume=volume,mass=mass,
        hkl=np.array(hkl,copy=True),mult=np.array(mult,copy=True),enum_q=enum_q,
        h=h,multiplicity=torch.as_tensor(mult,device=device,dtype=dtype),g=g,qh=qh,f2=f2,
        support_q_max=float(q_max),cache_status='extended' if old is not None else 'miss',
        computed_reflections=len(missing),reused_reflections=len(reuse))
    if store_safe:
 # Input tensors may alias mutable user structures; cached copies must not.
        for name in ('lattice','frac','z','occupancy','nh_values','hydrogen_coefficients'):
            values[name]=values[name].detach().clone()
    for name in ('hkl','mult','enum_q'):values[name].setflags(write=False)
    return PreparedBragg(**values)


class BraggStructureCache:
    """Process-local LRU; only largest-seen supports, no future precomputation."""
    def __init__(self,max_bytes=256*1024*1024,max_entries=64,namespace=None):
        if not isinstance(max_bytes,int) or not isinstance(max_entries,int) or min(max_bytes,max_entries)<0:
            raise ValueError('cache bounds must be nonnegative integers')
        self.max_bytes=max_bytes;self.max_entries=max_entries;self.namespace=namespace
        self._entries=OrderedDict();self._bytes=0
        self._stats={k:0 for k in ('hits','misses','extensions','computed_reflections','reused_reflections',
                                  'evictions','oversize_skips','autograd_bypasses','mutated_output_invalidations')}
    def _namespace(self):
        if self.namespace is None:
            from .replay import implementation_digest
            self.namespace=implementation_digest()
        return self.namespace
    def clear(self,*,reset_stats=False):
        self._entries.clear();self._bytes=0
        if reset_stats:
            for key in self._stats:self._stats[key]=0
    def info(self):
        placements=sorted({(str(entry[0].h.device),str(entry[0].h.dtype)) for entry in self._entries.values()})
        return dict(self._stats,entries=len(self._entries),resident_bytes=self._bytes,
                    max_bytes=self.max_bytes,max_entries=self.max_entries,version=CACHE_VERSION,
                    namespace=self.namespace,placements=placements,scope='process-local')
    def prepare(self,structure,q_max,config,*,device=None,dtype=torch.float64):
        structure.validate()
        device=torch.device(device if device is not None else structure.lattice.device)
        if device.type=='cuda' and device.index is None:device=torch.device('cuda',torch.cuda.current_device())
        if dtype not in (torch.float32,torch.float64):raise ValueError('Bragg cache supports float32/float64 physics')
        a_numpy,hmax=_request_bounds(structure,q_max,config)
        differentiable=torch.is_grad_enabled() and any(torch.is_tensor(getattr(structure,k)) and getattr(structure,k).requires_grad
            for k in ('lattice','frac','atomic_numbers','hydrogen_counts','occupancy'))
        if differentiable:
            self._stats['autograd_bypasses']+=1
            return replace(_build(structure,q_max,config,device,dtype,a_numpy,hmax),cache_status='autograd_bypass')
        if not self.max_bytes or not self.max_entries:
            self._stats['misses']+=1
            with torch.inference_mode(False),torch.no_grad():
                result=_build(structure,q_max,config,device,dtype,a_numpy,hmax)
            self._stats['computed_reflections']+=result.computed_reflections
            return replace(result,cache_status='disabled')
        key=_content_key(structure,device,dtype,config,self._namespace())
        item=self._entries.get(key)
        if item is not None and _tensor_versions(item[0])!=item[1]:
            self._bytes-=item[0].nbytes;del self._entries[key];item=None
            self._stats['mutated_output_invalidations']+=1
        old=item[0] if item is not None else None
        if old is not None:self._entries.move_to_end(key)
        if old is not None and float(q_max)<=old.support_q_max:
            mask=((old.enum_q>1e-12)&(old.enum_q<=float(q_max)+1e-12)
                  &np.all(np.abs(old.hkl)<=hmax[None],axis=1))
            if int(mask.sum())>config.max_reflections:raise ValueError(f'candidate reflections exceed budget {config.max_reflections}')
            result=old.select(mask,q_max)
            self._stats['hits']+=1;self._stats['reused_reflections']+=len(result.hkl)
            return result
 # Normal tensors retain mutation counters even under a caller's inference mode.
        with torch.inference_mode(False),torch.no_grad():
            result=_build(structure,q_max,config,device,dtype,a_numpy,hmax,old,store_safe=True)
        self._stats['extensions' if old is not None else 'misses']+=1
        self._stats['computed_reflections']+=result.computed_reflections
        self._stats['reused_reflections']+=result.reused_reflections
        if self.max_entries==0 or self.max_bytes==0 or result.nbytes>self.max_bytes:
            self._stats['oversize_skips']+=1
            return result
        if key in self._entries:
            previous=self._entries.pop(key);self._bytes-=previous[0].nbytes
        while self._entries and (len(self._entries)>=self.max_entries or self._bytes+result.nbytes>self.max_bytes):
            _,removed=self._entries.popitem(last=False);self._bytes-=removed[0].nbytes;self._stats['evictions']+=1
        self._entries[key]=(result,_tensor_versions(result));self._bytes+=result.nbytes
        return result


_DEFAULT_CACHE=None

def configured_bragg_cache(config):
    """One process-local cache with the exact requested memory/entry bounds.

 A zero bound disables retention. Reconfiguration replaces the prior cache
 so a more conservative request cannot retain an earlier larger allocation.
 """
    global _DEFAULT_CACHE
    bounds=(getattr(config,'bragg_cache_bytes',0),getattr(config,'bragg_cache_entries',64))
    if _DEFAULT_CACHE is None or (_DEFAULT_CACHE.max_bytes,_DEFAULT_CACHE.max_entries)!=bounds:
        _DEFAULT_CACHE=BraggStructureCache(max_bytes=bounds[0],max_entries=bounds[1])
    return _DEFAULT_CACHE


def prepare_bragg_structure(structure,q_max,config,*,device=None,dtype=torch.float64,cache=None):
    return (configured_bragg_cache(config) if cache is None else cache).prepare(structure,q_max,config,device=device,dtype=dtype)
