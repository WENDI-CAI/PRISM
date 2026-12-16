"""End-to-end private scene -> public observation, without truth-side inputs."""
from __future__ import annotations
from dataclasses import asdict, fields, replace
from pathlib import Path
import hashlib
import json
import math
import os
import tempfile
import torch
from .contracts import (SimulationConfig, GridSpec, CrystalStructure, LatentScene,
                        InstrumentSpec, ScatteringOutput, SimulationResult,
                        Observation, SceneBatchMetadata, SIMULATION_VERSION)

class OfflineReplayRequired(RuntimeError):
    """An explicitly requested reference scene has no prepared replay."""


def resolve_config(value=None):
    if isinstance(value, SimulationConfig):
        cfg=value
    else:
        value=dict(value or {})
        unknown=set(value)-{f.name for f in fields(SimulationConfig)}
        if unknown: raise ValueError(f'unknown simulation fields: {sorted(unknown)}')
        if isinstance(value.get('grid'),dict): value['grid']=GridSpec(**value['grid'])
        cfg=SimulationConfig(**value)
    if cfg.version != SIMULATION_VERSION: raise ValueError('simulation version mismatch')
    from .contracts import Q_ADAPTER_VERSION
    if cfg.grid.version != Q_ADAPTER_VERSION:raise ValueError('Q adapter version mismatch')
    cfg.grid.edges()
    w=cfg.regime_weights
    if len(w)!=4 or any(not math.isfinite(x) or x<0 for x in w) or abs(sum(w)-1)>1e-8: raise ValueError('regime weights must be four probabilities summing to one')
    if not math.isfinite(cfg.high_fidelity_fraction) or not 0<=cfg.high_fidelity_fraction<=1 or cfg.curriculum_steps<0: raise ValueError('invalid simulation curriculum')
    names=('max_reflections','max_index','max_scatter_atoms','max_pair_evaluations','native_bins','max_candidate_hkl','pair_chunk','q_chunk','max_scattering_q_bins')
    if any(not isinstance(getattr(cfg,k),int) or isinstance(getattr(cfg,k),bool) or getattr(cfg,k)<1 for k in names): raise ValueError('invalid simulation budget')
    if not math.isfinite(cfg.scattering_q_margin) or cfg.scattering_q_margin<0:raise ValueError('invalid scattering Q margin')
    if not isinstance(cfg.bragg_grouped_continuum, bool):
        raise ValueError('bragg_grouped_continuum must be boolean')
    if cfg.instrument_backend not in ('reference', 'grouped_fft'):
        raise ValueError('unknown native instrument backend')
    if not isinstance(cfg.instrument_fast_options, dict):
        raise ValueError('instrument_fast_options must be a mapping')
    if cfg.instrument_backend == 'grouped_fft':
        from .instrument_fast import resolve_fast_options
        resolve_fast_options(cfg.instrument_fast_options)
    elif cfg.instrument_fast_options:
        raise ValueError('fast instrument options require grouped_fft backend')
    for name, minimum in (('bragg_cache_bytes', 0), ('bragg_cache_entries', 1)):
        value = getattr(cfg, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError('invalid Bragg cache capacity')
    return cfg


def _canonical(value, _memo=None):
 # Scope reuse to this single serialization. Repeated target/phase references
 # share the exact same value, but mutations between calls must be rehashed.
    memo = {} if _memo is None else _memo
    if torch.is_tensor(value):
        key = id(value)
        if key not in memo:
            x=value.detach().cpu().contiguous()
            memo[key]={'shape':list(x.shape),'dtype':str(x.dtype),'sha256':hashlib.sha256(x.numpy().tobytes()).hexdigest()}
        return memo[key]
    if hasattr(value,'__dataclass_fields__'):return {f.name:_canonical(getattr(value,f.name),memo) for f in fields(value)}
    if isinstance(value,dict):return {str(k):_canonical(v,memo) for k,v in sorted(value.items())}
    if isinstance(value,(tuple,list)):return [_canonical(v,memo) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return str(value)
    return value


def draw_scene_seeds(count, *, device, generator=None):
    """Queue the original scalar draws and collect their values in one copy.

 A vector randint is intentionally not used: on CUDA it consumes Philox
 differently from repeated scalar calls. Both the seed sequence and final
 generator state therefore match the established scalar-draw protocol.
 """
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError('scene seed count must be a nonnegative integer')
    if count == 0:
        return []
    return torch.stack([
        torch.randint(0,2**31-1,(),device=device,generator=generator)
        for _ in range(count)
    ]).cpu().tolist()


def scene_key(scene,spec,config):
 # This digest is private audit/cache identity and never enters the encoder.
    c=asdict(config);c.pop('replay_root',None);c.pop('require_debye_replay',None)
    from .replay import implementation_digest
    document={'implementation_sha256':implementation_digest(),'scene':_canonical(scene),'instrument':_canonical(spec),'simulation':_canonical(c),
              'contract':'radial-scattering-per-mass/native-bin-counts'}
    return hashlib.sha256(json.dumps(document,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def combine_scattering(signals, phases):
    if len(signals)!=len(phases) or not signals:raise ValueError('phase/signal mismatch')
    q=signals[0].q
    density=torch.zeros_like(q)
    density_deferred=False
    continuum=torch.zeros_like(q)
    peaks={name:[] for name in ('peak_q','peak_area','gaussian_sigma_q','lorentz_hwhm_q')}
    for signal,phase in zip(signals,phases):
        if signal.units!='radial_scattering_per_mass':raise ValueError('incompatible phase scattering units')
        if signal.q is not q and (signal.q.shape!=q.shape or not torch.allclose(signal.q,q)):raise ValueError('phase Q grids differ')
        weight=phase.mass_fraction*phase.absorption_factor
        if signal.peak_q is not None:
            if signal.density is None:
                density_deferred=True
            else:
                density=density+signal.density*weight
            for name in peaks:
                value=getattr(signal,name)
                if value is None: raise ValueError('incomplete Bragg peak representation')
                peaks[name].append(value*weight if name=='peak_area' else value)
            if signal.continuum_density is not None:continuum=continuum+signal.continuum_density*weight
        else:
            if signal.density is None:
                raise ValueError('dense scattering without Bragg peaks requires density')
            continuum=continuum+signal.density*weight
    has_peaks=bool(peaks['peak_q'])
    if not has_peaks:density=continuum
    elif density_deferred:density=None
    if density is not None and (not torch.isfinite(density).all() or bool((density< -1e-9).any())):
        raise ValueError('invalid combined scattering')
    return ScatteringOutput(q=q,density=density,backend='mixture',
        **{k:torch.cat(v) if v else None for k,v in peaks.items()},
        continuum_density=continuum if has_peaks else None,
        audit={'phase_count':len(phases),'mass_fractions':[p.mass_fraction for p in phases],
               'normalization':'none; common per-mass scale'})


def _store_replay(path,key,result):
    path.parent.mkdir(parents=True,exist_ok=True)
    o=result.observation
    payload={'schema':'prism.replay','key':key,'observation':{
        k:(v.detach().cpu() if torch.is_tensor(v) else v) for k,v in o.__dict__.items()},
        'audit':result.audit,'provenance':result.provenance}
    fd,tmp=tempfile.mkstemp(prefix='.scene-',suffix='.pt',dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload,tmp);os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def _load_replay(path,key,scene,device):
    payload=torch.load(path,map_location=device,weights_only=True)
    from .replay import validate_payload_provenance
    provenance=validate_payload_provenance(payload,key,scene.target.structure)
    if provenance.get('target_semantics')!=scene.target.kind or provenance.get('target_transform')!=scene.provenance.get('target_transform','identity'):
        raise ValueError('replay target semantics mismatch')
    obs=Observation(**payload['observation']).validate()
    return SimulationResult(obs,scene.target,payload['audit'],dict(provenance,replayed=True))


def render_scene(scene:LatentScene,spec:InstrumentSpec,config=None,*,reference_compute=False,device=None):
    from .scattering import scatter_phase
    from .instrument import integrate_signal,expected_background_counts
    from .detector import observe
    cfg=resolve_config(config);scene.validate()
    key=scene_key(scene,spec,cfg)
 # CPU-resident private structures avoid GPU -> CPU round trips during
 # validation, identity hashing, discrete reflection enumeration and masses.
 # Device is an execution choice only; it never enters scene identity.
    device=torch.device(scene.phases[0].structure.lattice.device if device is None else device)
    debye=any(p.backend=='debye' for p in scene.phases)
    replay=Path(cfg.replay_root).expanduser()/f'{key}.pt' if cfg.replay_root else None
    if replay is not None and replay.is_file():return _load_replay(replay,key,scene,device)
    if debye and cfg.require_debye_replay and not reference_compute:
        raise OfflineReplayRequired(f'High-fidelity scene {key} requires prepared replay; run bounded reference preparation first')
 # Native observation physics uses TRUE wavelength(s), independently of the
 # model grid and of the reported wavelength used by the public adapter.
    edges=spec.edges(device=device,dtype=torch.float64)
    wavelengths=[spec.true_wavelength_A]
    if spec.secondary_wavelength_A and spec.secondary_ratio>0:wavelengths.append(spec.secondary_wavelength_A)
    native_q=[4*math.pi*torch.sin(torch.deg2rad(edges)/2)/wave for wave in wavelengths]
    lo=max(1e-4,min(float(x.min()) for x in native_q)-cfg.scattering_q_margin)
    hi=max(float(x.max()) for x in native_q)+cfg.scattering_q_margin
    dq=(cfg.grid.q_max-cfg.grid.q_min)/cfg.grid.n_bins
    nq=max(16,math.ceil((hi-lo)/dq)+1)
    if nq>cfg.max_scattering_q_bins:
        raise ValueError("native scattering Q coverage exceeds configured budget; prepare a bounded offline scene")
    q=torch.linspace(lo,hi,nq,device=device,dtype=torch.float64)
    signals=[]
    for phase_index,phase in enumerate(scene.phases):
        raw=f'{cfg.seed}:{scene.seed}:{phase_index}:microstructure'.encode()
        phase_seed=int.from_bytes(hashlib.sha256(raw).digest()[:8],'big')%(2**32)
 # Native integration reads complete peaks + continuum; do not build an
 # unused O(reflections * Q-bins) sampled Bragg curve. Public scatter_phase
 # callers still materialize it by default, and total_density is lazy-aware.
        signals.append(scatter_phase(phase,q,replace(cfg,seed=phase_seed),
                                     materialize_bragg_density=False))
    combined=combine_scattering(signals,scene.phases)
    integration_diagnostics = []
    def integrate_current(signal):
        if cfg.instrument_backend == 'reference':
            return integrate_signal(signal, spec)
        from .instrument_fast import integrate_signal_fast
        diagnostics = {}
        value = integrate_signal_fast(signal, spec, options=cfg.instrument_fast_options,
                                      diagnostics=diagnostics)
        integration_diagnostics.append(diagnostics)
        return value
    expected=integrate_current(combined)
    background=expected_background_counts(spec,device=expected.device,dtype=expected.dtype)
    generator=torch.Generator(device=expected.device).manual_seed(int(scene.seed)^0x5C31)
    obs=observe(expected,spec,generator=generator,expected_background_counts=background).validate()
    target_expected=expected if all(p.is_target for p in scene.phases) else sum(
        integrate_current(s)*p.mass_fraction*p.absorption_factor
        for s,p in zip(signals,scene.phases) if p.is_target)
    if not torch.is_tensor(target_expected):target_expected=torch.zeros_like(expected)
    usable=obs.valid.to(expected.dtype)
    f=spec.background_estimate_fraction if spec.background_subtract else 0.
    dark=spec.dark_rate*spec.exposure
    variance=expected+background+dark+f*f*(background+dark)
 # Audit reductions remain exact, but one host transfer replaces ten scalar
 # reads. Keep the original reduction dtypes and Python arithmetic below.
    metrics = torch.stack([
        expected.sum(), target_expected.sum(), background.sum(),
        (target_expected*usable).sum(), (variance*usable).sum(), usable.sum(),
        obs.saturated.any().to(expected.dtype), obs.valid.any().to(expected.dtype),
        obs.saturated.float().mean().to(expected.dtype),
        obs.missing.float().mean().to(expected.dtype),
    ]).cpu().tolist()
    (all_counts,target_counts,background_counts,usable_target,usable_variance,
     usable_count,any_saturated,any_valid,saturated_fraction,missing_fraction)=metrics
    usable_variance+=usable_count*(spec.read_noise_std/max(spec.gain,1e-12))**2*(1+f*f)
    nonlinear=spec.dead_time_s>0 or bool(any_saturated) or spec.smoothing_bins>1
    detectability=0. if not bool(any_valid) else (None if nonlinear else usable_target/math.sqrt(max(usable_variance,1e-12)))
    audit={'regime':scene.regime,'target_present':scene.target.target_present,
           'label_valid':scene.target.label_valid,'ambiguous':scene.target.ambiguous,
           'target_expected_counts':target_counts,'total_sample_expected_counts':all_counts,
           'background_expected_counts':background_counts,'target_detectability_proxy':detectability,
           'target_usable_expected_counts':usable_target,
           'detectability_note':('nonlinear/correlated/censored detector requires calibration' if nonlinear else 'usable-bin count proxy including independent blank variance; not identifiability'),
           'structure_identifiability_proxy':None,'structure_identifiability_note':'requires explicit competitor set',
           'saturated_fraction':saturated_fraction,'missing_fraction':missing_fraction,
           'backends':[s.backend for s in signals],'scattering':[s.audit for s in signals],
           'phase_count':len(scene.phases),'mass_fractions':[p.mass_fraction for p in scene.phases],
           'native_bin_count':len(expected),'scattering_q_support':[lo,hi],
           'reflection_support_policy':'native true-source Q extent plus declared finite margin; boundary-convergence calibration required',
           'scattering_q_margin':cfg.scattering_q_margin,'scattering_q_bins':nq,
           'instrument_integration': {'backend': cfg.instrument_backend,
                                      'calls': integration_diagnostics}}
    from .replay import implementation_digest
    from .contracts import Q_ADAPTER_VERSION
    target=scene.target.structure
    identity={'id':target.record_id,'digest':target.chemical_record_digest,'split':target.split,'family_id':target.family_id} if target is not None else {}
    provenance={'implementation_sha256':implementation_digest(),'q_adapter_version':Q_ADAPTER_VERSION,'record_identity':identity,
                'target_transform':scene.provenance.get('target_transform','identity'),'version':SIMULATION_VERSION,'scene_key':key,'seed':scene.seed,'replayed':False,
                'reference_compute':bool(reference_compute),'config':_canonical(cfg),
                'scene_provenance':scene.provenance,'target_semantics':scene.target.kind,
                'forward_scale':'radial_scattering_per_mass; no phase max normalization'}
    result=SimulationResult(obs,scene.target,audit,provenance)
    if replay is not None and reference_compute:_store_replay(replay,key,result)
    return result


def structures_from_batch(batch,batch_info=None):
    result=[]
    if batch_info is not None and not isinstance(batch_info,SceneBatchMetadata):raise TypeError(' requires SceneBatchMetadata, not legacy diffraction sticks')
    for i in range(batch.batch_size):
        mask=batch.atom_valid[i];n=int(mask.sum());em=batch.edge_batch==i
        ops=batch.op_valid[i]
        nh=batch.atom_nh_count[i,mask]
        nh_known=batch.atom_nh_count_known[i,mask]
        charge=getattr(batch,'atom_formal_charge',None);known=getattr(batch,'atom_formal_charge_known',None)
        bt=getattr(batch,'edge_bond_type',None);bk=getattr(batch,'edge_bond_type_known',None)
        record_id=str(batch.ids[i])
        s=CrystalStructure(atomic_numbers=batch.atom_z[i,mask].detach(),frac=batch.ref_frac[i,mask].detach(),
            lattice=batch.lattice[i].detach(),spacegroup=int(batch.sg[i]),
            ops_rot=batch.rot[i,ops].detach(),ops_trans24=(batch.trans[i,ops]*24).round().long().detach(),
            hydrogen_counts=torch.where(nh_known,nh,torch.zeros_like(nh)).detach(),
            edge_index=torch.stack((batch.edge_src[em],batch.edge_dst[em])).detach(),edge_shift=batch.edge_shift[em].detach(),
            formal_charges=charge[i,mask].detach() if charge is not None else None,
            formal_charge_known=known[i,mask].detach() if known is not None else None,
            bond_types=bt[em].detach() if bt is not None else None,bond_type_known=bk[em].detach() if bk is not None else None,
            record_id=record_id,family_id=batch_info.family_ids[i] if batch_info else record_id,
            split=batch_info.splits[i] if batch_info else 'train',
            chemical_record_digest=batch_info.record_digests[i] if batch_info else '')
        result.append(s.validate())
    return result


def generate_observation(batch,simulation=None,step=0,generator=None,batch_info=None,*,device=None):
    from .sampling import sample_scene
    cfg=resolve_config(simulation)
 # Supply the actual CPU model batch before its device transfer to keep
 # private preparation on the host. No independently supplied structure list
 # can silently disagree with the supervised coordinates/chemical identity.
    structures=structures_from_batch(batch,batch_info)
    output_device=torch.device(batch.lattice.device if device is None else device)
    seeds=draw_scene_seeds(len(structures),device=output_device,generator=generator)
    result=[]
    for i,(structure,seed) in enumerate(zip(structures,seeds)):
        pool=tuple(s for j,s in enumerate(structures) if j!=i and s.split==structure.split and s.family_id!=structure.family_id)
        if batch_info and batch_info.replay_files and batch_info.replay_files[i]:
            from .replay import load_scheduled_replay
            result.append(load_scheduled_replay(batch_info.replay_files[i],batch_info.replay_sha256[i],
                          batch_info.replay_keys[i],structure,cfg))
            continue
 # The frozen dataset schedule owns fidelity selection when present;
 # it substitutes observations, preserving every structure's weight.
        physical_cfg=replace(cfg,high_fidelity_fraction=0.) if batch_info and batch_info.scheduled_replay else cfg
        scene,spec=sample_scene(structure,physical_cfg,seed=seed,step=step,validation=structure.split!='train',phase_pool=pool)
        if not scene.target.label_valid or not scene.target.target_present or scene.target.ambiguous:
            raise ValueError('invalid/absent/ambiguous target cannot enter ordinary flow training')
        result.append(render_scene(scene,spec,cfg,device=output_device))
    return result
