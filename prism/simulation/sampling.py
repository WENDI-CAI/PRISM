"""Deterministic mechanism-based scene sampling, with no material recipes.

All numeric ranges here are provisional proposal defaults, not an independently
calibrated experimental distribution. Validation is invariant to training step.
High-fidelity selection has its own RNG stream and does not change physical
scene parameters. Requested reference scenes retain their physical dimensions;
the engine is responsible for replay/offline/budget policy, never silent shrink.
Uniform mean strain is not sampled here. The microstrain component is explicitly
zero-mean; scene.apply_mean_strain_to_scene handles a changed periodic target.
"""
from __future__ import annotations
from dataclasses import replace
import hashlib
import math
import random
import torch
from .contracts import (CrystalStructure, InstrumentSpec, LatentScene, Microstructure,
                        Phase, SimulationConfig, Target)

REGIMES = ('common','single_tail','joint_tails','near_no_information')
MECHANISMS = ('counts','background','resolution','coherence','coverage','calibration','texture','detector','mixture')


def _seed(*items):
    return int.from_bytes(hashlib.sha256('|'.join(str(x) for x in items).encode()).digest()[:8],'big') % (2**63-1)


def _log(rng,a,b):
    return math.exp(rng.uniform(math.log(a),math.log(b)))


def _regime_weights(config,step,validation):
    weights = tuple(float(x) for x in config.regime_weights)
    if len(weights)!=4 or any(not math.isfinite(x) or x<0 for x in weights) or sum(weights)<=0:
        raise ValueError('invalid regime weights')
    total = sum(weights)
    weights = tuple(x/total for x in weights)
    fraction = 1. if validation or config.curriculum_steps<=0 else min(1.,max(0.,step/config.curriculum_steps))
    initial = (.85,.15,0.,0.)
    return tuple((1-fraction)*a+fraction*b for a,b in zip(initial,weights)),fraction


def sample_scene(structure: CrystalStructure, config: SimulationConfig, seed: int,
                 step: int, validation: bool=False, phase_pool=()):
    structure.validate()
    if not 0 <= config.high_fidelity_fraction <= 1: raise ValueError('invalid high fidelity fraction')
    if config.native_bins < 16: raise ValueError('too few native bins')
    base = _seed(config.seed,seed,structure.record_id,structure.split,'val' if validation else step)
    rng = random.Random(_seed(base,'physical'))
    fidelity_rng = random.Random(_seed(base,'fidelity'))
    weights,curriculum = _regime_weights(config,step,validation)
    u,acc = rng.random(),0.
    regime = REGIMES[-1]
    for name,weight in zip(REGIMES,weights):
        acc += weight
        if u < acc:
            regime=name
            break
    pool = [s for s in phase_pool if s.split==structure.split and s is not structure
            and (not structure.record_id or s.record_id != structure.record_id)]
    if config.phase_pool_required and not pool: raise ValueError('same-split phase pool is required')
    mechanisms = tuple(m for m in MECHANISMS if m!='mixture' or pool)
    tails = ()
    if regime=='single_tail': tails=(rng.choice(mechanisms),)
    elif regime=='joint_tails': tails=tuple(rng.sample(mechanisms,rng.choice((2,3))))

    wavelength = rng.choice((1.540598,.71073,1.0))
    source_doublet = wavelength==1.540598 and rng.random()<.3
    spec = InstrumentSpec(
        true_wavelength_A=wavelength,
        reported_wavelength_A=wavelength*(1+rng.gauss(0,2e-5)),
        secondary_wavelength_A=wavelength*1.00249 if source_doublet else None,
        secondary_ratio=.5 if source_doublet else 0.,
        tth_min_deg=rng.uniform(.3,2.),tth_max_deg=rng.uniform(75,110),
        n_bins=config.native_bins,
        caglioti_U=_log(rng,.0001,.005),caglioti_V=0.,caglioti_W=_log(rng,.0002,.004),
        lorentz_fwhm_deg=_log(rng,.001,.025),asymmetry=rng.uniform(-.08,.08),
        zero_shift_deg=rng.gauss(0,.008),displacement_ratio=rng.gauss(0,1e-5),
        polarization=rng.uniform(.35,.65),transmission=rng.uniform(.5,1.),
        exposure=_log(rng,.2,20),flux=_log(rng,1e3,1e5),sample_mass=_log(rng,.05,3),
        background_level=_log(rng,1e-4,5e-3),
        background_coefficients=(1.,rng.uniform(-.2,.2),rng.uniform(0,.15)),
        halo_amplitude=_log(rng,1e-5,1e-3),halo_q=rng.uniform(.5,3.5),
        halo_sigma_q=rng.uniform(.15,.8),air_amplitude=_log(rng,1e-5,.001),
        dark_rate=_log(rng,.001,.1),gain=rng.uniform(.8,1.2),
        read_noise_std=rng.uniform(0,1.5),
        background_subtract=rng.random()<.2,
        background_estimate_fraction=rng.uniform(.9,1.1),
        smoothing_bins=3 if rng.random()<.1 else 1)
    domain = _log(rng,300,10000)
    micro = Microstructure(
        domain_lengths_A=tuple(domain*math.exp(rng.gauss(0,.2)) for _ in range(3)),
        microstrain=tuple(rng.uniform(0,.001) for _ in range(3)),
        biso_A2=rng.uniform(.2,4.),
        texture_r=1. if rng.random()<.75 else rng.uniform(.85,1.2),
        texture_axis_hkl=rng.choice(((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))),
        mechanism_id='periodic_reference_zero_mean_microstructure')
    for mechanism in tails:
        if mechanism=='counts':
            spec=replace(spec,exposure=_log(rng,1e-4,.05),sample_mass=_log(rng,1e-4,.03))
        elif mechanism=='background':
            spec=replace(spec,background_level=spec.background_level*_log(rng,30,1000),
                         halo_amplitude=_log(rng,.05,2.),air_amplitude=_log(rng,.02,1.))
        elif mechanism=='resolution':
            spec=replace(spec,caglioti_W=_log(rng,.1,1.8)**2,caglioti_U=_log(rng,.01,.4),
                         lorentz_fwhm_deg=_log(rng,.05,1.5),asymmetry=rng.uniform(-.65,.65))
        elif mechanism=='coherence':
            length=_log(rng,8,100)
            micro=replace(micro,domain_lengths_A=tuple(length*_log(rng,.4,2.5) for _ in range(3)),
                          microstrain=tuple(_log(rng,.005,.05) for _ in range(3)))
        elif mechanism=='coverage':
            lo=rng.uniform(1,65)
            spec=replace(spec,tth_min_deg=lo,tth_max_deg=lo+rng.uniform(8,25),
                         missing_intervals_deg=((lo+2,lo+4),) if rng.random()<.4 else ())
        elif mechanism=='calibration':
            spec=replace(spec,zero_shift_deg=rng.uniform(-1.5,1.5),
                         displacement_ratio=rng.uniform(-.005,.005),
                         quadratic_shift_deg=rng.uniform(-.4,.4),
                         reported_wavelength_A=wavelength*(1+rng.uniform(-.03,.03)))
        elif mechanism=='texture':
            micro=replace(micro,texture_r=_log(rng,.08,.35) if rng.random()<.5 else _log(rng,3,10))
        elif mechanism=='detector':
            spec=replace(spec,saturation_counts=_log(rng,20,2000),read_noise_std=_log(rng,5,100),
                         dark_rate=_log(rng,.5,10),dead_time_s=_log(rng,1e-6,1e-3),
                         spike_probability=_log(rng,1e-4,.005),spike_counts=_log(rng,500,1e4))
    near_mode=None
    if regime=='near_no_information':
        near_mode=rng.choice(('zero_exposure','fully_missing','vanishing_sample','vanishing_counts'))
        if near_mode=='zero_exposure': spec=replace(spec,exposure=0.)
        elif near_mode=='fully_missing':
            spec=replace(spec,missing_intervals_deg=((spec.tth_min_deg,spec.tth_max_deg),))
        elif near_mode=='vanishing_sample':
            spec=replace(spec,sample_mass=_log(rng,1e-9,1e-6),background_level=_log(rng,.01,1.))
        else: spec=replace(spec,exposure=_log(rng,1e-9,1e-6))
    target=Target(structure,kind='periodic_reference',label_valid=True,target_present=True)
    phases=[Phase(structure,1.,micro)]
    if 'mixture' in tails:
        other=rng.choice(pool)
        other.validate()
        fraction=_log(rng,.03,.5)
        phases=[Phase(structure,fraction,micro),Phase(other,1-fraction,micro,is_target=False)]
        same_family=bool(structure.family_id) and structure.family_id==other.family_id
        same_chemistry=bool(structure.chemical_record_digest) and structure.chemical_record_digest==other.chemical_record_digest
        if same_family or same_chemistry:
            target=Target(structure,kind='phase_set',label_valid=False,target_present=True,
                          ambiguous=True,alternatives=(structure,other),
                          reason='same-family competing mixture has no unique observable target selector')
    high_fidelity=fidelity_rng.random()<config.high_fidelity_fraction
    reasons=[]
    atom_estimates=[]
    pair_estimates=[]
    prepared=[]
    for index,phase in enumerate(phases):
        cell_lengths=torch.linalg.vector_norm(phase.structure.lattice.double(),dim=1).tolist()
        repeats=tuple(max(1,int(math.ceil(a/b))) for a,b in zip(phase.microstructure.domain_lengths_A,cell_lengths))
        partial=phase.structure.occupancy is not None and bool((phase.structure.occupancy < 1).any())
        physical=replace(phase.microstructure,finite_repeats=repeats,occupancy_disorder=partial)
        prepared.append(replace(phase,microstructure=physical,backend='debye' if high_fidelity else 'bragg'))
        atoms=len(phase.structure.atomic_numbers)*math.prod(repeats)
        pairs=atoms*atoms*config.grid.n_bins*physical.ensemble_size
        atom_estimates.append(atoms)
        pair_estimates.append(pairs)
        if high_fidelity:
            if physical.texture_r != 1.: reasons.append(f'phase_{index}:unsupported_reference_texture')
            if atoms > config.max_scatter_atoms: reasons.append(f'phase_{index}:max_scatter_atoms_exceeded')
            if pairs > config.max_pair_evaluations: reasons.append(f'phase_{index}:max_pair_evaluations_exceeded')
    provenance={
        'sampler_version':'mechanisms','numeric_ranges':'provisional_uncalibrated',
        'high_fidelity_requested':high_fidelity,'requires_offline':high_fidelity,
        'reference_reasons':tuple(reasons),
        'reference_atom_estimates':tuple(atom_estimates),
        'reference_pair_evaluation_estimates':tuple(pair_estimates),
        'curriculum_fraction':curriculum,'regime_probabilities':weights,
        'active_tail_mechanisms':tails,'near_no_information_mode':near_mode,
        'mean_strain_sampled':False,'phase_pool_size':len(pool),
    }
    scene=LatentScene(tuple(prepared),target,base,regime,structure.split,provenance).validate()
    return scene,spec
