""" public observation / private scene contracts.

Scattering convention: orientation-averaged differential intensity per atomic
mass unit, represented as density in Q (A^-1). All phases share that scale;
instrument and detector operations never individually max-normalize phases.
"""
from __future__ import annotations
from dataclasses import dataclass, field, fields, replace
from typing import Any
import math
import torch
from torch import Tensor

SIMULATION_VERSION = 'pxrd-simulation'
Q_ADAPTER_VERSION = 'q-counts-overlap-asinh'
Q_MIN, Q_MAX, N_BINS = 0.05, 4.60, 8192

@dataclass(frozen=True)
class GridSpec:
    q_min: float = Q_MIN
    q_max: float = Q_MAX
    n_bins: int = N_BINS
    version: str = Q_ADAPTER_VERSION
    def edges(self, device=None, dtype=torch.float64):
        if not (0 < self.q_min < self.q_max and self.n_bins >= 16):
            raise ValueError('invalid Q grid')
        return torch.linspace(self.q_min, self.q_max, self.n_bins+1, device=device, dtype=dtype)
    def centers(self, device=None, dtype=torch.float64):
        e=self.edges(device,dtype); return (e[1:]+e[:-1])/2

@dataclass
class CrystalStructure:
    atomic_numbers: Tensor
    frac: Tensor
    lattice: Tensor
    spacegroup: int = 1
    ops_rot: Tensor | None = None
    ops_trans24: Tensor | None = None
    occupancy: Tensor | None = None
    hydrogen_counts: Tensor | None = None
    edge_index: Tensor | None = None
    edge_shift: Tensor | None = None
    formal_charges: Tensor | None = None
    formal_charge_known: Tensor | None = None
    bond_types: Tensor | None = None
    bond_type_known: Tensor | None = None
    record_id: str = ''
    family_id: str = ''
    split: str = 'train'
    chemical_record_digest: str = ''
    def pin_memory(self):
        """Let DataLoader pin private structure tensors as well as public graphs.

 Return a new value without mutating dataset/shard-owned tensors. Private
 metadata remains on CPU for scene preparation; only physics arrays need
 device copies during rendering.
 """
        return replace(self, **{
            f.name: getattr(self, f.name).pin_memory()
            for f in fields(self) if torch.is_tensor(getattr(self, f.name))
        })

    def validate(self):
        z = self.atomic_numbers
        if not torch.is_tensor(z) or z.ndim != 1 or z.numel() == 0 or z.is_complex() or z.dtype == torch.bool:
            raise ValueError('atomic_numbers must be a nonempty one-dimensional real integer-valued tensor')
        if not bool(torch.isfinite(z).all()) or (z.is_floating_point() and not torch.equal(z, z.round())):
            raise ValueError('atomic_numbers must contain finite integers')
        n=len(z)
        if self.frac.shape != (n,3) or self.lattice.shape != (3,3): raise ValueError('invalid crystal shape')
        if not torch.isfinite(self.frac).all() or not torch.isfinite(self.lattice).all(): raise ValueError('nonfinite crystal')
        if float(torch.det(self.lattice.double())) <= 0: raise ValueError('lattice must have positive volume')
        if not bool(((self.atomic_numbers>=1)&(self.atomic_numbers<=118)).all()): raise ValueError('invalid element')
        if self.occupancy is not None and (self.occupancy.shape!=(n,) or not bool(((self.occupancy>=0)&(self.occupancy<=1)).all())): raise ValueError('invalid occupancy')
        if self.hydrogen_counts is not None and (self.hydrogen_counts.shape!=(n,) or bool((self.hydrogen_counts<0).any())): raise ValueError('invalid hydrogen counts')
        return self

@dataclass(frozen=True)
class Microstructure:
    domain_lengths_A: tuple[float,float,float] = (10000.,10000.,10000.)
    microstrain: tuple[float,float,float] = (0.,0.,0.)
    biso_A2: float = 2.
    texture_r: float = 1.
    texture_axis_hkl: tuple[float,float,float] = (0.,0.,1.)
    displacement_rms_A: float = 0.
    correlation_length_A: float = 5.
    finite_repeats: tuple[int,int,int] = (1,1,1)
    ensemble_size: int = 2
    occupancy_disorder: bool = False
    domain_ids: tuple[int,...] | None = None
    domain_translation_std_A: float = 0.
    mechanism_id: str = 'none'

@dataclass
class Phase:
    structure: CrystalStructure
    mass_fraction: float = 1.
    microstructure: Microstructure = field(default_factory=Microstructure)
    backend: str = 'bragg'
    is_target: bool = True
    absorption_factor: float = 1.

@dataclass
class Target:
    structure: CrystalStructure | None
    kind: str = 'periodic_reference'
    label_valid: bool = True
    target_present: bool = True
    ambiguous: bool = False
    alternatives: tuple[CrystalStructure,...] = ()
    reason: str = ''

@dataclass
class LatentScene:
    phases: tuple[Phase,...]
    target: Target
    seed: int = 0
    regime: str = 'common'
    split: str = 'train'
    provenance: dict[str,Any] = field(default_factory=dict)
    def validate(self):
        if not self.phases: raise ValueError('scene requires at least one phase')
        if any(p.mass_fraction<0 or not math.isfinite(p.mass_fraction) for p in self.phases): raise ValueError('invalid mass fractions')
        if abs(sum(p.mass_fraction for p in self.phases)-1)>1e-6: raise ValueError('mass fractions must sum to one')
        for p in self.phases:
            p.structure.validate()
            if p.structure.split != self.split: raise ValueError('cross-split phase mixing is forbidden')
            if p.absorption_factor<0 or not math.isfinite(p.absorption_factor): raise ValueError('invalid phase absorption')
        if self.target.target_present != any(p.is_target and p.mass_fraction>0 for p in self.phases): raise ValueError('target presence disagrees with phases')
        if self.target.label_valid and self.target.target_present and self.target.structure is None: raise ValueError('valid target requires a structure')
        if self.target.ambiguous and not self.target.alternatives: raise ValueError('ambiguous target requires alternatives')
        if self.target.label_valid and self.target.target_present:
            target=self.target.structure
            if target.split != self.split:raise ValueError('target split differs from scene split')
            def same_structure(other):
 # Object identity proves this binding even when tensors are
 # mutable. Distinct values still receive the complete comparison;
 # there is no persistent equality/validation cache.
                if other is target:
                    return True
                for name in ('atomic_numbers','lattice','frac','occupancy','hydrogen_counts',
                             'edge_index','edge_shift','formal_charges','formal_charge_known','bond_types','bond_type_known'):
                    a,b=getattr(target,name),getattr(other,name)
                    if (a is None)!=(b is None):return False
                    if a is not None and (a.shape!=b.shape or not torch.equal(a.detach().cpu(),b.detach().cpu())):return False
                return target.spacegroup==other.spacegroup
            target_phases=[p for p in self.phases if p.is_target and p.mass_fraction>0]
            if not any(same_structure(p.structure) for p in target_phases):
                raise ValueError('target structure is not bound to a declared target phase')
            if not self.target.ambiguous and not all(same_structure(p.structure) for p in target_phases):
                raise ValueError('unique target label disagrees with another declared target phase')
        return self

@dataclass(frozen=True)
class InstrumentSpec:
    true_wavelength_A: float = 1.540598
    reported_wavelength_A: float = 1.540598
    secondary_wavelength_A: float | None = None
    secondary_ratio: float = 0.
    tth_min_deg: float = 0.3
    tth_max_deg: float = 80.
    n_bins: int = 8192
    native_bin_edges: Tensor | None = None
    caglioti_U: float = .005
    caglioti_V: float = 0.
    caglioti_W: float = .001
    lorentz_fwhm_deg: float = 0.
    zero_shift_deg: float = 0.
    displacement_ratio: float = 0.
    quadratic_shift_deg: float = 0.
    asymmetry: float = 0.
    polarization: float = 0.5
    transmission: float = 1.
    exposure: float = 1.
    flux: float = 10000.
    sample_mass: float = 1.
    background_level: float = .001
    background_coefficients: tuple[float,...] = (1.,0.,0.,0.,0.,0.)
    halo_amplitude: float = 0.
    halo_q: float = 1.5
    halo_sigma_q: float = .35
    air_amplitude: float = 0.
    air_decay_deg: float = 2.
    dark_rate: float = 0.
    gain: float = 1.
    read_noise_std: float = 0.
    dead_time_s: float = 0.
    saturation_counts: float = float('inf')
    missing_intervals_deg: tuple[tuple[float,float],...] = ()
    spike_probability: float = 0.
    spike_counts: float = 1000.
    background_subtract: bool = False
    background_estimate_fraction: float = 1.
    smoothing_bins: int = 1
    def edges(self, device=None,dtype=torch.float64):
        if self.native_bin_edges is not None: return self.native_bin_edges.to(device=device,dtype=dtype)
        return torch.linspace(self.tth_min_deg,self.tth_max_deg,self.n_bins+1,device=device,dtype=dtype)
    def public_metadata(self):
        return {'coordinate':'two_theta_deg','wavelength_A':self.reported_wavelength_A,
                'intensity_kind':'bin_counts','gain':self.gain,'read_noise_std':self.read_noise_std}

@dataclass
class ScatteringOutput:
    q: Tensor
    density: Tensor | None  # None only when complete Bragg peaks defer this sampled curve
    backend: str
    peak_q: Tensor | None = None
    peak_area: Tensor | None = None
    gaussian_sigma_q: Tensor | None = None
    lorentz_hwhm_q: Tensor | None = None
    continuum_density: Tensor | None = None
    audit: dict[str,Any] = field(default_factory=dict)
    units: str = 'radial_scattering_per_mass'

@dataclass
class Observation:
    native_bin_edges: Tensor
    intensity: Tensor
    valid: Tensor
    missing: Tensor
    saturated: Tensor
    public_metadata: dict[str,Any]
    raw_counts: Tensor | None = None
    processing: tuple[str,...] = ()
    def validate(self):
        n=self.intensity.numel()
        if self.native_bin_edges.shape!=(n+1,) or not bool((self.native_bin_edges[1:]>self.native_bin_edges[:-1]).all()): raise ValueError('invalid native bin edges')
        if any(x.shape!=(n,) for x in (self.valid,self.missing,self.saturated)): raise ValueError('invalid observation masks')
        if bool((self.missing & self.saturated).any()) or bool((self.valid & (self.missing | self.saturated)).any()): raise ValueError('overlapping observation states')
        if not torch.isfinite(self.intensity).all(): raise ValueError('nonfinite observation')
        allowed={'coordinate','wavelength_A','intensity_kind','gain','read_noise_std','preprocessing','instrument_id'}
        if set(self.public_metadata)-allowed: raise ValueError('unapproved public metadata; latent fields are forbidden')
        return self

@dataclass
class ModelObservation:
    channels: Tensor  # [4,Q]: signed-asinh intensity, valid, saturated, coverage
    grid: GridSpec
    intensity: Tensor
    coverage: Tensor
    valid_fraction: Tensor
    saturated_fraction: Tensor
    public_scale: float
    def to(self, device):
        return ModelObservation(*(v.to(device) if torch.is_tensor(v) else v for v in self.__dict__.values()))

@dataclass(frozen=True)
class HypothesisContext:
    spacegroup: int
    rotations: Tensor | None = None
    translations24: Tensor | None = None
    max_candidates: int = 2000000
    q_margin: float = 0.2
    q_min: float = Q_MIN
    q_max: float = Q_MAX
    max_reflections: int = 200000
    max_index: int = 96
    max_cell_length_A: float = 200.

@dataclass(frozen=True)
class SimulationConfig:
    version: str = SIMULATION_VERSION
    grid: GridSpec = field(default_factory=GridSpec)
    regime_weights: tuple[float,float,float,float] = (.60,.25,.10,.05)
    curriculum_steps: int = 32000
    high_fidelity_fraction: float = .075
    max_reflections: int = 200000
    max_index: int = 96
    max_scatter_atoms: int = 256
    max_pair_evaluations: int = 500000000
    max_candidate_hkl: int = 2000000
    pair_chunk: int = 4096
    q_chunk: int = 128
    native_bins: int = 8192
    scattering_q_margin: float = 0.5
    max_scattering_q_bins: int = 65536
 # Explicit numerical execution contract. Reference remains the default.
    instrument_backend: str = 'reference'
    instrument_fast_options: dict[str,Any] = field(default_factory=dict)
    bragg_cache_bytes: int = 0
    bragg_cache_entries: int = 64
    bragg_grouped_continuum: bool = False
    phase_pool_required: bool = False
    replay_root: str = ''
    replay_catalog: str = ''
    require_debye_replay: bool = True
    seed: int = 0

@dataclass
class SimulationResult:
    observation: Observation
    target: Target
    audit: dict[str,Any]
    provenance: dict[str,Any]

@dataclass
class SceneBatchMetadata:
    splits: tuple[str,...]
    family_ids: tuple[str,...]
    record_digests: tuple[str,...]
    replay_files: tuple[str | None,...] = ()
    replay_sha256: tuple[str | None,...] = ()
    replay_keys: tuple[str | None,...] = ()
    scheduled_replay: bool = False
    def to(self, device, non_blocking=True):
        return self
    def pin_memory(self):
        return self
