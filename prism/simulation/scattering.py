"""Mass-scaled periodic and finite-configuration powder scattering.

For a random powder, with the common Thomson factor omitted:
 periodic peak Q-integral = 2*pi^2*m*|F_h|^2/(V_cell*M_cell*Q_h^2)
 finite differential intensity = sum_ij f_i*f_j*sinc(Q*r_ij)/M_cluster.
Thus supercell choices and phase fractions do not change the physical scale.
No phase is max-normalized, and no instrument Lorentz factor belongs here.

The fast peak shape is a TCH pseudo-Voigt approximation. Finite Debye sums are
exact for the supplied (unrelaxed) point-scatterer configurations and IT92
neutral-element form factors; they do not certify a real-material disorder law.
"""
from __future__ import annotations

from functools import lru_cache
import math
import numpy as np
import torch
from torch import Tensor

from prism.simulation.physics import torch_it92, torch_form_factor
from .contracts import Phase, ScatteringOutput, SimulationConfig
from .scene import (
    FiniteConfiguration, _numpy, atomic_masses, finite_configurations,
    mass_amu, validate_microstructure,
)



def _reflection_multiplicities(images: np.ndarray) -> np.ndarray:
    """Count distinct integer symmetry images per reflection, shape [R,G,3].

 Lexicographic sorting batches all reflections in the current bounded slab.
 Direct coordinate comparisons preserve exact equality without packed keys,
 integer subtraction/overflow, or a Python np.unique call per reflection.
 Centering and Friedel duplicates are counted only once, as before.
 """
    order = np.lexsort((images[..., 2], images[..., 1], images[..., 0]), axis=1)
    ordered = np.take_along_axis(images, order[..., None], axis=1)
    distinct = np.any(ordered[:, 1:] != ordered[:, :-1], axis=-1)
    return 1 + distinct.sum(axis=1, dtype=np.int64)

def enumerate_candidate_reflections(
    lattice, rotations=None, translations24=None, q_max=4.8, *,
    q_min=0.0, max_candidates=2_000_000, max_reflections=200_000, chunk_size=4096,
):
    """Discrete hkl enumeration from this candidate and public symmetry only.

 Returns numpy (hkl int64[R,3], multiplicity int64[R]). Torch inputs are
 detached only for this discrete operation. Recompute Q and structure factors
 from these integers with Torch to retain continuous geometry derivatives.
 Budget overflow fails before the candidate box or symmetry image allocation.
 """
    a = _numpy(lattice, np.float64)
    if a.shape != (3, 3) or not np.isfinite(a).all() or np.linalg.det(a) <= 0:
        raise ValueError("candidate lattice must be a finite positive-volume 3x3 matrix")
    if not (0 <= q_min < q_max) or not np.isfinite([q_min, q_max]).all():
        raise ValueError("invalid candidate Q support")
    if min(max_candidates, max_reflections, chunk_size) < 1:
        raise ValueError("reflection budgets must be positive")
    rot = np.eye(3, dtype=np.int64)[None] if rotations is None else _numpy(rotations)
    if rot.ndim != 3 or rot.shape[1:] != (3, 3) or len(rot) < 1 or len(rot) > 384:
        raise ValueError("invalid or oversized public symmetry operations")
    if not np.isfinite(rot).all() or not np.equal(rot, np.round(rot)).all():
        raise ValueError("rotations must be exact integers")
    rot = rot.astype(np.int64)
    if not np.allclose(np.abs(np.linalg.det(rot)), 1., atol=1e-8, rtol=0):
        raise ValueError("symmetry rotations must be unimodular")
    trans = np.zeros((len(rot), 3)) if translations24 is None else _numpy(translations24, np.float64) / 24
    if trans.shape != (len(rot), 3) or not np.isfinite(trans).all():
        raise ValueError("translations24 must have shape [G,3]")
    metric = a @ a.T
 # Scale each Gram entry by its two vector lengths. An absolute tolerance
 # near a zero dot product spuriously rejects valid float32 chart decodes;
 # global max(G) would instead hide errors on short anisotropic axes.
    scale = np.sqrt(np.diag(metric)[:, None] * np.diag(metric)[None, :])
    residual = np.abs(np.einsum("gji,jk,gkl->gil", rot, metric, rot) - metric[None]) / scale[None]
    if not np.isfinite(residual).all() or float(residual.max()) > 1.e-6:
        raise ValueError("candidate lattice is incompatible with the supplied symmetry setting")
    hmax = np.floor(q_max / (2 * np.pi) * np.linalg.norm(a, axis=1)).astype(np.int64)
    box_size = math.prod(int(2 * h + 1) for h in hmax)
    if box_size > max_candidates:
        raise ValueError(f"candidate reflection box {box_size} exceeds budget {max_candidates}")
    axes_size = tuple(int(2 * h + 1) for h in hmax)
    stride0, stride1 = axes_size[1] * axes_size[2], axes_size[2]
    reciprocal = np.linalg.inv(a).T
    p1 = len(rot) == 1 and np.array_equal(rot[0], np.eye(3, dtype=np.int64))
    integral_translation = p1 and np.array_equal(trans[0], np.round(trans[0]))
    kept_parts, multiplicity_parts = [], []
    count = 0
 # Mixed-radix slabs have exactly meshgrid(indexing="ij") row order. The
 # complete bounding box is still checked above; chunking never truncates
 # reciprocal support. P1/Friedel representatives are precisely the positive
 # lexicographic half after the central zero row.
    first = box_size // 2 + 1 if p1 else 0
    for start in range(first, box_size, chunk_size):
        flat = np.arange(start, min(start + chunk_size, box_size), dtype=np.int64)
        h = np.stack((flat // stride0 - hmax[0],
                      (flat // stride1) % axes_size[1] - hmax[1],
                      flat % axes_size[2] - hmax[2]), axis=1)
        q = 2 * np.pi * np.linalg.norm(h @ reciprocal, axis=1)
        h = h[(q > 1e-12) & (q >= q_min - 1e-12) & (q <= q_max + 1e-12)]
        if not len(h):
            continue
        if p1:
 # The singleton identity orbit plus Friedel inversion always has
 # multiplicity two away from h=0. Avoid a Python np.unique call for
 # every reflection without changing its membership or ordering.
            if not integral_translation:
                phase = h @ trans[0]
                h = h[np.abs(phase - np.round(phase)) <= 1e-7]
            mult = np.full(len(h), 2, dtype=np.int64)
        else:
            images = np.einsum("nk,gkj->ngj", h, rot)
            all_images = np.concatenate([images, -images], axis=1)
            greater = ((all_images[..., 0] > h[:, None, 0])
                       | ((all_images[..., 0] == h[:, None, 0]) & (all_images[..., 1] > h[:, None, 1]))
                       | ((all_images[..., 0] == h[:, None, 0]) & (all_images[..., 1] == h[:, None, 1])
                          & (all_images[..., 2] > h[:, None, 2])))
            canonical = ~greater.any(axis=1)
            fixed = (images == h[:, None]).all(axis=2)
            phase = h @ trans.T
            absent = (fixed & (np.abs(phase - np.round(phase)) > 1e-7)).any(axis=1)
            selected = canonical & ~absent
            h = h[selected]
            mult = _reflection_multiplicities(all_images[selected])
        count += len(h)
        if count > max_reflections:
            raise ValueError(f"candidate reflections exceed budget {max_reflections}")
        if len(h):
            kept_parts.append(h)
            multiplicity_parts.append(mult)
    if not kept_parts:
        return np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(kept_parts), np.concatenate(multiplicity_parts)



@lru_cache(maxsize=230)
def _standard_operations(spacegroup):
    from prism.manifold.condition import group_operations
    if not 1 <= int(spacegroup) <= 230:
        raise ValueError("spacegroup must be in 1..230")
    return group_operations(int(spacegroup))


def candidate_reflections(
    lattice, spacegroup=1, q_min=0.0, q_max=4.8, max_reflections=200_000,
    max_index=96, max_cell_length_A=200., *, rotations=None,
    translations24=None, max_candidates=2_000_000,
):
    """Standard-setting public-SG wrapper, or explicit public operations.

 This function never accepts or consults a target reflection list. Unsupported
 nonstandard settings must supply their public operations explicitly.
 """
    a = _numpy(lattice, np.float64)
    if a.shape != (3, 3) or not np.isfinite(a).all():
        raise ValueError("invalid candidate lattice")
    lengths = np.linalg.norm(a, axis=1)
    if np.any(lengths > max_cell_length_A):
        raise ValueError("candidate exceeds declared cell-length prior")
    hmax = np.floor(q_max / (2 * np.pi) * lengths)
    if np.any(hmax > max_index):
        raise ValueError("candidate exceeds declared Miller-index budget")
    if rotations is None:
        rotations, standard_trans = _standard_operations(int(spacegroup))
        if translations24 is None:
            translations24 = standard_trans
    return enumerate_candidate_reflections(
        a, rotations, translations24, q_max, q_min=q_min,
        max_candidates=max_candidates, max_reflections=max_reflections,
    )


def atomic_form_factors(atomic_numbers: Tensor, q: Tensor, hydrogen_counts: Tensor | None = None) -> Tensor:
    """Return [Q,N] real IT92 amplitudes, including colocated implicit H.

 q may carry gradients. Neutral-element IT92 is the declared approximation;
 formal charge is not silently converted into an unvalidated scattering model.
 """
    z = torch.as_tensor(atomic_numbers, dtype=torch.long)
    if z.ndim != 1 or bool(((z < 1) | (z > 118)).any()):
        raise ValueError("invalid atomic numbers")
    nh = None if hydrogen_counts is None else torch.as_tensor(hydrogen_counts, dtype=q.dtype)
    if nh is not None and (nh.shape != z.shape or not torch.isfinite(nh).all() or bool((nh < 0).any())):
        raise ValueError("invalid implicit hydrogen counts")
    z = z.to(device=q.device, non_blocking=True)
    table = torch_it92(q.device, q.dtype)
    s2 = (q[:, None] / (4 * math.pi)).square()
    values = torch_form_factor(table, z[None], s2.expand(-1, len(z)))
    if nh is not None:
        nh = nh.to(device=q.device, non_blocking=True)
        values = values + nh[None] * torch_form_factor(table, torch.ones_like(z)[None], s2.expand(-1, len(z)))
    return values


def _q_edges(q):
    if q.ndim != 1 or len(q) < 2 or not torch.isfinite(q).all() or bool((q[1:] <= q[:-1]).any()) or bool((q < 0).any()):
        raise ValueError("q must be a finite increasing nonnegative vector")
    return torch.cat([q[:1] - (q[1:2] - q[:1]) / 2, (q[:-1] + q[1:]) / 2, q[-1:] + (q[-1:] - q[-2:-1]) / 2])


def _tch_parameters(sigma, gamma):
    gg, gl = sigma * math.sqrt(8 * math.log(2)), 2 * gamma
    width = (gg**5 + 2.69269*gg**4*gl + 2.42843*gg**3*gl**2
             + 4.47163*gg**2*gl**3 + .07842*gg*gl**4 + gl**5).clamp_min(0).pow(.2)
    ratio = gl / width.clamp_min(torch.finfo(width.dtype).tiny)
    eta = (1.36603*ratio - .47719*ratio.square() + .11116*ratio**3).clamp(0, 1)
    return width, eta


def peak_density(q, peak_q, peak_area, gaussian_sigma_q, lorentz_hwhm_q, *, chunk_size=128):
    """Bin-averaged TCH density; exact CDF integrals, no clipped local stencil."""
    edges = _q_edges(q)
    widths = edges[1:] - edges[:-1]
    out = torch.zeros_like(q)
    for start in range(0, len(peak_q), chunk_size):
        sl = slice(start, start + chunk_size)
        center, area = peak_q[sl], peak_area[sl]
        fwhm, eta = _tch_parameters(gaussian_sigma_q[sl], lorentz_hwhm_q[sl])
        delta = edges[:, None] - center[None]
        nonzero = fwhm > 0
        sigma = (fwhm / math.sqrt(8 * math.log(2))).clamp_min(1e-30)
        gamma = (fwhm / 2).clamp_min(1e-30)
        gcdf = .5 * (1 + torch.erf(delta / (math.sqrt(2) * sigma[None])))
        lcdf = .5 + torch.atan(delta / gamma[None]) / math.pi
        cdf = eta[None] * lcdf + (1 - eta[None]) * gcdf
        integrated = cdf[1:] - cdf[:-1]
        if bool((~nonzero).any()):
 # True delta peaks at zero sample broadening remain bin integrals.
            assignment = ((center[None] >= edges[:-1, None]) & (center[None] < edges[1:, None])).to(q.dtype)
            integrated = torch.where(nonzero[None], integrated, assignment)
        out = out + (integrated * area[None]).sum(-1) / widths
    return out


def _prepare_bragg_coefficients(z, q, hydrogen_counts):
    """Validate atom inputs once, outside the reflection-chunk loop."""
    z = torch.as_tensor(z, dtype=torch.long)
    if z.ndim != 1 or bool(((z < 1) | (z > 118)).any()):
        raise ValueError("invalid atomic numbers")
    if hydrogen_counts is None:
        nh = torch.zeros(len(z), device=q.device, dtype=q.dtype)
    else:
        nh = torch.as_tensor(hydrogen_counts, dtype=q.dtype)
        if nh.shape != z.shape or not torch.isfinite(nh).all() or bool((nh < 0).any()):
            raise ValueError("invalid implicit hydrogen counts")
        nh = nh.to(device=q.device, non_blocking=True)
    z = z.to(device=q.device, non_blocking=True)
    table = torch_it92(q.device, q.dtype)
    return table[z], table[1], nh


def _bragg_structure_factor_sq(h, q, frac, occupancy, coefficients, hydrogen_coefficients, nh):
    """One float64-capable F² tile, with no input checks or host/device copies."""
    s2 = (q[:, None] / (4 * math.pi)).square()
    values = (coefficients[None, :, :4]
              * torch.exp(-coefficients[None, :, 4:8] * s2[..., None])).sum(-1)
    values = values + coefficients[None, :, 8]
    hydrogen = (hydrogen_coefficients[None, :4]
                * torch.exp(-hydrogen_coefficients[None, 4:8] * s2)).sum(-1, keepdim=True)
    hydrogen = hydrogen + hydrogen_coefficients[8]
    factors = (values + nh[None] * hydrogen) * occupancy[None]
 # Keep the original multiplication order: (2*pi*h) @ frac.T.
    phi = 2 * math.pi * h @ frac.T
    return ((factors * torch.cos(phi)).sum(-1).square()
            + (factors * torch.sin(phi)).sum(-1).square())


@lru_cache(maxsize=1)
def _cuda_structure_factor_reducer():
 # Float64 geometry/amplitudes are retained. Fusion removes temporary arrays
 # and small kernel launches; it does not prune reflections or use TF32.
    return torch.compile(_bragg_structure_factor_sq, fullgraph=True, dynamic=True)


def _bragg_phase(phase: Phase, q: Tensor, config: SimulationConfig, *, materialize_density=True) -> ScatteringOutput:
    st, micro = phase.structure.validate(), phase.microstructure
    validate_microstructure(micro)
    if micro.displacement_rms_A or micro.domain_translation_std_A:
        raise ValueError("correlated displacement/domain translations require the finite Debye backend")
 # finite_repeats may describe the same physical scene's explicit reference
 # realization. The fast backend uses domain_lengths only; it does not add a
 # second finite-cluster contribution or change the reference metadata.
    qedges = _q_edges(q)
    prepared = None
    if config.bragg_cache_bytes:
        if st.occupancy is not None and bool((st.occupancy != 1).any()) and not micro.occupancy_disorder:
            raise ValueError("partial occupancy needs explicit independent occupancy-disorder semantics")
        from .scattering_cache import prepare_bragg_structure
        prepared = prepare_bragg_structure(st, float(qedges[-1]), config,
                                           device=q.device, dtype=q.dtype)
        a, x, z = prepared.lattice, prepared.frac, prepared.z
        hkl, mult, h, g, qh = prepared.hkl, prepared.mult, prepared.h, prepared.g, prepared.qh
        p, mass, f2 = prepared.occupancy, prepared.mass, prepared.f2
        nh = None if st.hydrogen_counts is None else st.hydrogen_counts.to(q.device, q.dtype)
    else:
 # P1/Friedel enumeration is intentional: equivalent directions may have
 # different size/strain/texture weights. Full-cell F gives exact extinctions.
        hkl, mult = candidate_reflections(
            st.lattice, 1, 0., float(qedges[-1]), config.max_reflections, config.max_index,
            max_cell_length_A=float("inf"), rotations=np.eye(3, dtype=np.int64)[None],
            translations24=np.zeros((1, 3)), max_candidates=config.max_candidate_hkl,
        )
        a = st.lattice.to(q.device, q.dtype)
        x = st.frac.to(q.device, q.dtype)
        z = st.atomic_numbers.to(q.device)
        h = torch.as_tensor(hkl, device=q.device, dtype=q.dtype)
        g = h @ torch.linalg.inv(a).T
        qh = 2 * math.pi * g.norm(dim=-1)
        p = torch.ones(len(z), device=q.device, dtype=q.dtype) if st.occupancy is None else st.occupancy.to(q.device, q.dtype)
        if st.occupancy is not None and bool((st.occupancy != 1).any()) and not micro.occupancy_disorder:
            raise ValueError("partial occupancy needs explicit independent occupancy-disorder semantics")
        nh = None if st.hydrogen_counts is None else st.hydrogen_counts.to(q.device, q.dtype)
 # Read current CPU source values when available. No persistent metadata
 # cache can go stale, and q dtype conversion preserves the old contract.
        mass = mass_amu(st.atomic_numbers,
                       None if st.hydrogen_counts is None else st.hydrogen_counts.to(dtype=q.dtype),
                       None if st.occupancy is None else st.occupancy.to(dtype=q.dtype))
        if mass <= 0:
            raise ValueError("phase contains no scattering mass")
        coefficients, hydrogen_coefficients, nh_values = _prepare_bragg_coefficients(st.atomic_numbers, q, st.hydrogen_counts)
        reducer = (_cuda_structure_factor_reducer() if q.device.type == "cuda"
                   else _bragg_structure_factor_sq)
        f2_parts = []
 # q_chunk remains the caller's explicit memory/computation budget.
        for start in range(0, len(h), max(1, config.q_chunk)):
            sl = slice(start, start + config.q_chunk)
            f2_parts.append(reducer(h[sl], qh[sl], x, p, coefficients,
                                    hydrogen_coefficients, nh_values))
        f2 = torch.cat(f2_parts) if f2_parts else q.new_zeros(0)
    attenuation = torch.exp(-2 * micro.biso_A2 * (qh / (4 * math.pi)).square())
    multiplicity = (prepared.multiplicity if prepared is not None
                    else torch.as_tensor(mult, device=q.device, dtype=q.dtype))
    area = 2 * math.pi**2 * multiplicity * f2 * attenuation
    area = area / (torch.det(a) * mass * qh.square().clamp_min(1e-30))
    directions = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    axes = prepared.axes if prepared is not None else torch.linalg.qr(a.T).Q.T
    components = directions @ axes.T
    lengths = torch.as_tensor(micro.domain_lengths_A, device=q.device, dtype=q.dtype)
    inv_length = torch.where(torch.isinf(lengths), torch.zeros_like(lengths), lengths.reciprocal())
    gamma = math.pi * .9 * ((components * inv_length).square().sum(-1)).sqrt()
 # Independent Gaussian diagonal strain components in the same principal frame.
    eps = torch.as_tensor(micro.microstrain, device=q.device, dtype=q.dtype)
    sigma = qh * ((components.square() * eps).square().sum(-1)).sqrt()
    reciprocal = prepared.reciprocal if prepared is not None else torch.linalg.inv(a).T
    texture_axis = torch.as_tensor(micro.texture_axis_hkl, device=q.device, dtype=q.dtype) @ reciprocal
    texture_axis = texture_axis / texture_axis.norm()
    cosine2 = (directions @ texture_axis).square().clamp(0, 1)
    texture = (micro.texture_r**2 * cosine2 + (1 - cosine2) / micro.texture_r).pow(-1.5)
    area = area * texture
    density = peak_density(q, qh, area, sigma, gamma) if materialize_density else None
 # Species grouping rearranges the same independent thermal/occupancy sum.
    if config.bragg_grouped_continuum:
        from .scattering_grouped import grouped_bragg_continuum
        continuum = grouped_bragg_continuum(st, q, micro.biso_A2, mass)
    else:
        factors_grid = atomic_form_factors(st.atomic_numbers, q, st.hydrogen_counts)
        dw = torch.exp(-2 * micro.biso_A2 * (q / (4 * math.pi)).square())
 # Self minus coherent self: independent occupancy and thermal diffuse.
        continuum = (factors_grid.square() * (p[None] - p[None].square() * dw[:, None])).sum(-1) / mass
    return ScatteringOutput(
        q=q, density=density, backend="bragg", peak_q=qh, peak_area=area,
        gaussian_sigma_q=sigma, lorentz_hwhm_q=gamma, continuum_density=continuum,
        audit={
            "normalization": "2pi2_mF2_over_VMQ2", "mass_amu": mass,
            "n_reflections": len(h), "q_support_max": float(qedges[-1]),
            "structure_cache": ({"status": prepared.cache_status,
                                 "computed_reflections": prepared.computed_reflections,
                                 "reused_reflections": prepared.reused_reflections}
                                if prepared is not None else {"status": "disabled"}),
            "direction_enumeration": "P1_Friedel_full_cell_extinctions",
            "size_profile": "ellipsoidal_scherrer_tch_approximation",
            "finite_repeats_reference": tuple(micro.finite_repeats),
            "explicit_finite_configuration_added": False,
            "strain_model": "independent_principal_diagonal_gaussian",
            "diffuse_model": "independent_thermal_and_site_occupancy",
            "form_factor_model": "IT92_neutral_elements_with_colocated_implicit_H",
            "calibrated": False,
        },
    )


def debye_intensity(
    configuration: FiniteConfiguration, q: Tensor, *, biso_A2=0., pair_chunk=4096,
    q_chunk=128, max_atoms=256, max_pair_evaluations=500_000_000,
    normalize_mass=True,
) -> Tensor:
    """Bounded Debye sum including self terms and optional independent thermal motion."""
    if q.ndim != 1 or not q.is_floating_point() or not torch.isfinite(q).all() or bool((q < 0).any()):
        raise ValueError("Debye Q values must be a finite nonnegative vector")
    output_dtype = q.dtype
    q = q.to(dtype=torch.float64)
    xyz = torch.as_tensor(configuration.cart_A, device=q.device, dtype=q.dtype)
    n = len(xyz)
    if n > max_atoms or min(pair_chunk, q_chunk) < 1:
        raise ValueError("Debye atom/chunk budget exceeded")
    pairs = n * (n - 1) // 2
    work = len(q) * pairs
    if work > max_pair_evaluations:
        raise ValueError(f"Debye pair-Q evaluations {work} exceed budget {max_pair_evaluations}")
    if not math.isfinite(biso_A2) or biso_A2 < 0:
        raise ValueError("Biso must be finite and nonnegative")
    if n == 0:
        return torch.zeros_like(q)
    if xyz.shape != (n, 3) or not torch.isfinite(xyz).all():
        raise ValueError("invalid finite coordinates")
    z = torch.as_tensor(configuration.atomic_numbers, device=q.device, dtype=torch.long)
    nh = torch.as_tensor(configuration.hydrogen_counts, device=q.device, dtype=q.dtype)
    indices = torch.triu_indices(n, n, offset=1, device=q.device)
    output = []
    for start in range(0, len(q), q_chunk):
        qq = q[start:start + q_chunk]
        f = atomic_form_factors(z, qq, nh)
        total = f.square().sum(-1)
        cross = torch.zeros_like(qq)
        for pair_start in range(0, pairs, pair_chunk):
            ii, jj = indices[:, pair_start:pair_start + pair_chunk]
            distance = (xyz[ii] - xyz[jj]).norm(dim=-1)
            kernel = torch.sinc(qq[:, None] * distance[None] / math.pi)
            cross = cross + 2 * (f[:, ii] * f[:, jj] * kernel).sum(-1)
        total = total + cross * torch.exp(-2 * biso_A2 * (qq / (4 * math.pi)).square())
 # Tiny cancellation below zero is numerical, not a negative cross section.
        tolerance = 1e-9 * f.square().sum(-1).clamp_min(1)
        if bool((total < -tolerance).any()):
            raise ValueError("Debye intensity is materially negative")
        output.append(total.clamp_min(0))
    result = torch.cat(output) if output else q.new_zeros(0)
    if normalize_mass:
        mass = mass_amu(z, nh)
        if mass <= 0:
            raise ValueError("finite configuration has no mass")
        result = result / mass
    return result.to(dtype=output_dtype)


def _debye_phase(phase: Phase, q: Tensor, config: SimulationConfig) -> ScatteringOutput:
    micro = phase.microstructure
    validate_microstructure(micro)
    if abs(micro.texture_r - 1) > 1e-12:
        raise ValueError("Debye powder average requires random orientation (texture_r=1)")
    configurations = finite_configurations(phase, config)
    work = len(q) * sum(len(c.atomic_numbers) * (len(c.atomic_numbers) - 1) // 2 for c in configurations)
    if work > config.max_pair_evaluations:
        raise ValueError(f"Debye ensemble pair-Q evaluations {work} exceed budget {config.max_pair_evaluations}")
    mass_total = sum(mass_amu(c.atomic_numbers, c.hydrogen_counts) for c in configurations)
    raw = torch.zeros_like(q)
    for c in configurations:
        raw = raw + debye_intensity(
            c, q, biso_A2=micro.biso_A2, pair_chunk=config.pair_chunk,
            q_chunk=config.q_chunk, max_atoms=config.max_scatter_atoms,
            max_pair_evaluations=config.max_pair_evaluations, normalize_mass=False,
        )
    density = raw / mass_total
    return ScatteringOutput(
        q=q, density=density, backend="debye",
        audit={
            "normalization": "sum_ensemble_intensity_over_sum_ensemble_mass",
            "mass_amu": mass_total / len(configurations),
            "ensemble_size": len(configurations), "pair_q_evaluations": work,
            "configuration_atoms": [len(c.atomic_numbers) for c in configurations],
            "finite_repeats": tuple(micro.finite_repeats),
            "included_in_atomic_configurations": ["finite_size", "microstrain", "static_displacement", "domain_translation", "occupancy"],
            "analytic_size_or_strain_profile_added": False,
            "thermal_model": "independent_Gaussian_analytic_self_and_cross",
            "form_factor_model": "IT92_neutral_elements_with_colocated_implicit_H",
            "configurations": [c.provenance for c in configurations],
            "calibrated": False,
        },
    )


def scatter_phase(
    phase: Phase, q: Tensor, config: SimulationConfig | None = None, *,
    materialize_bragg_density: bool = True,
) -> ScatteringOutput:
    """Dispatch by physical representation; external curves remain eager by default.

 Native integration may defer the sampled Bragg curve because it consumes
 complete peak arrays and continuum directly. An explicit None then denotes
 deferred density, never a fabricated zero curve. calibration.total_density
 can materialize that same curve on demand.
 """
    if not isinstance(materialize_bragg_density, bool):
        raise TypeError("materialize_bragg_density must be bool")
    cfg = config or SimulationConfig()
    q = torch.as_tensor(q)
    if not q.is_floating_point():
        q = q.double()
    _q_edges(q)
    if phase.backend == "bragg":
        return _bragg_phase(phase, q, cfg, materialize_density=materialize_bragg_density)
    if phase.backend == "debye":
        return _debye_phase(phase, q, cfg)
    raise ValueError(f"unsupported scattering backend {phase.backend!r}")
