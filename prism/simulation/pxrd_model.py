"""PXRD-SALA: powder-pattern-conditioned crystal structure reconstruction.

The code below preserves the historical five-channel path. Explicit \nsimulation semantics dispatch to the seven-channel physical-Q adapter in\nprism.simulation.pattern_encoder.\n\nArchitecture (one network evaluation):

* **Crystal stream** -- SALA 2.0 orbit or full-cell tokens: 3 lattice tokens
 plus crystal tokens, with periodic-graph message passing and the
 multi-image contact / bond / hop pair biases. The generative state is the
 Wyckoff-orbit free coordinates and the constrained lattice, so every sample
 has the prescribed space group and Z exactly.
* **Pattern stream** -- the pattern on a fixed Q grid (wavelength-free) with
 five channels: observed intensity (sqrt), measured-window mask, the pattern
 *rendered from the model's own previous clean prediction* (self-conditioning
 feedback), its presence flag, and the reflection comb of the *current*
 lattice. A strided 1D conv stem (x16) gives 256 pattern tokens, refined by a
 time-conditioned transformer. The two physics channels let attention read
 directly where the current structure disagrees with the measurement.
* **Joint trunk** -- crystal and pattern tokens attend to each other in every
 Crystal-DiT block (one joint sequence). Pattern-pattern pairs get a learned
 relative-position bias in Q; crystal-pattern pairs get per-head constants.
* **Heads** -- legacy velocities or orbit JiT clean coordinates; the lattice
 head reads the lattice tokens. A pooled pattern summary also enters the
 AdaLN condition. Pattern dropout trains the unconditional model as well
 (classifier-free guidance).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch import Tensor

from prism.models.common import RMSNorm, zero_module
from prism.models.crystal_dit.blocks import CrystalDiTBlock
from prism.manifold import model as orbit_model
from prism.manifold.model_fullcell import PRISMDiT, PRISMDiTConfig
from prism.manifold.orbit import OrbitGeometry

from prism.simulation.simulate import N_BINS, lattice_comb, render_clean, structure_f2

PATTERN_CHANNELS = 5


@dataclass
class PXRDConfig:
    crystal: dict = field(default_factory=dict)
    d_pattern: int = 512
    pattern_layers: int = 6
    pattern_heads: int = 8
    pattern_ffn: int = 1408
    rel_buckets: int = 32
 # crystal stream: "orbit" (orbit tokens, SALA 2.0 production) or "fullcell";
 # checkpoints written before the option existed are full-cell
    architecture: str = "fullcell"
    simulation_version: str | None = None
    q_adapter: dict | None = None


class PatternEncoder(nn.Module):
    def __init__(self, d_pattern: int, d_cond: int, layers: int, heads: int, ffn: int, in_channels: int = PATTERN_CHANNELS):
        super().__init__()
        chans = [in_channels, 64, 128, 256, 384, 512]
        stem = [nn.Conv1d(chans[0], chans[1], 9, padding=4), nn.GELU()]
        for k in range(1, 5):
            stem += [nn.Conv1d(chans[k], chans[k + 1], 5, stride=2, padding=2), nn.GroupNorm(8, chans[k + 1]), nn.GELU()]
        self.stem = nn.Sequential(*stem)
        self.n_tokens = N_BINS // 16
        self.proj = nn.Linear(chans[-1], d_pattern)
        self.pos = nn.Parameter(torch.randn(self.n_tokens, d_pattern) * 0.02)
        self.cond_proj = nn.Linear(d_cond, d_pattern)
        self.blocks = nn.ModuleList(
            CrystalDiTBlock(d_model=d_pattern, d_cond=d_pattern, num_heads=heads, d_ffn=ffn, attention_backend="sdpa", pair_bias_enabled=False)
            for _ in range(layers)
        )
        self.norm = RMSNorm(d_pattern)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h = self.stem(x).transpose(1, 2)  # [B,P,C]
        h = self.proj(h) + self.pos[None]
        c = self.cond_proj(cond)
        valid = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        for block in self.blocks:
            h = block(h, condition=c, token_valid=valid, attention_bias=None)
        return self.norm(h)


class PatternStream:
    """Pattern tower, feedback channels and joint attention bias (mixed into a crystal model)."""

    def init_pattern_stream(self, cfg: PXRDConfig, d: int, h: int):
        self.pcfg = cfg
        self.pattern = PatternEncoder(cfg.d_pattern, d, cfg.pattern_layers, cfg.pattern_heads, cfg.pattern_ffn)
        self.pattern_out = nn.Linear(cfg.d_pattern, d)
        self.modality = nn.Parameter(torch.zeros(d))
        self.pattern_summary = zero_module(nn.Linear(cfg.d_pattern, d))
        self.absent = nn.Parameter(torch.zeros(d))
 # crystal->pattern, pattern->crystal, lattice<->pattern constants
        self.cross_bias = nn.Parameter(torch.zeros(4, h))
        self.rel_bias = nn.Parameter(torch.zeros(cfg.rel_buckets, h))
        p = self.pattern.n_tokens
        dist = (torch.arange(p)[:, None] - torch.arange(p)[None, :]).abs().float()
        bucket = torch.clamp(torch.log2(dist + 1) * (cfg.rel_buckets - 1) / math.log2(p), max=cfg.rel_buckets - 1).long()
        self.register_buffer("rel_bucket", bucket, persistent=False)

 # ------------------------------------------------------------------
    @torch.no_grad()
    def feedback_channels(self, batch, lattice: Tensor, frac_clean: Tensor | None, lattice_clean: Tensor | None, present_sc: Tensor | None) -> tuple[Tensor, Tensor]:
        """(rendered pattern of the previous clean prediction, comb of current lattice)."""

        sticks = batch.cache["sticks"]
        b = batch.batch_size
        comb = lattice_comb(sticks, lattice.float(), b)
        if frac_clean is None:
            return torch.zeros_like(comb), comb
        nh = torch.where(batch.atom_nh <= 4, batch.atom_nh, torch.zeros_like(batch.atom_nh))
        f2 = structure_f2(sticks, frac_clean.float(), batch.atom_z, nh, batch.atom_valid, lattice_clean.float())
        rendered = render_clean(sticks, lattice_clean.float(), b, intensities=f2)
        return rendered * present_sc[:, None].float(), comb

    def pattern_tokens(self, batch, cond: Tensor, lattice: Tensor, frac_clean, lattice_clean, present_sc) -> tuple[Tensor, Tensor]:
        obs = batch.cache["pxrd_obs"]
        mask = batch.cache["pxrd_mask"]
        present = batch.cache["pxrd_present"].float()[:, None]
        rendered, comb = self.feedback_channels(batch, lattice, frac_clean, lattice_clean, present_sc)
        sc_flag = (present_sc.float() if present_sc is not None else torch.zeros(batch.batch_size, device=obs.device))[:, None].expand_as(obs)
        x = torch.stack([obs.clamp_min(0).sqrt() * present, mask * present, rendered.sqrt(), sc_flag, comb], dim=1)
        tokens = self.pattern(x.to(cond.dtype), cond)
        return tokens, present

    def joint_bias(self, crystal_bias: Tensor | None, b: int, l0: int, p: int, dtype, device, pad: int = 0) -> Tensor:
        h = self.cfg.num_heads
        l1 = l0 + p
        bias = torch.zeros(b, h, l1 + pad, l1 + pad, device=device, dtype=dtype)
        if crystal_bias is not None:
            bias[:, :, :l0, :l0] = crystal_bias
        cb = self.cross_bias.to(dtype)
        bias[:, :, 3:l0, l0:l1] = cb[0][None, :, None, None]
        bias[:, :, l0:l1, 3:l0] = cb[1][None, :, None, None]
        bias[:, :, :3, l0:l1] = cb[2][None, :, None, None]
        bias[:, :, l0:l1, :3] = cb[3][None, :, None, None]
        bias[:, :, l0:l1, l0:l1] = self.rel_bias.to(dtype)[self.rel_bucket].permute(2, 0, 1)[None]
        return bias



class PRISMModel(PatternStream, PRISMDiT):
    """Full-cell crystal stream (one token per full-cell heavy atom)."""

    token_align = 8

    def __init__(self, cfg: PXRDConfig):
        crystal_cfg = PRISMDiTConfig(**_crystal_kwargs(PRISMDiTConfig, cfg.crystal, "fullcell"))
        super().__init__(crystal_cfg)
        self.init_pattern_stream(cfg, crystal_cfg.d_model, crystal_cfg.num_heads)

 # ------------------------------------------------------------------
    def forward(self, batch, w: Tensor, lattice: Tensor, z: Tensor, q_mask: Tensor, t: Tensor, self_condition=None):
        geo = OrbitGeometry(batch, lattice.float())
        frac, cart = geo.expand(w.float())
        sc_full = sc_q = None
        frac_clean = lattice_clean = present_sc = None
        if self.cfg.self_conditioning and self_condition is not None:
            dw, dz, present_sc = _self_condition_values(self_condition)
            orbit_present = present_sc[batch.orbit_batch].unsqueeze(-1).to(dw.dtype)
            sc_full = geo.expand_vectors((dw * orbit_present).float())
            sc_q = dz * present_sc.unsqueeze(-1).to(dz.dtype) * q_mask
            decode = batch.cache.get("decode_z")
            if len(self_condition) == 4 or decode is not None:
                with torch.no_grad():
                    lattice_clean = self_condition[3] if len(self_condition) == 4 else decode(z.float() + dz.float())
                    geo_c = OrbitGeometry(batch, lattice_clean)
                    frac_clean, _ = geo_c.expand(w.float() + dw.float() * self.cfg.coord_scale)
        atoms = self.atom_tokens(batch, geo, frac, cart, sc_full)
        lat = self.lattice_tokens(lattice.float(), z.float(), q_mask.float(), batch.n_atoms, sc_q)
        base_cond = self.condition(batch, t)
        ptok, present = self.pattern_tokens(batch, base_cond, lattice, frac_clean, lattice_clean, present_sc)
        summary = self.pattern_summary(ptok.mean(1))
        cond = base_cond + present.to(base_cond.dtype) * summary + (1 - present.to(base_cond.dtype)) * self.absent
        crystal = torch.cat([lat.to(atoms.dtype), atoms], dim=1)
        l0 = crystal.shape[1]
        pattern = self.pattern_out(ptok.to(atoms.dtype)) + self.modality
        hidden = torch.cat([crystal, pattern], dim=1)
        valid = torch.cat(
            [torch.ones(batch.batch_size, 3, device=w.device, dtype=torch.bool), batch.atom_valid, torch.ones(batch.batch_size, pattern.shape[1], device=w.device, dtype=torch.bool)],
            dim=1,
        )
 # masked padding tokens at the end make the sequence length a multiple of
 # 8: with an odd B * L^2 the bias-mixing weight gradient falls off the
 # tensor-core GEMM path (~500x slower) and attention re-pads its bias
        pad = (-hidden.shape[1]) % self.token_align
        if pad:
            hidden = torch.cat([hidden, hidden.new_zeros(hidden.shape[0], pad, hidden.shape[2])], dim=1)
            valid = torch.cat([valid, valid.new_zeros(valid.shape[0], pad)], dim=1)
        crystal_bias = self.pair_bias(batch, frac.detach(), lattice.detach(), hidden.dtype) if self.cfg.pair_bias else None
        bias = self.joint_bias(crystal_bias, batch.batch_size, l0, pattern.shape[1], hidden.dtype, w.device, pad)
        for block in self.blocks:
            hidden = block(hidden, condition=cond, token_valid=valid, attention_bias=bias)
        hidden = self.final(hidden, cond)
        v_full = self.atom_head(hidden[:, 3:l0]).float() * batch.atom_valid.unsqueeze(-1)
        v_w = geo.pullback(v_full)
        v_z = self.lattice_head(hidden[:, :3].reshape(batch.batch_size, -1)).float() * q_mask
        return v_w, v_z


class PXRDOrbitSALA(PatternStream, orbit_model.PRISMDiT):
    """Orbit-token crystal stream: one token per symmetry-unique atom orbit.

 The SALA 2.0 orbit model builds the 3 lattice + O orbit tokens and their
 image-aggregated pair bias; the pattern stream is appended through its
 ``extend_sequence`` hook, and the velocity heads read only the crystal
 tokens. Feedback channels render the full cell expanded from the clean
 prediction, exactly as in the full-cell model.
 """

    def __init__(self, cfg: PXRDConfig):
        crystal_cfg = orbit_model.PRISMDiTConfig(**_crystal_kwargs(orbit_model.PRISMDiTConfig, cfg.crystal, "orbit"))
        super().__init__(crystal_cfg)
        self.init_pattern_stream(cfg, crystal_cfg.d_model, crystal_cfg.num_heads)

    def extend_sequence(self, batch, hidden, valid, cond, bias, state):
        w, z, t = state["w"], state["z"], state["t"]
        frac_clean = lattice_clean = present_sc = None
        if self.cfg.self_conditioning and state["self_condition"] is not None:
            sc = state["self_condition"]
            dw, dz, present_sc = _self_condition_values(sc)
            decode = batch.cache.get("decode_z")
            if len(sc) == 4 or decode is not None:
                with torch.no_grad():
                    lattice_clean = sc[3] if len(sc) == 4 else decode(z.float() + dz.float())
                    frac_clean, _ = OrbitGeometry(batch, lattice_clean).expand(w.float() + dw.float() * self.cfg.coord_scale)
        ptok, present = self.pattern_tokens(batch, cond, state["lattice"], frac_clean, lattice_clean, present_sc)
        summary = self.pattern_summary(ptok.mean(1))
        present_c = present.to(cond.dtype)
        cond = cond + present_c * summary + (1 - present_c) * self.absent
        l0 = hidden.shape[1]
        pattern = self.pattern_out(ptok.to(hidden.dtype)) + self.modality
        hidden = torch.cat([hidden, pattern], dim=1)
        valid = torch.cat([valid, torch.ones(valid.shape[0], pattern.shape[1], device=valid.device, dtype=torch.bool)], dim=1)
        bias = self.joint_bias(bias, batch.batch_size, l0, pattern.shape[1], hidden.dtype, hidden.device)
        return hidden, valid, cond, bias


def _self_condition_values(state):
    if len(state) not in (3, 4):
        raise ValueError("self-conditioning must contain dw, dz, present and optionally clean_lattice")
    return state[:3]


def _crystal_kwargs(config_cls, values: dict, architecture: str) -> dict:
    """Validate before construction so misspelled or unsupported options fail."""
    from dataclasses import fields

    values = dict(values)
    declared = values.pop("architecture", architecture)
    if declared != architecture:
        raise ValueError(f"{architecture} constructor received architecture={declared!r}")
    if architecture == "fullcell":
 # Full-cell has no clean-state or JiT implementation. Accept explicit
 # legacy defaults without passing absent fields into its dataclass.
        for key, legacy in (("prediction_type", "velocity"), ("backbone", "dit")):
            if values.pop(key, legacy) != legacy:
                raise ValueError("fullcell supports only backbone=dit and prediction_type=velocity")
    names = {f.name for f in fields(config_cls)}
    unknown = sorted(set(values) - names)
    if unknown:
        raise ValueError(f"unknown {architecture} model options: {', '.join(unknown)}")
    return values


def build_pxrd_model(cfg: PXRDConfig):
    """``model.architecture`` in the crystal config selects the crystal stream."""

    from prism.simulation.runtime import validate_simulation_config

    simulation = validate_simulation_config({"simulation_version": cfg.simulation_version, "q_adapter": cfg.q_adapter})
    arch = cfg.crystal.get("architecture", cfg.architecture)
    if simulation != "pxrd-simulation-v1":
        if arch == "standard_orbit_dit":
            from prism.simulation.orbit_dit_adapter import PXRDStandardOrbitDiT
            return PXRDStandardOrbitDiT(cfg)
        if arch == "manifold_periodic":
            from prism.simulation.pattern_encoder import PXRDPeriodicModel
            return PXRDPeriodicModel(cfg)
        if arch == "fullcell_jit_mic":
            from prism.simulation.fullcell_model import V2PXRDFullCellJiT
            return V2PXRDFullCellJiT(cfg)
        if arch == "orbit":
            from prism.simulation.pattern_encoder import PXRDOrbitModel
            return PXRDOrbitModel(cfg)
        raise ValueError(" supports orbit, fullcell_jit_mic or manifold_periodic crystal architectures")
    if arch == "orbit":
        return PXRDOrbitSALA(cfg)
    if arch == "fullcell":
        return PRISMModel(cfg)
    raise ValueError(f"unknown architecture {arch!r}")
