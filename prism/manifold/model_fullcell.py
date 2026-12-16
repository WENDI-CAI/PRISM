"""SALA 2.0 velocity field: Crystal-DiT over Wyckoff orbits and periodic graphs.

Tokens are ``[3 lattice tokens, N unique full-cell heavy atoms]``. Compared
with SALA 1.0:

* atoms on special positions appear once (no duplicated orbit images); the
 atom head is pulled back to each orbit's free coordinates;
* the chemical graph is a periodic graph over full-cell atoms, so bonds across
 cell faces (polymers, MOFs, COFs) and between symmetry images of one
 molecule (molecules on special positions) are first-class;
* pair biases use bonds with their image shifts, hop distances on the
 periodic quotient graph, orbit/component relations and a multi-image radial
 contact field that is exact for small cells;
* Wyckoff site features (free dof, site point group, orbit multiplicity),
 component periodicity and the material category enter as conditions.

The transformer blocks, attention, lattice manifold and time embedding are the
SALA 1.0 implementations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from prism.core.lattice_manifold import NUM_LATTICE_TEMPLATES
from prism.models.common import GaussianRBF, RMSNorm, TimeEmbedding, zero_module
from prism.models.crystal_dit.blocks import CrystalDiTBlock, FinalAdaNorm
from prism.manifold.data import CATEGORIES, MAX_HOPS, PeriodicBatch
from prism.manifold.orbit import OrbitGeometry, fp32
from prism.periodic.chemical_features import NUM_BOND_TYPES


def fourier(x: Tensor, k: int) -> Tensor:
    freqs = torch.arange(1, k + 1, device=x.device, dtype=x.dtype) * (2 * math.pi)
    phase = x.unsqueeze(-1) * freqs
    return torch.cat([phase.sin(), phase.cos()], dim=-1).flatten(-2)


def quintic_envelope(d: Tensor, cutoff: float) -> Tensor:
    x = (d / cutoff).clamp(0.0, 1.0)
    return 1 - 10 * x**3 + 15 * x**4 - 6 * x**5


@dataclass
class PRISMDiTConfig:
    d_model: int = 1024
    num_heads: int = 16
    num_layers: int = 24
    d_ffn: int = 2816
    d_pair: int = 128
    num_rbf: int = 32
    contact_cutoff: float = 8.0
    num_graph_layers: int = 2
    num_fourier: int = 4
    coord_scale: float = 8.0
    self_conditioning: bool = True
    pair_bias: bool = True
    gradient_checkpointing: bool = True
    attention_backend: str = "sdpa"
    max_images: int = 343
    chemical_features: bool = False  # explicit bond types / formal charge


@torch.no_grad()
@fp32
def image_shifts(lattice: Tensor, cutoff: float, max_images: int, mode: str = "legacy") -> Tensor:
    if mode not in {"legacy", "optimized"}:
        raise ValueError("image-shift mode must be legacy or optimized")
    inv = torch.linalg.inv(lattice)
    if mode == "optimized":
        if not isinstance(max_images, int) or max_images < 1:
            raise ValueError("max_images must be a positive integer")
        reach_float = torch.floor(0.5 + cutoff * inv.norm(dim=-2)).amax(dim=0).clamp_min(1)
        if bool(torch.isnan(reach_float).any()):
            raise ValueError("non-finite reciprocal lattice in image search")
 # The nearest max_images points cannot need a coordinate beyond
 # max_images: a shorter axis-aligned prefix already fills the budget.
 # Cap before converting to int and never allocate the full large grid.
        reach = reach_float.clamp_max(max_images).long().tolist()
        total = math.prod(2 * radius + 1 for radius in reach)
        if total <= max_images:
 # Preserve the original lexicographic mesh order when untruncated.
            ranges = [torch.arange(-r, r + 1, device=lattice.device, dtype=lattice.dtype) for r in reach]
            return torch.stack(torch.meshgrid(*ranges, indexing="ij"), dim=-1).reshape(-1, 3)
        selected = []
        radius = 0
        while len(selected) < max_images:
            shell = []
            for x in range(-min(reach[0], radius), min(reach[0], radius) + 1):
                left = radius - abs(x)
                for y in range(-min(reach[1], left), min(reach[1], left) + 1):
                    z_abs = left - abs(y)
                    if z_abs <= reach[2]:
                        if z_abs == 0:
                            shell.append((x, y, 0))
                        else:
                            shell.extend(((x, y, -z_abs), (x, y, z_abs)))
 # Versioned optimized rule: Manhattan norm, then (x,y,z).
 # Legacy argsort did not define its tie order at the budget edge.
            shell.sort()
            selected.extend(shell[: max_images - len(selected)])
            radius += 1
        return lattice.new_tensor(selected)
 # wrapped deltas lie in [-1/2, 1/2], so an image n_k can be within the cutoff
 # only if |n_k| <= 1/2 + cutoff |A^-1 e_k|; keep at least one shell for the
 # closest-image search
    reach = torch.floor(0.5 + cutoff * inv.norm(dim=-2)).amax(dim=0).long().clamp_min(1)  # per axis
    ranges = [torch.arange(-int(r), int(r) + 1, device=lattice.device, dtype=lattice.dtype) for r in reach.tolist()]
    shifts = torch.stack(torch.meshgrid(*ranges, indexing="ij"), dim=-1).reshape(-1, 3)
    if shifts.shape[0] > max_images:
        order = shifts.abs().sum(-1).argsort()
        shifts = shifts[order[:max_images]]
    return shifts


@torch.no_grad()
@fp32
def multi_image_rbf(frac: Tensor, lattice: Tensor, valid: Tensor, rbf: GaussianRBF | None, cutoff: float, max_images: int, chunk: int = 27):
    """Sum of enveloped RBFs over all lattice images within ``cutoff``.

 ``frac`` [B,N,3] raw fractional coordinates. Returns ``(feat [B,N,N,R],
 min_dist [B,N,N], closest_delta_frac [B,N,N,3])``. The zero image of an
 atom with itself is excluded; other images of itself are included.
 """

    b, n, _ = frac.shape
    delta = frac[:, None, :, :] - frac[:, :, None, :]  # j - i
    delta = delta - delta.round()
    shifts = image_shifts(lattice, cutoff, max_images)
    feat = torch.zeros(b, n, n, rbf.centers.numel(), device=frac.device, dtype=frac.dtype) if rbf is not None else None
    min_dist = torch.full((b, n, n), 1e4, device=frac.device, dtype=frac.dtype)
    closest = torch.zeros(b, n, n, 3, device=frac.device, dtype=frac.dtype)
    eye = torch.eye(n, device=frac.device, dtype=torch.bool)[None, :, :, None]
    pair_valid = (valid[:, :, None] & valid[:, None, :]).unsqueeze(-1)
    per_shift = b * n * n * max(3, rbf.centers.numel() if rbf is not None else 3)
    chunk = max(1, min(chunk, int(1.5e8 // max(1, per_shift))))  # bound temporaries
    for s in shifts.split(chunk):
        d_frac = delta.unsqueeze(-2) + s  # [B,N,N,S,3]
        d = torch.einsum("bijsk,bkl->bijsl", d_frac, lattice).norm(dim=-1)  # [B,N,N,S]
        is_self = eye & (s.abs().sum(-1) == 0)
        usable = pair_valid & ~is_self
        d = torch.where(usable, d, torch.full_like(d, 1e4))
        within = d < cutoff
        if rbf is not None and bool(within.any()):
            env = quintic_envelope(d, cutoff) * within
            feat = feat + torch.einsum("bijs,bijsr->bijr", env, rbf(d))
        best, arg = d.min(dim=-1)
        better = best < min_dist
        min_dist = torch.where(better, best, min_dist)
        pick = torch.gather(d_frac, 3, arg[..., None, None].expand(b, n, n, 1, 3)).squeeze(3)
        closest = torch.where(better.unsqueeze(-1), pick, closest)
    return feat, min_dist, closest


@torch.no_grad()
def graph_hops(batch: PeriodicBatch) -> Tensor:
    """Hop distances [B,N,N] (uint8, capped at MAX_HOPS+1) on the GPU.

 Breadth-first expansion by repeated boolean adjacency products over the
 periodic quotient graph (image shifts ignored), cached on the batch.
 """

    cached = batch.cache.get("hops")
    if cached is not None:
        return cached
    b, n = batch.atom_valid.shape
    device = batch.atom_valid.device
    mm_dtype = torch.float16 if device.type == "cuda" else torch.float32
    adj = torch.zeros(b, n, n, device=device, dtype=mm_dtype)
    if batch.edge_src.numel():
        adj[batch.edge_batch, batch.edge_src, batch.edge_dst] = 1.0
    eye = torch.eye(n, device=device, dtype=torch.bool).expand(b, n, n)
    hops = torch.full((b, n, n), MAX_HOPS + 1, device=device, dtype=torch.uint8)
    hops[eye] = 0
    reach = eye.clone()
    frontier = eye.to(mm_dtype)
    for k in range(1, MAX_HOPS + 1):
        frontier = (torch.bmm(frontier, adj) > 0)
        new = frontier & ~reach
        if not bool(new.any()):
            break
        hops[new] = k
        reach |= new
        frontier = new.to(mm_dtype)
    batch.cache["hops"] = hops
    return hops


def formal_charge_features(batch: PeriodicBatch) -> Tensor:
    """Known neutral [0,1] remains distinct from unknown [0,0]."""
    if batch.atom_formal_charge is None or batch.atom_formal_charge_known is None:
        return torch.zeros(*batch.atom_valid.shape, 2, device=batch.atom_valid.device)
    known = batch.atom_formal_charge_known & batch.atom_valid
    charge = torch.where(known, batch.atom_formal_charge, torch.zeros_like(batch.atom_formal_charge))
    return torch.stack([charge.float() / 4.0, known.float()], dim=-1)


def edge_bond_ids(batch: PeriodicBatch) -> Tensor:
    if batch.edge_bond_type is None or batch.edge_bond_type_known is None:
        return torch.zeros_like(batch.edge_src)
    return torch.where(
        batch.edge_bond_type_known, batch.edge_bond_type, torch.zeros_like(batch.edge_bond_type),
    ).long()


class PeriodicGraphEncoder(nn.Module):
    """Message passing on the periodic chemical graph (topology only)."""

    def __init__(self, d: int, layers: int, chemical_features: bool = False):
        super().__init__()
        self.bond_type = nn.Embedding(NUM_BOND_TYPES, d) if chemical_features else None
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * d + 1, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(layers)
        )
        self.norms = nn.ModuleList(RMSNorm(d) for _ in range(layers))

    def forward(self, h: Tensor, batch: PeriodicBatch) -> Tensor:
        if batch.edge_src.numel() == 0:
            return h
        b, n, d = h.shape
        flat = h.reshape(b * n, d)
        src = batch.edge_batch * n + batch.edge_src
        dst = batch.edge_batch * n + batch.edge_dst
        crosses = (batch.edge_shift.abs().sum(-1, keepdim=True) > 0).to(h.dtype)
        degree = torch.zeros(b * n, 1, device=h.device, dtype=h.dtype).index_add_(0, src, torch.ones_like(crosses))
        bond = self.bond_type(edge_bond_ids(batch)) if self.bond_type is not None else None
        for layer, norm in zip(self.layers, self.norms):
            neighbor = flat[dst] if bond is None else flat[dst] + bond.to(flat.dtype)
            msg = layer(torch.cat([flat[src], neighbor, crosses], dim=-1))
            agg = torch.zeros_like(flat).index_add_(0, src, msg.to(flat.dtype)) / degree.clamp_min(1.0)
            flat = flat + norm(agg).to(flat.dtype)
        return flat.reshape(b, n, d)


class PRISMDiT(nn.Module):
    def __init__(self, cfg: PRISMDiTConfig):
        super().__init__()
        self.cfg = cfg
        d, h = cfg.d_model, cfg.num_heads
 # ---- atom chemistry / site features
        self.element = nn.Embedding(120, d)
        self.nh = nn.Embedding(6, d)
        self.hyb = nn.Embedding(5, d)
        self.degree = nn.Embedding(13, d)
        self.dof = nn.Embedding(4, d)
        self.site_pg = nn.Embedding(33, d)
        self.comp_dim = nn.Embedding(4, d)
        self.mult_proj = nn.Linear(2, d)
        self.chem_norm = RMSNorm(d)
        self.graph = PeriodicGraphEncoder(d, cfg.num_graph_layers, cfg.chemical_features)
        self.formal_charge = nn.Linear(2, d, bias=False) if cfg.chemical_features else None
        self.geom = nn.Sequential(nn.Linear(3 + 6 * cfg.num_fourier, d), nn.SiLU(), nn.Linear(d, d))
        self.atom_sc = zero_module(nn.Linear(3, d)) if cfg.self_conditioning else None
 # ---- lattice tokens
        self.lattice_in = nn.Sequential(nn.Linear(3 + 3 + 1 + 1 + 6 + 6, d), nn.SiLU(), nn.Linear(d, d))
        self.axis = nn.Embedding(3, d)
        self.lattice_sc = zero_module(nn.Linear(6, d)) if cfg.self_conditioning else None
 # ---- global condition
        self.time = TimeEmbedding(d, num_fourier_freqs=16, hidden_dim=d)
        self.sg = nn.Embedding(231, d)
        self.template = nn.Embedding(NUM_LATTICE_TEMPLATES, d)
        self.category = nn.Embedding(len(CATEGORIES), d)
        self.counts = nn.Sequential(nn.Linear(5, d), nn.SiLU(), nn.Linear(d, d))
        self.cond_norm = RMSNorm(d)
 # ---- pair bias
        if cfg.pair_bias:
            self.rbf = GaussianRBF(num_rbf=cfg.num_rbf, cutoff=cfg.contact_cutoff)
            self.contact_mlp = nn.Sequential(nn.Linear(cfg.num_rbf + 6 * 2, cfg.d_pair), nn.SiLU(), nn.Linear(cfg.d_pair, h))
            self.bond_mlp = nn.Sequential(nn.Linear(3 + 1 + 16, cfg.d_pair), nn.SiLU(), nn.Linear(cfg.d_pair, h))
            self.bond_rbf = GaussianRBF(num_rbf=16, cutoff=4.0)
            self.bond_type_bias = nn.Embedding(NUM_BOND_TYPES, h) if cfg.chemical_features else None
            self.hop = nn.Embedding(MAX_HOPS + 2, h)
            self.same_orbit = nn.Parameter(torch.zeros(h))
            self.same_component = nn.Parameter(torch.zeros(h))
            self.same_type = nn.Parameter(torch.zeros(h))
            self.token_pair = nn.Parameter(torch.zeros(4, h))
        self.blocks = nn.ModuleList(
            CrystalDiTBlock(
                d_model=d,
                d_cond=d,
                num_heads=h,
                d_ffn=cfg.d_ffn,
                attention_backend=cfg.attention_backend,
                pair_bias_enabled=cfg.pair_bias,
            )
            for _ in range(cfg.num_layers)
        )
        self.final = FinalAdaNorm(d, d)
        self.atom_head = zero_module(nn.Linear(d, 3))
        self.lattice_head = nn.Sequential(RMSNorm(3 * d), nn.Linear(3 * d, d), nn.SiLU(), zero_module(nn.Linear(d, 6)))

 # ------------------------------------------------------------------
    def atom_tokens(self, batch: PeriodicBatch, geo: OrbitGeometry, frac: Tensor, cart: Tensor, sc_full: Tensor | None) -> Tensor:
        orbit = batch.atom_orbit
        mult = batch.orbit_mult[orbit].float()
        g = batch.n_ops.float()[:, None].expand_as(mult)
        site = torch.stack([torch.log(g / mult.clamp_min(1)), torch.log(mult.clamp_min(1)) / 5], dim=-1)
        chem = (
            self.element(batch.atom_z.clamp(0, 119))
            + self.nh(batch.atom_nh)
            + self.hyb(batch.atom_hyb)
            + self.degree(batch.atom_degree)
            + self.dof(batch.orbit_dof[orbit])
            + self.site_pg(batch.orbit_site_pg[orbit].clamp(0, 32))
            + self.comp_dim(batch.atom_comp_dim.clamp(0, 3))
            + self.mult_proj(site)
        )
        if self.formal_charge is not None:
            chem = chem + self.formal_charge(formal_charge_features(batch).to(chem.dtype))
        chem = self.graph(self.chem_norm(chem), batch)
        geom_in = torch.cat([cart / self.cfg.coord_scale, fourier(frac, self.cfg.num_fourier)], dim=-1)
        hidden = chem + self.geom(geom_in)
        if self.atom_sc is not None and sc_full is not None:
            hidden = hidden + self.atom_sc(sc_full)
        return hidden * batch.atom_valid.unsqueeze(-1)

    def lattice_tokens(self, lattice: Tensor, z: Tensor, q_mask: Tensor, n_atoms: Tensor, sc_q: Tensor | None) -> Tensor:
        b = lattice.shape[0]
        with torch.autocast("cuda", enabled=False):
            inv_t = torch.linalg.inv(lattice.float()).transpose(-1, -2)
            volume = torch.det(lattice.float()).abs().clamp_min(1e-6)
        lengths = lattice.norm(dim=-1, keepdim=True)
        log_v = (torch.log(volume / n_atoms.float().clamp_min(1)) / 3.0)[:, None, None].expand(b, 3, 1)
        feats = torch.cat(
            [
                lattice / self.cfg.coord_scale / 4,
                inv_t * self.cfg.coord_scale,
                lengths / self.cfg.coord_scale / 4,
                log_v,
                z[:, None, :].expand(b, 3, 6),
                q_mask[:, None, :].expand(b, 3, 6),
            ],
            dim=-1,
        )
        tokens = self.lattice_in(feats) + self.axis.weight[None]
        if self.lattice_sc is not None and sc_q is not None:
            tokens = tokens + self.lattice_sc(sc_q)[:, None, :]
        return tokens

    def condition(self, batch: PeriodicBatch, t: Tensor) -> Tensor:
        n = batch.n_atoms.float()
        dim_mean = (batch.atom_comp_dim.float() * batch.atom_valid).sum(-1) / n.clamp_min(1)
        counts = torch.stack(
            [torch.log1p(n), torch.log1p(batch.n_orbits.float()), torch.log(batch.n_ops.float()), dim_mean, (batch.orbit_dof < 3).float().new_zeros(n.shape)],
            dim=-1,
        )
        special = torch.zeros_like(n).index_add_(0, batch.orbit_batch, (batch.orbit_dof < 3).float())
        counts[:, 4] = special / batch.n_orbits.float().clamp_min(1)
        cond = self.time(t * 1000.0) + self.sg(batch.sg) + self.template(batch.template) + self.category(batch.category) + self.counts(counts)
        return self.cond_norm(cond)

    def pair_bias(self, batch: PeriodicBatch, frac: Tensor, lattice: Tensor, dtype: torch.dtype) -> Tensor:
        b, n = batch.atom_valid.shape
        L = n + 3
        h = self.cfg.num_heads
 # geometric features depend only on the noisy state, which the
 # self-conditioning pre-pass and the main pass share: the flow sets a
 # fresh ``state_version`` token whenever the state changes
        version = batch.cache.get("state_version")
        cached = batch.cache.get("pair_geometry")
        if version is not None and cached is not None and cached[0] is version:
            feat, closest = cached[1]
        else:
            feat, _, closest = multi_image_rbf(frac.float(), lattice.float(), batch.atom_valid, self.rbf, self.cfg.contact_cutoff, self.cfg.max_images)
            if version is not None:
                batch.cache["pair_geometry"] = (version, (feat, closest))
        contact = self.contact_mlp(torch.cat([feat, fourier(closest, 2)], dim=-1).to(self.contact_mlp[0].weight.dtype))
        atom_bias = contact + self.hop(graph_hops(batch).long())
        same_orbit = (batch.atom_orbit[:, :, None] == batch.atom_orbit[:, None, :]).unsqueeze(-1)
        same_comp = (batch.atom_component[:, :, None] == batch.atom_component[:, None, :]).unsqueeze(-1)
        same_type = (batch.atom_comp_type[:, :, None] == batch.atom_comp_type[:, None, :]).unsqueeze(-1) & ~same_comp
        atom_bias = atom_bias + same_orbit * self.same_orbit + same_comp * self.same_component + same_type * self.same_type
        if batch.edge_src.numel():
            fi = frac[batch.edge_batch, batch.edge_src]
            fj = frac[batch.edge_batch, batch.edge_dst]
            with torch.autocast("cuda", enabled=False):
                vec = torch.einsum("ek,ekl->el", (fj + batch.edge_shift.to(frac.dtype) - fi).float(), lattice[batch.edge_batch].float())
            dist = vec.norm(dim=-1, keepdim=True)
            bond_feat = torch.cat([vec / 2.0, dist, self.bond_rbf(dist.squeeze(-1))], dim=-1)
            bond = self.bond_mlp(bond_feat.to(self.bond_mlp[0].weight.dtype))
            if self.bond_type_bias is not None:
                bond = bond + self.bond_type_bias(edge_bond_ids(batch)).to(bond.dtype)
            flat = atom_bias.reshape(b * n * n, h)
            index = batch.edge_batch * n * n + batch.edge_src * n + batch.edge_dst
            flat = flat.index_add(0, index, bond.to(flat.dtype))
            atom_bias = flat.reshape(b, n, n, h)
        bias = torch.zeros(b, L, L, h, device=frac.device, dtype=atom_bias.dtype)
        bias[:, 3:, 3:] = atom_bias
        bias[:, :3, :3] = self.token_pair[0]
        bias[:, :3, 3:] = self.token_pair[1]
        bias[:, 3:, :3] = self.token_pair[2]
        valid = torch.cat([torch.ones(b, 3, device=frac.device, dtype=torch.bool), batch.atom_valid], dim=1)
        bias = bias * (valid[:, :, None] & valid[:, None, :]).unsqueeze(-1)
        return bias.permute(0, 3, 1, 2).to(dtype).contiguous()

 # ------------------------------------------------------------------
    def forward(
        self,
        batch: PeriodicBatch,
        w: Tensor,
        lattice: Tensor,
        z: Tensor,
        q_mask: Tensor,
        t: Tensor,
        self_condition: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Predict normalized velocities ``(v_w [O,3], v_z [B,6])``.

 ``w`` are free coordinates in Å, ``lattice`` the decoded current
 lattice, ``z`` the whitened lattice state. ``self_condition`` is
 ``(dw_residual [O,3] (normalized), dz_residual [B,6], present [B])``.
 """

        geo = OrbitGeometry(batch, lattice.float())
        frac, cart = geo.expand(w.float())
        sc_full = sc_q = None
        if self.cfg.self_conditioning and self_condition is not None:
            dw, dz, present = self_condition
            orbit_present = present[batch.orbit_batch].unsqueeze(-1).to(dw.dtype)
            sc_full = geo.expand_vectors((dw * orbit_present).float())
            sc_q = dz * present.unsqueeze(-1).to(dz.dtype) * q_mask
        atoms = self.atom_tokens(batch, geo, frac, cart, sc_full)
        lat = self.lattice_tokens(lattice.float(), z.float(), q_mask.float(), batch.n_atoms, sc_q)
        hidden = torch.cat([lat.to(atoms.dtype), atoms], dim=1)
        valid = torch.cat([torch.ones(batch.batch_size, 3, device=w.device, dtype=torch.bool), batch.atom_valid], dim=1)
        cond = self.condition(batch, t)
        bias = self.pair_bias(batch, frac.detach(), lattice.detach(), hidden.dtype) if self.cfg.pair_bias else None
        for block in self.blocks:
            if self.cfg.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = checkpoint(lambda hh, blk=block: blk(hh, condition=cond, token_valid=valid, attention_bias=bias), hidden, use_reentrant=False)
            else:
                hidden = block(hidden, condition=cond, token_valid=valid, attention_bias=bias)
        hidden = self.final(hidden, cond)
        v_full = self.atom_head(hidden[:, 3:]).float() * batch.atom_valid.unsqueeze(-1)
        v_w = geo.pullback(v_full)
        v_z = self.lattice_head(hidden[:, :3].reshape(batch.batch_size, -1)).float() * q_mask
        return v_w, v_z
