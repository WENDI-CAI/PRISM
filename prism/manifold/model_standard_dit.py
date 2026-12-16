"""Hardware-aligned, square-matrix Full-Cell Symmetry-Expanded DiT velocity field for crystals.

Design highlights:
1. State on ASU Wyckoff Manifold, Computation on Full-Cell + 3x3x3 Supercell Physical Atoms:
 - Input ASU orbit coordinates w are expanded via OrbitGeometry.expand(w, L) into all N
 physical atoms in the unit cell (3 lattice tokens + N full-cell atom tokens, padded to
 a multiple of TOKEN_ALIGN = 16 for Ampere m16n8k16 Tensor Core MMA tiles).
 - Every symmetry-expanded atom i in the unit cell is an explicit token carrying its own
 3D Cartesian & fractional coordinates, boundary-continuous 3-torus Fourier features
 sin/cos(2*pi*k*f_i), generating space-group operator (R_{g(i)}, t_{g(i)}), connected-
 component 3D Center-of-Mass (CoM) frame, and deterministic chemical/VSEPR/ring invariants.
2. 3x3x3 Supercell Dual-Graph Message Passing on All N Full-Cell Atoms:
 - Covalent Bond Graph G_cov: O(E_cov) message passing on unwrapped covalent/coordination bonds.
 - 3x3x3 Supercell Non-Bonded Contact Graph G_pbc: O(N * k) message passing over the k nearest
 non-bonded neighbors (v, n_0) across all 27 unit cells (n_0 = -round(f_v - f_u)), directly
 capturing both in-cell inter-component packing and 2x2x2 / 3x3x3 supercell boundary contacts.
3. Width-expanded, depth-pruned, square-matrix DiT trunk (d_model = 1536 = 12*128,
 d_ffn = 1536 = 12*128, num_heads = 12 with head_dim = 128, num_layers = 8,
 d_cond = 768 = 6*128) with attention_bias = None (FlashAttention-2 fast path).
4. Full-Cell 3D Velocity + Covalent/Supercell Edge Force Readout & Exact Reynolds Pullback:
 - Each full-cell atom i predicts its 3D Cartesian velocity + covalent bond forces + 3x3x3
 supercell non-bonded contact forces, which are pulled back via OrbitGeometry.pullback
 onto the ASU Wyckoff tangent spaces C_r(L) * dof_mask, guaranteeing 100% exact space-group
 and special-Wyckoff symmetry preservation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from prism.core.lattice_manifold import NUM_LATTICE_TEMPLATES
from prism.models.common import (
    GaussianRBF,
    MPFeatureMixer,
    RMSNorm,
    ResidualFFN,
    TimeEmbedding,
    mp_residual,
    zero_module,
)
from prism.models.crystal_dit.blocks import CrystalDiTBlock, FinalAdaNorm
from prism.periodic.deterministic_chemistry import (
    DETERMINISTIC_CHEMISTRY_CONTRACT,
    FORMAL_CHARGE_OFFSET,
    MAX_COORDINATION_NUMBER,
    MAX_DETERMINISTIC_H,
    NUM_DETERMINISTIC_BOND_TYPES,
    NUM_DETERMINISTIC_HYB_CLASSES,
    NUM_LONE_PAIR_BINS,
    NUM_RESONANCE_BOND_TYPES,
    NUM_RING_CLASSES,
    extract_deterministic_chemistry,
)
from prism.manifold.data import CATEGORIES, PeriodicBatch
from prism.manifold.orbit import OrbitGeometry, fp32

TOKEN_ALIGN = 16


@dataclass
class StandardOrbitDiTConfig:
    architecture: str = "standard_orbit_dit"
    input_contract: str = DETERMINISTIC_CHEMISTRY_CONTRACT
    periodic_representation: str = "partner_ports"
    backbone: str = "dit"
    prediction_type: str = "velocity"
    d_model: int = 1536
    d_cond: int | None = None
    num_heads: int = 12
    num_layers: int = 8
    d_ffn: int = 1536
    num_graph_layers: int = 2
    num_bond_rbf: int = 251
    bond_cutoff: float = 12.0
    num_covalent_rbf: int = 256
    covalent_cutoff: float = 12.0
    num_self_rbf: int = 32
    self_cutoff: float = 48.0
    num_vdw_rbf: int = 64
    vdw_cutoff: float = 8.0
    num_pbc_rbf: int = 123
    pbc_cutoff: float = 10.0
    pbc_knn: int = 12
    num_fourier: int = 4
    coord_scale: float = 8.0
    time_embedding_scale: float = 1000.0
    self_conditioning: bool = False
    pair_bias: bool = False
    chemical_features: bool = True
    attention_backend: str = "sdpa"
    qk_norm: bool = True
    learned_attention_temperature: bool = False
    dropout: float = 0.0
    lattice_dropout: float = 0.0
    drop_path_rate: float = 0.0
    spectral_cross_attn: bool = False
    spec_token_dropout: float = 0.0
    attn_dropout: bool | float = 0.0
    gradient_checkpointing: bool = False
    compute_geometry_mode: str = "optimized"


@fp32
def canonicalize_full_cell_components(
    batch: PeriodicBatch,
    frac: Tensor,
    lattice: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Translate every independent connected component as a rigid whole into the unit cell [0, 1)^3.

 1. Multi-op 0D molecules (``atom_comp_dim == 0`` spanning multiple space-group operations)
 are first reunited into a single contiguous rigid body using topological intra-component
 ``edge_shift`` propagation (with CoM nearest-image fallback when edges are absent).
 2. Each contiguous component block (each entire 0D molecule, or each ``(comp, op)`` ASU
 repeating unit for 1D/2D/3D polymeric networks) is translated as a rigid whole by the
 integer lattice vector ``dn in Z^3`` that maximizes the number of its atoms falling inside
 ``[0, 1)^3`` (tie-broken by component CoM closest to ``[0.5, 0.5, 0.5]``).
 3. Individual atoms are NEVER wrapped independently, preserving all intra-component bond
 geometries and exact autograd Jacobians ``d(frac_cell)/d(w) = d(frac)/d(w)``.
 """
    bsz, n_max = batch.atom_valid.shape
    if n_max == 0:
        zero_shift = torch.zeros_like(frac)
        cart_out = torch.bmm(frac, lattice) if lattice is not None else None
        return frac, cart_out, zero_shift

    with torch.no_grad():
        device = frac.device
        valid = batch.atom_valid
        vf = valid.float()
        n_sub_total = bsz * n_max

        topo = batch.cache.get("_canon_comp_topo") if hasattr(batch, "cache") else None
        if topo is None or topo[0].device != device or topo[0].shape != (bsz, n_max):
            comp = batch.atom_component.long().clamp(0, max(0, n_max - 1))
            op = batch.atom_op.long().clamp_min(0)
            is_0d = (batch.atom_comp_dim == 0) & valid
            b_arange = torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1)

            same_sub = (
                (comp.unsqueeze(2) == comp.unsqueeze(1))
                & (op.unsqueeze(2) == op.unsqueeze(1))
                & valid.unsqueeze(2)
            )
            sub_local = torch.argmax(same_sub.to(torch.uint8), dim=-1)
            sub_id = b_arange * n_max + sub_local  # [B, N] in [0, B * N)

            same_block = (
                (comp.unsqueeze(2) == comp.unsqueeze(1))
                & (is_0d.unsqueeze(2) | (op.unsqueeze(2) == op.unsqueeze(1)))
                & valid.unsqueeze(2)
            )
            block_local = torch.argmax(same_block.to(torch.uint8), dim=-1)
            block_id_2d = b_arange * n_max + block_local  # [B, N] in [0, B * N)

            sub_shift_topo = torch.zeros((n_sub_total, 3), device=device, dtype=torch.float32)
            reached = torch.zeros(n_sub_total, device=device, dtype=torch.bool)
            reached.scatter_(0, block_id_2d.reshape(-1), valid.reshape(-1))

            if batch.edge_src.numel() > 0:
                eb = batch.edge_batch.long()
                eu = batch.edge_src.long()
                ev = batch.edge_dst.long()
                u_f = eb * n_max + eu
                v_f = eb * n_max + ev
                comp_f = comp.reshape(-1)
                op_f = op.reshape(-1)
                sub_f = sub_id.reshape(-1)
                e_0d_inter = (
                    (batch.atom_comp_dim.reshape(-1).index_select(0, u_f) == 0)
                    & (comp_f.index_select(0, u_f) == comp_f.index_select(0, v_f))
                    & (op_f.index_select(0, u_f) != op_f.index_select(0, v_f))
                )
                inter_idx = torch.nonzero(e_0d_inter, as_tuple=False).squeeze(-1)
                if inter_idx.numel() > 0:
                    su = sub_f.index_select(0, u_f.index_select(0, inter_idx))
                    sv = sub_f.index_select(0, v_f.index_select(0, inter_idx))
                    d_e = batch.edge_shift.index_select(0, inter_idx).float()
                    for _ in range(4):
                        can_prop = reached.index_select(0, su) & (~reached.index_select(0, sv))
                        prop_idx = torch.nonzero(can_prop, as_tuple=False).squeeze(-1)
                        if prop_idx.numel() == 0:
                            break
                        sv_p = sv.index_select(0, prop_idx)
                        su_p = su.index_select(0, prop_idx)
                        de_p = d_e.index_select(0, prop_idx)
                        sub_shift_topo[sv_p] = sub_shift_topo.index_select(0, su_p) + de_p
                        reached[sv_p] = True

            unreached_0d = is_0d & (~reached[sub_id])
            unreached_idx = torch.nonzero(unreached_0d.reshape(-1), as_tuple=False).squeeze(-1)
            has_unreached = unreached_idx.numel() > 0
            u_sub_cached = sub_id.reshape(-1).index_select(0, unreached_idx) if has_unreached else None
            u_anc_cached = block_id_2d.reshape(-1).index_select(0, unreached_idx) if has_unreached else None
            deltas_cached = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=device, dtype=torch.float32)
            topo = (sub_id, block_id_2d, is_0d, sub_shift_topo, u_sub_cached, u_anc_cached, has_unreached, deltas_cached)
            if hasattr(batch, "cache"):
                batch.cache["_canon_comp_topo"] = topo

        sub_id, block_id_2d, is_0d, sub_shift_topo, u_sub_cached, u_anc_cached, has_unreached, deltas = topo
        if has_unreached:
            sub_shift = sub_shift_topo.clone()
            sub_sum = torch.zeros((n_sub_total, 3), device=device, dtype=torch.float32).index_add_(
                0, sub_id.reshape(-1), (frac.float() * vf.unsqueeze(-1)).reshape(-1, 3)
            )
            sub_cnt = torch.zeros((n_sub_total, 1), device=device, dtype=torch.float32).index_add_(
                0, sub_id.reshape(-1), vf.reshape(-1, 1)
            )
            sub_mean = sub_sum / sub_cnt.clamp_min(1.0)
            sub_shift.index_copy_(
                0,
                u_sub_cached,
                -torch.round(sub_mean.index_select(0, u_sub_cached) - sub_mean.index_select(0, u_anc_cached)),
            )
        else:
            sub_shift = sub_shift_topo

        shift_0d = sub_shift[sub_id] * is_0d.unsqueeze(-1).float()
        f1 = frac.float() + shift_0d

        block_id = block_id_2d.reshape(-1)
        f1_flat = f1.reshape(-1, 3)
        vf_flat = vf.reshape(-1, 1)

        block_sum = torch.zeros((n_sub_total, 3), device=device, dtype=torch.float32).index_add_(
            0, block_id, f1_flat * vf_flat
        )
        block_cnt = torch.zeros((n_sub_total, 1), device=device, dtype=torch.float32).index_add_(
            0, block_id, vf_flat
        )
        block_mean = block_sum / block_cnt.clamp_min(1.0)
        s0_block = -torch.floor(block_mean)

        x0 = f1_flat + s0_block[block_id]
        x_cand = x0.unsqueeze(-1) + deltas.view(1, 1, 5)
        in_cell = ((x_cand >= 0.0) & (x_cand < 1.0)).float() * vf_flat.unsqueeze(-1)
        cand_counts = torch.zeros((n_sub_total, 15), device=device, dtype=torch.float32).index_add_(
            0, block_id, in_cell.reshape(-1, 15)
        ).view(n_sub_total, 3, 5)
        mean_cand = (block_mean + s0_block).unsqueeze(-1) + deltas.view(1, 1, 5)
        score = cand_counts - 1.0e-3 * (mean_cand - 0.5).abs()
        best_delta = deltas[score.argmax(dim=-1)]
        s_block = (s0_block + best_delta)[block_id].view(bsz, n_max, 3)
        atom_cell_shift = (shift_0d + s_block).round() * vf.unsqueeze(-1)

    frac_cell = (frac + atom_cell_shift.to(frac.dtype)) * valid.unsqueeze(-1).to(frac.dtype)
    cart_cell = torch.bmm(frac_cell, lattice) if lattice is not None else None
    return frac_cell, cart_cell, atom_cell_shift.to(frac.dtype)


@fp32
def canonicalize_asu_orbits(
    batch: PeriodicBatch,
    w: Tensor,
    lattice: Tensor,
) -> Tensor:
    """Translate general-position ASU fragments of w into [0, 1)^3 without wrapping individual atoms."""
    geo = OrbitGeometry(batch, lattice.float())
    rep = geo.rep_frac(w.float()).clone()
    n_orbits = rep.shape[0]
    if n_orbits == 0:
        return w

    with torch.no_grad():
        dof = batch.orbit_dof
        ob = batch.orbit_batch
        valid = batch.atom_valid
        ao = batch.atom_orbit
        aop = batch.atom_op
        parent = list(range(n_orbits))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        if batch.edge_src.numel() > 0:
            eb = batch.edge_batch.long().cpu().numpy()
            eu = batch.edge_src.long().cpu().numpy()
            ev = batch.edge_dst.long().cpu().numpy()
            esh = batch.edge_shift.cpu().numpy()
            ao_np = ao.cpu().numpy()
            aop_np = aop.cpu().numpy()
            for k in range(len(eb)):
                b_k, u_k, v_k = int(eb[k]), int(eu[k]), int(ev[k])
                if aop_np[b_k, u_k] == 0 and aop_np[b_k, v_k] == 0 and not (esh[k] != 0).any():
                    ra, rb = find(int(ao_np[b_k, u_k])), find(int(ao_np[b_k, v_k]))
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)

        frags = [find(o) for o in range(n_orbits)]
        by_frag: dict[int, list[int]] = {}
        for o, f_id in enumerate(frags):
            by_frag.setdefault(f_id, []).append(o)

        rep_np = rep.detach().cpu().numpy()
        dof_np = dof.detach().cpu().numpy()
        ob_np = ob.detach().cpu().numpy()
        ao_np = ao.detach().cpu().numpy()
        aop_np = aop.detach().cpu().numpy()
        valid_np = valid.detach().cpu().numpy()
        rot_np = batch.rot.detach().cpu().numpy().round().astype(int)
        eb_np = batch.edge_batch.long().cpu().numpy() if batch.edge_src.numel() > 0 else None
        eu_np = batch.edge_src.long().cpu().numpy() if batch.edge_src.numel() > 0 else None
        ev_np = batch.edge_dst.long().cpu().numpy() if batch.edge_src.numel() > 0 else None

        changed = False
        for orbits in by_frag.values():
            if not all(int(dof_np[o]) == 3 for o in orbits):
                continue
            coords = rep_np[orbits]
            dn = [0, 0, 0]
            for axis in range(3):
                x = coords[:, axis]
                xm = float(x.mean())
                cands = set(int(v) for v in x // 1.0) | {int(xm // 1.0)}
                best_d = 0
                best_key = (-1, -1e18)
                for d_int in sorted(cands):
                    xn = x - d_int
                    cnt = int(((xn >= 0.0) & (xn < 1.0)).sum())
                    key = (cnt, -abs((xm - d_int) - 0.5))
                    if key > best_key:
                        best_key = key
                        best_d = d_int
                dn[axis] = best_d
            if dn == [0, 0, 0]:
                continue
            b_idx = int(ob_np[orbits[0]])
            orbit_set = set(orbits)
            if eb_np is not None:
                m_edges = [idx for idx in range(len(eb_np)) if int(eb_np[idx]) == b_k] if False else [
                    idx for idx in range(len(eb_np)) if int(eb_np[idx]) == b_idx
                ]
                if m_edges:
                    n_b = valid_np.shape[1]
                    atom_dn = [[0, 0, 0] for _ in range(n_b)]
                    for a_i in range(n_b):
                        if valid_np[b_idx, a_i] and int(ao_np[b_idx, a_i]) in orbit_set:
                            r_mat = rot_np[b_idx, int(aop_np[b_idx, a_i])]
                            atom_dn[a_i] = [
                                int(dn[0] * r_mat[row, 0] + dn[1] * r_mat[row, 1] + dn[2] * r_mat[row, 2])
                                for row in range(3)
                            ]
                    if any(atom_dn[int(eu_np[e_i])] != atom_dn[int(ev_np[e_i])] for e_i in m_edges):
                        continue
            dn_t = torch.tensor(dn, device=rep.device, dtype=rep.dtype)
            rep[orbits] = rep[orbits] - dn_t
            changed = True

    if not changed:
        return w
    return geo.w_from_rep(rep).to(w.dtype)


def _fourier_features(frac: Tensor, num_freqs: int) -> Tensor:
    freqs = torch.arange(1, num_freqs + 1, device=frac.device, dtype=frac.dtype)
    phase = 2.0 * torch.pi * frac.unsqueeze(-1) * freqs
    return torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1).flatten(-2)


def _tag_muon(linear: nn.Linear) -> nn.Linear:
    linear._sala_muon = True
    return linear


try:
    import triton as _triton_idx
    import triton.language as _tl_idx

    @_triton_idx.jit
    def _triton_scatter_add_bf16_kernel(
        src_ptr, idx_ptr, out_ptr,
        M, D: _tl_idx.constexpr, BLOCK_D: _tl_idx.constexpr,
    ):
        pid_m = _tl_idx.program_id(0)
        pid_d = _tl_idx.program_id(1)
        if pid_m >= M:
            return
        d_row = _tl_idx.load(idx_ptr + pid_m)
        offs_d = pid_d * BLOCK_D + _tl_idx.arange(0, BLOCK_D)
        mask_d = offs_d < D
        val = _tl_idx.load(src_ptr + pid_m * D + offs_d, mask=mask_d, other=0.0).to(_tl_idx.float32)
        _tl_idx.atomic_add(out_ptr + d_row * D + offs_d, val, mask=mask_d)

    def _fast_bf16_scatter_add_2d(src: Tensor, idx: Tensor, n_out: int) -> Tensor:
        M, D = src.shape
        out = torch.zeros((n_out, D), device=src.device, dtype=torch.float32)
        if M == 0:
            return out.to(dtype=src.dtype)
        src_c = src.contiguous()
        BLOCK_D = min(512, _triton_idx.next_power_of_2(D))
        grid = (M, _triton_idx.cdiv(D, BLOCK_D))
        _triton_scatter_add_bf16_kernel[grid](
            src_c, idx, out, M, D=D, BLOCK_D=BLOCK_D, num_warps=4
        )
        return out.to(dtype=src.dtype)
except Exception:  # pragma: no cover
    _fast_bf16_scatter_add_2d = None


class _FastIndexSelect0(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, idx: Tensor) -> Tensor:
        ctx.save_for_backward(idx)
        ctx.n = x.shape[0]
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (idx,) = ctx.saved_tensors
        if grad_out.dtype in (torch.bfloat16, torch.float16):
            if False and _fast_bf16_scatter_add_2d is not None:
                return _fast_bf16_scatter_add_2d(grad_out, idx, ctx.n), None
            out = torch.zeros(
                (ctx.n, *grad_out.shape[1:]),
                device=grad_out.device,
                dtype=torch.float32,
            )
            out.index_add_(0, idx, grad_out.float())
            return out.to(dtype=grad_out.dtype), None
        out = grad_out.new_zeros((ctx.n, *grad_out.shape[1:]))
        out.index_add_(0, idx, grad_out)
        return out, None


class _FastIndexAdd0(torch.autograd.Function):
    @staticmethod
    def forward(ctx, msg: Tensor, dst: Tensor, n_nodes: int) -> Tensor:
        ctx.save_for_backward(dst)
        if msg.dtype in (torch.bfloat16, torch.float16):
            if False and _fast_bf16_scatter_add_2d is not None:
                return _fast_bf16_scatter_add_2d(msg, dst, n_nodes)
            out = torch.zeros(
                (n_nodes, *msg.shape[1:]),
                device=msg.device,
                dtype=torch.float32,
            )
            out.index_add_(0, dst, msg.float())
            return out.to(dtype=msg.dtype)
        out = msg.new_zeros((n_nodes, *msg.shape[1:]))
        out.index_add_(0, dst, msg)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (dst,) = ctx.saved_tensors
        return grad_out.index_select(0, dst), None, None


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_gather_silu_scatter_fwd(
        node_ptr, edge_ptr, src_ptr, dst_ptr, out_ptr,
        E, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_e >= E:
            return
        s_idx = tl.load(src_ptr + pid_e)
        d_idx = tl.load(dst_ptr + pid_e)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        nh = tl.load(node_ptr + s_idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        eh = tl.load(edge_ptr + pid_e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        x = nh + eh
        msg = (x * tl.sigmoid(x)).to(node_ptr.dtype.element_ty).to(tl.float32)
        tl.atomic_add(out_ptr + d_idx * D + offs_d, msg, mask=mask_d)

    @triton.jit
    def _triton_gather_silu_scatter_bwd(
        grad_out_ptr, node_ptr, edge_ptr, src_ptr, dst_ptr,
        grad_node_ptr, grad_edge_ptr,
        E, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_e >= E:
            return
        s_idx = tl.load(src_ptr + pid_e)
        d_idx = tl.load(dst_ptr + pid_e)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        go = tl.load(grad_out_ptr + d_idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        nh = tl.load(node_ptr + s_idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        eh = tl.load(edge_ptr + pid_e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        x = nh + eh
        sig = tl.sigmoid(x)
        dsilu = sig * (1.0 + x * (1.0 - sig))
        g_in = go * dsilu
        tl.store(grad_edge_ptr + pid_e * D + offs_d, g_in.to(grad_edge_ptr.dtype.element_ty), mask=mask_d)
        tl.atomic_add(grad_node_ptr + s_idx * D + offs_d, g_in, mask=mask_d)

    @triton.jit
    def _triton_ediff_add_silu_fwd(
        node_ptr, edge_ptr, src_ptr, dst_ptr, out_ptr,
        E, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_e >= E:
            return
        s_idx = tl.load(src_ptr + pid_e)
        d_idx = tl.load(dst_ptr + pid_e)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        ns = tl.load(node_ptr + s_idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        nd = tl.load(node_ptr + d_idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        eh = tl.load(edge_ptr + pid_e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        x = ns - nd + eh
        msg = (x * tl.sigmoid(x)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + pid_e * D + offs_d, msg, mask=mask_d)

    @triton.jit
    def _triton_ediff_add_silu_bwd(
        grad_msg_ptr, node_ptr, edge_ptr, src_ptr, dst_ptr,
        grad_node_ptr, grad_edge_ptr,
        E, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_e >= E:
            return
        s_idx = tl.load(src_ptr + pid_e)
        d_idx = tl.load(dst_ptr + pid_e)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        gm = tl.load(grad_msg_ptr + pid_e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ns = tl.load(node_ptr + s_idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        nd = tl.load(node_ptr + d_idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        eh = tl.load(edge_ptr + pid_e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        x = ns - nd + eh
        sig = tl.sigmoid(x)
        dsilu = sig * (1.0 + x * (1.0 - sig))
        g_in = gm * dsilu
        tl.store(grad_edge_ptr + pid_e * D + offs_d, g_in.to(grad_edge_ptr.dtype.element_ty), mask=mask_d)
        tl.atomic_add(grad_node_ptr + s_idx * D + offs_d, g_in, mask=mask_d)
        tl.atomic_add(grad_node_ptr + d_idx * D + offs_d, -g_in, mask=mask_d)

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False


class _FusedGatherSiluScatterAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, node_h: Tensor, edge_h: Tensor, src: Tensor, dst: Tensor, n_nodes: int) -> Tensor:
        E, D = edge_h.shape
        nh_c = node_h.contiguous()
        eh_c = edge_h.contiguous()
        ctx.save_for_backward(nh_c, eh_c, src, dst)
        ctx.n_nodes = int(n_nodes)
        out = torch.zeros((n_nodes, D), device=node_h.device, dtype=torch.float32)
        BLOCK_D = min(512, triton.next_power_of_2(D))
        grid = (E, triton.cdiv(D, BLOCK_D))
        _triton_gather_silu_scatter_fwd[grid](
            nh_c, eh_c, src, dst, out, E, D=D, BLOCK_D=BLOCK_D, num_warps=4
        )
        return out.to(dtype=node_h.dtype)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        node_h, edge_h, src, dst = ctx.saved_tensors
        E, D = edge_h.shape
        grad_node = torch.zeros((ctx.n_nodes, D), device=node_h.device, dtype=torch.float32)
        grad_edge = torch.empty_like(edge_h)
        BLOCK_D = min(512, triton.next_power_of_2(D))
        grid = (E, triton.cdiv(D, BLOCK_D))
        _triton_gather_silu_scatter_bwd[grid](
            grad_out.contiguous(), node_h, edge_h, src, dst,
            grad_node, grad_edge, E, D=D, BLOCK_D=BLOCK_D, num_warps=4
        )
        return grad_node.to(dtype=node_h.dtype), grad_edge, None, None, None


class _FusedEdgeDiffAddSilu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, node_h: Tensor, edge_h: Tensor, src: Tensor, dst: Tensor) -> Tensor:
        E, D = edge_h.shape
        nh_c = node_h.contiguous()
        eh_c = edge_h.contiguous()
        ctx.save_for_backward(nh_c, eh_c, src, dst)
        out = torch.empty_like(eh_c)
        BLOCK_D = min(512, triton.next_power_of_2(D))
        grid = (E, triton.cdiv(D, BLOCK_D))
        _triton_ediff_add_silu_fwd[grid](
            nh_c, eh_c, src, dst, out, E, D=D, BLOCK_D=BLOCK_D, num_warps=4
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        node_h, edge_h, src, dst = ctx.saved_tensors
        N, D = node_h.shape
        E = edge_h.shape[0]
        grad_node = torch.zeros((N, D), device=node_h.device, dtype=torch.float32)
        grad_edge = torch.empty_like(edge_h)
        BLOCK_D = min(512, triton.next_power_of_2(D))
        grid = (E, triton.cdiv(D, BLOCK_D))
        _triton_ediff_add_silu_bwd[grid](
            grad_out.contiguous(), node_h, edge_h, src, dst,
            grad_node, grad_edge, E, D=D, BLOCK_D=BLOCK_D, num_warps=4
        )
        return grad_node.to(dtype=node_h.dtype), grad_edge, None, None


class _FastEdgeDiffGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, src: Tensor, dst: Tensor) -> Tensor:
        ctx.save_for_backward(src, dst)
        ctx.n = x.shape[0]
        return x.index_select(0, src) - x.index_select(0, dst)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        src, dst = ctx.saved_tensors
        if grad_out.dtype in (torch.bfloat16, torch.float16):
            g = grad_out.float()
            out = torch.zeros(
                (ctx.n, *grad_out.shape[1:]),
                device=grad_out.device,
                dtype=torch.float32,
            )
            out.index_add_(0, src, g)
            out.index_add_(0, dst, g, alpha=-1.0)
            return out.to(dtype=grad_out.dtype), None, None
        out = grad_out.new_zeros((ctx.n, *grad_out.shape[1:]))
        out.index_add_(0, src, grad_out)
        out.index_add_(0, dst, grad_out, alpha=-1.0)
        return out, None, None


class GeometricSparseGraphBlock(nn.Module):
    """Node-centric O(N + E) periodic graph message passing with square d x d matrices."""

    def __init__(self, d_model: int, edge_dim: int, zero_init: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_msg = RMSNorm(d_model, elementwise_affine=False, eps=1.0e-6)
        self.node_proj = _tag_muon(nn.Linear(d_model, d_model, bias=False))
        self.edge_proj = nn.Linear(edge_dim, d_model, bias=False)
        msg_linear = _tag_muon(nn.Linear(d_model, d_model, bias=False))
        self.msg_out = zero_module(msg_linear) if zero_init else msg_linear
        self.gate_msg = nn.Parameter(torch.full((d_model,), 0.1))

        self.norm_ffn = RMSNorm(d_model, elementwise_affine=False, eps=1.0e-6)
        self.update = ResidualFFN(d_model, d_model, dropout=dropout)
        if zero_init:
            zero_module(self.update.down_proj)
        self.gate_ffn = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(
        self,
        hidden: Tensor,
        edge_src_flat: Tensor,
        edge_dst_flat: Tensor,
        edge_feat: Tensor,
        inv_deg: Tensor | None = None,
    ) -> Tensor:
        if edge_src_flat.numel() == 0 or hidden.shape[0] == 0:
            return hidden
        normed = self.norm_msg(hidden)
        node_h = self.node_proj(normed)
        edge_h = self.edge_proj(edge_feat.to(node_h.dtype))
        if _HAS_TRITON and node_h.is_cuda and node_h.dtype in (torch.bfloat16, torch.float16):
            agg = _FusedGatherSiluScatterAdd.apply(node_h, edge_h, edge_src_flat, edge_dst_flat, hidden.shape[0])
        else:
            msg = F.silu(_FastIndexSelect0.apply(node_h, edge_src_flat) + edge_h)
            agg = _FastIndexAdd0.apply(msg, edge_dst_flat, hidden.shape[0])
        if inv_deg is None:
            deg = torch.zeros((hidden.shape[0], 1), device=hidden.device, dtype=torch.float32)
            deg.index_add_(
                0,
                edge_dst_flat,
                torch.ones((edge_dst_flat.shape[0], 1), device=hidden.device, dtype=torch.float32),
            )
            inv_deg = deg.clamp_min(1.0).reciprocal()
        agg = self.msg_out(agg * inv_deg.to(agg.dtype))
        hidden = mp_residual(hidden, agg, self.gate_msg)
        hidden = mp_residual(hidden, self.update(self.norm_ffn(hidden)), self.gate_ffn)
        return hidden


class OrbitSymmetryFusionGate(nn.Module):
    """Gated residual fusion between full-cell N atom tokens and O symmetry-orbit pooled features."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, elementwise_affine=False, eps=1.0e-6)
        self.orbit_proj = _tag_muon(nn.Linear(d_model, d_model, bias=False))
        self.diff_scale = nn.Parameter(torch.full((d_model,), 0.5))
        self.gate = nn.Parameter(torch.full((d_model,), 0.05))

    def forward(
        self,
        hidden: Tensor,
        atom_orbit: Tensor,
        atom_valid: Tensor,
        orbit_counts: Tensor,
        n_orbits_total: int,
        n_max: int,
        safe_orbit_flat: Tensor | None = None,
        orbit_extra_fn=None,
    ) -> Tensor:
        if n_orbits_total == 0 or n_max == 0:
            return hidden
        bsz = hidden.shape[0]
        d = hidden.shape[-1]
        atom_h = hidden[:, 3 : 3 + n_max]
        dtype = atom_h.dtype
        valid_f = atom_valid.unsqueeze(-1).to(dtype)
        if safe_orbit_flat is None:
            safe_orbit_flat = atom_orbit.clamp(0, max(0, n_orbits_total - 1)).reshape(-1)
        atom_h_masked = atom_h.reshape(-1, d)
        pooled_sum = _FastIndexAdd0.apply(atom_h_masked, safe_orbit_flat, n_orbits_total)
        pooled = (pooled_sum.float() / orbit_counts.unsqueeze(-1)).to(dtype)
        orbit_proj_h = F.silu(self.orbit_proj(self.norm(pooled)))
        g = torch.tanh(self.gate).to(dtype)
        s = self.diff_scale.to(dtype)
        orbit_delta = g * (orbit_proj_h - s * pooled)
        if orbit_extra_fn is not None:
            orbit_delta = orbit_delta + orbit_extra_fn(pooled)
        bcast_delta = _FastIndexSelect0.apply(orbit_delta, safe_orbit_flat).view(bsz, n_max, d)
        atom_h_new = (atom_h * (1.0 + g * s) + bcast_delta) * valid_f
        if hidden.shape[1] == 3 + n_max:
            return torch.cat((hidden[:, :3], atom_h_new), dim=1)
        return torch.cat((hidden[:, :3], atom_h_new, hidden[:, 3 + n_max :]), dim=1)


class StandardOrbitDiT(nn.Module):
    """Full-Cell Symmetry-Expanded Atom-Token DiT + 3x3x3 Supercell Graph with Reynolds Pullback."""

    architecture = "standard_orbit_dit"
    token_layout = "full_cell_expanded"
    prediction_type = "velocity"
    supports_full_velocity_output = True

    def __init__(self, cfg: StandardOrbitDiTConfig) -> None:
        super().__init__()
        if cfg.input_contract != DETERMINISTIC_CHEMISTRY_CONTRACT:
            raise ValueError(
                f"StandardOrbitDiT requires input_contract={DETERMINISTIC_CHEMISTRY_CONTRACT!r}"
            )
        if cfg.periodic_representation != "partner_ports":
            raise ValueError("StandardOrbitDiT requires periodic_representation='partner_ports'")
        if cfg.pair_bias:
            raise ValueError("StandardOrbitDiT forbids 4D pair_bias; set pair_bias=False")
        if cfg.prediction_type != "velocity":
            raise ValueError("StandardOrbitDiT requires prediction_type='velocity'")

        self.cfg = cfg
        d = int(cfg.d_model)
        h = int(cfg.num_heads)
        if d % h != 0:
            raise ValueError(f"d_model={d} must be divisible by num_heads={h}")
        d_cond = int(cfg.d_cond) if cfg.d_cond is not None else (d // 2 if d >= 1024 else d)
        self.d_cond = d_cond

 # 1. Deterministic chemical, VSEPR electronic & ring embeddings (zero-unknown contract)
        self.element_emb = nn.Embedding(119, d, padding_idx=0)
        self.period_emb = nn.Embedding(8, d, padding_idx=0)
        self.group_emb = nn.Embedding(21, d, padding_idx=0)
        self.block_emb = nn.Embedding(5, d, padding_idx=0)
        self.nh_emb = nn.Embedding(MAX_DETERMINISTIC_H + 1, d)
        self.charge_emb = nn.Embedding(2 * FORMAL_CHARGE_OFFSET + 1, d)
        self.cn_emb = nn.Embedding(MAX_COORDINATION_NUMBER + 1, d)
        self.hyb_det_emb = nn.Embedding(NUM_DETERMINISTIC_HYB_CLASSES, d, padding_idx=0)
        self.lone_pair_emb = nn.Embedding(NUM_LONE_PAIR_BINS, d)
        self.ring_class_emb = nn.Embedding(NUM_RING_CLASSES, d)
        self.comp_dim_emb = nn.Embedding(4, d)
        self.comp_charge_emb = nn.Embedding(2 * FORMAL_CHARGE_OFFSET + 1, d)
        self.coord_port_proj = nn.Sequential(
            nn.Linear(2 * NUM_DETERMINISTIC_BOND_TYPES + 11, d, bias=False),
            nn.SiLU(),
            _tag_muon(nn.Linear(d, d, bias=False)),
        )
        self.atom_chem_mixer = MPFeatureMixer(8, d)

 # 2. Live 3D sparse covalent bond graph encoder on all N full-cell atoms
        self.bond_rbf = GaussianRBF(cfg.num_bond_rbf, cfg.bond_cutoff)
        self.bond_type_emb = nn.Embedding(NUM_DETERMINISTIC_BOND_TYPES, cfg.num_bond_rbf)
        self.bond_resonance_emb = nn.Embedding(NUM_RESONANCE_BOND_TYPES, cfg.num_bond_rbf)
        self.bond_ring_proj = nn.Linear(4, cfg.num_bond_rbf, bias=False)
        self.bond_strain_shift_proj = zero_module(nn.Linear(10, cfg.num_bond_rbf, bias=False))
        edge_dim = cfg.num_bond_rbf + 5
        self.graph_blocks = nn.ModuleList(
            [GeometricSparseGraphBlock(d, edge_dim, dropout=cfg.dropout) for _ in range(cfg.num_graph_layers)]
        )

 # 3. Live 3x3x3 Supercell Non-Bonded Contact Graph on all N full-cell atoms
        self.pbc_rbf = GaussianRBF(cfg.num_pbc_rbf, cfg.pbc_cutoff)
        pbc_edge_dim = cfg.num_pbc_rbf + 5  # 123 + 5 = 128 (128-aligned)
        self.pbc_graph_block = GeometricSparseGraphBlock(d, pbc_edge_dim, zero_init=True, dropout=cfg.dropout)

 # 4. Full-cell atom symmetry operator (R_{g(i)}, t_{g(i)}), Wyckoff subspace & 3D spatial embeddings
        self.dof_emb = nn.Embedding(4, d)
        self.site_pg_emb = nn.Embedding(32, d)
        self.wyckoff_geom_proj = nn.Sequential(
            nn.Linear(14, d, bias=False),
            nn.SiLU(),
            _tag_muon(nn.Linear(d, d, bias=False)),
        )
        self.sym_op_proj = zero_module(nn.Linear(12, d, bias=False))
        orbit_spatial_dim = 9 + 6 * cfg.num_fourier
        self.orbit_spatial_proj = nn.Sequential(
            nn.Linear(orbit_spatial_dim, d),
            nn.SiLU(),
            _tag_muon(nn.Linear(d, d, bias=False)),
        )
        self.comp_com_proj = zero_module(nn.Linear(7, d, bias=False))
        self.conf_geom_proj = zero_module(nn.Linear(16, d, bias=False))
        self.self_condition_proj = (
            zero_module(nn.Linear(5, d, bias=False)) if cfg.self_conditioning else None
        )
        self.orbit_token_type = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.orbit_mixer = MPFeatureMixer(
            6 + int(cfg.self_conditioning),
            d,
        )

 # 5. Lattice manifold token embedder (3 tokens)
        self.lattice_geom_proj = nn.Sequential(
            nn.Linear(20, d),
            nn.SiLU(),
            _tag_muon(nn.Linear(d, d, bias=False)),
        )
        self.lattice_axis_emb = nn.Embedding(3, d)
        self.lattice_sc_proj = (
            zero_module(nn.Linear(6, d, bias=False)) if cfg.self_conditioning else None
        )
        self.lattice_mixer = MPFeatureMixer(2 + int(cfg.self_conditioning), d)

 # 6. Global AdaLN condition embedder (width d_cond)
        self.time_emb = TimeEmbedding(d_cond)
        self.sg_emb = nn.Embedding(231, d_cond)
        self.template_emb = nn.Embedding(NUM_LATTICE_TEMPLATES, d_cond)
        self.category_emb = nn.Embedding(len(CATEGORIES), d_cond)
        self.count_proj = nn.Sequential(
            nn.Linear(3, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond, bias=False),
        )
        self.cond_mixer = MPFeatureMixer(5, d_cond)

 # 7. Wide, depth-pruned, square-matrix DiT trunk operating on (3 + N) full-cell tokens
        self.blocks = nn.ModuleList(
            [
                CrystalDiTBlock(
                    d_model=d,
                    d_cond=d_cond,
                    num_heads=h,
                    d_ffn=cfg.d_ffn,
                    dropout=cfg.dropout,
                    attn_dropout=float(cfg.attn_dropout),
                    use_flash=True,
                    qk_norm=cfg.qk_norm,
                    learned_attention_temperature=cfg.learned_attention_temperature,
                    attention_backend=cfg.attention_backend,
                    pair_bias_enabled=False,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.orbit_fusion_gates = nn.ModuleList(
            [OrbitSymmetryFusionGate(d) for _ in range(cfg.num_layers)]
        )
        self.final_norm = FinalAdaNorm(d, d_cond)

 # 8. Full-Cell 3D Velocity + Covalent & 3x3x3 Supercell Contact Force Readout Heads
        self.orbit_vel_head = nn.Sequential(
            _tag_muon(nn.Linear(d, d)),
            nn.SiLU(),
            zero_module(nn.Linear(d, 3)),
        )
        self.post_node_proj = _tag_muon(nn.Linear(d, d, bias=False))
        self.post_edge_proj = nn.Linear(edge_dim, d, bias=False)
        self.post_sym_edge_proj = zero_module(nn.Linear(12, d, bias=False))
        self.post_edge_force_out = zero_module(nn.Linear(d, 2, bias=False))

        self.post_pbc_edge_proj = nn.Linear(pbc_edge_dim, d, bias=False)
        self.post_pbc_force_out = zero_module(nn.Linear(d, 2, bias=False))

        d_conf = min(d, 128)
        self.post_conf_node_proj = nn.Linear(d, d_conf, bias=False)
        self.post_ang13_proj = nn.Linear(4, d_conf, bias=False)
        self.post_ang13_force_out = zero_module(nn.Linear(d_conf, 2, bias=False))
        self.post_tor14_proj = nn.Linear(12, d_conf, bias=False)
        self.post_tor14_force_out = zero_module(nn.Linear(d_conf, 3, bias=False))

        self.lattice_vel_head = nn.Sequential(
            _tag_muon(nn.Linear(d, d)),
            nn.SiLU(),
            nn.Flatten(start_dim=1),
            zero_module(nn.Linear(3 * d, 6)),
        )

    @fp32
    def _live_edge_features(
        self,
        chem,
        frac: Tensor,
        lattice: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute live 3D bond geometry + bond order + resonance/ring topology on full-cell covalent edges in O(E)."""
        n_max = frac.shape[1]
        if chem.edge_src.numel() == 0:
            empty_idx = chem.edge_src
            empty_feat = frac.new_empty((0, self.cfg.num_bond_rbf + 5))
            return empty_idx, empty_idx, empty_feat
        eb = chem.edge_graph
        u = chem.edge_src
        v = chem.edge_dst
        shift = chem.edge_shift
        src_flat = eb * n_max + u
        dst_flat = eb * n_max + v
        frac_flat = frac.reshape(-1, 3)
        d_frac = frac_flat.index_select(0, dst_flat) + shift - frac_flat.index_select(0, src_flat)
        d_cart = torch.bmm(d_frac.unsqueeze(1), lattice.index_select(0, eb)).squeeze(1)
        dist = d_cart.norm(dim=-1)
        unit = d_cart / dist.clamp_min(1e-6).unsqueeze(-1)
        d0 = (
            chem.edge_ideal_dist.to(dist.dtype)
            if getattr(chem, "edge_ideal_dist", None) is not None and chem.edge_ideal_dist.numel() == dist.numel()
            else torch.full_like(dist, 1.50)
        )
        cyc_sh = (
            chem.edge_cycle_shift.to(dist.dtype)
            if getattr(chem, "edge_cycle_shift", None) is not None and chem.edge_cycle_shift.shape == shift.shape
            else shift.to(dist.dtype)
        )
        rel_strain = ((dist - d0) / d0.clamp_min(0.8)).clamp(-2.0, 6.0)
        tanh_strain = torch.tanh((dist - d0) / 0.35)
        z_flat = chem.atom_z.reshape(-1)
        same_chem = (z_flat.index_select(0, src_flat) == z_flat.index_select(0, dst_flat)).to(dist.dtype)
        strain_shift_in = torch.cat(
            (
                rel_strain.unsqueeze(-1),
                tanh_strain.unsqueeze(-1),
                (d0 / 2.0).unsqueeze(-1),
                shift.to(dist.dtype).clamp(-3.0, 3.0),
                cyc_sh.clamp(-3.0, 3.0),
                same_chem.unsqueeze(-1),
            ),
            dim=-1,
        )
        rbf = (
            self.bond_rbf(dist)
            + self.bond_type_emb(chem.edge_type)
            + self.bond_resonance_emb(chem.edge_resonance_type)
            + self.bond_ring_proj(chem.edge_ring_flags.to(dist.dtype))
            + self.bond_strain_shift_proj(strain_shift_in)
        )
        crosses = (shift.abs().sum(dim=-1, keepdim=True) > 0).to(dist.dtype)
        scaled_d = (dist / self.cfg.coord_scale).unsqueeze(-1)
        feat = torch.cat((rbf, unit, scaled_d, crosses), dim=-1)
        src_flat = eb * n_max + u
        dst_flat = eb * n_max + v
        return src_flat, dst_flat, feat

    @torch.no_grad()
    @fp32
    def _live_supercell_pbc_edges(
        self,
        batch: PeriodicBatch,
        frac: Tensor,
        lattice: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Build 3x3x3 supercell periodic minimum-image k-NN non-bonded contact graph on all N full-cell atoms.

 For every valid full-cell atom u in [0, N), finds the k nearest non-bonded full-cell
 atoms (v, n_0) across all 27 unit cells (n_0 = -round(f_v - f_u)), returning directed
 edges (pbc_src_flat, pbc_dst_flat, pbc_feat, pbc_unit, pbc_dist).
 """
        bsz, n_max = batch.atom_valid.shape
        device = frac.device
        if n_max <= 1:
            empty_i = torch.zeros(0, device=device, dtype=torch.long)
            empty_f = frac.new_empty((0, self.cfg.num_pbc_rbf + 5))
            empty_u = frac.new_empty((0, 3))
            empty_d = frac.new_empty((0, 1))
            return empty_i, empty_i, empty_f, empty_u, empty_d

        cache = getattr(batch, "cache", None)
        if not self.training and isinstance(cache, dict):
            state_ver = cache.get("state_version")
            last_ver = cache.get("_pbc_last_state_ver")
            if state_ver is not None and state_ver is last_ver:
                pbc_cnt = int(cache.get("_pbc_knn_step_cnt", 1)) - 1
            else:
                pbc_cnt = int(cache.get("_pbc_knn_step_cnt", 0))
                cache["_pbc_knn_step_cnt"] = pbc_cnt + 1
                cache["_pbc_last_state_ver"] = state_ver
            total_steps = int(cache.get("ode_total_steps", 24))
            t_now_val = float(cache.get("_ode_t_now", 1.0))
            can_skip_knn = (total_steps > 20) and (t_now_val >= 0.40) and (pbc_cnt % 2 == 1)
            cached_knn = cache.get("_pbc_knn_topo")
            if cached_knn is not None and can_skip_knn and cached_knn[0] == bsz:
                _, b_idx, src_flat, dst_flat, n0_sel, is_inter_or_bd = cached_knn
                if b_idx.numel() == 0:
                    empty_i = torch.zeros(0, device=device, dtype=torch.long)
                    empty_f = frac.new_empty((0, self.cfg.num_pbc_rbf + 5))
                    empty_u = frac.new_empty((0, 3))
                    empty_d = frac.new_empty((0, 1))
                    return empty_i, empty_i, empty_f, empty_u, empty_d
                frac_flat = frac.reshape(bsz * n_max, 3)
                df_sel = frac_flat.index_select(0, dst_flat) - frac_flat.index_select(0, src_flat) + n0_sel
                d_vec = torch.bmm(df_sel.unsqueeze(1), lattice.index_select(0, b_idx)).squeeze(1)
                d_val = d_vec.norm(dim=-1)
                unit = d_vec / d_val.clamp_min(1.0e-6).unsqueeze(-1)
                rbf = self.pbc_rbf(d_val)
                scaled_d = (d_val / self.cfg.coord_scale).unsqueeze(-1)
                feat = torch.cat((rbf, unit, scaled_d, is_inter_or_bd), dim=-1)
                return src_flat, dst_flat, feat, unit, d_val.unsqueeze(-1)

        static_pair_key = ("_pbc_static_pair_v1", bsz, n_max, batch.atom_valid.data_ptr(), batch.atom_valid._version)
        static_pair = cache.get(static_pair_key) if isinstance(cache, dict) else None
        if static_pair is None:
            idx_n = torch.arange(n_max, device=device)
            not_diag = idx_n.view(1, n_max, 1) != idx_n.view(1, 1, n_max)
            valid_pair_base = batch.atom_valid.unsqueeze(2) & batch.atom_valid.unsqueeze(1) & not_diag
            comp = batch.atom_component.long()
            op = batch.atom_op.long()
            is_0d = batch.atom_comp_dim == 0
            same_asu_base = (comp.unsqueeze(2) == comp.unsqueeze(1)) & (
                is_0d.unsqueeze(2) | (op.unsqueeze(2) == op.unsqueeze(1))
            )
            static_pair = (valid_pair_base, same_asu_base)
            if isinstance(cache, dict):
                cache[static_pair_key] = static_pair
        valid_pair_base, same_asu_base = static_pair

        knn_dtype = torch.bfloat16 if (frac.is_cuda and bsz * n_max * n_max >= 65536) else frac.dtype
        f_knn = frac.to(knn_dtype)
        l_knn = lattice.to(knn_dtype)
        df_knn = f_knn.unsqueeze(2) - f_knn.unsqueeze(1)
        n0_knn = -torch.round(df_knn)
        same_cell_zero = n0_knn.abs().sum(dim=-1) == 0
        df_knn.add_(n0_knn)
        dist = torch.bmm(df_knn.view(bsz, n_max * n_max, 3), l_knn).view(bsz, n_max, n_max, 3).norm(dim=-1)

        same_asu_frag = same_asu_base & same_cell_zero
        valid_pair = (
            valid_pair_base
            & ((~same_asu_frag) | (dist > 2.38))
            & (dist <= float(self.cfg.pbc_cutoff))
            & (dist > 1.0e-5)
        )
        masked_dist = torch.where(valid_pair, dist.float(), torch.full((bsz, n_max, n_max), 1.0e6, device=device, dtype=torch.float32))
        k = min(int(self.cfg.pbc_knn), n_max)
        top_dist, top_v = torch.topk(masked_dist, k=k, dim=-1, largest=False)  # [B, N, k]
        top_valid = top_dist < 5.0e5
        b_idx, u_idx, k_idx = torch.nonzero(top_valid, as_tuple=True)
        if b_idx.numel() == 0:
            empty_i = torch.zeros(0, device=device, dtype=torch.long)
            empty_f = frac.new_empty((0, self.cfg.num_pbc_rbf + 5))
            empty_u = frac.new_empty((0, 3))
            empty_d = frac.new_empty((0, 1))
            if not self.training and isinstance(cache, dict):
                cache["_pbc_knn_topo"] = (bsz, empty_i, empty_i, empty_i, empty_u, empty_d)
            return empty_i, empty_i, empty_f, empty_u, empty_d

        v_idx = top_v[b_idx, u_idx, k_idx]
        src_flat = b_idx * n_max + u_idx
        dst_flat = b_idx * n_max + v_idx
        frac_flat = frac.float().reshape(bsz * n_max, 3)
        df_raw = frac_flat.index_select(0, dst_flat) - frac_flat.index_select(0, src_flat)
        n0_sel = -torch.round(df_raw)
        d_vec = torch.bmm((df_raw + n0_sel).unsqueeze(1), lattice.float().index_select(0, b_idx)).squeeze(1)
        d_val = d_vec.norm(dim=-1)
        unit = d_vec / d_val.clamp_min(1.0e-6).unsqueeze(-1)
        rbf = self.pbc_rbf(d_val)
        is_inter_or_bd = (~same_asu_frag[b_idx, u_idx, v_idx]).to(d_val.dtype).unsqueeze(-1)
        scaled_d = (d_val / self.cfg.coord_scale).unsqueeze(-1)
        feat = torch.cat((rbf, unit, scaled_d, is_inter_or_bd), dim=-1)
        if not self.training and isinstance(cache, dict):
            cache["_pbc_knn_topo"] = (bsz, b_idx, src_flat, dst_flat, n0_sel, is_inter_or_bd)
        return src_flat, dst_flat, feat, unit, d_val.unsqueeze(-1)

    @torch.no_grad()
    @fp32
    def _live_torsion_and_angle_features(
        self,
        chem,
        frac: Tensor,
        lattice: Tensor,
        bsz: int,
        n_max: int,
    ) -> Tensor:
        """Compute live 1-3 bond-angle (4-ch) and 4-body 1-4 dihedral/torsion (12-ch) features per full-cell atom."""
        flat_n = bsz * n_max
        out_13 = frac.new_zeros((flat_n, 4), dtype=torch.float32)
        out_14 = frac.new_zeros((flat_n, 12), dtype=torch.float32)
        self._cached_conf_basis = None
        if flat_n == 0:
            return frac.new_zeros((bsz, n_max, 16), dtype=torch.float32)

        frac_flat = frac.reshape(flat_n, 3)
        ang13_basis = None
        tor14_basis = None

 # 1. Live 1-3 bond-angle cosine & distance strain features (4 channels)
        if getattr(chem, "ang13_u", None) is not None and chem.ang13_u.numel() > 0:
            ab = chem.ang13_batch
            sa = chem.ang13_sa
            sc = chem.ang13_sc
            d13_0 = chem.ang13_ideal_dist
            u_idx_13 = chem.ang13_u_flat if getattr(chem, "ang13_u_flat", None) is not None else (ab * n_max + chem.ang13_u)
            a_idx_13 = chem.ang13_a_flat if getattr(chem, "ang13_a_flat", None) is not None else (ab * n_max + chem.ang13_a)
            c_idx_13 = chem.ang13_c_flat if getattr(chem, "ang13_c_flat", None) is not None else (ab * n_max + chem.ang13_c)

            f_u = frac_flat.index_select(0, u_idx_13)
            df_uac = torch.stack(
                (frac_flat.index_select(0, a_idx_13) + sa - f_u, frac_flat.index_select(0, c_idx_13) + sc - f_u),
                dim=1,
            )  # [A, 2, 3]
            r_uac = torch.bmm(df_uac, lattice.index_select(0, ab))
            r_ua, r_uc = r_uac[:, 0], r_uac[:, 1]
            n_ua = r_ua.norm(dim=-1).clamp_min(1.0e-5)
            n_uc = r_uc.norm(dim=-1).clamp_min(1.0e-5)
            cos_th = (r_ua * r_uc).sum(dim=-1) / (n_ua * n_uc)
            r_ac = r_uc - r_ua
            d_13 = r_ac.norm(dim=-1)
            u_13_chord = r_ac / d_13.clamp_min(1.0e-5).unsqueeze(-1)
            bis_vec = (r_ua / n_ua.unsqueeze(-1)) + (r_uc / n_uc.unsqueeze(-1))
            u_13_bis = bis_vec / bis_vec.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)
            rel_13 = ((d_13 - d13_0) / d13_0.clamp_min(1.0)).clamp(-2.0, 4.0)
            tanh_13 = torch.tanh((d_13 - d13_0) / 0.35)
            f13 = torch.stack((cos_th, rel_13.abs(), tanh_13, d_13 / self.cfg.coord_scale), dim=-1)
            ang13_basis = (u_idx_13, a_idx_13, c_idx_13, f13, u_13_chord, u_13_bis)

            out_13.index_add_(0, u_idx_13, f13)
            out_13.index_add_(0, a_idx_13, f13)
            out_13.index_add_(0, c_idx_13, f13)
            if getattr(chem, "ang13_inv_cnt", None) is not None:
                out_13 = out_13 * chem.ang13_inv_cnt
            else:
                cnt_13 = frac.new_zeros((flat_n, 1), dtype=torch.float32)
                ones_13 = frac.new_ones((u_idx_13.numel(), 1), dtype=torch.float32)
                for idx_t in (u_idx_13, a_idx_13, c_idx_13):
                    cnt_13.index_add_(0, idx_t, ones_13)
                out_13 = out_13 / cnt_13.clamp_min(1.0)

 # 2. Live 4-body dihedral/torsion harmonics (cos/sin phi, 2phi, 3phi) & 1-4 distance/planarity (12 channels)
        if getattr(chem, "tor14_u", None) is not None and chem.tor14_u.numel() > 0:
            tb = chem.tor14_batch
            sua = chem.tor14_sua
            suv = chem.tor14_suv
            svd = chem.tor14_svd
            is_pl = chem.tor14_is_planar.float()
            is_ac = chem.tor14_is_acyclic_conj.float()
            u_idx_14 = chem.tor14_u_flat if getattr(chem, "tor14_u_flat", None) is not None else (tb * n_max + chem.tor14_u)
            v_idx_14 = chem.tor14_v_flat if getattr(chem, "tor14_v_flat", None) is not None else (tb * n_max + chem.tor14_v)
            a_idx_14 = chem.tor14_a_flat if getattr(chem, "tor14_a_flat", None) is not None else (tb * n_max + chem.tor14_a)
            d_idx_14 = chem.tor14_d_flat if getattr(chem, "tor14_d_flat", None) is not None else (tb * n_max + chem.tor14_d)

            f_tu = frac_flat.index_select(0, u_idx_14)
            f_tv = frac_flat.index_select(0, v_idx_14)
            df_t = torch.stack(
                (
                    frac_flat.index_select(0, a_idx_14) + sua - f_tu,
                    f_tv + suv - f_tu,
                    frac_flat.index_select(0, d_idx_14) + svd - f_tv,
                ),
                dim=1,
            )  # [T, 3, 3]
            b_all = torch.bmm(df_t, lattice.index_select(0, tb))
            b0, b1, b2 = b_all[:, 0], b_all[:, 1], b_all[:, 2]
            r_ad = b1 + b2 - b0
            d_ad_raw = r_ad.norm(dim=-1)
            u_14_chord = r_ad / d_ad_raw.clamp_min(1.0e-5).unsqueeze(-1)
            d_14 = d_ad_raw / self.cfg.coord_scale

            b1_u = b1 / b1.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)
            v_perp = b0 - (b0 * b1_u).sum(dim=-1, keepdim=True) * b1_u
            w_perp = b2 - (b2 * b1_u).sum(dim=-1, keepdim=True) * b1_u
            vn = v_perp.norm(dim=-1).clamp_min(1.0e-5)
            wn = w_perp.norm(dim=-1).clamp_min(1.0e-5)
            denom = vn * wn
            cross_b1_v = torch.cross(b1_u, v_perp, dim=-1)
            n_tor_a = cross_b1_v / vn.unsqueeze(-1)
            n_tor_d = torch.cross(b1_u, w_perp, dim=-1) / wn.unsqueeze(-1)
            cos_p = ((v_perp * w_perp).sum(dim=-1) / denom).clamp(-1.0, 1.0)
            sin_p = ((cross_b1_v * w_perp).sum(dim=-1) / denom).clamp(-1.0, 1.0)
            cos_2p = cos_p.square() - sin_p.square()
            sin_2p = 2.0 * sin_p * cos_p
            cos_3p = 4.0 * cos_p * cos_p.square() - 3.0 * cos_p
            sin_3p = 3.0 * sin_p - 4.0 * sin_p * sin_p.square()

            planar_strain = sin_p.square() * is_pl
            stagger_strain = 0.5 * (1.0 + cos_3p) * (1.0 - is_pl)
            trans_strain = F.relu(cos_p + 0.5) * is_ac
            f14 = torch.stack(
                (
                    cos_p,
                    sin_p,
                    cos_2p,
                    sin_2p,
                    cos_3p,
                    sin_3p,
                    planar_strain,
                    stagger_strain,
                    trans_strain,
                    d_14.clamp(0.0, 4.0),
                    is_pl,
                    is_ac,
                ),
                dim=-1,
            )
            tor14_basis = (u_idx_14, v_idx_14, a_idx_14, d_idx_14, f14, n_tor_a, n_tor_d, u_14_chord)

            out_14.index_add_(0, u_idx_14, f14)
            out_14.index_add_(0, v_idx_14, f14)
            out_14.index_add_(0, a_idx_14, f14)
            out_14.index_add_(0, d_idx_14, f14)
            if getattr(chem, "tor14_inv_cnt", None) is not None:
                out_14 = out_14 * chem.tor14_inv_cnt
            else:
                cnt_14 = frac.new_zeros((flat_n, 1), dtype=torch.float32)
                ones_14 = frac.new_ones((u_idx_14.numel(), 1), dtype=torch.float32)
                for idx_t in (u_idx_14, v_idx_14, a_idx_14, d_idx_14):
                    cnt_14.index_add_(0, idx_t, ones_14)
                out_14 = out_14 / cnt_14.clamp_min(1.0)

        self._cached_conf_basis = (ang13_basis, tor14_basis)
        return torch.cat((out_13, out_14), dim=-1).view(bsz, n_max, 16)

    @fp32
    def _wyckoff_orbit_geometry_features(
        self,
        batch: PeriodicBatch,
        geo: OrbitGeometry,
    ) -> Tensor:
        """Exact tangent subspace projector P_r = C_r^T C_r, anchor a_r, and log multiplicities."""
        projector = torch.bmm(geo.C.transpose(-1, -2), geo.C).flatten(-2)  # [O_total, 9]
        anchor = batch.orbit_anchor.float()                                # [O_total, 3]
        mult = batch.orbit_mult.float().clamp_min(1.0)
        order = (batch.n_ops[batch.orbit_batch].float() / mult).clamp_min(1.0)
        return torch.cat((projector, anchor, mult.log().unsqueeze(-1), order.log().unsqueeze(-1)), dim=-1)

    def _encode_full_cell_atoms(
        self,
        batch: PeriodicBatch,
        geo: OrbitGeometry,
        frac: Tensor,
        cart: Tensor,
        w: Tensor,
        sc_info: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Encode all N symmetry-expanded physical atoms in the unit cell and their 3x3x3 supercell graph."""
        chem = extract_deterministic_chemistry(batch)
        bsz, n_max = batch.atom_valid.shape
        d = self.cfg.d_model
        valid_mask = batch.atom_valid
        compute_dtype = (
            torch.get_autocast_dtype(frac.device.type)
            if torch.is_autocast_enabled(frac.device.type)
            else self.element_emb.weight.dtype
        )
        valid_f = valid_mask.unsqueeze(-1).to(compute_dtype)

 # 1. Deterministic per-atom chemical, VSEPR electronic & ring embedding on all N full-cell atoms
        cache = getattr(batch, "cache", None)
        static_chem_key = ("_eval_raw_atom_chem", id(self), batch.atom_z.data_ptr(), compute_dtype)
        raw_atom_chem = cache.get(static_chem_key) if (not self.training and isinstance(cache, dict)) else None
        if raw_atom_chem is None:
            coord_port_in = torch.cat(
                (
                    chem.atom_bond_counts,
                    chem.atom_port_counts,
                    chem.atom_comp_log_size,
                    chem.atom_vsepr_features,
                    chem.atom_ring_counts,
                ),
                dim=-1,
            )
            _emb = lambda m, x: F.embedding(x, m.weight.to(compute_dtype), m.padding_idx)
            raw_atom_chem = self.atom_chem_mixer(
                _emb(self.element_emb, chem.atom_z),
                _emb(self.period_emb, chem.atom_period) + _emb(self.group_emb, chem.atom_group) + _emb(self.block_emb, chem.atom_block),
                _emb(self.nh_emb, chem.atom_attached_h),
                _emb(self.charge_emb, chem.atom_charge_idx),
                (
                    _emb(self.cn_emb, chem.atom_total_cn)
                    + _emb(self.hyb_det_emb, chem.atom_hyb_det)
                    + _emb(self.lone_pair_emb, chem.atom_lone_pairs)
                    + _emb(self.ring_class_emb, chem.atom_smallest_ring)
                ),
                _emb(self.comp_dim_emb, chem.atom_comp_dim),
                _emb(self.comp_charge_emb, chem.atom_comp_charge_idx),
                self.coord_port_proj(coord_port_in.to(compute_dtype)),
            ) * valid_f
            if not self.training and isinstance(cache, dict):
                cache[static_chem_key] = raw_atom_chem

 # 2. Sparse covalent bond graph message passing on all N full-cell atoms
        src_flat, dst_flat, edge_feat = self._live_edge_features(chem, frac, geo.lattice)
        flat_h = raw_atom_chem.reshape(bsz * n_max, d)
        inv_deg = None
        if dst_flat.numel() > 0 and len(self.graph_blocks) > 0:
            deg = flat_h.new_zeros((flat_h.shape[0], 1), dtype=torch.float32)
            deg.index_add_(0, dst_flat, flat_h.new_ones((dst_flat.shape[0], 1), dtype=torch.float32))
            inv_deg = deg.clamp_min(1.0).reciprocal()
        for block in self.graph_blocks:
            flat_h = block(flat_h, src_flat, dst_flat, edge_feat, inv_deg=inv_deg)
        atom_h = flat_h.reshape(bsz, n_max, d) * valid_f

 # Canonicalize full-cell components into [0, 1)^3 as rigid connected units without atom wrapping
        frac_cell, cart_cell, atom_cell_shift = canonicalize_full_cell_components(
            batch, frac, geo.lattice
        )

 # 3. 3x3x3 Supercell Non-Bonded Contact Graph message passing on all N full-cell atoms
        pbc_src, pbc_dst, pbc_feat, pbc_unit, pbc_dist = self._live_supercell_pbc_edges(
            batch, frac_cell, geo.lattice
        )
        pbc_inv_deg = None
        if pbc_dst.numel() > 0:
            pbc_deg = torch.zeros((bsz * n_max, 1), device=frac.device, dtype=torch.float32)
            pbc_deg.index_add_(
                0,
                pbc_dst,
                torch.ones((pbc_dst.shape[0], 1), device=frac.device, dtype=torch.float32),
            )
            pbc_inv_deg = pbc_deg.clamp_min(1.0).reciprocal()
        pbc_flat = self.pbc_graph_block(
            atom_h.reshape(bsz * n_max, d),
            pbc_src,
            pbc_dst,
            pbc_feat,
            inv_deg=pbc_inv_deg,
        )
        atom_pbc_h = pbc_flat.reshape(bsz, n_max, d) * valid_f

 # 4. Symmetry-orbit pooled chemical reference broadcast to each full-cell atom (1D index_select/add)
        n_orbits_total = batch.orbit_z.shape[0]
        safe_orbit_flat = geo.safe_orbit_flat
        pooled_orbit = atom_h.new_zeros((n_orbits_total, d), dtype=torch.float32)
        if n_orbits_total > 0 and atom_h.numel() > 0:
            pooled_orbit.index_add_(0, safe_orbit_flat, atom_h.reshape(bsz * n_max, d).float())
        pooled_orbit = (pooled_orbit / geo.counts.unsqueeze(-1)).to(atom_h.dtype)
        orbit_chem_atom = (
            _FastIndexSelect0.apply(pooled_orbit, safe_orbit_flat).view(bsz, n_max, d) * valid_f
            if n_orbits_total > 0 and safe_orbit_flat.numel() > 0
            else atom_h.new_zeros((bsz, n_max, d))
        )

 # 5. Full-cell atom Wyckoff subspace + generating Space-Group Operator (R_{g(i)}, t_{g(i)} + dn_i)
        wyck_raw = self._wyckoff_orbit_geometry_features(batch, geo)
        wyck_orbit = (
            F.embedding(chem.orbit_dof, self.dof_emb.weight.to(atom_h.dtype), self.dof_emb.padding_idx)
            + F.embedding(chem.orbit_site_pg, self.site_pg_emb.weight.to(atom_h.dtype), self.site_pg_emb.padding_idx)
            + self.wyckoff_geom_proj(wyck_raw.to(atom_h.dtype))
        )
        eff_trans = geo.atom_trans + atom_cell_shift.to(geo.atom_trans.dtype)
        sym_op_in = torch.cat((geo.atom_rot.flatten(-2), eff_trans), dim=-1)  # [B, N, 12]
        wyck_bcast = (
            _FastIndexSelect0.apply(wyck_orbit, safe_orbit_flat).view(bsz, n_max, wyck_orbit.shape[-1])
            if n_orbits_total > 0 and safe_orbit_flat.numel() > 0
            else atom_h.new_zeros((bsz, n_max, wyck_orbit.shape[-1]))
        )
        atom_wyck = (
            wyck_bcast.to(atom_h.dtype) + self.sym_op_proj(sym_op_in.to(atom_h.dtype))
        ) * valid_f

 # 6. Full-cell 3D Spatial + Boundary-Continuous Torus Fourier + Connected-Component CoM Frame
        w_masked = (w.float() * geo.dof_mask) / self.cfg.coord_scale  # [O_total, 3]
        w_atom_rep = (
            w_masked.index_select(0, safe_orbit_flat).view(bsz, n_max, 3)
            if n_orbits_total > 0 and safe_orbit_flat.numel() > 0
            else frac.new_zeros((bsz, n_max, 3))
        )
        w_atom_local = (w_atom_rep.unsqueeze(-2) @ geo.atom_rot.transpose(-1, -2)).squeeze(-2)
        cart_scaled = cart_cell.float() / self.cfg.coord_scale
        spatial_in = torch.cat(
            (w_atom_local, cart_scaled, frac_cell.float(), _fourier_features(frac_cell.float(), self.cfg.num_fourier)),
            dim=-1,
        )
        with torch.no_grad():
            vf = valid_mask.float()
            c_max = min(n_max, 64)
            comp_id = batch.atom_component.long().clamp(0, max(0, c_max - 1))
            flat_comp = (
                torch.arange(bsz, device=frac.device, dtype=torch.long).unsqueeze(1) * c_max + comp_id
            ).reshape(-1)
            comp_f_sum = frac_cell.new_zeros((bsz * c_max, 3)).index_add_(
                0, flat_comp, (frac_cell.float() * vf.unsqueeze(-1)).reshape(-1, 3)
            )
            comp_cnt = frac_cell.new_zeros((bsz * c_max, 1)).index_add_(0, flat_comp, vf.reshape(-1, 1))
            comp_f_mean = (comp_f_sum / comp_cnt.clamp_min(1.0)).view(bsz, c_max, 3)
            atom_com_frac = torch.gather(comp_f_mean, 1, comp_id.unsqueeze(-1).expand(bsz, n_max, 3))
            lever_cart = torch.bmm(frac_cell.float() - atom_com_frac, geo.lattice) / self.cfg.coord_scale
            df_com = comp_f_mean.unsqueeze(1) - comp_f_mean.unsqueeze(2)  # [B, C, C, 3]
            n0_com = -torch.round(df_com)
            d_com = torch.matmul(df_com + n0_com, geo.lattice.unsqueeze(1)).norm(dim=-1)  # [B, C, C]
            c_valid_1d = comp_cnt.view(bsz, c_max) > 0.5
            c_idx = torch.arange(c_max, device=frac.device)
            comp_pair_valid = (
                c_valid_1d.unsqueeze(1)
                & c_valid_1d.unsqueeze(2)
                & (c_idx.view(1, c_max, 1) != c_idx.view(1, 1, c_max))
            )
            min_com_d_c = (
                torch.where(comp_pair_valid, d_com, torch.full_like(d_com, 24.0)).amin(dim=-1, keepdim=True)
                / self.cfg.coord_scale
            )
            min_com_d = torch.gather(min_com_d_c, 1, comp_id.unsqueeze(-1))
            com_in = torch.cat((atom_com_frac - torch.floor(atom_com_frac), lever_cart, min_com_d), dim=-1)
        conf_in = self._live_torsion_and_angle_features(chem, frac, geo.lattice, bsz, n_max)
        atom_spatial = (
            self.orbit_spatial_proj(spatial_in.to(atom_h.dtype))
            + self.comp_com_proj(com_in.to(atom_h.dtype))
            + self.conf_geom_proj(conf_in.to(atom_h.dtype))
        ) * valid_f

        type_tok = self.orbit_token_type.to(atom_h.dtype).expand(bsz, n_max, d)
        parts = [orbit_chem_atom, atom_h, atom_wyck, atom_spatial, atom_pbc_h, type_tok]
        if self.self_condition_proj is not None:
            if sc_info is None:
                sc_info = atom_h.new_zeros((bsz, n_max, 5))
            parts.append(self.self_condition_proj(sc_info.to(atom_h.dtype)))

        tokens = self.orbit_mixer(*parts) * valid_f
        return (
            tokens,
            atom_h,
            src_flat,
            dst_flat,
            edge_feat,
            pbc_src,
            pbc_dst,
            pbc_feat,
            pbc_unit,
            pbc_dist,
        )

    def _encode_lattice(
        self,
        lattice: Tensor,
        z: Tensor,
        q_mask: Tensor,
        sc_q: Tensor | None,
    ) -> Tensor:
        bsz = lattice.shape[0]
        inv_t = torch.linalg.inv(lattice.float()).transpose(-1, -2)
        lengths = lattice.float().norm(dim=-1, keepdim=True) / self.cfg.coord_scale
        log_vol = torch.log(torch.det(lattice.float()).clamp_min(1e-6)).view(bsz, 1, 1).expand(bsz, 3, 1)
        z_exp = z.float().unsqueeze(1).expand(bsz, 3, 6)
        m_exp = q_mask.float().unsqueeze(1).expand(bsz, 3, 6)
        lat_in = torch.cat(
            (lattice.float() / self.cfg.coord_scale, inv_t, lengths, log_vol, z_exp, m_exp),
            dim=-1,
        )
        dtype = (
            torch.get_autocast_dtype(lattice.device.type)
            if torch.is_autocast_enabled(lattice.device.type)
            else self.lattice_axis_emb.weight.dtype
        )
        geom = self.lattice_geom_proj(lat_in.to(dtype))
        axes = self.lattice_axis_emb.weight.to(dtype)[None].expand(bsz, 3, -1)
        parts = [geom, axes]
        if self.lattice_sc_proj is not None:
            if sc_q is None:
                sc_q = torch.zeros_like(z)
            parts.append(self.lattice_sc_proj(sc_q.to(dtype)).unsqueeze(1).expand(bsz, 3, -1))
        return self.lattice_mixer(*parts)

    def _encode_condition(self, batch: PeriodicBatch, t: Tensor, o_counts: Tensor) -> Tensor:
        comp_masked = batch.atom_component.long().masked_fill(~batch.atom_valid, -1)
        comp_counts = (comp_masked.amax(dim=-1) + 1).clamp_min(0).to(device=t.device, dtype=torch.float32)
        counts = torch.stack(
            (
                torch.log1p(batch.n_atoms.float()),
                torch.log1p(o_counts.float()),
                torch.log1p(comp_counts),
            ),
            dim=-1,
        )
        t_emb = self.time_emb(t.float() * self.cfg.time_embedding_scale)
        dtype = t_emb.dtype
        return self.cond_mixer(
            t_emb,
            self.sg_emb(batch.sg.clamp(0, 230)),
            self.template_emb(batch.template.clamp(0, NUM_LATTICE_TEMPLATES - 1)),
            self.category_emb(batch.category.clamp(0, len(CATEGORIES) - 1)),
            self.count_proj(counts.to(dtype)),
        )

    def extend_sequence(
        self,
        batch: PeriodicBatch,
        hidden: Tensor,
        valid: Tensor,
        cond: Tensor,
        bias: Tensor | None,
        state: dict,
    ):
        return hidden, valid, cond, None

    def get_orbit_spectral_fn(
        self,
        layer_idx: int,
        batch: PeriodicBatch,
        state: dict,
    ):
        return None

    def forward(
        self,
        batch: PeriodicBatch,
        w: Tensor,
        lattice: Tensor,
        z: Tensor,
        q_mask: Tensor,
        t: Tensor,
        self_condition=None,
        *,
        return_full_velocity: bool = False,
    ) -> tuple[Tensor, Tensor]:
        bsz, n_max = batch.atom_valid.shape
        chem = extract_deterministic_chemistry(batch)
        cache = getattr(batch, "cache", None)
        state_ver = cache.get("state_version") if (not self.training and isinstance(cache, dict)) else None
        step_cache = cache.get("_dit_step_cache") if state_ver is not None else None
        if step_cache is not None and step_cache[0] is state_ver:
            (
                _,
                geo,
                frac,
                cart,
                atom_tokens,
                pre_atom_h,
                src_flat,
                dst_flat,
                edge_feat,
                pbc_src,
                pbc_dst,
                pbc_feat,
                pbc_unit,
                pbc_dist,
                lat_tokens,
                cond,
                cached_conf_basis,
            ) = step_cache
            self._cached_conf_basis = cached_conf_basis
        else:
            geo = OrbitGeometry(batch, lattice.float())
            frac, cart = geo.expand(w.float())

            sc_info = sc_q = None
            if self.cfg.self_conditioning and self_condition is not None:
                dw, dz, present = self_condition[:3]
                dw_masked = dw.float() * geo.dof_mask
                n_orbits_total = batch.orbit_z.shape[0]
                dw_atom = dw_masked[batch.atom_orbit.clamp(0, max(0, n_orbits_total - 1))]
                dw_local = (dw_atom.unsqueeze(-2) @ geo.atom_rot.transpose(-1, -2)).squeeze(-2)
                mag = dw_local.norm(dim=-1, keepdim=True)
                sc_info = torch.cat((dw_local, mag, torch.log1p(mag)), dim=-1) * present[:, None, None].float()
                sc_q = dz.float() * present[:, None].float() * q_mask.float()

            (
                atom_tokens,
                pre_atom_h,
                src_flat,
                dst_flat,
                edge_feat,
                pbc_src,
                pbc_dst,
                pbc_feat,
                pbc_unit,
                pbc_dist,
            ) = self._encode_full_cell_atoms(
                batch,
                geo,
                frac,
                cart,
                w,
                sc_info,
            )
            lat_tokens = self._encode_lattice(lattice, z, q_mask, sc_q)
            o_counts = torch.zeros(bsz, device=w.device, dtype=torch.float32).index_add_(
                0, batch.orbit_batch, torch.ones_like(batch.orbit_batch, dtype=torch.float32)
            )
            cond = self._encode_condition(batch, t, o_counts)
            if state_ver is not None:
                cache["_dit_step_cache"] = (
                    state_ver,
                    geo,
                    frac,
                    cart,
                    atom_tokens,
                    pre_atom_h,
                    src_flat,
                    dst_flat,
                    edge_feat,
                    pbc_src,
                    pbc_dst,
                    pbc_feat,
                    pbc_unit,
                    pbc_dist,
                    lat_tokens,
                    cond,
                    getattr(self, "_cached_conf_basis", None),
                )

 # Full-Cell Token Sequence: [3 Lattice Tokens + N Full-Cell Symmetry-Expanded Atom Tokens]
        hidden = torch.cat((lat_tokens.to(atom_tokens.dtype), atom_tokens), dim=1)
        valid = torch.cat(
            (torch.ones(bsz, 3, device=w.device, dtype=torch.bool), batch.atom_valid),
            dim=1,
        )

        ext_state = dict(
            w=w,
            frac=frac,
            lattice=lattice,
            z=z,
            t=t,
            geo=geo,
            orbit_valid=batch.atom_valid,
            self_condition=self_condition,
        )
        hidden, valid, cond, _ = self.extend_sequence(
            batch,
            hidden,
            valid,
            cond,
            None,
            ext_state,
        )

 # Pad sequence length to multiple of TOKEN_ALIGN (16) for Ampere m16n8k16 Tensor Cores
        pad = (-hidden.shape[1]) % TOKEN_ALIGN
        if pad:
            hidden = F.pad(hidden, (0, 0, 0, pad))
            valid = F.pad(valid, (0, pad), value=False)
        valid._has_valid_prefix = True
        if hidden.is_cuda:
            seq_len = int(hidden.shape[1])
            seqlens = valid.sum(dim=-1, dtype=torch.int32)
            cu_seqlens = torch.zeros(bsz + 1, device=hidden.device, dtype=torch.int32)
            cu_seqlens[1:] = torch.cumsum(seqlens, dim=0)
            valid_flat_idx = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(-1)
            valid._varlen_meta = (valid_flat_idx, cu_seqlens, seq_len, bsz * seq_len)

        n_orbits_total = batch.orbit_z.shape[0]
        safe_orbit_flat = geo.safe_orbit_flat
        num_layers = max(1, len(self.blocks))
        max_dp = float(getattr(self.cfg, "drop_path_rate", 0.0) or 0.0)
        for layer_idx, (block, fusion_gate) in enumerate(zip(self.blocks, self.orbit_fusion_gates)):
            orbit_spec_fn = self.get_orbit_spectral_fn(layer_idx, batch, ext_state)
            if self.cfg.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = checkpoint(
                    lambda hh, blk=block, fg=fusion_gate, osf=orbit_spec_fn: fg(
                        blk(hh, condition=cond, token_valid=valid, attention_bias=None),
                        batch.atom_orbit,
                        batch.atom_valid,
                        geo.counts,
                        n_orbits_total,
                        n_max,
                        safe_orbit_flat,
                        orbit_extra_fn=osf,
                    ),
                    hidden,
                    use_reentrant=False,
                )
            else:
                p_lat_drop = float(getattr(self.cfg, "lattice_dropout", 0.0) or 0.0)
                prev_lat = hidden[:, :3] if (self.training and p_lat_drop > 0.0) else None
                dp_prob = max_dp * (layer_idx / max(1, num_layers - 1)) if (self.training and max_dp > 0.0) else 0.0
                prev_hidden = hidden if dp_prob > 0.0 else None
                hidden = block(hidden, condition=cond, token_valid=valid, attention_bias=None)
                if prev_hidden is not None:
                    keep_prob = 1.0 - dp_prob
                    keep_mask = (torch.rand((bsz, 1, 1), device=hidden.device) < keep_prob).to(hidden.dtype) / keep_prob
                    hidden = torch.addcmul(prev_hidden, hidden - prev_hidden, keep_mask)
                if prev_lat is not None:
                    lat_upd = F.dropout(hidden[:, :3] - prev_lat, p=0.5 * p_lat_drop, training=True)
                    hidden = torch.cat((prev_lat + lat_upd, hidden[:, 3:]), dim=1)
                hidden = fusion_gate(
                    hidden,
                    batch.atom_orbit,
                    batch.atom_valid,
                    geo.counts,
                    n_orbits_total,
                    n_max,
                    safe_orbit_flat,
                    orbit_extra_fn=orbit_spec_fn,
                )

        hidden = self.final_norm(hidden, cond)
        atom_out = hidden[:, 3 : 3 + n_max]  # [B, N, d]

 # 1. Full-Cell Atom Velocity Readout rotated by each atom's space-group operator R_{g(i)}
        v_node_rep = self.orbit_vel_head(atom_out).float()  # [B, N, 3]
        v_node_frac = (v_node_rep @ geo.inverse.float())
        v_atom_frac = (v_node_frac.unsqueeze(-2) @ geo.atom_rot.float().transpose(-1, -2)).squeeze(-2)
        v_full_cart = (v_atom_frac @ geo.lattice.float()) * batch.atom_valid.unsqueeze(-1).float()

 # Shared post-DiT full-cell node projection for pairwise covalent & 3x3x3 supercell edge forces
        d = self.cfg.d_model
        post_atom_h = atom_out + pre_atom_h.to(atom_out.dtype)
        node_proj_flat = self.post_node_proj(post_atom_h.reshape(bsz * n_max, d))

 # 2. Full-Cell Post-DiT Directed Covalent Edge Force
        if src_flat.numel() > 0:
            edge_proj_h = self.post_edge_proj(edge_feat.to(node_proj_flat.dtype))
            eb = chem.edge_graph
            u_e = chem.edge_src
            v_e = chem.edge_dst
            max_op = max(1, batch.rot.shape[1])
            op_flat = batch.atom_op.reshape(-1)
            op_u = op_flat.index_select(0, src_flat).clamp(0, max_op - 1)
            op_v = op_flat.index_select(0, dst_flat).clamp(0, max_op - 1)
            rot_flat = batch.rot.reshape(-1, 9)
            trans_flat = batch.trans.reshape(-1, 3)
            d_rot = (
                rot_flat.index_select(0, eb * max_op + op_v)
                - rot_flat.index_select(0, eb * max_op + op_u)
            ).float()
            d_trans = (
                trans_flat.index_select(0, eb * max_op + op_v)
                - trans_flat.index_select(0, eb * max_op + op_u)
            ).float() + chem.edge_shift.float() * 0.25
            sym_edge_in = torch.cat((d_rot, d_trans), dim=-1)
            cov_edge_total = edge_proj_h + self.post_sym_edge_proj(sym_edge_in.to(node_proj_flat.dtype))
            if _HAS_TRITON and node_proj_flat.is_cuda and node_proj_flat.dtype in (torch.bfloat16, torch.float16):
                edge_msg = _FusedEdgeDiffAddSilu.apply(node_proj_flat, cov_edge_total, src_flat, dst_flat)
            else:
                edge_msg = F.silu(_FastEdgeDiffGather.apply(node_proj_flat, src_flat, dst_flat) + cov_edge_total)
            edge_coeff = self.post_edge_force_out(edge_msg).float()  # [E, 2]
            frac_flat = frac.reshape(bsz * n_max, 3)
            d_cart_e = torch.bmm(
                (frac_flat.index_select(0, dst_flat) + chem.edge_shift - frac_flat.index_select(0, src_flat)).unsqueeze(1),
                geo.lattice.index_select(0, eb),
            ).squeeze(1)
            dist_e = d_cart_e.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)
            unit_e = d_cart_e / dist_e
            d0_e = (
                chem.edge_ideal_dist.to(dist_e.dtype).unsqueeze(-1)
                if getattr(chem, "edge_ideal_dist", None) is not None and chem.edge_ideal_dist.numel() == dist_e.shape[0]
                else torch.full_like(dist_e, 1.50)
            )
            spring_vec = (d_cart_e - d0_e * unit_e) / self.cfg.coord_scale
            f_edge = edge_coeff[:, 0:1] * unit_e + edge_coeff[:, 1:2] * spring_vec
            f_atom_flat = f_edge.new_zeros((bsz * n_max, 3))
            f_atom_flat.index_add_(0, src_flat, f_edge)
            deg_flat = f_edge.new_zeros((bsz * n_max, 1))
            deg_flat.index_add_(0, src_flat, f_edge.new_ones((src_flat.shape[0], 1)))
            f_cov_cart = (f_atom_flat / deg_flat.clamp_min(1.0)).reshape(bsz, n_max, 3)
            v_full_cart = v_full_cart + f_cov_cart * batch.atom_valid.unsqueeze(-1).float()

 # 2b. Full-Cell Post-DiT 1-3 Angle Bending & 1-4 Dihedral Torsional Torque Readout (compact d_conf=128)
        conf_basis = getattr(self, "_cached_conf_basis", None)
        self._cached_conf_basis = None
        if conf_basis is not None and (conf_basis[0] is not None or conf_basis[1] is not None):
            ang13_basis, tor14_basis = conf_basis
            conf_node_flat = self.post_conf_node_proj(post_atom_h.reshape(bsz * n_max, d))
            f_conf_flat = v_full_cart.new_zeros((bsz * n_max, 3))
            if ang13_basis is not None:
                u_idx_13, a_idx_13, c_idx_13, f13, u_13_chord, u_13_bis = ang13_basis
                ang_msg = F.silu(
                    _FastEdgeDiffGather.apply(conf_node_flat, a_idx_13, c_idx_13)
                    + self.post_ang13_proj(f13.to(conf_node_flat.dtype))
                )
                ang_coeff = self.post_ang13_force_out(ang_msg).float()  # [A, 2]
                f_chord_13 = ang_coeff[:, 0:1] * u_13_chord
                f_bis_13 = ang_coeff[:, 1:2] * u_13_bis
                f_conf_flat.index_add_(0, c_idx_13, f_chord_13 + 0.5 * f_bis_13)
                f_conf_flat.index_add_(0, a_idx_13, -f_chord_13 + 0.5 * f_bis_13)
                f_conf_flat.index_add_(0, u_idx_13, -f_bis_13)
                if getattr(chem, "ang13_inv_cnt", None) is not None:
                    f_conf_flat = f_conf_flat * chem.ang13_inv_cnt
            if tor14_basis is not None:
                u_idx_14, v_idx_14, a_idx_14, d_idx_14, f14, n_tor_a, n_tor_d, u_14_chord = tor14_basis
                tor_msg = F.silu(
                    _FastEdgeDiffGather.apply(conf_node_flat, a_idx_14, d_idx_14)
                    + self.post_tor14_proj(f14.to(conf_node_flat.dtype))
                )
                tor_coeff = self.post_tor14_force_out(tor_msg).float()  # [T, 3]
                f_ta = tor_coeff[:, 0:1] * n_tor_a
                f_td = tor_coeff[:, 1:2] * n_tor_d
                f_cad = tor_coeff[:, 2:3] * u_14_chord
                f_tor_flat = v_full_cart.new_zeros((bsz * n_max, 3))
                f_tor_flat.index_add_(0, a_idx_14, f_ta - f_cad)
                f_tor_flat.index_add_(0, u_idx_14, -f_ta)
                f_tor_flat.index_add_(0, d_idx_14, f_td + f_cad)
                f_tor_flat.index_add_(0, v_idx_14, -f_td)
                if getattr(chem, "tor14_inv_cnt", None) is not None:
                    f_tor_flat = f_tor_flat * chem.tor14_inv_cnt
                f_conf_flat = f_conf_flat + f_tor_flat
            v_full_cart = v_full_cart + f_conf_flat.view(bsz, n_max, 3) * batch.atom_valid.unsqueeze(-1).float()
        touch_conf = (
            self.post_conf_node_proj.weight.sum()
            + self.post_ang13_proj.weight.sum()
            + self.post_ang13_force_out.weight.sum()
            + self.post_tor14_proj.weight.sum()
            + self.post_tor14_force_out.weight.sum()
        ) * 0.0
        v_full_cart = v_full_cart + touch_conf

 # 3. Full-Cell Post-DiT 3x3x3 Supercell Non-Bonded Contact Force
        if pbc_src.numel() > 0:
            pbc_edge_h = self.post_pbc_edge_proj(pbc_feat.to(node_proj_flat.dtype))
            if _HAS_TRITON and node_proj_flat.is_cuda and node_proj_flat.dtype in (torch.bfloat16, torch.float16):
                pbc_msg = _FusedEdgeDiffAddSilu.apply(node_proj_flat, pbc_edge_h, pbc_src, pbc_dst)
            else:
                pbc_msg = F.silu(
                    _FastEdgeDiffGather.apply(node_proj_flat, pbc_src, pbc_dst)
                    + pbc_edge_h
                )
            pbc_coeff = self.post_pbc_force_out(pbc_msg).float()  # [E_pbc, 2]
            repulse_mag = F.relu(2.80 - pbc_dist) / self.cfg.coord_scale
            f_pbc = pbc_coeff[:, 0:1] * pbc_unit + pbc_coeff[:, 1:2] * repulse_mag * (-pbc_unit)
            f_pbc_flat = f_pbc.new_zeros((bsz * n_max, 3))
            f_pbc_flat.index_add_(0, pbc_src, f_pbc)
            pbc_deg = f_pbc.new_zeros((bsz * n_max, 1))
            pbc_deg.index_add_(0, pbc_src, f_pbc.new_ones((pbc_src.shape[0], 1)))
            f_pbc_cart = (f_pbc_flat / pbc_deg.clamp_min(1.0)).reshape(bsz, n_max, 3)
            v_full_cart = v_full_cart + f_pbc_cart * batch.atom_valid.unsqueeze(-1).float()

 # 4. Exact Space-Group Reynolds Pullback from Full-Cell Atoms [B, N, 3] to ASU Wyckoff Orbits [O_total, 3]
        v_w = geo.pullback(v_full_cart) * geo.dof_mask
        v_w = geo.center(v_w) * geo.dof_mask

        p_lat_head = float(getattr(self.cfg, "lattice_dropout", 0.0) or 0.0)
        if self.training and p_lat_head > 0.0:
            lat_h = F.silu(self.lattice_vel_head[0](hidden[:, :3]))
            lat_h = F.dropout(lat_h, p=p_lat_head, training=True)
            v_z = self.lattice_vel_head[3](lat_h.flatten(start_dim=1)).float() * q_mask.float()
        else:
            v_z = self.lattice_vel_head(hidden[:, :3]).float() * q_mask.float()

        if return_full_velocity:
            full_vel = geo.expand_vectors(v_w)
            return full_vel.float(), v_z.float()
        return v_w.float(), v_z.float()


__all__ = ["StandardOrbitDiT", "StandardOrbitDiTConfig", "TOKEN_ALIGN", "canonicalize_asu_orbits", "canonicalize_full_cell_components"]
