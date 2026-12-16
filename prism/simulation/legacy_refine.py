"""Fast pattern-driven refinement of generated candidates (batched, GPU).

Optimises the generative state itself (Wyckoff free coordinates ``w`` and the
constrained lattice ``q``), so refined structures keep the space group and Z
exactly. Objective per candidate:

* pattern misfit: cosine misfit between the candidate's simulated pattern and
 the background-subtracted observation, at a coarse and a fine resolution
 (coarse first, which widens the basin for peak positions);
* bond restraints: relative Huber deviation of every bond and 1–3 distance
 from its value in the generated candidate (the generator's geometry is the
 prior; refinement may not distort molecules);
* clash penalty on non-bonded pairs more than two bonds apart.

Returns refined coordinates, lattices and the final misfit used for ranking.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from prism.simulation.fitness import profile_rwp
from prism.simulation.simulate import structure_f2
from prism.core.lattice_manifold import lattice_to_q, q_active_mask, q_to_lattice
from prism.manifold.model_fullcell import graph_hops, multi_image_rbf
from prism.manifold.orbit import OrbitGeometry


@dataclass
class RefineConfig:
    steps: int = 200
    lr_w: float = 0.02  # Å
    lr_q: float = 0.002
    restraint_weight: float = 2.0
    clash_weight: float = 1.0
    clash_distance: float = 2.9  # Å, heavy-atom non-bonded floor
    coarse_steps: float = 0.4  # fraction of steps on the coarse pattern
    q_max: float = 3.6


def background_subtract(obs, mask):
    bg = -F.max_pool1d(-obs[:, None], 301, 1, 150)[:, 0]
    bg = F.avg_pool1d(bg[:, None], 301, 1, 150)[:, 0]
    net = (obs - bg).clamp_min(0)
    return F.avg_pool1d(net[:, None], 5, 1, 2)[:, 0] * mask


def _pair_distances(batch, frac, lattice, src, dst, shift):
    return torch.einsum("ek,ekl->el", frac[batch, dst] + shift - frac[batch, src], lattice[batch]).norm(dim=-1)


def refine(batch, sticks, w0: torch.Tensor, lattice0: torch.Tensor, obs: torch.Tensor, mask: torch.Tensor, cfg: RefineConfig | None = None) -> dict:
    cfg = cfg or RefineConfig()
    dev = w0.device
    b = batch.batch_size
    obs = obs.float()
    mask = mask.float()
    q_act = q_active_mask(spacegroup=batch.sg, lattice_template_id=batch.template)
 # non-finite or degenerate candidate lattices (possible from an undertrained
 # generator) are replaced by a unit cube and will simply score badly
    bad = ~torch.isfinite(lattice0).all((-1, -2)) | (torch.linalg.det(lattice0.float()).abs() < 1.0)
    lattice0 = torch.where(bad[:, None, None], torch.eye(3, device=dev) * 10.0, lattice0.float())
    w0 = torch.nan_to_num(w0.float())
    q0 = lattice_to_q(lattice0.float(), spacegroup=batch.sg, lattice_template_id=batch.template)
    w = w0.detach().clone().float().requires_grad_(True)
    q = q0.detach().clone().requires_grad_(True)
    nh = torch.where(batch.atom_nh <= 4, batch.atom_nh, torch.zeros_like(batch.atom_nh))
    with torch.no_grad():
        frac0, _ = OrbitGeometry(batch, lattice0.float()).expand(w0.float())
        bond_ref = _pair_distances(batch.edge_batch, frac0, lattice0.float(), batch.edge_src, batch.edge_dst, batch.edge_shift) if batch.edge_src.numel() else None
        angle_ref = _pair_distances(batch.angle_batch, frac0, lattice0.float(), batch.angle_src, batch.angle_dst, batch.angle_shift) if batch.angle_src.numel() else None
        hops = graph_hops(batch)
    opt = torch.optim.Adam([{"params": [w], "lr": cfg.lr_w}, {"params": [q], "lr": cfg.lr_q}])
    history = []
    for it in range(cfg.steps):
        widths = (0.02, 0.04) if it < cfg.coarse_steps * cfg.steps else (0.004, 0.008, 0.016)
        lattice = q_to_lattice(q * q_act + q0 * (1 - q_act), spacegroup=batch.sg, lattice_template_id=batch.template)
        frac, _ = OrbitGeometry(batch, lattice).expand(w)
        f2 = structure_f2(sticks, frac, batch.atom_z, nh, batch.atom_valid, lattice)
        misfit = profile_rwp(sticks, lattice, f2, obs, mask, q_max=cfg.q_max, widths=widths, shifts=(0, -2, 2) if it % 2 else (0,))
        loss = misfit.clone()
        if bond_ref is not None:
            d = _pair_distances(batch.edge_batch, frac, lattice, batch.edge_src, batch.edge_dst, batch.edge_shift)
            r = F.huber_loss(d / bond_ref, torch.ones_like(d), delta=0.05, reduction="none")
            loss = loss + cfg.restraint_weight * torch.zeros(b, device=dev).index_add_(0, batch.edge_batch, r) / torch.bincount(batch.edge_batch, minlength=b).clamp_min(1)
        if angle_ref is not None:
            d = _pair_distances(batch.angle_batch, frac, lattice, batch.angle_src, batch.angle_dst, batch.angle_shift)
            r = F.huber_loss(d / angle_ref, torch.ones_like(d), delta=0.05, reduction="none")
            loss = loss + cfg.restraint_weight * torch.zeros(b, device=dev).index_add_(0, batch.angle_batch, r) / torch.bincount(batch.angle_batch, minlength=b).clamp_min(1)
        if cfg.clash_weight > 0 and it % 10 == 0:
            with torch.no_grad():
                _, dmin, closest = multi_image_rbf(frac.detach(), lattice.detach(), batch.atom_valid, None, cfg.clash_distance + 0.5, 125)
                raw = frac.detach()[:, None, :, :] - frac.detach()[:, :, None, :]
                img = torch.round(closest - raw)
                close = (dmin < cfg.clash_distance) & (hops >= 3) & batch.atom_valid[:, :, None] & batch.atom_valid[:, None, :]
        if cfg.clash_weight > 0:
            bi, i, j = torch.nonzero(close, as_tuple=True)
            if bi.numel():
                dij = torch.einsum("pk,pkl->pl", frac[bi, j] + img[bi, i, j] - frac[bi, i], lattice[bi]).norm(dim=-1)
                pen = F.relu(cfg.clash_distance - dij) ** 2
                loss = loss + cfg.clash_weight * torch.zeros(b, device=dev).index_add_(0, bi, pen) / batch.n_atoms.float()
        opt.zero_grad(set_to_none=True)
        loss = torch.nan_to_num(loss, nan=10.0, posinf=10.0)
        loss.sum().backward()
        for p in (w, q):
            if p.grad is not None:
                p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
        opt.step()
        with torch.no_grad():
            q.clamp_(-6.0, 6.0)
        if it % 20 == 0 or it == cfg.steps - 1:
            history.append(misfit.detach())
    with torch.no_grad():
        lattice = q_to_lattice(q * q_act + q0 * (1 - q_act), spacegroup=batch.sg, lattice_template_id=batch.template)
        frac, _ = OrbitGeometry(batch, lattice).expand(w)
        f2 = structure_f2(sticks, frac, batch.atom_z, nh, batch.atom_valid, lattice)
        final = profile_rwp(sticks, lattice, f2, obs, mask, q_max=cfg.q_max)
        strain = torch.zeros(b, device=dev)
        if bond_ref is not None:
            d = _pair_distances(batch.edge_batch, frac, lattice, batch.edge_src, batch.edge_dst, batch.edge_shift)
            strain = torch.zeros(b, device=dev).index_add_(0, batch.edge_batch, (d / bond_ref - 1).abs()) / torch.bincount(batch.edge_batch, minlength=b).clamp_min(1)
    final = torch.where(bad | ~torch.isfinite(final), torch.full_like(final, 10.0), final)
    return {"w": w.detach(), "lattice": lattice, "frac": frac, "misfit": final, "bond_strain": strain, "history": torch.stack(history, 1)}
