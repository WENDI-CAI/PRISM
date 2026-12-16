"""Contact geometry from dynamically matched, translation-label-free bonds.

Only ConnectionPlan preparation reads stored image labels. Each endpoint state
selects its own bond images; consistent finite graphs exclude their tree-lifted
molecular image, while periodic/inconsistent graphs exclude only 1-2/1-3 images.
Actual candidate distances use the same bounded image enumerator as attention
and bond supervision. Coordinates are never wrapped or changed.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor

from prism.manifold.orbit import fp32
from prism.manifold.periodic_ports import prepare_connection_plan, connection_distances, resolve_connection_geometry
from prism.manifold.sala1_contacts import SALA1ContactOutput


@dataclass(frozen=True)
class _ContactGroup:
    graph: Tensor
    left: Tensor
    right: Tensor
 # Every algebraic near-image expression has at most two matched bond slots.
    slots: Tensor  # [P,K,2], shifted by one; zero is the exact zero-image vector
    signs: Tensor


@dataclass(frozen=True)
class _Topology:
    component: Tensor  # flattened padded atoms -> quotient component
    finite: Tensor
    slot_pair: Tensor
    slot_source: Tensor
    slot_target: Tensor
    tree_layers: tuple  # (child, parent, slot, sign), all flattened atom indices
    groups: tuple[_ContactGroup, ...]


def _topology(batch, plan) -> _Topology:
    """Cache endpoint-only combinatorics; runtime geometry never reads labels."""
    cached = batch.static_cache.get("port_contact_topology_v1")
    if cached is not None and cached[0] is plan:
        return cached[1]
    n, b = batch.max_atoms, batch.batch_size
    device = batch.atom_valid.device
    valid = (batch.atom_valid & (batch.atom_z > 1)).detach().cpu().tolist()
    pairs = list(zip(plan.pair_graph.detach().cpu().tolist(), plan.pair_src.detach().cpu().tolist(),
                     plan.pair_dst.detach().cpu().tolist(), plan.pair_count.detach().cpu().tolist(),
                     plan.pair_periodic.detach().cpu().tolist()))
    adjacency = [[] for _ in range(b * n)]
    slot_pair, source, target, periodic_slot = [], [], [], []
    for pair, (graph, src, dst, count, periodic) in enumerate(pairs):
        src, dst = graph * n + src, graph * n + dst
        for _ in range(count):
            slot = len(source)
            slot_pair.append(pair); source.append(src); target.append(dst); periodic_slot.append(periodic)
            adjacency[src].append((dst, slot, 1))
            adjacency[dst].append((src, slot, -1))
    component = [-1] * (b * n)
    finite, layers = [], []
    for graph in range(b):
        for atom in range(n):
            root = graph * n + atom
            if not valid[graph][atom] or component[root] >= 0:
                continue
            comp = len(finite)
            finite.append(True)
            component[root] = comp
            queue = deque([(root, 0)])
            while queue:
                parent, depth = queue.popleft()
                for child, slot, sign in adjacency[parent]:
                    if periodic_slot[slot]:
                        finite[comp] = False
                    if component[child] >= 0:
                        continue
                    component[child] = comp
                    while len(layers) <= depth:
                        layers.append([])
                    layers[depth].append((child, parent, slot, sign))
                    queue.append((child, depth + 1))
 # The plan contains heavy-atom endpoints. Keep padding harmless for gathers.
    component = [max(value, 0) for value in component]
    near = {}

    def add_path(src, dst, terms):
        graph, left, right = src // n, src % n, dst % n
        if not valid[graph][left] or not valid[graph][right]:
            return
        direction = 1 if left <= right else -1
        combined = {}
        for slot, sign in terms:
            combined[slot] = combined.get(slot, 0) + direction * sign
        expression = tuple(sorted((slot, sign) for slot, sign in combined.items() if sign))
        if not expression and left == right:
            return  # zero self image is always excluded below
        near.setdefault((graph, min(left, right), max(left, right)), set()).add(expression)

    for src, neighbors in enumerate(adjacency):
        for mid, first, sign in neighbors:
            add_path(src, mid, [(first, sign)])
            for dst, second, second_sign in adjacency[mid]:
                add_path(src, dst, [(first, sign), (second, second_sign)])
 # Most atom pairs have no 1-2/1-3 expression. Enumerate their exact
 # upper triangle in NumPy rather than creating O(N^2) Python objects.
    grouped, zero_rows = {}, []
    near_by_graph = [[] for _ in range(b)]
    for (graph, left, right), expressions in sorted(near.items()):
        near_by_graph[graph].append((left, right))
        grouped.setdefault(len(expressions), []).append((graph, left, right, sorted(expressions)))
    for graph in range(b):
        atoms = np.flatnonzero(valid[graph])
        i, j = np.triu_indices(len(atoms))
        left, right = atoms[i], atoms[j]
        has_near = np.zeros((n, n), dtype=bool)
        if near_by_graph[graph]:
            near_left, near_right = np.asarray(near_by_graph[graph], dtype=np.int64).T
            has_near[near_left, near_right] = True
        keep = ~has_near[left, right]
        zero_rows.append(np.stack((np.full(keep.sum(), graph), left[keep], right[keep])))
    tensor = lambda values: torch.tensor(values, device=device, dtype=torch.long)
    groups = []
    zero = np.concatenate(zero_rows, axis=1) if zero_rows else np.empty((3, 0), dtype=np.int64)
    if zero.shape[1]:
        graph, left, right = torch.from_numpy(zero).to(device=device, dtype=torch.long)
        empty = torch.empty((zero.shape[1], 0, 2), dtype=torch.long, device=device)
        groups.append(_ContactGroup(graph, left, right, empty, empty))
    for k, rows in sorted(grouped.items()):
        slots, signs = [], []
        for _, _, _, expressions in rows:
            slot_row, sign_row = [], []
            for expression in expressions:
                padded = list(expression) + [(-1, 0)] * (2 - len(expression))
                slot_row.append([slot + 1 for slot, _ in padded])
                sign_row.append([sign for _, sign in padded])
            slots.append(slot_row); signs.append(sign_row)
        groups.append(_ContactGroup(
            tensor([row[0] for row in rows]), tensor([row[1] for row in rows]), tensor([row[2] for row in rows]),
            tensor(slots).reshape(len(rows), k, 2), tensor(signs).reshape(len(rows), k, 2),
        ))
    result = _Topology(
        tensor(component), torch.tensor(finite, device=device, dtype=torch.bool),
        tensor(slot_pair), tensor(source), tensor(target),
        tuple(tuple(tensor([row[column] for row in layer]) for column in range(4)) for layer in layers),
        tuple(groups),
    )
    batch.static_cache["port_contact_topology_v1"] = (plan, result)
    return result


@torch.no_grad()
def _matched_graph(batch, plan, topology, frac, lattice, active, cutoff, budget, matched=None):
    if matched is None:
        matched = connection_distances(plan, frac, lattice, active_graphs=active,
                                       cutoff=cutoff, max_candidates=budget)
    slot_active = active[plan.pair_graph[topology.slot_pair]]
    if not torch.equal(matched.pair_index, topology.slot_pair[slot_active]):
        raise RuntimeError("matched bond slots do not agree with contact topology")
    images = torch.zeros((topology.slot_pair.numel(), 3), device=frac.device, dtype=torch.long)
    images[slot_active] = matched.image.long()
    lift = torch.zeros((batch.batch_size * batch.max_atoms, 3), device=frac.device, dtype=torch.long)
    for child, parent, slot, sign in topology.tree_layers:
        lift[child] = lift[parent] + images[slot] * sign[:, None]
    mismatch = (lift[topology.slot_target] - lift[topology.slot_source] != images).any(-1)
    inconsistent = torch.zeros_like(topology.finite, dtype=torch.long).index_add_(
        0, topology.component[topology.slot_source], mismatch.long(),
    ) > 0
    finite = topology.finite & ~inconsistent
    return torch.cat((images.new_zeros((1, 3)), images)), lift, finite, inconsistent & topology.finite


def _excluded(topology, group, indices, images, lift, finite, max_atoms):
    left = group.graph[indices] * max_atoms + group.left[indices]
    right = group.graph[indices] * max_atoms + group.right[indices]
    left_component, right_component = topology.component[left], topology.component[right]
    same_finite = (left_component == right_component) & finite[left_component]
    near = (images[group.slots[indices]] * group.signs[indices, ..., None]).sum(-2)
    tree = lift[right] - lift[left]
    excluded = torch.cat((tree[:, None], torch.zeros_like(tree[:, None]), near), 1)
    valid = torch.cat((same_finite[:, None], (left == right)[:, None],
                       (~same_finite)[:, None].expand(-1, near.shape[1])), 1)
    return excluded, valid


@fp32
def _nearest_allowed(frac, lattice, graph, left, right, excluded, valid, *, cutoff, budget,
                     initial_only=False):
    from prism.manifold.contact_nearest import nearest_allowed_images

    def within(selected, radius):
        return nearest_allowed_images(
            frac, lattice, graph[selected], left[selected], right[selected],
            excluded[selected], valid[selected], cutoff=radius, budget=budget)

    all_pairs = torch.arange(graph.numel(), device=frac.device)
    result = within(all_pairs, float(cutoff))
    pending = (~torch.isfinite(result)).nonzero(as_tuple=True)[0]
    fallback = torch.zeros_like(graph, dtype=torch.bool)
    if initial_only or not pending.numel():
        return result, fallback
 # Only reference-contact pairs need this recovery. A finite candidate grid
 # with more distinct images than exclusions guarantees an allowed image;
 # its distance bounds a second complete sphere search. There is no arbitrary
 # maximum physical distance such as 128 A for large but valid cells.
    with torch.no_grad():
        exclusions = valid[pending].sum(-1).max().item()
        radius = 1
        while (2 * radius + 1) ** 3 <= exclusions:
            radius += 1
        if (2 * radius + 1) ** 3 > budget:
            raise RuntimeError("contact exclusions exceed bounded image-candidate budget")
        axis = torch.arange(-radius, radius + 1, device=frac.device, dtype=torch.long)
        grid = torch.cartesian_prod(axis, axis, axis).reshape(-1, 3)
        delta = frac[graph[pending], right[pending]] - frac[graph[pending], left[pending]]
        center = -torch.round(delta).long()
        images = center[:, None] + grid[None]
 # Cancel the large unwrapped center before adding unit-cell offsets;
 # casting center+grid to float32 first would erase offsets above 2**24.
 # This is a search upper bound, not a returned differentiable distance.
 # TF32 batched matmul can underestimate it relative to the enumerator's
 # live FP32 kernel. Compute the bound in FP64 before rounding outward.
        centered = delta.double() + center.double()
        distances = torch.linalg.vector_norm(
            (centered[:, None] + grid.double()[None]) @ lattice[graph[pending]].double(), dim=-1,
        )
        allowed = torch.ones_like(distances, dtype=torch.bool)
        for index in range(excluded.shape[1]):
            allowed &= ~(valid[pending, index, None] & (images == excluded[pending, index, None]).all(-1))
        upper = distances.masked_fill(~allowed, torch.inf).min(-1).values
        if not bool(torch.isfinite(upper).all()):
            raise RuntimeError("contact search could not construct a finite allowed-image bound")
        upper = upper + 1e-4 + upper * 1e-5
 # Batch only queries with the same lattice and complete integer search box.
 # Their maximum upper bound has the same radii tuple, so it cannot inflate
 # any query's candidate budget. Distances/exclusions remain per query.
    with torch.no_grad():
        graphs, graph_index = torch.unique(graph[pending], sorted=True, return_inverse=True)
        reciprocal = torch.linalg.inv(lattice[graphs].float().double()).norm(dim=-2)
        extent = upper[:, None] * reciprocal[graph_index]
        radii = torch.floor(extent + .5 + 1e-10 * (1 + extent)).long()
        keys = torch.cat((graph[pending, None], radii), -1)
        _, group_index = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
        order = torch.argsort(group_index, stable=True)
        counts = torch.bincount(group_index)
        bounds = upper.new_full((counts.numel(),), -torch.inf).scatter_reduce_(
            0, group_index, upper, reduce="amax", include_self=True,
        )
        ordered_pending = pending[order]
        groups = list(zip(counts.detach().cpu().tolist(), bounds.detach().cpu().tolist()))
    start = 0
    for count, bound in groups:
        selected = ordered_pending[start:start + count]
        start += count
        for _ in range(3):
            recovered = within(selected, bound)
            complete = torch.isfinite(recovered)
            result = result.index_copy(0, selected[complete], recovered[complete])
            fallback[selected[complete]] = True
            selected = selected[~complete]
            if not selected.numel():
                break
 # Retry only still-missing queries; retain the existing finite
 # candidate budget and outward-only numerical-bound recovery.
            bound *= 2.0
        else:
            raise RuntimeError("bounded contact image search failed to recover its allowed candidate")
    return result, fallback


@fp32
def compute_port_contacts(batch, pred_frac, true_frac, pred_lattice, true_lattice, *,
                          cutoff=8.0, huber_delta=.5, vdw_offset=1., vdw=None,
                          active_graphs=None, pair_chunk_size=1024, max_candidates=65536,
                          connection_geometry=None):
    """Original contact/clash formula with state-specific matched-image exclusions."""
    if pred_frac.shape != batch.ref_frac.shape or true_frac.shape != pred_frac.shape:
        raise ValueError("contact coordinates must be padded full-cell [B,N,3]")
    if pred_lattice.shape != batch.lattice.shape or true_lattice.shape != pred_lattice.shape:
        raise ValueError("contact lattices must be [B,3,3]")
    if any(not math.isfinite(value) or value <= 0 for value in (cutoff, huber_delta)):
        raise ValueError("contact cutoff and Huber delta must be positive")
    if not math.isfinite(vdw_offset) or vdw_offset < 0 or pair_chunk_size < 1:
        raise ValueError("invalid contact execution settings")
    active = torch.ones(batch.batch_size, device=pred_frac.device, dtype=torch.bool) if active_graphs is None else active_graphs
    if active.shape != (batch.batch_size,) or active.dtype != torch.bool or active.device != pred_frac.device:
        raise ValueError("active_graphs must be a Boolean vector on the coordinate device")
    zero = pred_frac.masked_fill(~batch.atom_valid[..., None], 0).sum((1, 2)) * 0
    zero = zero + pred_lattice.sum((1, 2)) * 0
    names = ("contact_pair_count", "clash_normalizer_pair_count", "target_capped_pair_count",
             "predicted_clash_pair_count", "predicted_periodic_fallback_count", "target_periodic_fallback_count",
             "evaluated_pair_count", "predicted_finite_cycle_fallback_count", "target_finite_cycle_fallback_count")
    counts = {name: zero.detach().clone() for name in names}
    if not bool(active.any()):
        return SALA1ContactOutput(zero, zero, counts)
    plan = prepare_connection_plan(batch)
    topology = _topology(batch, plan)
    matches = (None, None)
    if connection_geometry is not None:
        matches = resolve_connection_geometry(
            connection_geometry, batch, pred_frac, pred_lattice, true_lattice,
            reference_frac=true_frac, active_graphs=active, cutoff=cutoff, max_candidates=max_candidates,
        )
    predicted_graph = _matched_graph(batch, plan, topology, pred_frac, pred_lattice, active, cutoff, max_candidates, matches[0])
    reference_graph = _matched_graph(batch, plan, topology, true_frac, true_lattice, active, cutoff, max_candidates, matches[1])
    for key, matched in (("predicted_finite_cycle_fallback_count", predicted_graph),
                         ("target_finite_cycle_fallback_count", reference_graph)):
 # Count components once by their first atom, including isolated atoms.
        if topology.finite.numel():
            roots = torch.full_like(topology.finite, batch.batch_size * batch.max_atoms, dtype=torch.long)
            all_atoms = torch.arange(topology.component.numel(), device=pred_frac.device)
            valid_atoms = batch.atom_valid.flatten()
            roots.scatter_reduce_(0, topology.component[valid_atoms], all_atoms[valid_atoms], reduce="amin")
            graph = roots // batch.max_atoms
            counts[key].index_add_(0, graph, (matched[3] & active[graph]).float())
    if vdw is None:
        from prism.postprocess.geometry.contact_statistics import element_vdw_radii
        vdw = torch.tensor(element_vdw_radii()[0], device=pred_frac.device, dtype=torch.float32)
    radii = vdw.to(device=pred_frac.device, dtype=torch.float32)
    search_radius = max(float(cutoff), 2 * float(radii.max()) - vdw_offset)
    contact_sum, clash_sum = zero.clone(), zero.clone()
    for group in topology.groups:
        indices = active[group.graph].nonzero(as_tuple=True)[0]
        for start in range(0, indices.numel(), pair_chunk_size):
            selected = indices[start:start + pair_chunk_size]
            graph, left, right = group.graph[selected], group.left[selected], group.right[selected]
            pred_excluded, pred_valid = _excluded(topology, group, selected, *predicted_graph[:3], batch.max_atoms)
            ref_excluded, ref_valid = _excluded(topology, group, selected, *reference_graph[:3], batch.max_atoms)
            predicted, pred_fallback = _nearest_allowed(pred_frac, pred_lattice, graph, left, right,
                pred_excluded, pred_valid, cutoff=search_radius, budget=max_candidates, initial_only=True)
            with torch.no_grad():
                reference, ref_fallback = _nearest_allowed(true_frac, true_lattice, graph, left, right,
                    ref_excluded, ref_valid, cutoff=search_radius, budget=max_candidates, initial_only=True)
            contact = reference <= cutoff
            recover = (contact & ~torch.isfinite(predicted)).nonzero(as_tuple=True)[0]
            if recover.numel():
                recovered, _ = _nearest_allowed(pred_frac, pred_lattice, graph[recover], left[recover], right[recover],
                    pred_excluded[recover], pred_valid[recover], cutoff=search_radius, budget=max_candidates)
                predicted = predicted.index_copy(0, recover, recovered)
                pred_fallback[recover] = True
            floor = (radii[batch.atom_z[graph, left].clamp(0, radii.numel()-1)]
                     + radii[batch.atom_z[graph, right].clamp(0, radii.numel()-1)] - vdw_offset).clamp_min(0)
            capped = reference < floor
 # Outside the search sphere, prediction cannot clash and reference
 # cannot cap the vdW floor. Exact distances are unnecessary there.
            clash_prediction = torch.where(torch.isfinite(predicted), predicted, floor)
            penetration = (torch.minimum(floor, reference) - clash_prediction).clamp_min(0)
            normalizer = contact | capped
            safe_prediction = torch.where(contact, predicted, torch.zeros_like(predicted))
            safe_reference = torch.where(contact, reference, torch.zeros_like(reference))
            error = (safe_prediction - safe_reference).abs()
            quadratic = error.clamp_max(huber_delta)
            value = .5 * quadratic.square() + huber_delta * (error - quadratic)
            contact_sum = contact_sum.index_add(0, graph, value * contact)
            clash_sum = clash_sum.index_add(0, graph, penetration.square())
            masks = (contact, normalizer, capped, penetration.detach() > 0, pred_fallback, ref_fallback,
                     torch.ones_like(contact))
            for name, mask in zip(names[:7], masks):
                counts[name].index_add_(0, graph, mask.float())
    return SALA1ContactOutput(contact_sum / counts["contact_pair_count"].clamp_min(1),
                             clash_sum / counts["clash_normalizer_pair_count"].clamp_min(1), counts)


def port_contact_clash(batch, pred_frac, pred_lattice, true_lattice, *, cutoff=8., search=8.,
                       huber_delta=.5, vdw=None, active_graphs=None, block_size=128, connection_geometry=None):
    if not math.isfinite(search) or search < cutoff or block_size < 1:
        raise ValueError("invalid contact execution settings")
    result = compute_port_contacts(batch, pred_frac, batch.ref_frac, pred_lattice, true_lattice,
        cutoff=cutoff, huber_delta=huber_delta, vdw=vdw, active_graphs=active_graphs,
        pair_chunk_size=max(1, min(16384, int(block_size) ** 2)), connection_geometry=connection_geometry)
    return result.contact, result.clash
