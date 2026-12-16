"""Translation-label-free covalent connection capacities and clean bond loss.

The immutable source graph is read once to count unique undirected physical
bonds. Learned inputs retain endpoint objects, six bond types and capacities,
never integer image labels. Geometry finds its own actual images in each state;
coordinates and source records are never wrapped or rewritten. This is a
versioned quotient-connectivity contract, not preservation of the source net's
integer cycle subgroup: endpoint capacities alone cannot fix that topology.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import torch
from torch import Tensor
import torch.nn.functional as F

from prism.manifold.entities import ensure_entity_metadata

CONNECTION_SCHEMA = "prism.periodic-ports.v1"
_BOND_TYPES = {1: 0, 2: 1, 3: 2, 5: 3, 7: 4, 8: 5}


@dataclass(frozen=True)
class ConnectionPlan:
 # Typed groups; each count is an undirected physical-bond multiplicity.
    graph: Tensor
    src: Tensor
    dst: Tensor
    bond_type: Tensor  # single/double/triple/coordination/quadruple/ionic = 0..5
    count: Tensor
    pair_index: Tensor
    periodic: Tensor
 # Unique endpoint objects, shared across their different typed capacities.
    pair_graph: Tensor
    pair_src: Tensor
    pair_dst: Tensor
    pair_count: Tensor
    pair_periodic: Tensor
    atom_port_counts: Tensor  # [B,N,6], repetition-closing port incidences only
    atom_connection_counts: Tensor  # [B,N,6], all incidences; self-image adds 2
    port_count: Tensor  # typed-group capacities with nonzero source cycle residual

    @property
    def schema(self) -> str:
        return CONNECTION_SCHEMA

    @property
    def num_pairs(self) -> int:
        return self.pair_graph.numel()


def _signature(batch):
    names = ("atom_valid", "atom_z", "atom_nh", "atom_formal_charge", "atom_formal_charge_known",
             "edge_batch", "edge_src", "edge_dst", "edge_shift", "edge_bond_type", "edge_bond_type_known",
             "entity_component", "entity_lift", "entity_rank")
    return tuple(None if (v := getattr(batch, name, None)) is None else
                 (v.data_ptr(), v._version, tuple(v.shape), v.dtype, v.device) for name in names)


def prepare_connection_plan(batch) -> ConnectionPlan:
    """Collapse source image labels without losing partner/type multiplicities.

 Reverse records and duplicate records of the same physical bond count once.
 For a self-image edge, +n and -n are that same undirected physical bond, but
 its atom has two incidences. Contradictory reverse bond types fail closed.
 Port sites are endpoints of nonzero cycle residuals against the deterministic
 source spanning tree. Only the Boolean residual status is retained, never
 its direction or magnitude. This is invariant to integer endpoint reimaging;
 the chosen quotient-tree cut is not a unique chemical repeat-unit boundary.
 The derived plan is cached against tensor identity and mutation versions.
 """
    signature = _signature(batch)
    cached = batch.static_cache.get(CONNECTION_SCHEMA)
    if cached is not None and cached[0] == signature:
        return cached[1]
    count = batch.edge_src.numel()
    if count and (batch.edge_bond_type is None or batch.edge_bond_type_known is None):
        raise ValueError("periodic ports require complete bond types")
    physical = {}
    if count:
        if not bool(batch.edge_bond_type_known.all()):
            raise ValueError("periodic ports do not accept unknown bond types")
        shifts = batch.edge_shift.detach().cpu()
        if shifts.shape != (count, 3) or not bool(torch.isfinite(shifts).all()) or not bool((shifts == shifts.round()).all()):
            raise ValueError("source connection images must be finite integer triples")
        rows = zip(batch.edge_batch.detach().cpu().tolist(), batch.edge_src.detach().cpu().tolist(),
                   batch.edge_dst.detach().cpu().tolist(), shifts.long().tolist(),
                   batch.edge_bond_type.detach().cpu().tolist())
        valid = batch.atom_valid.detach().cpu()
        for graph, src, dst, image, kind in rows:
            if kind not in _BOND_TYPES:
                raise ValueError("periodic ports require integral/coordination/ionic bond types")
            if not (0 <= graph < batch.batch_size and 0 <= src < batch.max_atoms and 0 <= dst < batch.max_atoms
                    and bool(valid[graph, src]) and bool(valid[graph, dst])):
                raise ValueError("connection endpoint is outside valid atom objects")
            if src == dst and not any(image):
                raise ValueError("zero-image chemical self edge is invalid")
            forward = (graph, src, dst, *image)
            reverse = (graph, dst, src, *(-value for value in image))
            key = min(forward, reverse)
            if key in physical and physical[key] != kind:
                raise ValueError("conflicting chemical types for the same physical connection")
            physical[key] = kind
    entities = ensure_entity_metadata(batch)
    component = entities.component.detach().cpu()
    ranks = entities.rank.detach().cpu()
    lift = entities.lift.detach().cpu().tolist()
 # Under f_i -> f_i + g_i, source s_ij -> s_ij + g_i - g_j
 # and lift_i -> lift_i + g_root - g_i. Their cycle residual is
 # unchanged. Retain only its nonzero flag, not a translation label.
    port_groups = Counter()
    for (graph, src, dst, *image), kind in physical.items():
        if any(image[k] + lift[graph][src][k] - lift[graph][dst][k] for k in range(3)):
            port_groups[(graph, src, dst, _BOND_TYPES[kind])] += 1
    grouped = Counter((g, i, j, _BOND_TYPES[kind]) for (g, i, j, *_), kind in physical.items())
    keys = sorted(grouped)
    pair_keys = sorted({key[:3] for key in keys})
    pair_lookup = {key: index for index, key in enumerate(pair_keys)}
    device = batch.atom_valid.device
    integer = lambda values: torch.tensor(values, dtype=torch.long, device=device)
    typed = integer(keys).reshape(-1, 4)
    pairs = integer(pair_keys).reshape(-1, 3)
    multiplicity = integer([grouped[key] for key in keys])
    port_multiplicity = integer([port_groups[key] for key in keys])
    pair_index = integer([pair_lookup[key[:3]] for key in keys])
    pair_count = torch.zeros(len(pair_keys), dtype=torch.long, device=device).index_add_(0, pair_index, multiplicity)
    pair_periodic = torch.tensor([bool(ranks[component[g, i]] > 0) for g, i, j in pair_keys], dtype=torch.bool, device=device)
    periodic = pair_periodic[pair_index]
    atom_counts = torch.zeros((*batch.atom_valid.shape, 6), dtype=torch.long, device=device)
    port_counts = torch.zeros_like(atom_counts)
    if keys:
        for endpoint in (typed[:, 1], typed[:, 2]):
            atom_counts.index_put_((typed[:, 0], endpoint, typed[:, 3]), multiplicity, accumulate=True)
            port_counts.index_put_((typed[:, 0], endpoint, typed[:, 3]), port_multiplicity, accumulate=True)
    result = ConnectionPlan(
        typed[:, 0], typed[:, 1], typed[:, 2], typed[:, 3], multiplicity, pair_index, periodic,
        pairs[:, 0], pairs[:, 1], pairs[:, 2], pair_count, pair_periodic, port_counts, atom_counts, port_multiplicity,
    )
    batch.static_cache[CONNECTION_SCHEMA] = (_signature(batch), result)
    return result


def directed_connections(plan: ConnectionPlan) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return graph/src/dst/type for degree-preserving covalent messages.

 Multiplicities are explicit repeated messages. Self-image edges produce two
 same-endpoint messages, representing their two physical bond incidences.
 """
    index = torch.repeat_interleave(torch.arange(plan.count.numel(), device=plan.count.device), plan.count)
    return (torch.cat((plan.graph[index], plan.graph[index])),
            torch.cat((plan.src[index], plan.dst[index])),
            torch.cat((plan.dst[index], plan.src[index])),
            torch.cat((plan.bond_type[index], plan.bond_type[index])))


class ConnectionCapacityError(RuntimeError):
    """A bounded actual-image search could not satisfy an endpoint capacity."""


@dataclass(frozen=True)
class ConnectionDistances:
    pair_index: Tensor  # sorted by pair, then increasing distance within pair
    distance: Tensor
    image: Tensor  # [M,3], selected runtime geometry only; never a learned label
    fallback: Tensor  # [num_pairs], whether the initial cutoff lacked capacity


def _positive_half(image: Tensor) -> Tensor:
    """One representative of each nonzero self-image pair {n,-n}."""
    return ((image[:, 0] > 0)
            | ((image[:, 0] == 0) & (image[:, 1] > 0))
            | ((image[:, 0] == 0) & (image[:, 1] == 0) & (image[:, 2] > 0)))


def connection_distances(
    plan: ConnectionPlan, frac: Tensor, lattice: Tensor, *, active_graphs: Tensor | None = None,
    cutoff: float = 8.0, max_candidates: int = 65536, max_radius_expansions: int = 4,
) -> ConnectionDistances:
    """Select nearest actual images subject to each endpoint-pair capacity.

 Finite and periodic components use the same search. Original image labels
 are absent. Distinct type capacities share one candidate pool, so an image
 cannot be reused by two types. Type-to-distance assignment is deliberately
 marginalized: the supervised object is each pair's sorted length multiset.
 The first search contains all images within cutoff; only insufficient pairs
 retry at doubled radii, with a bounded explicit failure instead of omission.
 """
    from prism.manifold.periodic_images import enumerate_pair_images

    if not math.isfinite(cutoff) or cutoff <= 0 or max_radius_expansions < 0:
        raise ValueError("connection search requires positive cutoff and nonnegative expansion count")
    if active_graphs is None:
        active_graphs = torch.ones(lattice.shape[0], dtype=torch.bool, device=lattice.device)
    if active_graphs.shape != (lattice.shape[0],) or active_graphs.dtype != torch.bool:
        raise ValueError("active_graphs must be a Boolean vector per crystal")
    pending = active_graphs[plan.pair_graph].nonzero(as_tuple=True)[0]
    fallback = torch.zeros(plan.num_pairs, dtype=torch.bool, device=lattice.device)
    selected_pair, selected_distance, selected_image = [], [], []
    radius = float(cutoff)
    for attempt in range(max_radius_expansions + 1):
        if not pending.numel():
            break
        images = enumerate_pair_images(
            frac, lattice, plan.pair_graph[pending], plan.pair_src[pending], plan.pair_dst[pending],
            radius, max_image_candidates=max_candidates,
        )
        self_pair = plan.pair_src[pending] == plan.pair_dst[pending]
        keep = ~self_pair[images.pair_index] | _positive_half(images.image)
        local_pair, distance = images.pair_index[keep], images.distance[keep]
        available = torch.bincount(local_pair, minlength=pending.numel())
        capacity = plan.pair_count[pending]
        complete = available >= capacity
        if bool(complete.any()):
 # Stable two-key ordering: pair primary, distance secondary.
            order = torch.argsort(distance, stable=True)
            order = order[torch.argsort(local_pair[order], stable=True)]
            ordered_pair = local_pair[order]
            starts = available.cumsum(0) - available
            rank = torch.arange(order.numel(), device=order.device) - torch.repeat_interleave(starts, available)
            take = complete[ordered_pair] & (rank < capacity[ordered_pair])
            selected_pair.append(pending[ordered_pair[take]])
            selected_distance.append(distance[order[take]])
            selected_image.append(images.image[keep][order[take]])
        incomplete = ~complete
        if not bool(incomplete.any()):
            pending = pending[:0]
            break
        fallback[pending[incomplete]] = True
        pending = pending[incomplete]
        radius *= 2
    if pending.numel():
        examples = list(zip(plan.pair_graph[pending].detach().cpu().tolist(),
                            plan.pair_src[pending].detach().cpu().tolist(),
                            plan.pair_dst[pending].detach().cpu().tolist(),
                            plan.pair_count[pending].detach().cpu().tolist()))[:8]
        raise ConnectionCapacityError(f"actual-image search cannot fill connection capacities after {max_radius_expansions + 1} searches; (graph,src,dst,count)={examples}")
    if not selected_pair:
        return ConnectionDistances(plan.pair_graph[:0], frac.new_empty((0,), dtype=torch.float32),
                                   plan.pair_graph.new_empty((0, 3)), fallback)
    pair = torch.cat(selected_pair)
    distance = torch.cat(selected_distance)
    order = torch.argsort(pair, stable=True)
    return ConnectionDistances(pair[order], distance[order], torch.cat(selected_image)[order], fallback)



def _geometry_binding(value: Tensor):
    return (id(value), value.data_ptr(), value._version, tuple(value.shape), value.dtype, value.device,
            value.requires_grad, value.is_leaf)


@dataclass(frozen=True)
class ConnectionGeometry:
    """One forward's shared selection; never cache across states or backward."""
    plan: ConnectionPlan
    predicted: ConnectionDistances
    reference: ConnectionDistances
    active_graphs: Tensor
 # Strong references prevent tensor-address reuse from validating stale data.
    sources: tuple[Tensor, ...]
    bindings: tuple
    options: tuple[float, int, int]


def prepare_connection_geometry(
    batch, pred_frac: Tensor, pred_lattice: Tensor, ref_lattice: Tensor, *,
    active_graphs: Tensor | None = None, reference_frac: Tensor | None = None,
    cutoff: float = 8.0, max_candidates: int = 65536, max_radius_expansions: int = 4,
) -> ConnectionGeometry:
    """Match prediction/reference once, retaining the prediction distance graph.

 Contact uses only the selected discrete images; bond supervision consumes
 the same differentiable distances. This object is local to the loss call,
 not a persistent per-batch autograd cache.
 """
    plan = prepare_connection_plan(batch)
    reference_frac = batch.ref_frac if reference_frac is None else reference_frac
    if active_graphs is None:
        active_graphs = torch.ones(batch.batch_size, dtype=torch.bool, device=pred_frac.device)
    if (active_graphs.shape != (batch.batch_size,) or active_graphs.dtype != torch.bool
            or active_graphs.device != pred_frac.device):
        raise ValueError("shared connection activity must be Boolean [B] on the coordinate device")
    options = (float(cutoff), int(max_candidates), int(max_radius_expansions))
    arguments = dict(active_graphs=active_graphs, cutoff=cutoff, max_candidates=max_candidates,
                     max_radius_expansions=max_radius_expansions)
    predicted = connection_distances(plan, pred_frac.float(), pred_lattice.float(), **arguments)
    with torch.no_grad():
        reference = connection_distances(plan, reference_frac.float(), ref_lattice.float(), **arguments)
    if not torch.equal(predicted.pair_index, reference.pair_index):
        raise RuntimeError("prediction/reference connection capacities disagree")
    sources = (pred_frac, pred_lattice, reference_frac, ref_lattice, active_graphs)
    return ConnectionGeometry(plan, predicted, reference, active_graphs, sources,
                              tuple(_geometry_binding(value) for value in sources), options)


def resolve_connection_geometry(
    geometry: ConnectionGeometry, batch, pred_frac: Tensor, pred_lattice: Tensor, ref_lattice: Tensor, *,
    active_graphs: Tensor | None = None, reference_frac: Tensor | None = None,
    cutoff: float = 8.0, max_candidates: int = 65536, max_radius_expansions: int = 4,
    require_distance_grad: bool = False,
) -> tuple[ConnectionDistances, ConnectionDistances]:
    """Validate one-forward bindings and optionally select a smaller time gate."""
    reference_frac = batch.ref_frac if reference_frac is None else reference_frac
    sources = (pred_frac, pred_lattice, reference_frac, ref_lattice)
    bindings = tuple(_geometry_binding(value) for value in sources)
    if (geometry.plan is not prepare_connection_plan(batch)
            or bindings != geometry.bindings[:4]
            or _geometry_binding(geometry.active_graphs) != geometry.bindings[4]
            or geometry.options != (float(cutoff), int(max_candidates), int(max_radius_expansions))):
        raise ValueError("shared connection geometry does not belong to these unmodified inputs/options")
    predicted, reference = geometry.predicted, geometry.reference
    if (require_distance_grad and torch.is_grad_enabled()
            and (pred_frac.requires_grad or pred_lattice.requires_grad)
            and predicted.distance.numel() and not predicted.distance.requires_grad):
        raise ValueError("no-grad connection selection cannot replace differentiable bond distances")
    if active_graphs is None:
        active_graphs = torch.ones_like(geometry.active_graphs)
    if (active_graphs.shape != geometry.active_graphs.shape or active_graphs.dtype != torch.bool
            or active_graphs.device != geometry.active_graphs.device):
        raise ValueError("shared connection activity must be Boolean [B] on the coordinate device")
    if active_graphs is geometry.active_graphs:
        return predicted, reference
    if bool((active_graphs & ~geometry.active_graphs).any()):
        raise ValueError("shared connection geometry does not cover the requested active graphs")
    keep = active_graphs[geometry.plan.pair_graph[predicted.pair_index]]
    pair_active = active_graphs[geometry.plan.pair_graph]
    def subset(value):
        return ConnectionDistances(value.pair_index[keep], value.distance[keep], value.image[keep],
                                   value.fallback & pair_active)
    return subset(predicted), subset(reference)


def periodic_port_bond_loss(
    batch, pred_frac: Tensor, pred_lattice: Tensor, ref_lattice: Tensor, *,
    active_graphs: Tensor | None = None, huber_delta: float = 0.1, cutoff: float = 8.0,
    max_candidates: int = 65536, max_radius_expansions: int = 4,
    connection_geometry: ConnectionGeometry | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Per-crystal relative-Huber loss of capacity-matched clean bond lengths.

 Both states select their own nearest compatible image set. Sorting scalar
 lengths provides permutation-invariant rank matching within each pair. Every
 unique undirected physical bond has one slot, including self-image bonds;
 predictions/reference use their own lattice and unwrapped coordinates.
 """
    if not math.isfinite(huber_delta) or huber_delta <= 0:
        raise ValueError("bond Huber delta must be positive")
    plan = prepare_connection_plan(batch)
    options = dict(active_graphs=active_graphs, cutoff=cutoff, max_candidates=max_candidates,
                   max_radius_expansions=max_radius_expansions)
    if connection_geometry is None:
        predicted = connection_distances(plan, pred_frac.float(), pred_lattice.float(), **options)
        with torch.no_grad():
            reference = connection_distances(plan, batch.ref_frac.float(), ref_lattice.float(), **options)
    else:
        predicted, reference = resolve_connection_geometry(
            connection_geometry, batch, pred_frac, pred_lattice, ref_lattice,
            require_distance_grad=True, **options,
        )
    if not torch.equal(predicted.pair_index, reference.pair_index):
        raise RuntimeError("prediction/reference connection capacities disagree")
    graph = plan.pair_graph[predicted.pair_index]
    periodic = plan.pair_periodic[predicted.pair_index]
    relative = (predicted.distance - reference.distance) / reference.distance.clamp_min(0.5)
    per_bond = F.huber_loss(relative, torch.zeros_like(relative), delta=huber_delta, reduction="none")
    zero = (pred_lattice.float().sum((-2, -1))
            + torch.where(batch.atom_valid[..., None], pred_frac.float(), 0.0).sum((-2, -1))) * 0
    aggregate = lambda values: zero.index_add(0, graph, values)
    counts = aggregate(torch.ones_like(relative))
    loss = aggregate(per_bond) / counts.clamp_min(1)
    periodic_count = aggregate(periodic.to(relative.dtype))
    fallback = predicted.fallback | reference.fallback
    fallback_count = zero.index_add(0, plan.pair_graph, fallback.to(zero.dtype))
    pair_active = (torch.ones_like(plan.pair_graph, dtype=torch.bool) if active_graphs is None
                   else active_graphs[plan.pair_graph])
    diagnostics = {
        "bond_pair_count": zero.index_add(0, plan.pair_graph, pair_active.to(zero.dtype)).detach(),
        "bond_count": counts.detach(), "bond_relerr_sum": aggregate(relative.abs()).detach(),
        "periodic_bond_count": periodic_count.detach(),
        "periodic_bond_relerr_sum": aggregate(relative.abs() * periodic).detach(),
        "finite_bond_count": (counts - periodic_count).detach(),
        "finite_bond_relerr_sum": aggregate(relative.abs() * ~periodic).detach(),
        "bond_match_fallback_count": fallback_count.detach(),
    }
    return loss, diagnostics



def direct_edge_bond_loss(
    batch, pred_frac: Tensor, pred_lattice: Tensor, ref_lattice: Tensor, *,
    active_graphs: Tensor | None = None, huber_delta: float = 0.1,
) -> tuple[Tensor, dict[str, Tensor]]:
    """O(E) pure-tensor relative-Huber bond length loss on explicit periodic edges."""
    if not math.isfinite(huber_delta) or huber_delta <= 0:
        raise ValueError("bond Huber delta must be positive")
    if active_graphs is None:
        active_graphs = torch.ones(batch.batch_size, dtype=torch.bool, device=pred_frac.device)
    if (active_graphs.shape != (batch.batch_size,) or active_graphs.dtype != torch.bool
            or active_graphs.device != pred_frac.device):
        raise ValueError("active_graphs must be a Boolean [B] vector on the coordinate device")

    zero = (
        pred_lattice.float().sum((-2, -1))
        + torch.where(batch.atom_valid[..., None], pred_frac.float(), 0.0).sum((-2, -1))
    ) * 0.0

    if batch.edge_src.numel() == 0:
        empty_diag = {
            "bond_pair_count": zero.detach().clone(),
            "bond_count": zero.detach().clone(),
            "bond_relerr_sum": zero.detach().clone(),
            "periodic_bond_count": zero.detach().clone(),
            "periodic_bond_relerr_sum": zero.detach().clone(),
            "finite_bond_count": zero.detach().clone(),
            "finite_bond_relerr_sum": zero.detach().clone(),
            "bond_match_fallback_count": zero.detach().clone(),
        }
        return zero, empty_diag

    n_max = pred_frac.shape[1]
    pred_f_flat = pred_frac.float().reshape(-1, 3)
    pred_l = pred_lattice.float()
    ref_l = ref_lattice.float()

    cache = getattr(batch, "cache", None)
    b_key = (
        "_direct_edge_bond_topo_v1",
        n_max,
        batch.edge_src.data_ptr(),
        batch.edge_src._version,
        ref_l.data_ptr(),
        ref_l._version,
    )
    b_topo = cache.get(b_key) if isinstance(cache, dict) else None
    if b_topo is None:
        with torch.no_grad():
            eb_all = batch.edge_batch.long()
            src_all = batch.edge_src.long()
            dst_all = batch.edge_dst.long()
            shift_all = batch.edge_shift
            keep_u = (src_all < dst_all) | ((src_all == dst_all) & _positive_half(shift_all))
            keep_idx = torch.nonzero(keep_u, as_tuple=False).squeeze(-1)
            if keep_idx.numel() > 0:
                eb = eb_all.index_select(0, keep_idx)
                src = src_all.index_select(0, keep_idx)
                dst = dst_all.index_select(0, keep_idx)
                shift_f = shift_all.index_select(0, keep_idx).float()
                src_flat = eb * n_max + src
                dst_flat = eb * n_max + dst
                ref_f_flat = batch.ref_frac.float().reshape(-1, 3)
                d_ref = torch.bmm(
                    (ref_f_flat.index_select(0, dst_flat) + shift_f - ref_f_flat.index_select(0, src_flat)).unsqueeze(1),
                    ref_l.index_select(0, eb),
                ).squeeze(1).norm(dim=-1)
                comp_dim_flat = batch.atom_comp_dim.reshape(-1)
                periodic_f = ((comp_dim_flat.index_select(0, src_flat) > 0) | (shift_f.abs().sum(-1) > 0)).float()
                b_topo = (eb, src_flat, dst_flat, shift_f, d_ref, periodic_f)
            else:
                b_topo = None
            if isinstance(cache, dict):
                cache[b_key] = b_topo

    if b_topo is None:
        empty_diag = {
            "bond_pair_count": zero.detach().clone(),
            "bond_count": zero.detach().clone(),
            "bond_relerr_sum": zero.detach().clone(),
            "periodic_bond_count": zero.detach().clone(),
            "periodic_bond_relerr_sum": zero.detach().clone(),
            "finite_bond_count": zero.detach().clone(),
            "finite_bond_relerr_sum": zero.detach().clone(),
            "bond_match_fallback_count": zero.detach().clone(),
        }
        return zero, empty_diag

    eb, src_flat, dst_flat, shift_f, d_ref, periodic_f = b_topo
    act_e = active_graphs.index_select(0, eb).to(pred_f_flat.dtype)

    d_pred = torch.bmm(
        (pred_f_flat.index_select(0, dst_flat) + shift_f - pred_f_flat.index_select(0, src_flat)).unsqueeze(1),
        pred_l.index_select(0, eb),
    ).squeeze(1).norm(dim=-1)

    relative = (d_pred - d_ref) / d_ref.clamp_min(0.5)
    per_bond = F.huber_loss(relative, torch.zeros_like(relative), delta=huber_delta, reduction="none") * act_e
    rel_abs = relative.abs() * act_e

    aggregate = lambda values: zero.index_add(0, eb, values)
    counts = aggregate(act_e)
    loss = aggregate(per_bond) / counts.clamp_min(1.0)
    periodic_count = aggregate(periodic_f * act_e)

    diagnostics = {
        "bond_pair_count": counts.detach(),
        "bond_count": counts.detach(),
        "bond_relerr_sum": aggregate(rel_abs).detach(),
        "periodic_bond_count": periodic_count.detach(),
        "periodic_bond_relerr_sum": aggregate(rel_abs * periodic_f).detach(),
        "finite_bond_count": (counts - periodic_count).detach(),
        "finite_bond_relerr_sum": aggregate(rel_abs * (1.0 - periodic_f)).detach(),
        "bond_match_fallback_count": zero.detach().clone(),
    }
    return loss, diagnostics



def direct_angle_distance_loss(
    batch, pred_frac: Tensor, pred_lattice: Tensor, ref_lattice: Tensor, *,
    active_graphs: Tensor | None = None, huber_delta: float = 0.1,
) -> tuple[Tensor, dict[str, Tensor]]:
    """O(A) pure-tensor relative-Huber 1-3 covalent angle distance loss on unwrapped coordinates."""
    if not math.isfinite(huber_delta) or huber_delta <= 0:
        raise ValueError("angle Huber delta must be positive")
    if active_graphs is None:
        active_graphs = torch.ones(batch.batch_size, dtype=torch.bool, device=pred_frac.device)

    zero = (
        pred_lattice.float().sum((-2, -1))
        + torch.where(batch.atom_valid[..., None], pred_frac.float(), 0.0).sum((-2, -1))
    ) * 0.0

    if batch.angle_src.numel() == 0:
        return zero, {"angle_count": zero.detach().clone(), "angle_relerr_sum": zero.detach().clone()}

    ab = batch.angle_batch.long()
    src = batch.angle_src.long()
    dst = batch.angle_dst.long()
    shift = batch.angle_shift
    keep = active_graphs[ab]

    ab = ab[keep]
    src = src[keep]
    dst = dst[keep]
    shift_f = shift[keep].float()
    if src.numel() == 0:
        return zero, {"angle_count": zero.detach().clone(), "angle_relerr_sum": zero.detach().clone()}

    n_max = pred_frac.shape[1]
    pred_f_flat = pred_frac.float().reshape(-1, 3)
    ref_f_flat = batch.ref_frac.float().reshape(-1, 3)
    pred_l = pred_lattice.float()
    ref_l = ref_lattice.float()
    src_flat = ab * n_max + src
    dst_flat = ab * n_max + dst

    d_pred = torch.bmm(
        (pred_f_flat.index_select(0, dst_flat) + shift_f - pred_f_flat.index_select(0, src_flat)).unsqueeze(1),
        pred_l.index_select(0, ab),
    ).squeeze(1).norm(dim=-1)
    with torch.no_grad():
        d_ref = torch.bmm(
            (ref_f_flat.index_select(0, dst_flat) + shift_f - ref_f_flat.index_select(0, src_flat)).unsqueeze(1),
            ref_l.index_select(0, ab),
        ).squeeze(1).norm(dim=-1)

    relative = (d_pred - d_ref) / d_ref.clamp_min(0.8)
    per_angle = F.huber_loss(relative, torch.zeros_like(relative), delta=huber_delta, reduction="none")

    aggregate = lambda values: zero.index_add(0, ab, values)
    counts = aggregate(torch.ones_like(relative))
    loss = aggregate(per_angle) / counts.clamp_min(1.0)
    return loss, {
        "angle_count": counts.detach(),
        "angle_relerr_sum": aggregate(relative.abs()).detach(),
    }


def direct_nonbonded_clash_loss(
    batch, pred_frac: Tensor, pred_lattice: Tensor, ref_lattice: Tensor, *,
    active_graphs: Tensor | None = None, vdw_table: Tensor | None = None,
    max_neighbors: int = 16,
) -> Tensor:
    """Fast O(B * O * N) periodic minimum-image non-bonded steric clash loss across 3x3x3 supercells."""
    from prism.manifold.model import orbit_layout

    if active_graphs is None:
        active_graphs = torch.ones(batch.batch_size, dtype=torch.bool, device=pred_frac.device)

    zero = (
        pred_lattice.float().sum((-2, -1))
        + torch.where(batch.atom_valid[..., None], pred_frac.float(), 0.0).sum((-2, -1))
    ) * 0.0

    orbit_valid, rep, key_slot = orbit_layout(batch)
    bsz, o_max = rep.shape
    n_max = pred_frac.shape[1]
    if o_max < 1 or n_max <= 1:
        return zero

    pred_f = pred_frac.float()
    pred_l = pred_lattice.float()
    rep_idx = rep.unsqueeze(-1).expand(bsz, o_max, 3)
    rep_pred_f = torch.gather(pred_f, 1, rep_idx)  # [B, O, 3]
    df_pred = pred_f.unsqueeze(1) - rep_pred_f.unsqueeze(2)  # [B, O, N, 3]

    with torch.no_grad():
        ref_f = batch.ref_frac.float()
        ref_l = ref_lattice.float()
        rep_ref_f = torch.gather(ref_f, 1, rep_idx)
        df_ref = ref_f.unsqueeze(1) - rep_ref_f.unsqueeze(2)
        n0_pred = -torch.round(df_pred.detach())
        n0_ref = -torch.round(df_ref)
        d_ref = torch.matmul(df_ref + n0_ref, ref_l.unsqueeze(1)).norm(dim=-1)

        atom_idx = torch.arange(n_max, device=pred_frac.device).view(1, 1, n_max)
        same_atom_zero = (atom_idx == rep.unsqueeze(2)) & (n0_pred.abs().sum(dim=-1) == 0)
        comp = batch.atom_component.long()
        comp_rep = torch.gather(comp, 1, rep)
        same_comp = comp.unsqueeze(1) == comp_rep.unsqueeze(2)
 # Exclude intramolecular covalent 1-2 and 1-3 pairs (short reference distance in same component & cell)
        is_intramol_cov = same_comp & ((n0_pred == n0_ref).all(dim=-1) | (n0_pred.abs().sum(dim=-1) == 0)) & (d_ref < 2.42)
        valid_pair = (
            active_graphs.view(bsz, 1, 1)
            & orbit_valid.unsqueeze(2)
            & batch.atom_valid.unsqueeze(1)
            & (~same_atom_zero)
            & (~is_intramol_cov)
            & (d_ref > 1.0e-4)
        )

    dc_pred = torch.matmul(df_pred + n0_pred, pred_l.unsqueeze(1))
    d_pred = (dc_pred.square().sum(dim=-1) + 1.0e-8).sqrt()

    with torch.no_grad():
        masked_d_pred = torch.where(valid_pair, d_pred.detach(), torch.full_like(d_pred, 1.0e6))
        k = min(int(max_neighbors), n_max)
        _, top_idx = torch.topk(masked_d_pred, k=k, dim=-1, largest=False)
        top_valid = torch.gather(valid_pair, 2, top_idx)
        top_d_ref = torch.gather(d_ref, 2, top_idx)

    top_d_pred = torch.gather(d_pred, 2, top_idx)
    if vdw_table is not None:
        z_all = batch.atom_z.clamp(0, vdw_table.numel() - 1)
        r_all = vdw_table[z_all]
        r_rep = torch.gather(r_all, 1, rep)
        r_nbr = torch.gather(r_all.unsqueeze(1).expand(bsz, o_max, n_max), 2, top_idx)
        vdw_floor = (0.76 * (r_rep.unsqueeze(-1) + r_nbr)).clamp(2.20, 2.80)
    else:
        vdw_floor = torch.full_like(top_d_ref, 2.45)

    floor = torch.minimum((top_d_ref - 0.05).clamp_min(1.0), vdw_floor)
    raw_viol = F.relu(floor - top_d_pred) * top_valid.to(top_d_pred.dtype)
    violation = raw_viol.square()
    active_clash_cnt = (raw_viol.detach() > 0).to(top_d_pred.dtype).sum(dim=(1, 2))
    denom = (active_clash_cnt + 4.0).clamp_min(4.0)
    max_viol = violation.amax(dim=(1, 2))
    return zero + (violation.sum(dim=(1, 2)) / denom) + 0.25 * max_viol


def direct_ring_planarity_loss(
    batch, pred_frac: Tensor, pred_lattice: Tensor, ref_lattice: Tensor, *,
    active_graphs: Tensor | None = None, huber_delta: float = 0.1,
) -> tuple[Tensor, dict[str, Tensor]]:
    """O(R + Q) pure-tensor 6-ring 1-4 para-distance and sp2/ring out-of-plane planarity loss."""
    from prism.periodic.deterministic_chemistry import (
        DETERMINISTIC_CHEMISTRY_CONTRACT,
        extract_deterministic_chemistry,
    )

    if not math.isfinite(huber_delta) or huber_delta <= 0:
        raise ValueError("ring/planarity Huber delta must be positive")
    if active_graphs is None:
        active_graphs = torch.ones(batch.batch_size, dtype=torch.bool, device=pred_frac.device)

    zero = (
        pred_lattice.float().sum((-2, -1))
        + torch.where(batch.atom_valid[..., None], pred_frac.float(), 0.0).sum((-2, -1))
    ) * 0.0

    cached_chem = batch.cache.get(DETERMINISTIC_CHEMISTRY_CONTRACT) if hasattr(batch, "cache") else None
    if cached_chem is None and (
        batch.atom_formal_charge is None
        or batch.atom_formal_charge_known is None
        or bool((batch.atom_valid & (~batch.atom_formal_charge_known)).any())
    ):
        return zero, {
            "ring_para_count": zero.detach().clone(),
            "ring_para_relerr_sum": zero.detach().clone(),
            "planar_oop_count": zero.detach().clone(),
            "planar_oop_err_sum": zero.detach().clone(),
        }

    chem = cached_chem if cached_chem is not None else extract_deterministic_chemistry(batch)
    n_max = pred_frac.shape[1]
    pred_f_flat = pred_frac.float().reshape(-1, 3)
    ref_f_flat = batch.ref_frac.float().reshape(-1, 3)
    pred_l = pred_lattice.float()
    ref_l = ref_lattice.float()
    aggregate = lambda gb, values: zero.index_add(0, gb, values)

 # 1. 6-membered ring 1-4 para-diagonal distance loss
    loss_para = zero
    para_cnt = zero.detach().clone()
    para_err_sum = zero.detach().clone()
    if chem.ring6_para_src.numel() > 0:
        pb_all = chem.ring6_para_batch
        keep_p = torch.nonzero(active_graphs.index_select(0, pb_all), as_tuple=False).squeeze(-1)
        if keep_p.numel() > 0:
            pb = pb_all.index_select(0, keep_p)
            pu_flat = pb * n_max + chem.ring6_para_src.index_select(0, keep_p)
            pd_flat = pb * n_max + chem.ring6_para_dst.index_select(0, keep_p)
            ps = chem.ring6_para_shift.index_select(0, keep_p).float()
            d_pred = torch.bmm(
                (pred_f_flat.index_select(0, pd_flat) + ps - pred_f_flat.index_select(0, pu_flat)).unsqueeze(1),
                pred_l.index_select(0, pb),
            ).squeeze(1).norm(dim=-1)
            with torch.no_grad():
                d_ref = torch.bmm(
                    (ref_f_flat.index_select(0, pd_flat) + ps - ref_f_flat.index_select(0, pu_flat)).unsqueeze(1),
                    ref_l.index_select(0, pb),
                ).squeeze(1).norm(dim=-1)
            rel_p = (d_pred - d_ref) / d_ref.clamp_min(1.0)
            per_p = F.huber_loss(rel_p, torch.zeros_like(rel_p), delta=huber_delta, reduction="none")
            para_cnt = aggregate(pb, torch.ones_like(rel_p))
            loss_para = aggregate(pb, per_p) / para_cnt.clamp_min(1.0)
            para_err_sum = aggregate(pb, rel_p.abs()).detach()
            para_cnt = para_cnt.detach()

 # 2. 4-atom improper / ring out-of-plane height loss (batched 3-vector bmm)
    loss_oop = zero
    oop_cnt = zero.detach().clone()
    oop_err_sum = zero.detach().clone()
    if chem.planar_u.numel() > 0:
        qb_all = chem.planar_batch
        keep_q = torch.nonzero(active_graphs.index_select(0, qb_all), as_tuple=False).squeeze(-1)
        if keep_q.numel() > 0:
            qb = qb_all.index_select(0, keep_q)
            qu_flat = qb * n_max + chem.planar_u.index_select(0, keep_q)
            qa_flat = qb * n_max + chem.planar_a.index_select(0, keep_q)
            qbi_flat = qb * n_max + chem.planar_b.index_select(0, keep_q)
            qc_flat = qb * n_max + chem.planar_c.index_select(0, keep_q)
            sa = chem.planar_sa.index_select(0, keep_q).float()
            sb = chem.planar_sb.index_select(0, keep_q).float()
            sc = chem.planar_sc.index_select(0, keep_q).float()

            pf_qu = pred_f_flat.index_select(0, qu_flat)
            df_q_p = torch.stack(
                (
                    pred_f_flat.index_select(0, qa_flat) + sa - pf_qu,
                    pred_f_flat.index_select(0, qbi_flat) + sb - pf_qu,
                    pred_f_flat.index_select(0, qc_flat) + sc - pf_qu,
                ),
                dim=1,
            )  # [Q, 3, 3]
            r_all_p = torch.bmm(df_q_p, pred_l.index_select(0, qb))
            r1_p, r2_p, r3_p = r_all_p[:, 0], r_all_p[:, 1], r_all_p[:, 2]
            n_p = torch.cross(r1_p, r2_p, dim=-1)
            h_p = (r3_p * n_p).sum(dim=-1) / (n_p.norm(dim=-1) + 0.1)
            abs_h_p = torch.sqrt(h_p.square() + 1.0e-8)

            with torch.no_grad():
                rf_qu = ref_f_flat.index_select(0, qu_flat)
                df_q_r = torch.stack(
                    (
                        ref_f_flat.index_select(0, qa_flat) + sa - rf_qu,
                        ref_f_flat.index_select(0, qbi_flat) + sb - rf_qu,
                        ref_f_flat.index_select(0, qc_flat) + sc - rf_qu,
                    ),
                    dim=1,
                )
                r_all_r = torch.bmm(df_q_r, ref_l.index_select(0, qb))
                r1_r, r2_r, r3_r = r_all_r[:, 0], r_all_r[:, 1], r_all_r[:, 2]
                n_r = torch.cross(r1_r, r2_r, dim=-1)
                h_r = (r3_r * n_r).sum(dim=-1) / (n_r.norm(dim=-1) + 0.1)
                abs_h_r = torch.sqrt(h_r.square() + 1.0e-8)

            oop_err = (abs_h_p - abs_h_r) / 1.4
            per_q = F.huber_loss(oop_err, torch.zeros_like(oop_err), delta=huber_delta, reduction="none")
            oop_cnt = aggregate(qb, torch.ones_like(oop_err))
            loss_oop = aggregate(qb, per_q) / oop_cnt.clamp_min(1.0)
            oop_err_sum = aggregate(qb, (abs_h_p - abs_h_r).abs()).detach()
            oop_cnt = oop_cnt.detach()

 # 3. 4-body dihedral/torsion & 1-4 distance conformational loss on tor14_* (batched 3-vector bmm)
    loss_tor14 = zero
    if getattr(chem, "tor14_u", None) is not None and chem.tor14_u.numel() > 0:
        tb_all = chem.tor14_batch
        keep_t = torch.nonzero(active_graphs.index_select(0, tb_all), as_tuple=False).squeeze(-1)
        if keep_t.numel() > 0:
            tb = tb_all.index_select(0, keep_t)
            ta_flat = tb * n_max + chem.tor14_a.index_select(0, keep_t)
            tu_flat = tb * n_max + chem.tor14_u.index_select(0, keep_t)
            tv_flat = tb * n_max + chem.tor14_v.index_select(0, keep_t)
            td_flat = tb * n_max + chem.tor14_d.index_select(0, keep_t)
            sua = chem.tor14_sua.index_select(0, keep_t).float()
            suv = chem.tor14_suv.index_select(0, keep_t).float()
            svd = chem.tor14_svd.index_select(0, keep_t).float()
            is_pl = chem.tor14_is_planar.index_select(0, keep_t).float()

            pf_tu = pred_f_flat.index_select(0, tu_flat)
            pf_tv = pred_f_flat.index_select(0, tv_flat)
            df_t_p = torch.stack(
                (
                    pred_f_flat.index_select(0, ta_flat) + sua - pf_tu,
                    pf_tv + suv - pf_tu,
                    pred_f_flat.index_select(0, td_flat) + svd - pf_tv,
                ),
                dim=1,
            )  # [T, 3, 3]
            b_all_p = torch.bmm(df_t_p, pred_l.index_select(0, tb))
            b0_p, b1_p, b2_p = b_all_p[:, 0], b_all_p[:, 1], b_all_p[:, 2]
            d14_p = (b1_p + b2_p - b0_p).norm(dim=-1)
            b1_pu = b1_p / (b1_p.norm(dim=-1, keepdim=True) + 1.0e-5)
            vp_p = b0_p - (b0_p * b1_pu).sum(dim=-1, keepdim=True) * b1_pu
            wp_p = b2_p - (b2_p * b1_pu).sum(dim=-1, keepdim=True) * b1_pu
            den_p = (vp_p.norm(dim=-1) * wp_p.norm(dim=-1)).clamp_min(1.0e-4)
            cos_p = ((vp_p * wp_p).sum(dim=-1) / den_p).clamp(-1.0, 1.0)
            sin_p_abs = (((torch.cross(b1_pu, vp_p, dim=-1) * wp_p).sum(dim=-1) / den_p).square() + 1.0e-8).sqrt()

            with torch.no_grad():
                rf_tu = ref_f_flat.index_select(0, tu_flat)
                rf_tv = ref_f_flat.index_select(0, tv_flat)
                df_t_r = torch.stack(
                    (
                        ref_f_flat.index_select(0, ta_flat) + sua - rf_tu,
                        rf_tv + suv - rf_tu,
                        ref_f_flat.index_select(0, td_flat) + svd - rf_tv,
                    ),
                    dim=1,
                )
                b_all_r = torch.bmm(df_t_r, ref_l.index_select(0, tb))
                b0_r, b1_r, b2_r = b_all_r[:, 0], b_all_r[:, 1], b_all_r[:, 2]
                d14_r = (b1_r + b2_r - b0_r).norm(dim=-1)
                b1_ru = b1_r / (b1_r.norm(dim=-1, keepdim=True) + 1.0e-5)
                vp_r = b0_r - (b0_r * b1_ru).sum(dim=-1, keepdim=True) * b1_ru
                wp_r = b2_r - (b2_r * b1_ru).sum(dim=-1, keepdim=True) * b1_ru
                den_r = (vp_r.norm(dim=-1) * wp_r.norm(dim=-1)).clamp_min(1.0e-4)
                cos_r = ((vp_r * wp_r).sum(dim=-1) / den_r).clamp(-1.0, 1.0)
                sin_r_abs = (((torch.cross(b1_ru, vp_r, dim=-1) * wp_r).sum(dim=-1) / den_r).square() + 1.0e-8).sqrt()

            rel_d14 = (d14_p - d14_r) / d14_r.clamp_min(1.5)
            ang_t_err = 0.5 * (cos_p - cos_r).abs() + (0.5 + 0.5 * is_pl) * (sin_p_abs - sin_r_abs).abs()
            per_t = (
                F.huber_loss(rel_d14, torch.zeros_like(rel_d14), delta=huber_delta, reduction="none")
                + F.huber_loss(ang_t_err, torch.zeros_like(ang_t_err), delta=huber_delta, reduction="none")
            )
            t_cnt = aggregate(tb, torch.ones_like(per_t)).clamp_min(1.0)
            loss_tor14 = aggregate(tb, per_t) / t_cnt

    return loss_para + loss_oop + 0.35 * loss_tor14, {
        "ring_para_count": para_cnt,
        "ring_para_relerr_sum": para_err_sum,
        "planar_oop_count": oop_cnt,
        "planar_oop_err_sum": oop_err_sum,
    }



def direct_edge_velocity_loss(
    batch,
    pred_v_w: Tensor,
    target_v_w: Tensor,
    lattice_t: Tensor,
    *,
    pred_full_v: Tensor | None = None,
    target_full_v: Tensor | None = None,
    ref_lattice: Tensor | None = None,
    pred_lattice: Tensor | None = None,
) -> Tensor:
    """O(E + A + T + Q) unified 1-2/1-3/1-4 & planar relative velocity MSE across all noise levels t in [0, 1].

 Acts as an anisotropic Riemannian metric in tangent/velocity space that supervises:
 1. 1-2 covalent bond vector & radial stretch velocity (weighted by reference stiffness),
 2. 1-3 bond-angle chord & bisector bending velocity,
 3. 1-4 dihedral chord & differential wing-normal torsional velocity,
 4. 4-atom conjugated/sp2 out-of-plane normal velocity.
 """
    from prism.periodic.deterministic_chemistry import (
        DETERMINISTIC_CHEMISTRY_CONTRACT,
        extract_deterministic_chemistry,
    )
    from prism.manifold.orbit import OrbitGeometry

    zero = pred_v_w.float().sum() * 0.0 + pred_v_w.new_zeros(batch.batch_size, dtype=torch.float32)
    if batch.edge_src.numel() == 0:
        return zero

    if pred_full_v is None or target_full_v is None:
        geo_t = OrbitGeometry(batch, lattice_t.float())
        pred_full_v = geo_t.expand_vectors(pred_v_w.float())
        with torch.no_grad():
            target_full_v = geo_t.expand_vectors(target_v_w.float())

    n_max = pred_full_v.shape[1]
    pv_flat = pred_full_v.reshape(-1, 3)
    tv_flat = target_full_v.reshape(-1, 3)
    dv_atom_flat = pv_flat - tv_flat  # [B*N, 3] velocity residual in normalized full-cell frame

    cache = getattr(batch, "cache", None)
    cached_chem = cache.get(DETERMINISTIC_CHEMISTRY_CONTRACT) if isinstance(cache, dict) else None
    has_chem = cached_chem is not None or (
        batch.atom_formal_charge is not None
        and batch.atom_formal_charge_known is not None
        and not bool((batch.atom_valid & (~batch.atom_formal_charge_known)).any())
    )
    chem = (cached_chem if cached_chem is not None else extract_deterministic_chemistry(batch)) if has_chem else None

    ref_l = (ref_lattice if ref_lattice is not None else getattr(batch, "lattice", lattice_t)).float()
    ref_key = (
        "_rel_vel_ref_v2",
        n_max,
        batch.edge_src.data_ptr(),
        batch.edge_src._version,
        ref_l.data_ptr(),
        ref_l._version,
    )
    ref_geom = cache.get(ref_key) if isinstance(cache, dict) else None
    if ref_geom is None:
        with torch.no_grad():
            ref_f_flat = batch.ref_frac.float().reshape(-1, 3)
            eb_all = batch.edge_batch.long()
            src_all = batch.edge_src.long()
            dst_all = batch.edge_dst.long()
            shift_all = batch.edge_shift
            keep = (src_all < dst_all) | ((src_all == dst_all) & _positive_half(shift_all))
            if getattr(batch, "edge_bond_type", None) is not None:
                keep = keep & (batch.edge_bond_type.long() != 8)
            keep_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
            if keep_idx.numel() > 0:
                eb = eb_all.index_select(0, keep_idx)
                src_flat = eb * n_max + src_all.index_select(0, keep_idx)
                dst_flat = eb * n_max + dst_all.index_select(0, keep_idx)
                sh_12 = shift_all.index_select(0, keep_idx).float()
                df12_0 = ref_f_flat.index_select(0, dst_flat) + sh_12 - ref_f_flat.index_select(0, src_flat)
                r12_0 = torch.bmm(
                    df12_0.unsqueeze(1),
                    ref_l.index_select(0, eb),
                ).squeeze(1)
                d12_0 = r12_0.norm(dim=-1).clamp_min(0.6)
                u12_0 = r12_0 / d12_0.unsqueeze(-1)
                w12 = (1.6 / d12_0).clamp(0.7, 1.35)
                c12 = zero.index_add(0, eb, torch.ones_like(d12_0)).clamp_min(1.0)
                geom_12 = (eb, src_flat, dst_flat, df12_0, d12_0, u12_0, w12, c12)
            else:
                geom_12 = None

            geom_13 = None
            geom_14 = None
            geom_pl = None
            if chem is not None:
                if getattr(chem, "ang13_u", None) is not None and chem.ang13_u.numel() > 0:
                    ab = chem.ang13_batch
                    u13_f = chem.ang13_u_flat if getattr(chem, "ang13_u_flat", None) is not None else (ab * n_max + chem.ang13_u)
                    aa_f = chem.ang13_a_flat if getattr(chem, "ang13_a_flat", None) is not None else (ab * n_max + chem.ang13_a)
                    ac_f = chem.ang13_c_flat if getattr(chem, "ang13_c_flat", None) is not None else (ab * n_max + chem.ang13_c)
                    rf_u = ref_f_flat.index_select(0, u13_f)
                    df_13 = torch.stack(
                        (
                            ref_f_flat.index_select(0, aa_f) + chem.ang13_sa.float() - rf_u,
                            ref_f_flat.index_select(0, ac_f) + chem.ang13_sc.float() - rf_u,
                        ),
                        dim=1,
                    )
                    r_13 = torch.bmm(df_13, ref_l.index_select(0, ab))
                    rua_0, ruc_0 = r_13[:, 0], r_13[:, 1]
                    rac_0 = ruc_0 - rua_0
                    d13_0 = rac_0.norm(dim=-1).clamp_min(1.0)
                    u13_0 = rac_0 / d13_0.unsqueeze(-1)
                    bis_0 = (rua_0 / rua_0.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)) + (
                        ruc_0 / ruc_0.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)
                    )
                    ubis_0 = bis_0 / bis_0.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)
                    w13 = (2.4 / d13_0).clamp(0.6, 1.3)
                    c13 = zero.index_add(0, ab, torch.ones_like(d13_0)).clamp_min(1.0)
                    geom_13 = (ab, u13_f, aa_f, ac_f, u13_0, ubis_0, w13, c13)

                if getattr(chem, "tor14_u", None) is not None and chem.tor14_u.numel() > 0:
                    tb = chem.tor14_batch
                    ta_f = chem.tor14_a_flat if getattr(chem, "tor14_a_flat", None) is not None else (tb * n_max + chem.tor14_a)
                    tu_f = chem.tor14_u_flat if getattr(chem, "tor14_u_flat", None) is not None else (tb * n_max + chem.tor14_u)
                    tv_f = chem.tor14_v_flat if getattr(chem, "tor14_v_flat", None) is not None else (tb * n_max + chem.tor14_v)
                    td_f = chem.tor14_d_flat if getattr(chem, "tor14_d_flat", None) is not None else (tb * n_max + chem.tor14_d)
                    rf_tu = ref_f_flat.index_select(0, tu_f)
                    rf_tv = ref_f_flat.index_select(0, tv_f)
                    df_14 = torch.stack(
                        (
                            ref_f_flat.index_select(0, ta_f) + chem.tor14_sua.float() - rf_tu,
                            rf_tv + chem.tor14_suv.float() - rf_tu,
                            ref_f_flat.index_select(0, td_f) + chem.tor14_svd.float() - rf_tv,
                        ),
                        dim=1,
                    )
                    b_14 = torch.bmm(df_14, ref_l.index_select(0, tb))
                    b0_0, b1_0, b2_0 = b_14[:, 0], b_14[:, 1], b_14[:, 2]
                    rad_0 = b1_0 + b2_0 - b0_0
                    d14_0 = rad_0.norm(dim=-1).clamp_min(1.5)
                    u14_0 = rad_0 / d14_0.unsqueeze(-1)
                    b1u_0 = b1_0 / b1_0.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)
                    vp_0 = b0_0 - (b0_0 * b1u_0).sum(dim=-1, keepdim=True) * b1u_0
                    wp_0 = b2_0 - (b2_0 * b1u_0).sum(dim=-1, keepdim=True) * b1u_0
                    df14_ad_0 = df_14[:, 1] + df_14[:, 2] - df_14[:, 0]
                    na_0 = torch.cross(b1u_0, vp_0, dim=-1) / vp_0.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)
                    nd_0 = torch.cross(b1u_0, wp_0, dim=-1) / wp_0.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)
                    is_pl_0 = chem.tor14_is_planar.float()
                    is_ac_0 = (
                        chem.tor14_is_acyclic_conj.float()
                        if getattr(chem, "tor14_is_acyclic_conj", None) is not None
                        else torch.zeros_like(is_pl_0)
                    )
                    w14 = 1.0 + 1.2 * (1.0 - is_pl_0) + 0.8 * is_ac_0
                    c14 = zero.index_add(0, tb, w14).clamp_min(1.0)
                    geom_14 = (tb, ta_f, tu_f, tv_f, td_f, df14_ad_0, d14_0, u14_0, na_0, nd_0, is_pl_0, w14, c14)

                if getattr(chem, "planar_u", None) is not None and chem.planar_u.numel() > 0:
                    qb = chem.planar_batch
                    qu_f = qb * n_max + chem.planar_u
                    qa_f = qb * n_max + chem.planar_a
                    qbi_f = qb * n_max + chem.planar_b
                    qc_f = qb * n_max + chem.planar_c
                    rf_qu = ref_f_flat.index_select(0, qu_f)
                    df_pl = torch.stack(
                        (
                            ref_f_flat.index_select(0, qa_f) + chem.planar_sa.float() - rf_qu,
                            ref_f_flat.index_select(0, qbi_f) + chem.planar_sb.float() - rf_qu,
                        ),
                        dim=1,
                    )
                    r_pl = torch.bmm(df_pl, ref_l.index_select(0, qb))
                    n_pl_raw = torch.cross(r_pl[:, 0], r_pl[:, 1], dim=-1)
                    n_pl_0 = n_pl_raw / n_pl_raw.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)
                    cpl = zero.index_add(0, qb, n_pl_0.new_ones((qb.shape[0],))).clamp_min(1.0)
                    geom_pl = (qb, qu_f, qc_f, n_pl_0, cpl)

            ref_geom = (geom_12, geom_13, geom_14, geom_pl)
            if isinstance(cache, dict):
                cache[ref_key] = ref_geom

    geom_12, geom_13, geom_14, geom_pl = ref_geom
    if geom_12 is None:
        return zero

    eb, src_flat, dst_flat, df12_0, d12_0, u12_0, w12, c12 = geom_12
    dv12 = dv_atom_flat.index_select(0, dst_flat) - dv_atom_flat.index_select(0, src_flat)
    if pred_lattice is not None:
        dlat_12 = (pred_lattice.float() - ref_l).index_select(0, eb)
        dv12_lat = torch.bmm(df12_0.unsqueeze(1), dlat_12).squeeze(1) / d12_0.unsqueeze(-1).clamp_min(1.0)
        dv12 = dv12 + 0.25 * dv12_lat
    rad12 = (dv12 * u12_0).sum(dim=-1).square()
    err12 = w12 * ((dv12.square().sum(dim=-1) / 3.0 + 0.5 * rad12) / 1.5)
    loss_vel = 0.30 * (zero.index_add(0, eb, err12) / c12)

    if geom_13 is not None:
        ab, u13_f, aa_f, ac_f, u13_0, ubis_0, w13, c13 = geom_13
        dv_a = dv_atom_flat.index_select(0, aa_f)
        dv_c = dv_atom_flat.index_select(0, ac_f)
        dv_u = dv_atom_flat.index_select(0, u13_f)
        dv13 = dv_c - dv_a
        dv_bend = 0.5 * (dv_a + dv_c) - dv_u
        e13 = w13 * (
            (
                dv13.square().sum(dim=-1) / 3.0
                + 0.5 * (dv13 * u13_0).sum(dim=-1).square()
                + 0.35 * (dv_bend * ubis_0).sum(dim=-1).square()
            )
            / 1.85
        )
        loss_vel = loss_vel + 0.18 * (zero.index_add(0, ab, e13) / c13)

    if geom_14 is not None:
        tb, ta_f, tu_f, tv_f, td_f, df14_ad_0, d14_0, u14_0, na_0, nd_0, is_pl_0, w14, c14 = geom_14
        dv_a = dv_atom_flat.index_select(0, ta_f)
        dv_u = dv_atom_flat.index_select(0, tu_f)
        dv_v = dv_atom_flat.index_select(0, tv_f)
        dv_d = dv_atom_flat.index_select(0, td_f)
        dv14 = dv_d - dv_a
        if pred_lattice is not None:
            dlat_14 = (pred_lattice.float() - ref_l).index_select(0, tb)
            dv14_lat = torch.bmm(df14_ad_0.unsqueeze(1), dlat_14).squeeze(1) / d14_0.unsqueeze(-1).clamp_min(1.5)
            dv14 = dv14 + 0.25 * dv14_lat
        vn_a = ((dv_a - dv_u) * na_0).sum(dim=-1)
        vn_d = ((dv_d - dv_v) * nd_0).sum(dim=-1)
        e14 = w14 * (
            (
                dv14.square().sum(dim=-1) / 3.0
                + 0.45 * (dv14 * u14_0).sum(dim=-1).square()
                + 0.85 * (vn_d - vn_a).square()
                + 0.50 * is_pl_0 * (vn_a.square() + vn_d.square())
            )
            / 2.30
        )
        loss_vel = loss_vel + 0.40 * (zero.index_add(0, tb, e14) / c14)

    if geom_pl is not None:
        qb, qu_f, qc_f, n_pl_0, cpl = geom_pl
        dv_pl = dv_atom_flat.index_select(0, qc_f) - dv_atom_flat.index_select(0, qu_f)
        e_pl = ((dv_pl * n_pl_0).sum(dim=-1).square() + dv_pl.square().sum(dim=-1) / 3.0) / 2.0
        loss_vel = loss_vel + 0.12 * (zero.index_add(0, qb, e_pl) / cpl)

    return loss_vel


def direct_component_com_velocity_loss(
    batch,
    pred_v_w: Tensor,
    target_v_w: Tensor,
    lattice_t: Tensor,
    *,
    pred_full_v: Tensor | None = None,
    target_full_v: Tensor | None = None,
) -> Tensor:
    """O(B * N) connected-component rigid-body Center-of-Mass (CoM) velocity MSE across all noise levels t in [0, 1].

 Supervises the mean full-cell velocity vector of each connected component (molecular fragment,
 counterion, solvent, or framework sub-network) with zero host-device synchronization.
 """
    from prism.manifold.orbit import OrbitGeometry

    bsz, n_max = batch.atom_valid.shape
    zero = pred_v_w.float().sum() * 0.0 + pred_v_w.new_zeros(bsz, dtype=torch.float32)
    if n_max == 0:
        return zero

    if pred_full_v is None or target_full_v is None:
        geo_t = OrbitGeometry(batch, lattice_t.float())
        pred_full_v = geo_t.expand_vectors(pred_v_w.float())
        with torch.no_grad():
            target_full_v = geo_t.expand_vectors(target_v_w.float())

    valid_f = batch.atom_valid.float()
    comp_id = batch.atom_component.long().clamp(0, max(0, n_max - 1))
    flat_comp = (
        torch.arange(bsz, device=pred_v_w.device, dtype=torch.long).unsqueeze(1) * n_max + comp_id
    ).reshape(-1)

    v_diff = (pred_full_v - target_full_v) * valid_f.unsqueeze(-1)
    comp_v_diff = v_diff.new_zeros((bsz * n_max, 3)).index_add_(0, flat_comp, v_diff.reshape(-1, 3))
    comp_cnt = v_diff.new_zeros((bsz * n_max, 1)).index_add_(0, flat_comp, valid_f.reshape(-1, 1))
    comp_mean_v_diff = comp_v_diff / comp_cnt.clamp_min(1.0)
    comp_valid = (comp_cnt.squeeze(-1) > 0.5).float()
    comp_err_sq = (comp_mean_v_diff.square().sum(dim=-1) / 3.0) * comp_valid

    num_comp = comp_valid.view(bsz, n_max).sum(dim=-1).clamp_min(1.0)
    return zero + comp_err_sq.view(bsz, n_max).sum(dim=-1) / num_comp


def project_covalent_geometry(
    batch,
    w0: Tensor,
    pred_lattice: Tensor,
    *,
    steps_a: int = 18,
    steps_harm: int = 0,
    steps_b: int = 0,
) -> Tensor:
    """Public-condition Wyckoff-subspace covalent bond, VSEPR angle, ring-planarity & 3x3x3 supercell steric projection.

 Strictly uses only public chemical topology (extract_deterministic_chemistry(batch))
 and the predicted lattice/coordinates, with zero reference-coordinate access and
 zero coordinate wrapping. Preserves exact space-group and Wyckoff symmetry at every step,
 while eliminating both in-cell inter-component and 2x2x2/3x3x3 periodic boundary clashes.
 """
    from prism.periodic.deterministic_chemistry import COV_RADIUS_TABLE, extract_deterministic_chemistry
    from prism.manifold.model import orbit_layout
    from prism.manifold.orbit import OrbitGeometry

    if (
        batch.edge_src.numel() == 0
        or batch.atom_formal_charge is None
        or batch.atom_formal_charge_known is None
        or not bool(batch.atom_formal_charge_known[batch.atom_valid].all())
    ):
        return w0

    with torch.enable_grad(), torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
        device = w0.device
        chem = extract_deterministic_chemistry(batch)
        geo = OrbitGeometry(batch, pred_lattice.float())
        w_init = geo.center(w0.detach().float() * geo.dof_mask) * geo.dof_mask
        if chem.edge_src.numel() == 0 or chem.edge_ideal_dist is None:
            return w_init.to(w0.dtype)

        r_cov_lut = torch.tensor(COV_RADIUS_TABLE, device=device, dtype=torch.float32)
        eb = chem.edge_graph
        u = chem.edge_src
        v = chem.edge_dst
        sh = chem.edge_shift
        keep_e = (u < v) | ((u == v) & _positive_half(sh))
        eb_u = eb[keep_e]
        u_u = u[keep_e]
        v_u = v[keep_e]
        sh_u = sh[keep_e].float()
        if eb_u.numel() == 0:
            return w_init.to(w0.dtype)

        zu = chem.atom_z[eb_u, u_u]
        zv = chem.atom_z[eb_u, v_u]
        et = chem.edge_type[keep_e]
        blk_u = chem.atom_block[eb_u, u_u]
        blk_v = chem.atom_block[eb_u, v_u]
        d_ideal = chem.edge_ideal_dist[keep_e].float()

        r_sum = r_cov_lut[zu] + r_cov_lut[zv]
        max_viewer_d = torch.maximum(r_sum * 1.65, r_sum + 0.80)
        is_cov = (et <= 2) | (et == 4)
        is_main_cov = is_cov & ((blk_u <= 2) | (blk_v <= 2))
        is_ring_cov = is_main_cov & (chem.edge_ring_flags[keep_e].sum(dim=-1) > 0)

        tol_e = torch.where(
            is_ring_cov,
            torch.full_like(d_ideal, 0.002),
            torch.where(is_main_cov, torch.full_like(d_ideal, 0.015), torch.full_like(d_ideal, 0.25)),
        )
        weight_e = torch.where(
            is_ring_cov,
            torch.full_like(d_ideal, 18.0),
            torch.where(
                is_main_cov,
                torch.full_like(d_ideal, 10.0),
                torch.where(
                    is_cov,
                    torch.full_like(d_ideal, 2.5),
                    torch.where(et == 3, torch.full_like(d_ideal, 0.50), torch.zeros_like(d_ideal)),
                ),
            ),
        )

 # Build 1-3 VSEPR covalent angle pairs from directed covalent edges
        cov_dir = (chem.edge_type <= 2) | (chem.edge_type == 4)
        c_eb = chem.edge_graph[cov_dir]
        c_u = chem.edge_src[cov_dir]
        c_v = chem.edge_dst[cov_dir]
        c_sh = chem.edge_shift[cov_dir].float()
        c_d0 = chem.edge_ideal_dist[cov_dir].float()

        bsz, n_max = batch.atom_valid.shape
        u_flat = c_eb * n_max + c_u
        order = torch.argsort(u_flat)
        u_s, v_s, eb_s, sh_s, d0_s = u_flat[order], c_v[order], c_eb[order], c_sh[order], c_d0[order]
        n_c = u_s.numel()
        if n_c > 1:
            idx_c = torch.arange(n_c, device=device).unsqueeze(1)
            deltas = torch.arange(1, 6, device=device).unsqueeze(0)
            prev = (idx_c - deltas).clamp_min(0)
            same_center = (idx_c >= deltas) & (u_s.unsqueeze(1) == u_s[prev])
            row_i, col_d = torch.nonzero(same_center, as_tuple=True)
            row_j = row_i - (col_d + 1)
            ang_b = eb_s[row_i]
            ang_center = c_u[order][row_i]
            ang_a, ang_c = v_s[row_j], v_s[row_i]
            ang_sh = sh_s[row_i] - sh_s[row_j]
            d1, d2 = d0_s[row_j], d0_s[row_i]
            cos_theta0 = chem.atom_vsepr_features[ang_b, ang_center, 0].clamp(-1.0, 0.0)
            cos_theta0 = torch.where(cos_theta0 == 0.0, torch.full_like(cos_theta0, -0.333333), cos_theta0)
            d13_vsepr = torch.sqrt((d1.square() + d2.square() - 2.0 * d1 * d2 * cos_theta0).clamp_min(1.0))
            in_small_ring = (chem.atom_ring_counts[ang_b, ang_center, 0] > 0) | (chem.atom_ring_counts[ang_b, ang_center, 1] > 0)
            ang_is_main = ((chem.atom_block[ang_b, ang_center] <= 2) & (~in_small_ring)).float()
        else:
            ang_b = torch.zeros(0, device=device, dtype=torch.long)

        pb, pu, pd, ps = chem.ring6_para_batch, chem.ring6_para_src, chem.ring6_para_dst, chem.ring6_para_shift.float()
        d_para_ideal = (
            chem.ring6_para_ideal_dist.float()
            if chem.ring6_para_ideal_dist is not None and chem.ring6_para_ideal_dist.numel() == pb.numel()
            else (r_cov_lut[chem.atom_z[pb, pu]] + r_cov_lut[chem.atom_z[pb, pd]]) * 1.915
        )
        deg_cov = torch.zeros((bsz, n_max), device=device, dtype=torch.float32)
        if u_flat.numel() > 0:
            deg_cov.view(-1).index_add_(0, u_flat, torch.ones_like(u_flat, dtype=torch.float32))
        valid_para = (
            ((chem.atom_block[pb, pu] <= 2) & (chem.atom_block[pb, pd] <= 2) & (deg_cov[pb, pu] <= 4) & (deg_cov[pb, pd] <= 4)).float()
            if pb.numel() > 0
            else torch.zeros(0, device=device, dtype=torch.float32)
        )

        qb, qu, qa, qb_i, qc = chem.planar_batch, chem.planar_u, chem.planar_a, chem.planar_b, chem.planar_c
        sa, sb, sc_sh = chem.planar_sa.float(), chem.planar_sb.float(), chem.planar_sc.float()
        valid_planar = (
            ((chem.atom_block[qb, qu] <= 2) & (deg_cov[qb, qu] <= 3)).float()
            if qb.numel() > 0
            else torch.zeros(0, device=device, dtype=torch.float32)
        )

 # Build 3x3x3 Periodic Supercell Non-Bonded Steric Exclusion & vdW Radii Tables
        orbit_valid, rep, key_slot = orbit_layout(batch)
        o_max = rep.shape[1]
        use_full_27 = (bsz * o_max * n_max) <= 65536
        if use_full_27:
            stencil = torch.tensor(
                [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
                dtype=torch.float32,
                device=device,
            )
        else:
            stencil = torch.tensor(
                [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
                dtype=torch.float32,
                device=device,
            )
        n_sten = stencil.shape[0]

        def pack_key(b_t: Tensor, u_t: Tensor, v_t: Tensor, sh_t: Tensor) -> Tensor:
            sx = (sh_t[..., 0].long() + 15).clamp(0, 30)
            sy = (sh_t[..., 1].long() + 15).clamp(0, 30)
            sz = (sh_t[..., 2].long() + 15).clamp(0, 30)
            return ((((b_t.long() * n_max + u_t.long()) * n_max + v_t.long()) * 31 + sx) * 31 + sy) * 31 + sz

        b_grid_self = torch.arange(bsz, device=device, dtype=torch.long).unsqueeze(1).expand(bsz, n_max).reshape(-1)
        i_grid_self = torch.arange(n_max, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, n_max).reshape(-1)
        excl_parts = [pack_key(b_grid_self, i_grid_self, i_grid_self, torch.zeros((bsz * n_max, 3), device=device))]
        if eb.numel() > 0:
            k_12_f = pack_key(eb, u, v, sh)
            k_12_r = pack_key(eb, v, u, -sh)
            excl_1hop_keys = torch.unique(torch.cat((k_12_f, k_12_r)))
            excl_parts.append(k_12_f)
            excl_parts.append(k_12_r)
        else:
            excl_1hop_keys = torch.zeros(0, device=device, dtype=torch.long)
        if ang_b.numel() > 0:
            excl_parts.append(pack_key(ang_b, ang_a, ang_c, ang_sh))
            excl_parts.append(pack_key(ang_b, ang_c, ang_a, -ang_sh))
        if pb.numel() > 0:
            excl_parts.append(pack_key(pb, pu, pd, ps))
            excl_parts.append(pack_key(pb, pd, pu, -ps))
        tb_tor = getattr(chem, "tor14_batch", None)
        if tb_tor is not None and tb_tor.numel() > 0:
            ta_tor = chem.tor14_a
            tu_tor = chem.tor14_u
            tv_tor = chem.tor14_v
            td_tor = chem.tor14_d
            sua_tor = chem.tor14_sua.float()
            suv_tor = chem.tor14_suv.float()
            svd_tor = chem.tor14_svd.float()
            sad_tor = chem.tor14_sad.float()
            tor_is_pl = chem.tor14_is_planar.float()
            tor_is_ac = chem.tor14_is_acyclic_conj.float()
            tor_is_main = ((chem.atom_block[tb_tor, tu_tor] <= 2) & (chem.atom_block[tb_tor, tv_tor] <= 2)).float()
            tor_is_flex = (1.0 - tor_is_pl) * tor_is_main
            excl_parts.append(pack_key(tb_tor, ta_tor, td_tor, sad_tor))
            excl_parts.append(pack_key(tb_tor, td_tor, ta_tor, -sad_tor))
        else:
            tb_tor = torch.zeros(0, device=device, dtype=torch.long)
        excl_set = torch.unique(torch.cat(excl_parts))

        vdw_list = [1.75] * 120
        for z_i, r_v in [
            (5, 1.80), (6, 1.70), (7, 1.55), (8, 1.52), (9, 1.47),
            (14, 2.10), (15, 1.80), (16, 1.80), (17, 1.75), (35, 1.85), (53, 1.98),
        ]:
            vdw_list[z_i] = r_v
        vdw_lut = torch.tensor(vdw_list, device=device, dtype=torch.float32)
        z_all = chem.atom_z.clamp(0, 119)
        z_rep = torch.gather(z_all, 1, rep)  # [B, O]
        blk_all = chem.atom_block
        blk_rep = torch.gather(blk_all, 1, rep)  # [B, O]
        is_main_pair = (blk_rep.unsqueeze(2) <= 2) & (blk_all.unsqueeze(1) <= 2)  # [B, O, N]
        r_vdw_pair = (0.76 * (vdw_lut[z_rep].unsqueeze(2) + vdw_lut[z_all].unsqueeze(1))).clamp(2.38, 2.82)
        r_vdw_pair = torch.where(is_main_pair, r_vdw_pair, torch.full_like(r_vdw_pair, 2.10))

        comp_all = batch.atom_component.long()
        comp_rep = torch.gather(comp_all, 1, rep)  # [B, O]
        same_comp_pair = comp_rep.unsqueeze(2) == comp_all.unsqueeze(1)  # [B, O, N]
        op_all = batch.atom_op.long()
        op_rep = torch.gather(op_all, 1, rep)  # [B, O]
        same_op_pair = op_rep.unsqueeze(2) == op_all.unsqueeze(1)  # [B, O, N]
        same_asu_frag = same_comp_pair & same_op_pair  # [B, O, N]
        valid_on = orbit_valid.unsqueeze(2) & batch.atom_valid.unsqueeze(1)  # [B, O, N]

        b_on_grid = torch.arange(bsz, device=device, dtype=torch.long)[:, None, None, None].expand(bsz, o_max, n_max, n_sten)
        u_on_grid = rep[:, :, None, None].expand(bsz, o_max, n_max, n_sten)
        v_on_grid = torch.arange(n_max, device=device, dtype=torch.long)[None, None, :, None].expand(bsz, o_max, n_max, n_sten)

        ob = batch.orbit_batch
        orbit_mult_grid = torch.ones((bsz, o_max), device=device, dtype=torch.float32)
        orbit_mult_grid[batch.orbit_batch, batch.orbit_slot] = batch.orbit_mult.float()
        lat_f = pred_lattice.float()

 # Precompute 1D flat indices & Cartesian shift vectors once
        u_u_flat = eb_u * n_max + u_u
        v_u_flat = eb_u * n_max + v_u
        sh_u_cart = torch.bmm(sh_u.unsqueeze(1), lat_f[eb_u]).squeeze(1)

        if ang_b.numel() > 0:
            ang_a_flat = ang_b * n_max + ang_a
            ang_c_flat = ang_b * n_max + ang_c
            ang_sh_cart = torch.bmm(ang_sh.unsqueeze(1), lat_f[ang_b]).squeeze(1)

        if pb.numel() > 0:
            pu_flat = pb * n_max + pu
            pd_flat = pb * n_max + pd
            ps_cart = torch.bmm(ps.unsqueeze(1), lat_f[pb]).squeeze(1)

        if qb.numel() > 0:
            qu_flat = qb * n_max + qu
            qa_flat = qb * n_max + qa
            qb_i_flat = qb * n_max + qb_i
            qc_flat = qb * n_max + qc
            sa_cart = torch.bmm(sa.unsqueeze(1), lat_f[qb]).squeeze(1)
            sb_cart = torch.bmm(sb.unsqueeze(1), lat_f[qb]).squeeze(1)
            sc_cart = torch.bmm(sc_sh.unsqueeze(1), lat_f[qb]).squeeze(1)
            is_star_q = ((sa.abs().sum(dim=-1) + sb.abs().sum(dim=-1) + sc_sh.abs().sum(dim=-1)) >= 0) & (
                (chem.atom_hyb_det[qb, qu] == 3) & (deg_cov[qb, qu] == 3)
            )
            c_is_1hop = pack_key(qb, qu, qc, sc_sh)
            is_1hop_c_f = (torch.isin(c_is_1hop, excl_1hop_keys) & is_star_q).float() * valid_planar

        if tb_tor.numel() > 0:
            tu_tor_flat = tb_tor * n_max + tu_tor
            tv_tor_flat = tb_tor * n_max + tv_tor
            ta_tor_flat = tb_tor * n_max + ta_tor
            td_tor_flat = tb_tor * n_max + td_tor
            sua_cart = torch.bmm(sua_tor.unsqueeze(1), lat_f[tb_tor]).squeeze(1)
            suv_cart = torch.bmm(suv_tor.unsqueeze(1), lat_f[tb_tor]).squeeze(1)
            svd_cart = torch.bmm(svd_tor.unsqueeze(1), lat_f[tb_tor]).squeeze(1)
            sad_cart = torch.bmm(sad_tor.unsqueeze(1), lat_f[tb_tor]).squeeze(1)

        sten_cart = torch.matmul(stencil.unsqueeze(0), lat_f).view(bsz, 1, 1, n_sten, 3)
        rep_exp3 = rep.unsqueeze(-1).expand(bsz, o_max, 3)
        n0_cache = [None, None, None, None]

        def compute_per_graph_energy(w_curr: Tensor, anchor_w: Tensor, oop_weight: float = 24.0, clash_weight: float = 4.5, active_idx: Tensor | None = None):
            frac, cart = geo.expand(w_curr)
            cart_flat = cart.view(-1, 3)
            cu = cart_flat.index_select(0, u_u_flat)
            cv = cart_flat.index_select(0, v_u_flat)
            d_e = (cv - cu + sh_u_cart).norm(dim=-1)
            err_e = F.relu((d_e - d_ideal).abs() - tol_e)
            barrier_hi = F.relu(d_e - (max_viewer_d - 0.22)) * is_cov.float()
            barrier_lo = F.relu((d_ideal - 0.12).clamp_min(0.95) - d_e) * is_cov.float()
            e_term = weight_e * err_e.square() + 50.0 * (barrier_hi.square() + barrier_lo.square())
            g_base = torch.zeros(bsz, device=device, dtype=torch.float32).index_add_(0, eb_u, e_term)

            if ang_b.numel() > 0:
                d_ac = (cart_flat.index_select(0, ang_c_flat) - cart_flat.index_select(0, ang_a_flat) + ang_sh_cart).norm(dim=-1)
                err_ac = F.relu((d_ac - d13_vsepr).abs() - 0.015) * ang_is_main
                clash_ac = F.relu(2.15 - d_ac) * ang_is_main
                a_term = 12.0 * err_ac.square() + 15.0 * clash_ac.square()
                g_base = g_base.index_add(0, ang_b, a_term)

            if pb.numel() > 0:
                d_p = (cart_flat.index_select(0, pd_flat) - cart_flat.index_select(0, pu_flat) + ps_cart).norm(dim=-1)
                err_p = F.relu((d_p - d_para_ideal).abs() - 0.008) * valid_para
                g_base = g_base.index_add(0, pb, 24.0 * err_p.square())

            g_oop_unit = torch.zeros(bsz, device=device, dtype=torch.float32)
            if qb.numel() > 0:
                c_qu = cart_flat.index_select(0, qu_flat)
                r1 = cart_flat.index_select(0, qa_flat) - c_qu + sa_cart
                r2 = cart_flat.index_select(0, qb_i_flat) - c_qu + sb_cart
                r3 = cart_flat.index_select(0, qc_flat) - c_qu + sc_cart
                n_vec = torch.cross(r1, r2, dim=-1)
                h_oop = ((r3 * n_vec).sum(dim=-1) / (n_vec.norm(dim=-1) + 0.05)) * valid_planar
                u1 = r1 / (r1.norm(dim=-1, keepdim=True) + 1.0e-5)
                u2 = r2 / (r2.norm(dim=-1, keepdim=True) + 1.0e-5)
                u3 = r3 / (r3.norm(dim=-1, keepdim=True) + 1.0e-5)
                bis12 = u1 + u2
                bis12_u = bis12 / (bis12.norm(dim=-1, keepdim=True) + 1.0e-5)
                bis_pen = F.relu((u3 * bis12_u).sum(dim=-1) + 0.90) * is_1hop_c_f
                g_oop_unit = g_oop_unit.index_add(0, qb, h_oop.square() + 0.8 * bis_pen.square())

            if tb_tor.numel() > 0:
                c_tu = cart_flat.index_select(0, tu_tor_flat)
                c_tv = cart_flat.index_select(0, tv_tor_flat)
                c_ta = cart_flat.index_select(0, ta_tor_flat)
                c_td = cart_flat.index_select(0, td_tor_flat)
                b0_t = c_ta - c_tu + sua_cart
                b1_t = c_tv - c_tu + suv_cart
                b2_t = c_td - c_tv + svd_cart
                r_ad_t = c_td - c_ta + sad_cart
                d14_t = (r_ad_t.square().sum(dim=-1) + 1.0e-6).sqrt()
                b1_tu = b1_t / (b1_t.square().sum(dim=-1, keepdim=True) + 1.0e-6).sqrt()
                vp_t = b0_t - (b0_t * b1_tu).sum(dim=-1, keepdim=True) * b1_tu
                wp_t = b2_t - (b2_t * b1_tu).sum(dim=-1, keepdim=True) * b1_tu
                den_t = ((vp_t.square().sum(dim=-1) + 1.0e-6) * (wp_t.square().sum(dim=-1) + 1.0e-6)).sqrt()
                cos_t = ((vp_t * wp_t).sum(dim=-1) / den_t).clamp(-0.9999, 0.9999)
                sin_t_sq = (1.0 - cos_t.square()).clamp_min(0.0)
                cos_3t = 4.0 * cos_t * cos_t.square() - 3.0 * cos_t
                e_tor_oop = 0.45 * sin_t_sq * tor_is_pl + 0.35 * (1.0 + cos_t).square() * tor_is_ac
                e_tor_base = 0.25 * (0.5 * (1.0 + cos_3t)) * tor_is_flex + 8.0 * F.relu(2.32 - d14_t).square() * tor_is_main
                g_oop_unit = g_oop_unit.index_add(0, tb_tor, e_tor_oop)
                g_base = g_base.index_add(0, tb_tor, e_tor_base)

 # 3x3x3 Periodic Supercell Non-Bonded Steric Repulsion pulled back to ASU orbits
            g_clash = torch.zeros(bsz, device=device, dtype=torch.float32)
            clash_e = torch.zeros(bsz, device=device, dtype=torch.float32)
            if o_max > 0 and n_max > 1 and clash_weight > 0:
                with torch.no_grad():
                    f_rep_d = torch.gather(frac.detach(), 1, rep_exp3)
                    n0 = -torch.round(frac.detach().unsqueeze(1) - f_rep_d.unsqueeze(2))  # [B, O, N, 3]
                    if n0_cache[0] is None or not torch.equal(n0, n0_cache[0]):
                        n_all = n0.unsqueeze(3) + stencil.view(1, 1, 1, n_sten, 3)  # [B, O, N, S, 3]
                        keys = pack_key(b_on_grid, u_on_grid, v_on_grid, n_all)
                        is_excl = torch.isin(keys, excl_set)
                        same_asu_zero = same_asu_frag.unsqueeze(-1) & (n_all.abs().sum(dim=-1) == 0)
                        valid_ic = valid_on.unsqueeze(-1) & (~is_excl) & (~same_asu_zero)
                        valid_intra = valid_on.unsqueeze(-1) & (~is_excl) & same_asu_zero
                        n0_cart = torch.matmul(n0.view(bsz, -1, 3), lat_f).view(bsz, o_max, n_max, 3)
                        n0_cache[0] = n0
                        n0_cache[1] = n0_cart
                        n0_cache[2] = valid_ic.float()
                        n0_cache[3] = valid_intra.float()
                    n0_cart, valid_ic_f, valid_intra_f = n0_cache[1], n0_cache[2], n0_cache[3]
                if active_idx is not None and active_idx.numel() < bsz:
                    cart_a = cart.index_select(0, active_idx)
                    c_rep_a = torch.gather(cart_a, 1, rep_exp3.index_select(0, active_idx))
                    dc_base_a = (cart_a.unsqueeze(1) - c_rep_a.unsqueeze(2)) + n0_cart.index_select(0, active_idx)
                    dc_all_a = dc_base_a.unsqueeze(3) + sten_cart.index_select(0, active_idx)
                    dist_all_a = (dc_all_a.square().sum(dim=-1) + 1.0e-4).sqrt()
                    vic_a = valid_ic_f.index_select(0, active_idx)
                    vin_a = valid_intra_f.index_select(0, active_idx)
                    rvdw_a = r_vdw_pair.index_select(0, active_idx).unsqueeze(-1)
                    clash_pen_a = F.relu(rvdw_a - dist_all_a) * vic_a + F.relu(2.25 - dist_all_a) * vin_a
                    om_a = orbit_mult_grid.index_select(0, active_idx)[:, :, None, None]
                    clash_e_a = (clash_pen_a.square() * om_a).sum(dim=(1, 2, 3))
                    clash_e = torch.zeros(bsz, device=device, dtype=torch.float32).index_copy(0, active_idx, clash_e_a)
                    with torch.no_grad():
                        sev_a = ((dist_all_a < 2.15) * vic_a + (dist_all_a < 2.08) * vin_a) > 0.5
                        g_clash.index_copy_(0, active_idx, sev_a.float().sum(dim=(1, 2, 3)))
                else:
                    c_rep = torch.gather(cart, 1, rep_exp3)  # [B, O, 3]
                    dc_base = (cart.unsqueeze(1) - c_rep.unsqueeze(2)) + n0_cart  # [B, O, N, 3]
                    dc_all = dc_base.unsqueeze(3) + sten_cart  # [B, O, N, S, 3]
                    dist_all = (dc_all.square().sum(dim=-1) + 1.0e-4).sqrt()  # [B, O, N, S]
                    clash_pen = F.relu(r_vdw_pair.unsqueeze(-1) - dist_all) * valid_ic_f + F.relu(2.25 - dist_all) * valid_intra_f
                    clash_e = (clash_pen.square() * orbit_mult_grid[:, :, None, None]).sum(dim=(1, 2, 3))
                    with torch.no_grad():
                        severe_ic = ((dist_all < 2.15) * valid_ic_f + (dist_all < 2.08) * valid_intra_f) > 0.5
                        g_clash = severe_ic.float().sum(dim=(1, 2, 3))

            reg_term = 0.0003 * (w_curr - anchor_w).square().sum(dim=-1)
            g_reg = torch.zeros(bsz, device=device, dtype=torch.float32).index_add_(0, ob, reg_term)
            g_energy = g_base + oop_weight * g_oop_unit + clash_weight * clash_e + g_reg
            with torch.no_grad():
                g_eval = g_base.detach() + 24.0 * g_oop_unit.detach() + 4.5 * clash_e.detach() + g_reg.detach()
                abn = (((d_e.detach() > max_viewer_d) | (d_e.detach() < 0.35)) & is_cov).float()
                g_abn = torch.zeros(bsz, device=device, dtype=torch.float32).index_add_(0, eb_u, abn)
            return g_energy, g_eval, g_abn, g_clash

        w_best = w_init.clone().detach()
        with torch.no_grad():
            _, best_e, best_abn, best_clash = compute_per_graph_energy(w_init, w_init, oop_weight=24.0)
            best_score = best_abn * 1.0e5 + best_clash * 5.0e2 + best_e

 # Stage A: 3D-hinge unfolding + Covalent/VSEPR/Ring-planarity + 3x3x3 Supercell Steric projection
        w = w_init.clone().detach().requires_grad_(True)
        opt_a = torch.optim.Adam([w], lr=0.22)
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=steps_a, eta_min=0.005)
        unfold_steps_a = max(1, int(steps_a * 0.35))
        for step in range(steps_a):
            opt_a.zero_grad()
            oop_w = 0.20 if step < unfold_steps_a else 24.0 * ((step - unfold_steps_a) / max(1, steps_a - unfold_steps_a))
            g_energy, cur_e, cur_abn, cur_clash = compute_per_graph_energy(w, w_init, oop_weight=oop_w, clash_weight=4.5)
            g_energy.sum().backward()
            with torch.no_grad():
                if step >= unfold_steps_a and (step % 5 == 0 or step == steps_a - 1):
                    cur_score = cur_abn * 1.0e5 + cur_clash * 5.0e2 + cur_e
                    imp = cur_score < best_score
                    best_score = torch.where(imp, cur_score, best_score)
                    w_best = torch.where(imp[ob].unsqueeze(-1), w.detach().clone(), w_best)
                w.grad.copy_(geo.center(w.grad * geo.dof_mask) * geo.dof_mask)
            opt_a.step()
            sched_a.step()
            with torch.no_grad():
                w.copy_(geo.center(w * geo.dof_mask) * geo.dof_mask)
                if step == steps_a - 1:
                    _, cur_e, cur_abn, cur_clash = compute_per_graph_energy(w, w_init, oop_weight=24.0, clash_weight=4.5)
                    cur_score = cur_abn * 1.0e5 + cur_clash * 5.0e2 + cur_e
                    imp = cur_score < best_score
                    best_score = torch.where(imp, cur_score, best_score)
                    w_best = torch.where(imp[ob].unsqueeze(-1), w.detach().clone(), w_best)

        if steps_harm <= 0 or steps_b <= 0:
            return w_best.detach().to(w0.dtype)

 # Stage B1: For graphs with remaining abnormal covalent bonds OR unresolved severe clashes, run Harmonic Periodic Barycentric Untangling
        with torch.no_grad():
            _, _, rem_abn, rem_clash = compute_per_graph_energy(w_best, w_init, oop_weight=24.0, clash_weight=4.5)
            need_untangle = (rem_abn > 0) | (rem_clash > 0)
            orbit_untangle = need_untangle[ob]

        if bool(need_untangle.any()):
            untangle_idx = torch.nonzero(need_untangle, as_tuple=False).squeeze(-1)
            w_u = w_init.clone().detach().requires_grad_(True)
            opt_h = torch.optim.Adam([w_u], lr=0.45)
            active_e_f = (is_cov & need_untangle[eb_u]).float()
            active_a_f = (ang_is_main * need_untangle[ang_b].float()) if ang_b.numel() > 0 else None
            for _ in range(steps_harm):
                opt_h.zero_grad()
                _, cart_h = geo.expand(w_u)
                cart_h_flat = cart_h.view(-1, 3)
                d_vec = cart_h_flat.index_select(0, v_u_flat) - cart_h_flat.index_select(0, u_u_flat) + sh_u_cart
                loss_h = (active_e_f * d_vec.square().sum(dim=-1)).sum()
                if ang_b.numel() > 0:
                    d_ac_vec = cart_h_flat.index_select(0, ang_c_flat) - cart_h_flat.index_select(0, ang_a_flat) + ang_sh_cart
                    loss_h = loss_h + 0.25 * (active_a_f * d_ac_vec.square().sum(dim=-1)).sum()
                loss_h = loss_h + 0.001 * (w_u - w_init).square().sum()
                loss_h.backward()
                with torch.no_grad():
                    g = w_u.grad * orbit_untangle.unsqueeze(-1).float()
                    w_u.grad.copy_(geo.center(g * geo.dof_mask) * geo.dof_mask)
                opt_h.step()
                with torch.no_grad():
                    w_u.copy_(geo.center(w_u * geo.dof_mask) * geo.dof_mask)

            w_harm = w_u.detach().clone()
            opt_b = torch.optim.Adam([w_u], lr=0.22)
            sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=steps_b, eta_min=0.005)
            unfold_steps_b = max(1, int(steps_b * 0.35))
            for step in range(steps_b):
                opt_b.zero_grad()
                oop_w = 0.20 if step < unfold_steps_b else 24.0 * ((step - unfold_steps_b) / max(1, steps_b - unfold_steps_b))
                g_energy, cur_e, cur_abn, cur_clash = compute_per_graph_energy(w_u, w_harm, oop_weight=oop_w, clash_weight=4.5, active_idx=untangle_idx)
                (g_energy * need_untangle.float()).sum().backward()
                with torch.no_grad():
                    if step >= unfold_steps_b and (step % 5 == 0 or step == steps_b - 1):
                        cur_score = cur_abn * 1.0e5 + cur_clash * 5.0e2 + cur_e
                        imp = need_untangle & (cur_score < best_score)
                        best_score = torch.where(imp, cur_score, best_score)
                        w_best = torch.where(imp[ob].unsqueeze(-1), w_u.detach().clone(), w_best)
                    g = w_u.grad * orbit_untangle.unsqueeze(-1).float()
                    w_u.grad.copy_(geo.center(g * geo.dof_mask) * geo.dof_mask)
                opt_b.step()
                sched_b.step()
                with torch.no_grad():
                    w_u.copy_(geo.center(w_u * geo.dof_mask) * geo.dof_mask)
                    if step == steps_b - 1:
                        _, cur_e, cur_abn, cur_clash = compute_per_graph_energy(w_u, w_harm, oop_weight=24.0, clash_weight=4.5, active_idx=untangle_idx)
                        cur_score = cur_abn * 1.0e5 + cur_clash * 5.0e2 + cur_e
                        imp = need_untangle & (cur_score < best_score)
                        best_score = torch.where(imp, cur_score, best_score)
                        w_best = torch.where(imp[ob].unsqueeze(-1), w_u.detach().clone(), w_best)

 # Stage B2: For graphs with 0 abnormal bonds but remaining supercell/inter-component steric clashes,
 # run high-weight Steric-Covalent De-clashing from w_best
        with torch.no_grad():
            _, _, rem_abn2, rem_clash2 = compute_per_graph_energy(w_best, w_init, oop_weight=24.0, clash_weight=4.5)
            need_declash = rem_clash2 > 0
            orbit_declash = need_declash[ob]

        if bool(need_declash.any()):
            declash_idx = torch.nonzero(need_declash, as_tuple=False).squeeze(-1)
            w_c = w_best.clone().detach().requires_grad_(True)
            steps_c = max(10, steps_b // 2)
            opt_c = torch.optim.Adam([w_c], lr=0.20)
            sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=steps_c, eta_min=0.005)
            for step in range(steps_c):
                opt_c.zero_grad()
                g_energy, cur_e, cur_abn, cur_clash = compute_per_graph_energy(w_c, w_best, oop_weight=24.0, clash_weight=14.0, active_idx=declash_idx)
                (g_energy * need_declash.float()).sum().backward()
                with torch.no_grad():
                    if step % 5 == 0 or step == steps_c - 1:
                        cur_score = cur_abn * 1.0e5 + cur_clash * 5.0e2 + cur_e
                        imp = need_declash & (cur_score < best_score)
                        best_score = torch.where(imp, cur_score, best_score)
                        w_best = torch.where(imp[ob].unsqueeze(-1), w_c.detach().clone(), w_best)
                    g = w_c.grad * orbit_declash.unsqueeze(-1).float()
                    w_c.grad.copy_(geo.center(g * geo.dof_mask) * geo.dof_mask)
                opt_c.step()
                sched_c.step()
                with torch.no_grad():
                    w_c.copy_(geo.center(w_c * geo.dof_mask) * geo.dof_mask)
                    if step == steps_c - 1:
                        _, cur_e, cur_abn, cur_clash = compute_per_graph_energy(w_c, w_best, oop_weight=24.0, clash_weight=4.5, active_idx=declash_idx)
                        cur_score = cur_abn * 1.0e5 + cur_clash * 5.0e2 + cur_e
                        imp = need_declash & (cur_score < best_score)
                        best_score = torch.where(imp, cur_score, best_score)
                        w_best = torch.where(imp[ob].unsqueeze(-1), w_c.detach().clone(), w_best)

        return w_best.detach().to(w0.dtype)
