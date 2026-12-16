"""Chemical species and physical periodic instances of full-cell atom tokens.

Identity uses static, typed chemical topology, never reference coordinates.
A quotient component describes complete finite chemistry or periodic cell
content. A physical instance additionally records a coset of the component's
integer cycle-shift subgroup. Local numeric IDs are used only for pooling and
equality; they carry no learned identity or dependence on record identifiers.

Species are typed topochemical WL fingerprints, not stereochemical identities
or proofs of graph isomorphism. Periodic fingerprints describe the supplied
quotient representation; they are not canonical across arbitrary supercells.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch
from torch import Tensor

from prism.periodic.chemical_features import NUM_BOND_TYPES

ENTITY_STATS_DIM = 124
ENTITY_STAT_ELEMENT_FRACTIONS = slice(0, 120)
ENTITY_STAT_LOG_COUNT = 120
ENTITY_STAT_FORMAL_CHARGE = 121
ENTITY_STAT_CHARGE_KNOWN = 122
ENTITY_STAT_DIMENSION = 123
ENTITY_STAT_NAMES = (
    *(f"element_fraction_{z}" for z in range(120)),
    "log1p_atom_count", "known_formal_charge_sum_per_cell_content",
    "formal_charge_known_fraction", "periodic_dimension",
)
ENTITY_FIELDS = (
    "component", "instance", "species", "lift", "hnf", "rank",
    "component_batch", "stats", "component_sizes", "instance_sizes",
)
DIFFERENT_SPECIES = 0
SAME_SPECIES_DIFFERENT_INSTANCE = 1
SAME_INSTANCE = 2


@dataclass(frozen=True)
class EntityMetadata:
    component: Tensor  # [B,N], global flat quotient-component pool IDs; padding=-1
    instance: Tensor  # [B,N], component + coset(-lift_i); padding=-1
    species: Tensor  # [B,N], typed topochemical equality IDs; padding=-1
    lift: Tensor  # [B,N,3], raw-convention integer tree lifts
    hnf: Tensor  # [C,3,3], integer column HNF, columns aligned to pivot row
    rank: Tensor  # [C], rank of the integer cycle subgroup
    component_batch: Tensor  # [C]
    stats: Tensor  # [C,124], see ENTITY_STAT_NAMES
    component_sizes: Tensor  # [C]
    instance_sizes: Tensor  # [I]

    @property
    def num_components(self) -> int:
        return self.component_sizes.numel()

    @property
    def num_instances(self) -> int:
        return self.instance_sizes.numel()


def _integer_array(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or not np.isfinite(array).all() or not np.equal(array, np.rint(array)).all():
        raise ValueError(f"{name} must be a finite integer array with shape {shape}")
 # Stored periodic shifts are small. Reject values that cannot be represented
 # exactly by the signed-int64 tensors used for subsequent integer arithmetic.
    if array.size and (array.min() < -(2**63) + 1 or array.max() >= 2**63):
        raise ValueError(f"{name} exceeds the supported int64 range")
    return array.astype(np.int64)


def _column_hnf(cycles):
    """Canonical integer subgroup basis; dimension alone loses e.g. H=2Z."""
    vectors = set()
    for vector in cycles:
        vector = tuple(int(x) for x in vector)
        if any(vector):
            last = next(x for x in reversed(vector) if x)
            vectors.add(tuple(-x for x in vector) if last < 0 else vector)
    vectors = sorted(vectors)
    output = np.zeros((3, 3), dtype=np.int64)
    if not vectors:
        return output, 0
 # Most framework records have axis-aligned unit cycles. Chains can have an
 # arbitrary primitive direction; both cases avoid importing symbolic code.
    if all(sum(x != 0 for x in vector) == 1 for vector in vectors):
        for axis in range(3):
            output[axis, axis] = math.gcd(*(abs(vector[axis]) for vector in vectors))
        return output, int(np.count_nonzero(np.diag(output)))
    first = vectors[0]
    content = math.gcd(*map(abs, first))
    primitive = tuple(x // content for x in first)
    pivot = max(k for k, x in enumerate(primitive) if x)
    coefficients = []
    for vector in vectors:
        if vector[pivot] % primitive[pivot]:
            break
        coefficient = vector[pivot] // primitive[pivot]
        if tuple(coefficient * x for x in primitive) != vector:
            break
        coefficients.append(coefficient)
    if len(coefficients) == len(vectors):
        output[:, pivot] = np.asarray(primitive) * math.gcd(*map(abs, coefficients))
        return output, 1

    from sympy import Matrix
    from sympy.matrices.normalforms import hermite_normal_form

    basis = hermite_normal_form(Matrix(3, len(vectors), lambda i, j: vectors[j][i]))
    for column in range(basis.cols):
        values = [int(basis[row, column]) for row in range(3)]
        pivot = max(row for row, value in enumerate(values) if value)
        if values[pivot] <= 0:
            raise RuntimeError("cycle HNF must have positive pivots")
        output[:, pivot] = values
    return output, basis.cols


def _reduce_cpu(vector, hnf):
    remainder = [int(x) for x in vector]
    for pivot in (2, 1, 0):
        divisor = int(hnf[pivot, pivot])
        if divisor:
            quotient = remainder[pivot] // divisor
            for row in range(3):
                remainder[row] -= quotient * int(hnf[row, pivot])
    return tuple(remainder)


def _typed_edges(sample, n):
    edge = np.asarray(sample["edge_index"])
    if edge.ndim != 2 or edge.shape[0] != 2:
        raise ValueError("edge_index must have shape [2,E]")
    count = edge.shape[1]
    edge = _integer_array(edge, (2, count), "edge_index")
    shifts = _integer_array(sample["edge_shift"], (count, 3), "edge_shift")
    kinds = _integer_array(sample.get("edge_bond_type", np.zeros(count)), (count,), "edge_bond_type")
    known = np.asarray(sample.get("edge_bond_type_known", np.zeros(count, dtype=bool)), dtype=bool)
    if known.shape != (count,) or ((kinds < 0) | (kinds >= NUM_BOND_TYPES)).any():
        raise ValueError("invalid edge chemical type metadata")
    if edge.size and ((edge < 0) | (edge >= n)).any():
        raise ValueError("entity edge refers to an invalid atom")
    physical = {}
    for (src, dst), shift, kind, observed in zip(edge.T, shifts, kinds, known):
        src, dst, kind = int(src), int(dst), int(kind) if observed else 0
        vector = tuple(map(int, shift))
        if src == dst and not any(vector):
            raise ValueError("zero-image chemical self edge is invalid")
        forward = (src, dst, *vector)
        reverse = (dst, src, *(-x for x in vector))
        key = min(forward, reverse)
        if key in physical and physical[key] != kind:
            raise ValueError("conflicting chemical types for the same periodic bond")
        physical[key] = kind
    adjacency = [[] for _ in range(n)]
    for (src, dst, x, y, z), kind in sorted(physical.items()):
        adjacency[src].append((dst, (x, y, z), kind))
        adjacency[dst].append((src, (-x, -y, -z), kind))
    return [sorted(row) for row in adjacency]


def _components(adjacency):
    n = len(adjacency)
    component = [-1] * n
    lift = [(0, 0, 0)] * n
    members, bases, ranks = [], [], []
    for root in range(n):
        if component[root] >= 0:
            continue
        cid = len(members)
        component[root] = cid
        queue, atoms, cycles = deque([root]), [], []
        while queue:
            src = queue.popleft()
            atoms.append(src)
            for dst, shift, _ in adjacency[src]:
                target = tuple(lift[src][axis] + shift[axis] for axis in range(3))
                if component[dst] < 0:
                    component[dst], lift[dst] = cid, target
                    queue.append(dst)
                else:
                    if component[dst] != cid:
                        raise RuntimeError("inconsistent undirected component traversal")
                    cycles.append(tuple(target[axis] - lift[dst][axis] for axis in range(3)))
        hnf, rank = _column_hnf(cycles)
        members.append(sorted(atoms)); bases.append(hnf); ranks.append(rank)
    return np.asarray(component, dtype=np.int64), np.asarray(lift, dtype=np.int64).reshape(n, 3), members, bases, ranks


def _species_fingerprint(members, adjacency, labels, dimension):
    """Permutation and image-gauge invariant typed quotient fingerprint."""
    colors = {atom: repr(labels[atom]) for atom in members}
    history = [tuple(sorted(colors.values()))]
    for _ in range(min(8, max(1, len(members)))):
        colors = {
            atom: hashlib.sha256(repr((
                colors[atom], tuple(sorted((kind, colors[neighbor]) for neighbor, _, kind in adjacency[atom])),
            )).encode()).hexdigest()
            for atom in members
        }
        history.append(tuple(sorted(colors.values())))
    return hashlib.sha256(repr((int(dimension), tuple(history))).encode()).hexdigest()


def collate_entity_metadata(samples: list[dict], n_max: int | None = None) -> dict[str, Tensor]:
    """Build optional batch tensors on CPU after raw-convention augmentation."""
    bsz = len(samples)
    n_max = max((len(sample["atom_z"]) for sample in samples), default=0) if n_max is None else n_max
    component = np.full((bsz, n_max), -1, dtype=np.int64)
    instance = component.copy()
    species = component.copy()
    lift = np.zeros((bsz, n_max, 3), dtype=np.int64)
    all_hnf, all_rank, all_batch, all_stats, component_sizes = [], [], [], [], []
    instance_sizes, atom_fingerprints = [], []
    for graph, sample in enumerate(samples):
        n = len(sample["atom_z"])
        slots = _integer_array(sample.get("_entity_slots", np.arange(n)), (n,), "atom slots")
        if len(set(slots.tolist())) != n or (n and ((slots < 0) | (slots >= n_max)).any()):
            raise ValueError("entity atom slots must be unique and valid")
        z = _integer_array(sample["atom_z"], (n,), "atom_z")
        nh = _integer_array(sample["atom_nh"], (n,), "atom_nh")
        charge = _integer_array(sample.get("atom_formal_charge", np.zeros(n)), (n,), "atom_formal_charge")
        known = np.asarray(sample.get("atom_formal_charge_known", np.zeros(n, dtype=bool)), dtype=bool)
        if known.shape != (n,) or ((z < 0) | (z >= 120)).any():
            raise ValueError("invalid atom chemical identity metadata")
        labels = [(int(z[i]), int(nh[i]), int(charge[i]) if known[i] else None) for i in range(n)]
        adjacency = _typed_edges(sample, n)
        _, local_lift, groups, bases, ranks = _components(adjacency)
        lift[graph, slots] = local_lift
        for local_cid, atoms in enumerate(groups):
            global_cid = len(component_sizes)
            size = len(atoms)
            component[graph, slots[atoms]] = global_cid
            component_sizes.append(size)
            all_hnf.append(bases[local_cid]); all_rank.append(ranks[local_cid]); all_batch.append(graph)
            statistics = np.zeros(ENTITY_STATS_DIM, dtype=np.float32)
            statistics[:120] = np.bincount(z[atoms], minlength=120) / size
            statistics[ENTITY_STAT_LOG_COUNT] = math.log1p(size)
            statistics[ENTITY_STAT_FORMAL_CHARGE] = np.where(known[atoms], charge[atoms], 0).sum()
            statistics[ENTITY_STAT_CHARGE_KNOWN] = known[atoms].mean()
            statistics[ENTITY_STAT_DIMENSION] = ranks[local_cid]
            all_stats.append(statistics)
            fingerprint = _species_fingerprint(atoms, adjacency, labels, ranks[local_cid])
            atom_fingerprints.append((graph, slots[atoms], fingerprint))
            classes = {}
            for atom in atoms:
                coset = _reduce_cpu(-local_lift[atom], bases[local_cid])
                if coset not in classes:
                    classes[coset] = len(instance_sizes)
                    instance_sizes.append(0)
                iid = classes[coset]
                instance[graph, slots[atom]] = iid
                instance_sizes[iid] += 1
    species_ids = {fingerprint: index for index, fingerprint in enumerate(sorted({row[2] for row in atom_fingerprints}))}
    for graph, slots, fingerprint in atom_fingerprints:
        species[graph, slots] = species_ids[fingerprint]
    arrays = dict(
        component=component, instance=instance, species=species, lift=lift,
        hnf=np.asarray(all_hnf, dtype=np.int64).reshape(-1, 3, 3),
        rank=np.asarray(all_rank, dtype=np.int64), component_batch=np.asarray(all_batch, dtype=np.int64),
        stats=np.asarray(all_stats, dtype=np.float32).reshape(-1, ENTITY_STATS_DIM),
        component_sizes=np.asarray(component_sizes, dtype=np.int64),
        instance_sizes=np.asarray(instance_sizes, dtype=np.int64),
    )
    return {"entity_" + name: torch.from_numpy(value) for name, value in arrays.items()}


def _signature(batch):
    names = ("atom_valid", "atom_z", "atom_nh", "atom_formal_charge", "atom_formal_charge_known",
             "edge_batch", "edge_src", "edge_dst", "edge_shift", "edge_bond_type", "edge_bond_type_known")
    return tuple(
        None if (value := getattr(batch, name, None)) is None
        else (value.data_ptr(), value._version, tuple(value.shape), value.dtype, value.device)
        for name in names
    )


def _samples_from_batch(batch):
    """Fallback transfers static topology only; no positions or lattice enter."""
    names = ("atom_valid", "atom_z", "atom_nh", "atom_formal_charge", "atom_formal_charge_known",
             "edge_batch", "edge_src", "edge_dst", "edge_shift", "edge_bond_type", "edge_bond_type_known")
    cpu = {name: value.detach().cpu().numpy() for name in names
           if (value := getattr(batch, name, None)) is not None}
    samples = []
    for graph, valid in enumerate(cpu["atom_valid"]):
        slots = np.flatnonzero(valid)
        remap = np.full(len(valid), -1, dtype=np.int64); remap[slots] = np.arange(len(slots))
        selected = cpu["edge_batch"] == graph
        sample = {"_entity_slots": slots}
        for name in ("atom_z", "atom_nh", "atom_formal_charge", "atom_formal_charge_known"):
            if name in cpu:
                sample[name] = cpu[name][graph, slots]
        sample["edge_index"] = remap[np.stack([cpu["edge_src"][selected], cpu["edge_dst"][selected]])]
        sample["edge_shift"] = cpu["edge_shift"][selected]
        for name in ("edge_bond_type", "edge_bond_type_known"):
            if name in cpu:
                sample[name] = cpu[name][selected]
        samples.append(sample)
    return samples


def ensure_entity_metadata(batch) -> EntityMetadata:
    """Use CPU-precomputed tensors, or cache a one-time static-topology fallback.

 Prepared fields and their source chemical topology form one immutable
 batch. Source edits detected after the first call discard prepared fields,
 even if normal batch caches were cleared. Edits before first use on a newly
 constructed/moved batch must instead recollate or clear its entity_* fields.
 """
    signature = _signature(batch)
    cached = batch.cache.get("entity_metadata_v1")
    if cached is not None and cached[0] == signature:
        return cached[1]
    prepared = all(getattr(batch, "entity_" + name, None) is not None for name in ENTITY_FIELDS)
    prepared_signature = getattr(batch, "_entity_prepared_signature", None)
    if prepared and prepared_signature is not None and prepared_signature != signature:
 # A cache clear does not make stale prepared tensors valid again.
        for name in ENTITY_FIELDS:
            setattr(batch, "entity_" + name, None)
        prepared = False
    if prepared and cached is None:
        batch._entity_prepared_signature = signature
        metadata = EntityMetadata(**{name: getattr(batch, "entity_" + name) for name in ENTITY_FIELDS})
    else:
        tensors = collate_entity_metadata(_samples_from_batch(batch), batch.max_atoms)
        metadata = EntityMetadata(**{
            name: tensors["entity_" + name].to(batch.atom_valid.device) for name in ENTITY_FIELDS
        })
    batch.cache["entity_metadata_v1"] = (signature, metadata)
    return metadata


def entity_relations(metadata: EntityMetadata, graph: Tensor, src: Tensor, dst: Tensor, shift: Tensor) -> Tensor:
    """Classify selected raw periodic images: 0 other species, 1 other instance, 2 same instance.

 For (i in cell 0, j in cell s), physical connectivity is exactly
 s + lift_i - lift_j in H. Under a raw-coordinate reimaging f_i'=f_i+a_i,
 supply the corresponding s'=s+a_i-a_j; relation values are unchanged.
 All subgroup operations use int64 and three Hermite reductions, not
 floating-point inverses or dimension/rank membership heuristics.
 """
    count = graph.numel()
    if graph.ndim != 1 or src.shape != (count,) or dst.shape != (count,) or shift.shape != (count, 3):
        raise ValueError("entity image queries must be [E],[E],[E],[E,3]")
    if any(value.dtype != torch.long for value in (graph, src, dst, shift)):
        raise TypeError("entity image query indices and shifts must be int64")
    if metadata.num_components == 0 or count == 0:
        return torch.zeros_like(graph)
    left = metadata.component[graph, src]
    right = metadata.component[graph, dst]
    valid = (left >= 0) & (right >= 0)
    same_species = valid & (metadata.species[graph, src] == metadata.species[graph, dst])
    same_component = valid & (left == right)
    component = left.clamp_min(0)
    zero_image = (shift == 0).all(-1)
 # Raw-token instance IDs already encode exact subgroup cosets. Most
 # molecular queries need only this equality or a finite-tree lift check.
    raw_same = metadata.instance[graph, src] == metadata.instance[graph, dst]
    dimension = metadata.rank[component]
    full_translation = (metadata.hnf.diagonal(dim1=-2, dim2=-1) == 1).all(-1)[component]
    remainder = shift + metadata.lift[graph, src] - metadata.lift[graph, dst]
    same = same_component & (
        (zero_image & raw_same) | full_translation
        | ((dimension == 0) & (remainder == 0).all(-1))
    )
 # Only nonzero images within a genuinely nontrivial periodic subgroup
 # require integer division. Compress once, without separate per-case
 # dynamic gathers for finite molecules, cross-component pairs or Z^3.
    selected = (same_component & ~zero_image & (dimension != 0) & ~full_translation).nonzero(as_tuple=True)[0]
    if selected.numel():
        residue = remainder[selected]
        hnf = metadata.hnf[component[selected]]
        for pivot in (2, 1, 0):
            divisor = hnf[:, pivot, pivot]
            quotient = torch.div(residue[:, pivot], divisor.clamp_min(1), rounding_mode="floor")
            quotient = quotient * (divisor != 0)
            residue = residue - quotient[:, None] * hnf[:, :, pivot]
        same = same.index_copy(0, selected, (residue == 0).all(-1))
    return torch.where(same, torch.full_like(graph, SAME_INSTANCE),
                       torch.where(same_species, torch.full_like(graph, SAME_SPECIES_DIFFERENT_INSTANCE),
                                   torch.full_like(graph, DIFFERENT_SPECIES)))


def pool_by_entity(values: Tensor, ids: Tensor, sizes: Tensor) -> Tensor:
    """Mean-pool atom features without learning the arbitrary entity ID values."""
    if values.ndim != 3 or ids.shape != values.shape[:2] or sizes.ndim != 1:
        raise ValueError("entity pooling expects [B,N,D], [B,N], [groups]")
    if not sizes.numel():
        return values.new_zeros(0, values.shape[-1])
 # Entity size must not change numerical weighting through BF16/FP16
 # accumulation. Cast only the final mean back to the token dtype.
    accumulation_dtype = torch.float32 if values.dtype in (torch.bfloat16, torch.float16) else values.dtype
    pooled = torch.zeros(sizes.numel(), values.shape[-1], device=values.device, dtype=accumulation_dtype)
    masked = torch.where((ids >= 0)[..., None], values, torch.zeros_like(values)).to(accumulation_dtype)
    pooled.index_add_(0, ids.clamp_min(0).reshape(-1), masked.reshape(-1, values.shape[-1]))
    return (pooled / sizes.clamp_min(1).to(accumulation_dtype)[:, None]).to(values.dtype)
