"""Complete, packed periodic cutoff neighborhoods for orbit representatives.

An edge is a *particular periodic image*, not a minimum-image pair. Images are
enumerated independently for each crystal; the work budget only tiles the
search and never truncates the physical neighborhood.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class PeriodicNeighbors:
    graph: Tensor
    query: Tensor
    atom: Tensor
    shift: Tensor
    displacement: Tensor
    distance: Tensor

    @property
    def num_edges(self) -> int:
        return self.graph.numel()


# Beyond this addressable candidate domain a malformed/noisy cell should fail
# explicitly, rather than silently change the model's neighborhood or hang.
_MAX_CANDIDATES = 2**31 - 1
_MAX_INTEGER = 2**30


def _empty(frac: Tensor, dtype: torch.dtype) -> PeriodicNeighbors:
    index = torch.empty(0, device=frac.device, dtype=torch.long)
    return PeriodicNeighbors(
        index, index.clone(), index.clone(), index.new_empty((0, 3)),
        torch.empty((0, 3), device=frac.device, dtype=dtype),
        torch.empty(0, device=frac.device, dtype=dtype),
    )


def _reach(lattice: np.ndarray, cutoff: float) -> tuple[int, int, int]:
    try:
        reciprocal = np.linalg.inv(lattice)
    except np.linalg.LinAlgError as exc:
        raise ValueError("periodic neighbors require a nonsingular lattice") from exc
    bounds = 0.5 + cutoff * np.linalg.norm(reciprocal, axis=0)
    if not np.isfinite(bounds).all() or np.any(bounds >= _MAX_INTEGER):
        raise ValueError("periodic neighborhood has unrepresentable reciprocal bounds")
 # With nearest-wrapped pair deltas, |n_k| <= 1/2 + R |L^-1[:,k]|.
 # A tiny outward margin makes a rounding error unable to omit a shell.
    return tuple(int(math.floor(float(value) + 1e-10 * max(1.0, float(value)))) for value in bounds)


def _reduce_basis(lattice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bounded 3D LLL, returning exact integer U with reduced L = U @ L.

 This is used only when a skew basis gives an unnecessarily large image
 box. Only three-by-three lattice metadata ever moves to the CPU.
 """
    basis = lattice.copy()
    transform = np.eye(3, dtype=np.int64)

    def gram_schmidt():
        orthogonal = basis.copy()
        mu = np.zeros((3, 3))
        norm = np.zeros(3)
        for i in range(3):
            for j in range(i):
                if not np.isfinite(norm[j]) or norm[j] <= 0:
                    raise ValueError("periodic neighbors require a nonsingular lattice")
                mu[i, j] = np.dot(basis[i], orthogonal[j]) / norm[j]
                orthogonal[i] -= mu[i, j] * orthogonal[j]
            norm[i] = np.dot(orthogonal[i], orthogonal[i])
        return mu, norm

    k = 1
    for _ in range(256):
        if k >= 3:
            reduced = transform.astype(np.float64) @ lattice
            return reduced, transform
        mu, norm = gram_schmidt()
        for j in range(k - 1, -1, -1):
            quotient = int(round(float(mu[k, j])))
            if quotient:
                candidate = transform[k].astype(object) - quotient * transform[j].astype(object)
                if max(abs(int(value)) for value in candidate) >= _MAX_INTEGER:
                    raise ValueError("periodic basis requires unrepresentable integer shifts")
                transform[k] = candidate.astype(np.int64)
                basis[k] = transform[k].astype(np.float64) @ lattice
                mu, norm = gram_schmidt()
        if norm[k] >= (0.75 - mu[k, k - 1] ** 2) * norm[k - 1]:
            k += 1
        else:
            basis[[k, k - 1]] = basis[[k - 1, k]]
            transform[[k, k - 1]] = transform[[k - 1, k]]
            k = max(k - 1, 1)
    raise ValueError("periodic lattice basis reduction did not converge")


def _integer_inverse(matrix: np.ndarray) -> np.ndarray:
 # A unimodular inverse is integral. Verify the rounded inverse with exact
 # Python integers before accepting it, never trust a floating determinant.
    rounded = np.rint(np.linalg.inv(matrix.astype(np.float64)))
    if not np.isfinite(rounded).all() or np.any(np.abs(rounded) >= _MAX_INTEGER):
        raise ValueError("periodic basis inverse requires unrepresentable integer shifts")
    inverse = rounded.astype(np.int64)
    product = matrix.astype(object) @ inverse.astype(object)
    if not np.array_equal(product, np.eye(3, dtype=object)):
        raise ValueError("periodic basis change lost its exact integer inverse")
    return inverse


def _row_product(vector: Tensor, matrix: Tensor) -> Tensor:
 # Explicit 3D arithmetic avoids TF32 changing geometric cutoff decisions.
    return (vector[..., 0, None] * matrix[0]
            + vector[..., 1, None] * matrix[1]
            + vector[..., 2, None] * matrix[2])


def _validate_inputs(frac, lattice, atom_valid, rep, orbit_valid, cutoff, max_work_elements):
    if frac.ndim != 3 or frac.shape[-1] != 3 or not frac.is_floating_point():
        raise ValueError("frac must be a floating tensor with shape [B,N,3]")
    bsz, n_atoms, _ = frac.shape
    if lattice.shape != (bsz, 3, 3) or not lattice.is_floating_point():
        raise ValueError("lattice must be floating with shape [B,3,3]")
    if atom_valid.shape != (bsz, n_atoms) or atom_valid.dtype != torch.bool:
        raise ValueError("atom_valid must be boolean with shape [B,N]")
    if rep.ndim != 2 or rep.shape[0] != bsz or rep.dtype != torch.long:
        raise ValueError("rep must have integer shape [B,O]")
    if orbit_valid.shape != rep.shape or orbit_valid.dtype != torch.bool:
        raise ValueError("orbit_valid must be boolean with shape [B,O]")
    if any(value.device != frac.device for value in (lattice, atom_valid, rep, orbit_valid)):
        raise ValueError("periodic neighbor inputs must share a device")
    if not isinstance(max_work_elements, int) or isinstance(max_work_elements, bool) or max_work_elements < 16:
        raise ValueError("max_work_elements must be an integer >= 16")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be finite and positive")
    dtype = torch.float64 if frac.dtype == torch.float64 or lattice.dtype == torch.float64 else torch.float32
    active = orbit_valid.any(dim=1)
    if not bool(active.any()):
        return dtype, active
    active_reps = rep[orbit_valid]
    if bool(((active_reps < 0) | (active_reps >= n_atoms)).any()):
        raise ValueError("a valid orbit representative is outside the atom array")
    graph_ids = torch.arange(bsz, device=frac.device)[:, None].expand_as(rep)
    if not bool(atom_valid[graph_ids[orbit_valid], active_reps].all()):
        raise ValueError("a valid orbit representative refers to a padded atom")

    return dtype, active


@torch.no_grad()
def iter_periodic_neighbors(
    frac: Tensor,
    lattice: Tensor,
    atom_valid: Tensor,
    rep: Tensor,
    orbit_valid: Tensor,
    cutoff: float,
    *,
    max_work_elements: int = 2_000_000,
):
    """Yield bounded chunks of all representative-to-atom cutoff images.

 Shapes are frac [B,N,3], lattice [B,3,3], atom_valid [B,N], rep and
 orbit_valid [B,O]. Query indices retain the original padded orbit slots.
 The raw integer image convention is exactly
 displacement = (frac[g,atom] + shift - frac[g,rep[g,query]]) @ lattice[g].
 Only an atom with itself at raw shift zero is excluded; all nonzero self
 images and all distinct periodic images of another atom are retained.

 Geometry is no-grad FP32 (FP64 input remains FP64), including under AMP.
 The budget bounds live pair/image work, not the number of returned edges.
 Inactive padded graphs/atoms are ignored, even if their geometry is NaN.
 Chunk boundaries/order may depend on the work budget; edge identity does not.
 """
    dtype, active = _validate_inputs(
        frac, lattice, atom_valid, rep, orbit_valid, cutoff, max_work_elements,
    )
    if not bool(active.any()):
        return
    coordinates = frac.to(dtype=dtype)
    lattice_metadata = lattice.detach().double().cpu().numpy()
    active_list = active.detach().cpu().tolist()
 # 16 scalar working values per candidate leave room for distances,
 # image identity, masks and 3D displacement, excluding returned edges.
    candidate_budget = max(1, max_work_elements // 16)
    for graph, is_active in enumerate(active_list):
        if not is_active:
            continue
        atoms = torch.nonzero(atom_valid[graph], as_tuple=False).flatten()
        queries = torch.nonzero(orbit_valid[graph], as_tuple=False).flatten()
        representatives = rep[graph, queries]
        local_frac = coordinates[graph, atoms]
        if not bool(torch.isfinite(local_frac).all()):
            raise ValueError("valid atoms require finite fractional coordinates")
        original_lattice = lattice_metadata[graph]
        if not np.isfinite(original_lattice).all():
            raise ValueError("active crystals require finite lattice entries")
        reach = _reach(original_lattice, cutoff)
        transform = np.eye(3, dtype=np.int64)
        reduced_lattice = original_lattice
        if math.prod(2 * value + 1 for value in reach) > 4096:
            reduced_lattice, transform = _reduce_basis(original_lattice)
            reach = _reach(reduced_lattice, cutoff)
        inverse = _integer_inverse(transform)
        lengths = tuple(2 * value + 1 for value in reach)
        image_count = math.prod(lengths)
        pair_count = queries.numel() * atoms.numel()
        if image_count * pair_count > _MAX_CANDIDATES:
            raise ValueError(
                "periodic neighborhood search exceeds the representable candidate domain "
                f"({image_count} images x {pair_count} pairs); inspect the lattice/cutoff"
            )
        transform_tensor = torch.as_tensor(transform, device=frac.device)
        inverse_tensor = torch.as_tensor(inverse, device=frac.device, dtype=dtype)
        reduced_tensor = torch.as_tensor(reduced_lattice, device=frac.device, dtype=dtype)
        all_reduced = _row_product(coordinates[graph], inverse_tensor)
        valid_reduced = all_reduced[atoms]
        if not bool(torch.isfinite(valid_reduced).all()) or bool((valid_reduced.abs() >= _MAX_INTEGER).any()):
            raise ValueError("fractional coordinates require unrepresentable integer image shifts")
        floors = torch.floor(all_reduced).to(torch.long)
        wrapped = all_reduced - floors.to(dtype)
 # Fill the work tile in whichever axis has sufficient extent.
        image_chunk = min(image_count, max(1, candidate_budget // min(pair_count, 2048)))
        pair_chunk = max(1, min(pair_count, candidate_budget // image_chunk))
        for pair_start in range(0, pair_count, pair_chunk):
            pair_id = torch.arange(pair_start, min(pair_start + pair_chunk, pair_count), device=frac.device)
            query_local = torch.div(pair_id, atoms.numel(), rounding_mode="floor")
            atom_local = pair_id.remainder(atoms.numel())
            query_slot = queries[query_local]
            atom_id = atoms[atom_local]
            rep_id = representatives[query_local]
            delta = wrapped[atom_id] - wrapped[rep_id]
            pair_round = torch.round(delta).to(torch.long)
            delta = delta - pair_round.to(dtype)
            carry = floors[rep_id] - floors[atom_id] - pair_round
            same_atom = atom_id == rep_id
            for image_start in range(0, image_count, image_chunk):
                image_id = torch.arange(image_start, min(image_start + image_chunk, image_count), device=frac.device)
                shifts = torch.stack((
                    torch.div(image_id, lengths[1] * lengths[2], rounding_mode="floor") - reach[0],
                    torch.div(image_id, lengths[2], rounding_mode="floor").remainder(lengths[1]) - reach[1],
                    image_id.remainder(lengths[2]) - reach[2],
                ), dim=-1)
                displacement = _row_product(delta[:, None] + shifts.to(dtype)[None], reduced_tensor)
                squared_distance = displacement.square().sum(dim=-1)
                usable = (squared_distance < cutoff * cutoff) & ~(
                    same_atom[:, None] & (shifts == 0).all(dim=-1)[None]
                )
                selected_pair, selected_image = torch.nonzero(usable, as_tuple=True)
                if selected_pair.numel() == 0:
                    continue
                raw_shift = _row_product(shifts[selected_image] + carry[selected_pair], transform_tensor)
                yield PeriodicNeighbors(
                    torch.full_like(selected_pair, graph),
                    query_slot[selected_pair], atom_id[selected_pair], raw_shift,
                    displacement[selected_pair, selected_image],
                    squared_distance[selected_pair, selected_image].sqrt(),
                )

@torch.no_grad()
def periodic_neighbors(
    frac: Tensor,
    lattice: Tensor,
    atom_valid: Tensor,
    rep: Tensor,
    orbit_valid: Tensor,
    cutoff: float,
    *,
    max_work_elements: int = 2_000_000,
) -> PeriodicNeighbors:
    """Materialize a complete neighborhood in canonical raw-edge order.

 Model fields should use iter_periodic_neighbors and reduce chunks directly;
 this wrapper is convenient for inspections and small explicit-neighbor
 consumers, and deliberately retains all returned edges in memory.
 """
    chunks = list(iter_periodic_neighbors(
        frac, lattice, atom_valid, rep, orbit_valid, cutoff,
        max_work_elements=max_work_elements,
    ))
    dtype = torch.float64 if frac.dtype == torch.float64 or lattice.dtype == torch.float64 else torch.float32
    if not chunks:
        return _empty(frac, dtype)
    names = ("graph", "query", "atom", "shift", "displacement", "distance")
    values = [torch.cat([getattr(chunk, name) for chunk in chunks]) for name in names]
 # Sorting raw identity, not internal reduced-basis enumeration, keeps this
 # inspection API stable under tiling and harmless lattice basis reductions.
    order = torch.arange(values[0].numel(), device=frac.device)
    columns = (*values[:3], *values[3].unbind(-1))
    for column in reversed(columns):
        order = order[column[order].argsort(stable=True)]
    return PeriodicNeighbors(*(value[order] for value in values))


@dataclass(frozen=True)
class PeriodicPairSums:
    """Packed valid atom pairs, with exact complete-image geometric sums."""
    graph: Tensor
    query: Tensor
    atom: Tensor
    radial: Tensor
    count: Tensor
    vector: Tensor | None
    image_count: Tensor


@torch.no_grad()
def periodic_pair_sums(
    frac: Tensor,
    lattice: Tensor,
    atom_valid: Tensor,
    rep: Tensor,
    orbit_valid: Tensor,
    rbf,
    vrbf,
    cutoff: float,
    *,
    max_work_elements: int = 2_000_000,
    reduction: str = "auto",
) -> PeriodicPairSums:
    """Reduce complete periodic images without materializing an edge list.

 All valid representative/atom pairs are returned, including empty ones.
 radial is sum(envelope * RBF); count is the sum of smooth cutoff weights;
 vector is sum(envelope * vector_RBF * unit displacement), or None.
 image_count counts raw images inside the strict cutoff after excluding
 only a representative's own zero image.

 Exactly equal nearest-wrapped fractional pair deltas share one image
 calculation. No coordinate rounding or approximate binning is introduced.
 This factorization is particularly effective for the initially coincident
 clean prediction, but preserves arbitrary pair geometry. The work budget
 includes radial/vector feature temporaries, not just displacement vectors.
 Per-image terms retain the geometry dtype; image sums accumulate in FP64
 and round once to the output dtype, avoiding density-dependent drift.
 reduction='sparse' gathers cutoff images and retains the reference
 index-add path. 'dense' reduces masked image tiles directly in FP64.
 'auto' uses the latter when sphere_volume/(cell_volume*image_box_size)
 is at least 0.15, and otherwise avoids evaluating cutoff-external RBFs.
 """
    if reduction not in {"auto", "sparse", "dense"}:
        raise ValueError("periodic pair reduction must be auto, sparse or dense")
    dtype, active = _validate_inputs(
        frac, lattice, atom_valid, rep, orbit_valid, cutoff, max_work_elements,
    )
    width = rbf.centers.numel()
    vector_width = 0 if vrbf is None else vrbf.centers.numel()
 # Conservative FP32-equivalent working allowance, including the FP64
 # sparse casts / dense reduced outputs as well as live vector products.
    geometry_factor = 2 if dtype == torch.float64 else 1
    scratch_width = geometry_factor * (24 + 3 * width) + (14 if geometry_factor == 2 else 10) * vector_width
    if max_work_elements < scratch_width:
        raise ValueError(
            f"max_work_elements must be >= {scratch_width} for these RBF widths"
        )
    candidate_budget = max_work_elements // scratch_width
    device = frac.device
    outputs = [[] for _ in range(7)]
    coordinates = frac.to(dtype=dtype)
    lattice_metadata = lattice.detach().double().cpu().numpy()

    for graph, is_active in enumerate(active.detach().cpu().tolist()):
        if not is_active:
            continue
        atoms = torch.nonzero(atom_valid[graph], as_tuple=False).flatten()
        queries = torch.nonzero(orbit_valid[graph], as_tuple=False).flatten()
        if not bool(torch.isfinite(coordinates[graph, atoms]).all()):
            raise ValueError("valid atoms require finite fractional coordinates")
        original_lattice = lattice_metadata[graph]
        if not np.isfinite(original_lattice).all():
            raise ValueError("active crystals require finite lattice entries")
        reach = _reach(original_lattice, cutoff)
        reduced_lattice = original_lattice
        transform = np.eye(3, dtype=np.int64)
        if math.prod(2 * value + 1 for value in reach) > 4096:
            reduced_lattice, transform = _reduce_basis(original_lattice)
            reach = _reach(reduced_lattice, cutoff)
        inverse = _integer_inverse(transform)
        inverse_tensor = torch.as_tensor(inverse, device=device, dtype=dtype)
        reduced_tensor = torch.as_tensor(reduced_lattice, device=device, dtype=dtype)
        all_reduced = _row_product(coordinates[graph], inverse_tensor)
        valid_reduced = all_reduced[atoms]
        if not bool(torch.isfinite(valid_reduced).all()) or bool((valid_reduced.abs() >= _MAX_INTEGER).any()):
            raise ValueError("fractional coordinates require unrepresentable integer image shifts")
        wrapped = all_reduced - all_reduced.floor()
        query_slot = queries.repeat_interleave(atoms.numel())
        atom_id = atoms.repeat(queries.numel())
        rep_id = rep[graph, query_slot]
        delta = wrapped[atom_id] - wrapped[rep_id]
        delta = delta - delta.round()
        unique_delta, lookup = torch.unique(
            delta, sorted=True, return_inverse=True, dim=0,
        )
        unique_count = unique_delta.shape[0]
        lengths = tuple(2 * value + 1 for value in reach)
        image_count = math.prod(lengths)
        density = (4 * math.pi / 3) * cutoff**3 / (
            abs(float(np.linalg.det(reduced_lattice))) * image_count
        )
        dense_reduction = reduction == "dense" or (reduction == "auto" and density >= 0.15)
 # The Cartesian product is streamed and need not fit one index.
 # Only each independently indexed axis must fit the kernel domain.
        if image_count > _MAX_CANDIDATES or unique_count > _MAX_CANDIDATES:
            raise ValueError(
                "periodic pair sum exceeds an individual indexing dimension "
                f"({image_count} images, {unique_count} distinct displacements)"
            )
 # Reference accumulation must not lose opposing small image terms.
 # Keep per-image geometry/RBF at the requested dtype, accumulate in
 # FP64, then round once. The output retains the requested geometry dtype.
        radial = torch.zeros(unique_count, width, device=device, dtype=torch.float64)
        count = torch.zeros(unique_count, device=device, dtype=torch.float64)
        multiplicity = torch.zeros(unique_count, device=device, dtype=torch.long)
        vector = torch.zeros(unique_count, vector_width, 3, device=device, dtype=torch.float64) if vrbf is not None else None
        image_chunk = min(image_count, max(1, candidate_budget // min(unique_count, 2048)))
        pair_chunk = max(1, min(unique_count, candidate_budget // image_chunk))

        for pair_start in range(0, unique_count, pair_chunk):
            pair_stop = min(pair_start + pair_chunk, unique_count)
            pair_delta = unique_delta[pair_start:pair_stop]
            for image_start in range(0, image_count, image_chunk):
                image_id = torch.arange(image_start, min(image_start + image_chunk, image_count), device=device)
                shifts = torch.stack((
                    torch.div(image_id, lengths[1] * lengths[2], rounding_mode="floor") - reach[0],
                    torch.div(image_id, lengths[2], rounding_mode="floor").remainder(lengths[1]) - reach[1],
                    image_id.remainder(lengths[2]) - reach[2],
                ), dim=-1)
                displacement = _row_product(pair_delta[:, None] + shifts.to(dtype)[None], reduced_tensor)
                squared_distance = displacement.square().sum(dim=-1)
                within = squared_distance < cutoff * cutoff
                if dense_reduction:
 # Images absent from every pair in this tile contribute
 # exact zeros; discard entire columns before the RBF work.
                    live_images = torch.nonzero(within.any(dim=0), as_tuple=True)[0]
                    if live_images.numel() == 0:
                        continue
                    within = within[:, live_images]
                    squared_distance = squared_distance[:, live_images]
                    displacement = displacement[:, live_images]
 # Safe zeros outside the cutoff prevent inf/inf and 0*NaN;
 # active image terms use exactly the reference arithmetic.
                    distance = torch.where(within, squared_distance, 0).sqrt()
                    x = (distance / cutoff).clamp(0, 1)
                    weight = ((1 - x).pow(3) * (1 + 3 * x + 6 * x.square())) * within
                    radial[pair_start:pair_stop] += (
                        rbf(distance).to(dtype) * weight[..., None]
                    ).sum(dim=1, dtype=torch.float64)
                    count[pair_start:pair_stop] += weight.sum(dim=1, dtype=torch.float64)
                    multiplicity[pair_start:pair_stop] += within.sum(dim=1)
                    if vector is not None:
                        safe_vector = torch.where(within[..., None], displacement, 0)
                        unit = safe_vector / distance.clamp_min(1e-6)[..., None]
                        weighted_radial = vrbf(distance).to(dtype) * weight[..., None]
                        vector[pair_start:pair_stop] += (
                            weighted_radial[..., None] * unit[:, :, None, :]
                        ).sum(dim=1, dtype=torch.float64)
                    continue
                selected_pair, selected_image = torch.nonzero(
                    within, as_tuple=True,
                )
                if selected_pair.numel() == 0:
                    continue
                group = selected_pair + pair_start
                distance = squared_distance[selected_pair, selected_image].sqrt()
                x = (distance / cutoff).clamp(0, 1)
                weight = (1 - x).pow(3) * (1 + 3 * x + 6 * x.square())
                radial.index_add_(0, group, (rbf(distance).to(dtype) * weight[:, None]).double())
                count.index_add_(0, group, weight.double())
                multiplicity.index_add_(0, group, torch.ones_like(group))
                if vector is not None:
                    unit = displacement[selected_pair, selected_image] / distance.clamp_min(1e-6)[:, None]
                    weighted_radial = vrbf(distance).to(dtype) * weight[:, None]
                    vector.index_add_(0, group, (weighted_radial[:, :, None] * unit[:, None, :]).double())

        radial, count = radial.to(dtype), count.to(dtype)
        vector = vector.to(dtype) if vector is not None else None
        same_atom = atom_id == rep_id
        pair_radial = radial[lookup]
        pair_count = count[lookup]
        pair_multiplicity = multiplicity[lookup]
 # A geometry class can include both own-atom and coincident other-atom
 # pairs. Remove the zero image only from the former after expansion.
        zero_radial = rbf(coordinates.new_zeros(1)).to(dtype)[0]
        pair_radial = pair_radial - same_atom[:, None].to(dtype) * zero_radial
        pair_count = pair_count - same_atom.to(dtype)
        pair_multiplicity = pair_multiplicity - same_atom.long()
        empty = pair_multiplicity == 0
        pair_radial = pair_radial.masked_fill(empty[:, None], 0)
        pair_count = pair_count.masked_fill(empty, 0)
        pair_vector = vector[lookup].masked_fill(empty[:, None, None], 0) if vector is not None else None
        outputs[0].append(torch.full_like(query_slot, graph))
        outputs[1].append(query_slot)
        outputs[2].append(atom_id)
        outputs[3].append(pair_radial)
        outputs[4].append(pair_count)
        if pair_vector is not None:
            outputs[5].append(pair_vector)
        outputs[6].append(pair_multiplicity)

    if not outputs[0]:
        index = torch.empty(0, device=device, dtype=torch.long)
        return PeriodicPairSums(
            index, index.clone(), index.clone(), coordinates.new_empty((0, width)),
            coordinates.new_empty(0),
            coordinates.new_empty((0, vector_width, 3)) if vrbf is not None else None,
            index.clone(),
        )
    return PeriodicPairSums(*(
        torch.cat(parts) if parts else None for parts in outputs
    ))


@torch.no_grad()
def nearest_periodic_displacements(
    delta: Tensor,
    graph: Tensor,
    lattice: Tensor,
    *,
    max_work_elements: int = 64_000_000,
) -> tuple[Tensor, Tensor]:
    """Return exact nearest-image distances and Cartesian vectors for P pairs.

 delta[P,3] is a raw fractional destination-minus-source displacement;
 graph[P] selects lattice[B,3,3]. The search changes to a verified integer
 reduced basis, obtains a finite upper bound from an actual wrapped image,
 and completely enumerates the reciprocal-lattice bounds for that radius.
 It never assumes that the nearest image lies in a fixed 27-image stencil.

 Equal distances select the lexicographically smallest *original-basis*
 integer image shift. This deterministic rule is unchanged by integer
 wrapping of delta. Internal FP64 arithmetic protects nearest-image and tie
 decisions; output is FP64 when either geometric input is FP64, otherwise
 FP32. Geometry has no autograd history; zero-distance vectors are zero.
 """
    if delta.ndim != 2 or delta.shape[-1] != 3 or not delta.is_floating_point():
        raise ValueError("delta must be floating with shape [P,3]")
    if lattice.ndim != 3 or lattice.shape[1:] != (3, 3) or not lattice.is_floating_point():
        raise ValueError("lattice must be floating with shape [B,3,3]")
    if graph.shape != delta.shape[:1] or graph.dtype != torch.long:
        raise ValueError("graph must be integer with shape [P]")
    if lattice.device != delta.device or graph.device != delta.device:
        raise ValueError("nearest-image inputs must share a device")
    if not isinstance(max_work_elements, int) or isinstance(max_work_elements, bool) or max_work_elements < 16:
        raise ValueError("max_work_elements must be an integer >= 16")
    dtype = torch.float64 if delta.dtype == torch.float64 or lattice.dtype == torch.float64 else torch.float32
    if delta.shape[0] == 0:
        return delta.new_empty(0, dtype=dtype), delta.new_empty((0, 3), dtype=dtype)
    if not bool(torch.isfinite(delta).all()):
        raise ValueError("nearest-image displacements must be finite")
    if bool(((graph < 0) | (graph >= lattice.shape[0])).any()):
        raise ValueError("nearest-image graph is outside the lattice array")
    metadata = lattice.detach().double().cpu().numpy()
    distances = torch.empty(delta.shape[0], device=delta.device, dtype=torch.float64)
    vectors = torch.empty_like(delta, dtype=torch.float64)
    candidate_budget = max_work_elements // 16
    device = delta.device

    for graph_id in torch.unique(graph, sorted=True).detach().cpu().tolist():
        rows = torch.nonzero(graph == graph_id, as_tuple=False).flatten()
        original = metadata[graph_id]
        if not np.isfinite(original).all():
            raise ValueError("nearest-image lattices must be finite")
        try:
            np.linalg.inv(original)
        except np.linalg.LinAlgError as exc:
            raise ValueError("nearest-image lattice must be nonsingular") from exc
        reduced, transform = _reduce_basis(original)
        inverse = _integer_inverse(transform)
        transform_tensor = torch.as_tensor(transform, device=device)
        inverse_tensor = torch.as_tensor(inverse, device=device, dtype=torch.float64)
        reduced_tensor = torch.as_tensor(reduced, device=device, dtype=torch.float64)
        original_tensor = torch.as_tensor(original, device=device, dtype=torch.float64)
        raw = delta[rows].double()
        transformed = _row_product(raw, inverse_tensor)
        if not bool(torch.isfinite(transformed).all()) or bool((transformed.abs() >= _MAX_INTEGER).any()):
            raise ValueError("nearest-image coordinates require unrepresentable integer shifts")
        center = transformed.round().long()
        wrapped = transformed - center.double()
        center_raw = _row_product(center, transform_tensor)
        best_shift = -center_raw
        best_vector = _row_product(raw + best_shift.double(), original_tensor)
        best_squared = best_vector.square().sum(dim=-1)
        upper_bound = float(best_squared.max().sqrt())
        if not math.isfinite(upper_bound):
            raise ValueError("nearest-image lattice has unrepresentable Cartesian distances")
        if upper_bound > 0:
            radius = upper_bound + 1e-10 * (1 + upper_bound)
            reach = _reach(reduced, radius)
            lengths = tuple(2 * value + 1 for value in reach)
            images = math.prod(lengths)
            if images > _MAX_CANDIDATES:
                raise ValueError("nearest-image bounds exceed the image indexing domain")
            image_chunk = min(images, max(1, candidate_budget // min(rows.numel(), 2048)))
            pair_chunk = max(1, min(rows.numel(), candidate_budget // image_chunk))
            for start in range(0, rows.numel(), pair_chunk):
                stop = min(start + pair_chunk, rows.numel())
                for image_start in range(0, images, image_chunk):
                    image_id = torch.arange(image_start, min(image_start + image_chunk, images), device=device)
                    shifts = torch.stack((
                        torch.div(image_id, lengths[1] * lengths[2], rounding_mode="floor") - reach[0],
                        torch.div(image_id, lengths[2], rounding_mode="floor").remainder(lengths[1]) - reach[1],
                        image_id.remainder(lengths[2]) - reach[2],
                    ), dim=-1)
                    raw_images = _row_product(shifts, transform_tensor)
                    order = torch.arange(shifts.shape[0], device=device)
                    for column in (2, 1, 0):
                        order = order[raw_images[order, column].argsort(stable=True)]
                    shifts, raw_images = shifts[order], raw_images[order]
                    candidate = _row_product(wrapped[start:stop, None] + shifts.double()[None], reduced_tensor)
                    _, choice = candidate.square().sum(dim=-1).min(dim=1)
                    chosen_shift = raw_images[choice] - center_raw[start:stop]
                    chosen_vector = _row_product(raw[start:stop] + chosen_shift.double(), original_tensor)
                    chosen_squared = chosen_vector.square().sum(dim=-1)
                    previous_shift = best_shift[start:stop]
                    less = (
                        (chosen_shift[:, 0] < previous_shift[:, 0])
                        | ((chosen_shift[:, 0] == previous_shift[:, 0]) & (chosen_shift[:, 1] < previous_shift[:, 1]))
                        | ((chosen_shift[:, :2] == previous_shift[:, :2]).all(dim=-1) & (chosen_shift[:, 2] < previous_shift[:, 2]))
                    )
                    take = (chosen_squared < best_squared[start:stop]) | (
                        (chosen_squared == best_squared[start:stop]) & less
                    )
                    best_squared[start:stop] = torch.where(take, chosen_squared, best_squared[start:stop])
                    best_shift[start:stop] = torch.where(take[:, None], chosen_shift, previous_shift)
                    best_vector[start:stop] = torch.where(take[:, None], chosen_vector, best_vector[start:stop])
        vectors[rows] = torch.where((best_squared == 0)[:, None], 0, best_vector)
        distances[rows] = best_squared.sqrt()
    return distances.to(dtype), vectors.to(dtype)
