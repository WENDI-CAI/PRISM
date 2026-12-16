"""SALA 2.0 generation CLI.

 # candidates for held-out processed records
 python -m prism.manifold.generate --ckpt checkpoints/G-noPXRD/model.pt --index data/index.pkl \
 --split test --limit 20 --num-samples 50 --out gen/test

 # a reference CIF (any system: molecule, MOF, COF, polymer) with its own Wyckoff assignment
 python -m prism.manifold.generate --ckpt last.pt --cif target.cif --num-samples 20 --out gen/target

 # explicit specification with special Wyckoff sites (YAML)
 # spacegroup: 14
 # components: [{smiles: "c1ccc2ccccc2c1", wyckoff: "2a"}, {smiles: "O", count: 2}]
 python -m prism.manifold.generate --ckpt last.pt --spec spec.yaml --num-samples 20 --out gen/spec

Each candidate is written as a symmetric CIF (operations + asymmetric unit)
and a P1 CIF with the periodic bond graph (``_geom_bond`` with image codes).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle

import numpy as np
import torch

from prism.periodic import elements as el
from prism.periodic.symops import ops_to_xyz
from prism.manifold.data import NH_UNKNOWN, collate, record_to_sample
from prism.manifold.chemistry_input import chemistry_features_for_split
from prism.manifold.flow import FlowConfig, ManifoldFlow
from prism.manifold.model import build_model
from prism.periodic.chemical_features import ChemistryFeatureStore, with_unknown_features, sha256


def load_flow(path: str, device: str = "cuda", use_ema: bool = True) -> ManifoldFlow:
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = state["config"]
    flow = ManifoldFlow(build_model(cfg.get("model", {})), FlowConfig(**cfg.get("flow", {})))
    weights = state["ema"] if use_ema and "ema" in state else state["model"]
    flow.model.load_state_dict(weights)
 # Dataset labels are optional for new CIF/spec inputs, but index inference
 # must use the same content-bound feature sidecar as its checkpoint.
    for key in (
        "chemistry_features_manifest", "chemistry_features_sha256",
        "heldout_chemistry_features_manifest", "heldout_chemistry_features_sha256",
        "kekule_features_manifest", "kekule_features_sha256",
    ):
        setattr(flow, key, cfg.get(key, ""))
    return flow.to(device).eval()


def index_conditions(
    index_path: str, split: str, limit: int, *,
    chemistry_features_manifest: str = "", chemistry_features_sha256: str = "",
    kekule_features_manifest: str = "", kekule_features_sha256: str = "",
):
    """Load generation labels through the same immutable store as training."""
    with open(index_path, "rb") as handle:
        index = pickle.load(handle)
    chemistry = (
        ChemistryFeatureStore(chemistry_features_manifest, chemistry_features_sha256)
        if chemistry_features_manifest else None
    )
    if chemistry is not None and chemistry.manifest.get("index_sha256") != sha256(index_path):
        raise ValueError("generation index differs from chemical feature manifest")
    kekule = None
    if kekule_features_manifest or kekule_features_sha256:
        from prism.crystal_data.chemistry_kekule import KekuleFeatureStore
        kekule = KekuleFeatureStore(
            kekule_features_manifest, kekule_features_sha256,
            chemistry_manifest_sha256=chemistry_features_sha256,
        )
        if kekule.manifest.get("index_sha256") != sha256(index_path):
            raise ValueError("generation index differs from Kekule manifest")
    cache: dict[str, list] = {}
    for entry in index[split][:limit]:
        if entry["shard"] not in cache:
            with open(entry["shard"], "rb") as handle:
                cache[entry["shard"]] = pickle.load(handle)
        rec = cache[entry["shard"]][entry["item"]]
        if chemistry is not None:
            rec = chemistry.enrich(rec, entry["shard"], entry["item"])
        if kekule is not None:
            rec = kekule.enrich(rec, entry["shard"], entry["item"])
        rec = dict(
            rec, category=entry.get("category", rec.get("category")),
            lattice_template=entry.get("template"),
        )
        yield record_to_sample(rec), rec["lattice"]


def cell_parameters(lattice: np.ndarray) -> tuple[float, ...]:
    a, b, c = np.linalg.norm(lattice, axis=1)
    alpha = math.degrees(math.acos(np.dot(lattice[1], lattice[2]) / (b * c)))
    beta = math.degrees(math.acos(np.dot(lattice[0], lattice[2]) / (a * c)))
    gamma = math.degrees(math.acos(np.dot(lattice[0], lattice[1]) / (a * b)))
    return a, b, c, alpha, beta, gamma


def _cell_block(name: str, lattice: np.ndarray) -> list[str]:
    a, b, c, al, be, ga = cell_parameters(lattice)
    return [
        f"data_{name}",
        f"_cell_length_a {a:.5f}",
        f"_cell_length_b {b:.5f}",
        f"_cell_length_c {c:.5f}",
        f"_cell_angle_alpha {al:.4f}",
        f"_cell_angle_beta {be:.4f}",
        f"_cell_angle_gamma {ga:.4f}",
    ]


def _realize_partner_ports(sample: dict, lattice: np.ndarray, frac: np.ndarray, *,
                           cutoff: float = 8.0, max_candidates: int = 65536,
                           max_radius_expansions: int = 4) -> tuple[dict, dict]:
    """Realize an immutable shift-free condition in the generated geometry."""
    from prism.manifold.periodic_ports import prepare_connection_plan, connection_distances

    batch = collate([sample], entity_features=True)
    plan = prepare_connection_plan(batch)
    n = len(sample["atom_z"])
    raw = np.asarray(frac[:n])
    with torch.no_grad():
        selected = connection_distances(
            plan, torch.as_tensor(raw, dtype=torch.float32)[None],
            torch.as_tensor(lattice, dtype=torch.float32)[None], cutoff=cutoff,
            max_candidates=max_candidates, max_radius_expansions=max_radius_expansions,
        )
    enum = (1, 2, 3, 5, 7, 8)
    names = ("single", "double", "triple", "coordination", "quadruple", "ionic")
    source_codes = {}
    for (src, dst), kind, source in zip(np.asarray(sample["edge_index"]).T,
                                       sample["edge_bond_type"], sample["edge_bond_type_source"]):
        source_codes.setdefault((min(int(src), int(dst)), max(int(src), int(dst)), int(kind)), int(source))
    groups = []
    for src, dst, kind, count, pair, periodic, port_count in zip(
        plan.src.tolist(), plan.dst.tolist(), plan.bond_type.tolist(),
        plan.count.tolist(), plan.pair_index.tolist(), plan.periodic.tolist(), plan.port_count.tolist(),
    ):
        groups.append({"source": src, "target": dst, "bond_type": names[kind],
                       "bond_type_enum": enum[kind], "count": count,
                       "pair_index": pair, "periodic": periodic, "port_count": port_count})
    rows_by_pair, types_by_pair = [[] for _ in range(plan.num_pairs)], [[] for _ in range(plan.num_pairs)]
    for row, pair in enumerate(selected.pair_index.tolist()):
        rows_by_pair[pair].append(row)
    for group in groups:
        types_by_pair[group["pair_index"]].extend([group["bond_type_enum"]] * group["count"])
 # A deterministic bond-order heuristic, not a unique chemical assignment.
    type_priority = {7: 0, 3: 1, 2: 2, 1: 3, 5: 4, 8: 5}  # quadruple, triple, double, single, coordination, ionic
    for capacity_types in types_by_pair:
        capacity_types.sort(key=type_priority.__getitem__)
    selected_images, selected_distances = selected.image.tolist(), selected.distance.tolist()
    pairs, images, types, sources, bonds = [], [], [], [], []
    for pair in range(plan.num_pairs):
        rows = rows_by_pair[pair]
        rows.sort(key=lambda row: (selected_distances[row], tuple(selected_images[row])))
        capacity_types = types_by_pair[pair]
        if len(rows) != len(capacity_types):
            raise RuntimeError("realized periodic graph does not satisfy its partner capacities")
        src, dst = int(plan.pair_src[pair]), int(plan.pair_dst[pair])
        for row, kind in zip(rows, capacity_types):
            image = selected_images[row]
            distance = float(np.linalg.norm(((raw[dst] - raw[src]) + np.asarray(image)) @ lattice))
            bonds.append({"pair_index": pair, "source": src, "target": dst,
                          "bond_type_enum": kind, "image": image, "distance_A": distance})
            pairs.extend(((src, dst), (dst, src)))
            images.extend((image, [-value for value in image]))
            types.extend((kind, kind))
            source = source_codes[(src, dst, kind)]
            sources.extend((source, source))
    realized = dict(sample)
    realized.update(
        edge_index=np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T,
        edge_shift=np.asarray(images, dtype=np.int64).reshape(-1, 3),
        edge_bond_type=np.asarray(types, dtype=np.int8),
        edge_bond_type_known=np.ones(len(types), dtype=bool),
        edge_bond_type_source=np.asarray(sources, dtype=np.int8),
    )
    atom_objects = [
        {"atom_index": atom, "asu_orbit_index": int(sample["atom_orbit"][atom]),
         "symmetry_operation_index": int(sample["atom_op"][atom])}
        for atom in range(n)
    ]
    metadata = {
        "schema": "prism.partner-port-realization",
        "condition": {"schema": plan.schema, "atom_objects": atom_objects,
                      "connections": groups,
                      "port_convention": ("cycle-closing connection capacities relative to a deterministic graph cut; "
                                          "the selected repeat unit is not chemically unique")},
        "realization": {
            "method": "nearest distinct actual images subject to each partner-pair capacity",
            "initial_cutoff_A": float(cutoff),
            "max_radius_expansions": int(max_radius_expansions),
            "expanded_pair_indices": selected.fallback.nonzero(as_tuple=True)[0].tolist(),
            "type_image_assignment": ("covalent bond order descending: quadruple, triple, double, single; "
                                      "then coordination, then ionic; assign ascending distances, with image-tuple tie breaks"),
            "assignment_status": "deterministic representative; type-to-image assignment is not uniquely constrained",
            "bonds": bonds,
        },
    }
    return realized, metadata


def write_cifs(prefix: str, sample: dict, lattice: np.ndarray, rep_frac: np.ndarray,
               frac: np.ndarray, *, input_contract: str = "legacy",
               periodic_representation: str = "explicit_images", connection_cutoff: float = 8.0,
               max_image_candidates: int = 65536, max_radius_expansions: int = 4) -> dict:
    """Write symmetric and P1 CIFs; preserve any unencodable bonds in a sidecar.

 ASU and P1 coordinates keep the unwrapped integration convention. The
 explicit_images contract keeps source bonds; partner_ports realizes new
 images from generated geometry while preserving typed endpoint capacities.
 A CIF image code has
 exactly three translation digits; arbitrary integer images cannot be
 represented by concatenating wider integers. Such rows are explicitly
 reported as incomplete, with the complete exact graph in a JSON sidecar.
 """
    sample = with_unknown_features(sample)
    port_metadata = None
    if periodic_representation not in {"explicit_images", "partner_ports"}:
        raise ValueError(f"unsupported periodic representation: {periodic_representation}")
    if periodic_representation == "partner_ports":
        sample, port_metadata = _realize_partner_ports(
            sample, lattice, frac, cutoff=connection_cutoff, max_candidates=max_image_candidates,
            max_radius_expansions=max_radius_expansions,
        )
    n = len(sample["atom_z"])
    nh = np.asarray(sample.get("atom_nh", np.full(n, NH_UNKNOWN)))
    nh_known = np.asarray(sample.get("atom_nh_known", nh != NH_UNKNOWN), dtype=bool)
    if input_contract not in {"legacy", "complete_identity_v1"}:
        raise ValueError(f"unsupported CIF input contract: {input_contract}")
    if input_contract == "complete_identity_v1" and "atom_attached_h" in sample:
        nh = np.asarray(sample["atom_attached_h"])
        nh_known = nh >= 0
        if "atom_nh_known" in sample:
            nh_known &= np.asarray(sample["atom_nh_known"], dtype=bool)
    if nh.shape != (n,) or nh_known.shape != (n,):
        raise ValueError("attached-hydrogen labels must match atom count")

    def orbit_label(values, known, members):
        values, known = values[members], known[members]
        return str(int(values[0])) if len(values) and known.all() and np.all(values == values[0]) else "."

    rot = np.round(sample["rot"]).astype(np.int64)
    trans24 = np.round(sample["trans"] * 24).astype(np.int64)
    name = os.path.basename(prefix)
    lines = _cell_block(name, lattice)
    if port_metadata is not None:
        lines += ["_sala_periodic_representation partner_ports",
                  f"_sala_periodic_bonds_sidecar '{name}_periodic_bonds.json'"]
    lines += ["_sala_coordinate_convention unwrapped", f"_symmetry_Int_Tables_number {sample['sg']}", "loop_", "_symmetry_equiv_pos_as_xyz"]
    lines += [f"'{ops_to_xyz(r, t)}'" for r, t in zip(rot, trans24)]
    lines += ["loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_symmetry_multiplicity", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_formal_charge", "_atom_site_attached_hydrogens"]
    for o, (z, mult) in enumerate(zip(sample["orbit_z"], sample["orbit_mult"])):
        sym = el.symbol_of(int(z))
        x, y, w = rep_frac[o]
        members = sample["atom_orbit"] == o
        charge = orbit_label(sample["atom_formal_charge"], sample["atom_formal_charge_known"], members)
        hydrogens = orbit_label(nh, nh_known, members)
        lines.append(f"{sym}{o + 1} {sym} {int(mult)} {x:.6f} {y:.6f} {w:.6f} {charge} {hydrogens}")
    with open(prefix + ".cif", "w") as handle:
        handle.write("\n".join(lines) + "\n")

    raw_frac = np.asarray(frac[:n])
    labels = [f"{el.symbol_of(int(z))}{k + 1}" for k, z in enumerate(sample["atom_z"])]
    edges = np.asarray(sample["edge_index"])
    shifts = np.asarray(sample["edge_shift"], dtype=np.int64)
 # In n_klm each digit encodes a unit-cell translation relative to 5.
    encodable = ((shifts >= -5) & (shifts <= 4)).all(axis=1)
    positive = np.zeros(len(shifts), dtype=bool)
    undecided = np.ones(len(shifts), dtype=bool)
    for axis in range(3):
        positive |= undecided & (shifts[:, axis] > 0)
        undecided &= shifts[:, axis] == 0
    canonical = (edges[0] < edges[1]) | ((edges[0] == edges[1]) & positive)
    omitted = np.flatnonzero(canonical & ~encodable)
    total_bonds = int(canonical.sum())
    sidecar = os.path.basename(prefix) + "_periodic_bonds.json" if len(omitted) or port_metadata is not None else None
    if sidecar:
        payload = {
            "schema": "prism.periodic-bond-export" if port_metadata is not None else "prism.periodic-bond-export",
            "target": sample["id"],
            "p1_cif": os.path.basename(prefix) + "_P1.cif",
            "reason": ("runtime partner-capacity realization and shift-free condition" if port_metadata is not None
                       else "raw image shift exceeds three-digit CIF code"),
            "coordinate_convention": "unwrapped row fractional vectors; bond = (f_j + shift - f_i) @ lattice",
            "lattice": np.asarray(lattice).tolist(),
            "atom_labels": labels,
            "atom_z": np.asarray(sample["atom_z"]).tolist(),
            "raw_frac": raw_frac.tolist(),
            "edge_index": edges.tolist(),
            "edge_shift_raw": np.asarray(sample["edge_shift"]).tolist(),
            "edge_bond_type": np.asarray(sample["edge_bond_type"]).tolist(),
            "edge_bond_type_known": np.asarray(sample["edge_bond_type_known"]).tolist(),
            "omitted_cif_edge_indices": omitted.tolist(),
        }
        if port_metadata is not None:
            payload["periodic_representation"] = periodic_representation
            payload["partner_ports"] = port_metadata
        with open(os.path.join(os.path.dirname(prefix), sidecar), "w") as handle:
            json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
            handle.write("\n")

    lines = _cell_block(name + "_P1", lattice) + ["_symmetry_Int_Tables_number 1", "loop_", "_symmetry_equiv_pos_as_xyz", "'x,y,z'"]
    lines += [
        "_sala_coordinate_convention unwrapped",
        f"_sala_periodic_bonds_complete {'no' if len(omitted) else 'yes'}",
        f"_sala_periodic_bonds_omitted {len(omitted)}",
    ]
    if sidecar:
 # Custom tags are machine-readable; comments also warn ordinary viewers.
        lines += [
            f"_sala_periodic_bonds_sidecar '{sidecar}'",
            (f"# {len(omitted)} bond rows exceed CIF image-code range." if len(omitted)
             else "# Bond images were realized from generated geometry and partner capacities."),
            f"# Complete exact periodic graph: {sidecar}",
        ]
    lines += ["loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_formal_charge", "_atom_site_attached_hydrogens"]
    for k, (lab, z, f) in enumerate(zip(labels, sample["atom_z"], raw_frac)):
        charge = str(int(sample["atom_formal_charge"][k])) if sample["atom_formal_charge_known"][k] else "."
        hydrogens = str(int(nh[k])) if nh_known[k] else "."
        lines.append(f"{lab} {el.symbol_of(int(z))} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f} {charge} {hydrogens}")
    included = np.flatnonzero(canonical & encodable)
    if len(included):
        lines += ["loop_", "_geom_bond_atom_site_label_1", "_geom_bond_atom_site_label_2", "_geom_bond_distance", "_geom_bond_site_symmetry_2", "_ccdc_geom_bond_type"]
        type_names = (".", "single", "double", "triple", "aromatic", "coordination", "delocalized", "quadruple", "ionic")
        for k in included:
            i, j = edges[:, k]
            shift = shifts[k]
            d = np.linalg.norm((raw_frac[j] + shift - raw_frac[i]) @ lattice)
            code = "1_" + "".join(str(int(5 + v)) for v in shift)
            kind = type_names[int(sample["edge_bond_type"][k])] if sample["edge_bond_type_known"][k] else "."
            lines.append(f"{labels[i]} {labels[j]} {d:.4f} {code} {kind}")
    with open(prefix + "_P1.cif", "w") as handle:
        handle.write("\n".join(lines) + "\n")
    return {
        "sidecar": sidecar,
        "omitted_bonds": len(omitted),
        "total_bonds": total_bonds,
        "exported_bonds": len(included),
        "bond_annotations_complete": len(omitted) == 0,
    }


def lattice_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Relative volume error (%) and Hencky shape error (SALA 1.0 metric)."""

    vp, vr = abs(np.linalg.det(pred)), abs(np.linalg.det(ref))
    gp = pred @ pred.T / vp ** (2 / 3)
    gr = ref @ ref.T / vr ** (2 / 3)
    w, v = np.linalg.eigh(gr)
    gr_inv_half = v @ np.diag(w**-0.5) @ v.T
    strain = np.linalg.eigvalsh(gr_inv_half @ gp @ gr_inv_half)
    e = 0.5 * np.log(np.clip(strain, 1e-12, None))
    return {"rel_volume_error_pct": abs(vp - vr) / vr * 100, "hencky_shape_error": float(np.sqrt(np.mean((e - e.mean()) ** 2)))}


def _partner_clash_count(sample, frac, lattice, *, connection_cutoff=8.0,
                         max_image_candidates=65536, max_radius_expansions=4):
    """Legacy severe-overlap radius with realized 1/2-hop image exclusions."""
    from prism.manifold.periodic_images import enumerate_pair_images

    realized, _ = _realize_partner_ports(
        with_unknown_features(sample), lattice, frac, cutoff=connection_cutoff,
        max_candidates=max_image_candidates, max_radius_expansions=max_radius_expansions,
    )
    n = len(realized["atom_z"])
    adjacency = [[] for _ in range(n)]
    excluded = set()
    for (src, dst), image in zip(realized["edge_index"].T, realized["edge_shift"]):
        src, dst, image = int(src), int(dst), tuple(map(int, image))
        adjacency[src].append((dst, image))
        excluded.add((src, dst, *image))
    for src, neighbors in enumerate(adjacency):
        for middle, first in neighbors:
            for dst, second in adjacency[middle]:
                excluded.add((src, dst, *(a + b for a, b in zip(first, second))))
    pairs = torch.triu_indices(n, n)
    with torch.no_grad():
        images = enumerate_pair_images(
            torch.as_tensor(frac[:n], dtype=torch.float32)[None],
            torch.as_tensor(lattice, dtype=torch.float32)[None],
            torch.zeros(pairs.shape[1], dtype=torch.long), pairs[0], pairs[1], 3.0,
            max_image_candidates=max_image_candidates,
        )
    radii = np.array([el.vdw_radius(el.symbol_of(int(z))) for z in realized["atom_z"]])
    count = 0
    for pair, image, distance in zip(images.pair_index.tolist(), images.image.tolist(), images.distance.tolist()):
        src, dst = int(pairs[0, pair]), int(pairs[1, pair])
        if src == dst and next((value for value in image if value), 0) <= 0:
            continue
        if (src, dst, *image) in excluded:
            continue
        if distance < max(0., radii[src] + radii[dst] - 2.):
            count += 1
    return count


def clash_count(sample: dict, frac: np.ndarray, lattice: np.ndarray, tolerance: float = 1.0, *,
                periodic_representation: str = "explicit_images", connection_cutoff: float = 8.0,
                max_image_candidates: int = 65536, max_radius_expansions: int = 4) -> int:
    """Non-bonded pairs closer than vdW_i + vdW_j - 2 Å (SALA 1.0 severe overlap)."""

    if periodic_representation == "partner_ports":
        return _partner_clash_count(sample, frac, lattice, connection_cutoff=connection_cutoff,
                                    max_image_candidates=max_image_candidates,
                                    max_radius_expansions=max_radius_expansions)
    if periodic_representation != "explicit_images":
        raise ValueError(f"unsupported periodic representation: {periodic_representation}")
    from prism.periodic.graph import periodic_pairs_array

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path

    n = len(sample["atom_z"])
    if sample["edge_index"].size:
        graph = coo_matrix((np.ones(sample["edge_index"].shape[1]), tuple(sample["edge_index"])), shape=(n, n)).tocsr()
        hops = shortest_path(graph, method="D", unweighted=True, directed=False)
    else:
        hops = np.full((n, n), np.inf)
    i, j, s, d = periodic_pairs_array(frac[:n], lattice, 3.0)
    bonded = {(int(a), int(b), *map(int, x)) for (a, b), x in zip(sample["edge_index"].T, sample["edge_shift"])}
    vdw = np.array([el.vdw_radius(el.symbol_of(int(z))) for z in sample["atom_z"]])
    count = 0
    for a, b, x, dist in zip(i, j, s, d):
        if (int(a), int(b), *map(int, x)) in bonded:
            continue
        if hops[a, b] <= 2:
            continue
        if dist < max(0.0, vdw[a] + vdw[b] - 2.0):
            count += 1
    return count


def generate(flow: ManifoldFlow, samples: list[dict], num_samples: int, steps: int, batch_size: int, device: str, seed: int, out: str, references: list[dict | None]):
    os.makedirs(out, exist_ok=True)
    summary = []
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    jobs = [(k, r) for k in range(len(samples)) for r in range(num_samples)]
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start : start + batch_size]
        batch = collate(
            [samples[k] for k, _ in chunk],
            compute_graph_mode=getattr(flow.model.cfg, "compute_geometry_mode", "legacy"),
            entity_features=(getattr(flow.model, "architecture", "") == "manifold_periodic"
                             or getattr(flow.model.cfg, "entity_attention", False)),
            periodic_port_features=getattr(flow.model.cfg, "periodic_representation", "") == "partner_ports",
        ).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            result = flow.sample(batch, steps=steps, generator=gen)
        lattice = result["lattice"].float().cpu().numpy()
        frac = result["frac"].float().cpu().numpy()
        rep = result["rep_frac"].float().cpu().numpy()
        orbit_batch = batch.orbit_batch.cpu().numpy()
        for b, (k, r) in enumerate(chunk):
            s = samples[k]
            name = f"{s['id'].replace(':', '_').replace('/', '_')}_s{r:03d}"
            geometry_options = dict(
                periodic_representation=getattr(flow.model.cfg, "periodic_representation", "explicit_images"),
                connection_cutoff=getattr(flow.model.cfg, "contact_cutoff", 8.0),
                max_image_candidates=getattr(flow.model.cfg, "max_image_candidates", 65536),
            )
            write_cifs(os.path.join(out, name), s, lattice[b], rep[orbit_batch == b], frac[b],
                       input_contract=getattr(flow.model.cfg, "input_contract", "legacy"), **geometry_options)
            entry = {"target": s["id"], "sample": r, "file": name + ".cif",
                     "clashes": clash_count(s, frac[b], lattice[b], **geometry_options)}
            if geometry_options["periodic_representation"] == "partner_ports":
                entry["clash_metric"] = "prism.partner-image-severe-clash.v1"
            if references[k] is not None:
                entry.update(lattice_metrics(lattice[b], references[k]))
            summary.append(entry)
    with open(os.path.join(out, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--index")
    parser.add_argument("--chemistry-features-manifest")
    parser.add_argument("--chemistry-features-sha256", default="")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--cif")
    parser.add_argument("--spec")
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args()

    flow = load_flow(args.ckpt, args.device, use_ema=not args.no_ema)
    samples, refs = [], []
    if args.index:
        if args.chemistry_features_manifest:
            features = dict(chemistry_features_manifest=args.chemistry_features_manifest,
                            chemistry_features_sha256=args.chemistry_features_sha256,
                            kekule_features_manifest=getattr(flow, "kekule_features_manifest", ""),
                            kekule_features_sha256=getattr(flow, "kekule_features_sha256", ""))
        else:
            config = {key: getattr(flow, key, "") for key in (
                "chemistry_features_manifest", "chemistry_features_sha256",
                "heldout_chemistry_features_manifest", "heldout_chemistry_features_sha256",
                "kekule_features_manifest", "kekule_features_sha256",
            )}
            features = chemistry_features_for_split(config, args.split, index_path=args.index)
        for sample, reference in index_conditions(args.index, args.split, args.limit, **features):
            samples.append(sample)
            refs.append(reference)
    if args.cif:
        from prism.periodic.cif_source import read_cif
        from prism.periodic.pipeline import PipelineConfig, process

        for raw in read_cif(args.cif, "user"):
            result = process(raw, PipelineConfig(detect_symmetry_for_p1=True))
            if result.record is None:
                raise SystemExit(f"cannot condition on {args.cif}: {result.reject} {result.detail}")
            from prism.manifold.condition import condition_from_record
            samples.append(condition_from_record(
                result.record, integer_bonds=getattr(flow.model, "architecture", "") == "manifold_periodic",
                input_contract=getattr(flow.model.cfg, "input_contract", "legacy"),
            ))
            refs.append(result.record["lattice"])
    if args.spec:
        import yaml

        from prism.manifold.condition import ComponentSpec, CrystalSpec, build_condition

        with open(args.spec) as handle:
            data = yaml.safe_load(handle)
        comps = []
        for values in data["components"]:
            values = dict(values)
            smiles = values.pop("smiles", None)
            comps.append(ComponentSpec.from_smiles(smiles, **values) if smiles is not None else ComponentSpec(**values))
        samples.append(build_condition(
            CrystalSpec(int(data["spacegroup"]), comps, category=data.get("category", "molecular_organic")),
            integer_bonds=getattr(flow.model, "architecture", "") == "manifold_periodic",
            input_contract=getattr(flow.model.cfg, "input_contract", "legacy"),
        ))
        refs.append(None)
    if not samples:
        raise SystemExit("give --index, --cif or --spec")
    summary = generate(flow, samples, args.num_samples, args.steps, args.batch_size, args.device, args.seed, args.out, refs)
    clash_free = np.mean([s["clashes"] == 0 for s in summary])
    msg = {"candidates": len(summary), "clash_free_fraction": float(clash_free)}
    with_ref = [s for s in summary if "rel_volume_error_pct" in s]
    if with_ref:
        msg["mean_rel_volume_error_pct"] = float(np.mean([s["rel_volume_error_pct"] for s in with_ref]))
        msg["mean_hencky_shape_error"] = float(np.mean([s["hencky_shape_error"] for s in with_ref]))
    print(json.dumps(msg, indent=1))


if __name__ == "__main__":
    main()
