"""Deterministic integral bond representation on a periodic voltage graph.

Only aromatic/delocalized (enum 4/6) labels change to single/double (1/2).
Coordinates, atom identity, connectivity, image shifts, charge and H are fixed.
A failed valence constraint is an explicit error, never an arbitrary single bond.
Kekule labels are a resonance representative; positional Wyckoff symmetry stays
exact even where a localized resonance form does not have all point symmetries.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from collections import OrderedDict
from pathlib import Path

import networkx as nx
import numpy as np

SCHEMA = "prism.kekule-representation"
ALGORITHM = "periodic_fixed_identity_kekule_v1"
ACTIVE_TYPES = (4, 6)
# Local closed-shell covalent valences. Coordination/ionic edges contribute zero.
VALENCES = {
    5: {0: (3,), -1: (4,)},
    6: {0: (4,), -1: (3,), 1: (3,)},
    7: {0: (3,), -1: (2,), 1: (4,)},
    8: {0: (2,), -1: (1,), 1: (3,)},
    14: {0: (4,), -1: (3,), 1: (3,)},
    15: {0: (3, 5), -1: (6,), 1: (4,)},
    16: {0: (2, 4, 6), -1: (1,), 1: (3,)},
    33: {0: (3, 5), -1: (6,), 1: (4,)},
    34: {0: (2, 4, 6), -1: (1,), 1: (3,)},
    52: {0: (2, 4, 6), -1: (1,), 1: (3,)},
}


class KekuleError(ValueError):
    def __init__(self, reason, **details):
        self.reason = reason
        self.details = details
        super().__init__(
            reason + (": " + json.dumps(details, sort_keys=True) if details else "")
        )


def chemical_graph_digest(record):
    """Bind the overlay to exact preconversion labels and periodic topology."""
    h = hashlib.sha256()
    for key in (
        "atom_z",
        "atom_formal_charge",
        "atom_formal_charge_known",
        "atom_nh",
        "atom_nh_known",
        "edge_index",
        "edge_shift",
        "edge_bond_type",
        "edge_bond_type_known",
    ):
        arr = np.ascontiguousarray(record[key])
        h.update(
            key.encode()
            + arr.dtype.str.encode()
            + repr(arr.shape).encode()
            + arr.tobytes()
        )
    return h.hexdigest()


def physical_edges(record):
    """Sorted reverse-pair physical edges, preserving parallel images/self edges."""
    edge = np.asarray(record["edge_index"])
    shift = np.asarray(record["edge_shift"])
    if edge.ndim != 2 or edge.shape[0] != 2 or shift.shape != (edge.shape[1], 3):
        raise KekuleError("invalid_edge_shape")
    if not np.isfinite(shift).all() or not np.equal(shift, np.round(shift)).all():
        raise KekuleError("noninteger_image_shift")
    keys = {}
    for k, ((i, j), s) in enumerate(zip(edge.T, shift)):
        key = (int(i), int(j), *map(int, s))
        if key in keys:
            raise KekuleError("duplicate_image_edge", edge=key)
        keys[key] = k
    bonds = []
    types = np.asarray(record["edge_bond_type"])
    for key in sorted(keys):
        i, j, *s = key
        rev = (j, i, *[-v for v in s])
        if rev not in keys:
            raise KekuleError("missing_reverse_image_edge", edge=key)
        if key == rev:
            raise KekuleError("zero_image_self_edge", edge=key)
        if key < rev:
            a, b = keys[key], keys[rev]
            if types[a] != types[b]:
                raise KekuleError("reverse_bond_type_conflict", edge=key)
            bonds.append((key, a, b))
    return bonds


def _binary_assignment(endpoints, options, keys):
    """Exact degree-constrained binary edge choice, no finite-molecule assumption."""
    nodes = sorted(options)
 # Most aromatic/delocalized chemistry is an ordinary matching problem.
    if all(len(options[i]) == 1 and options[i][0] in (0, 1) for i in nodes):
        required = {i for i in nodes if options[i][0] == 1}
        graph = nx.Graph()
        graph.add_nodes_from(sorted(required))
        edge_for_pair = {}
        for k, (i, j) in enumerate(endpoints):
            if i == j or i not in required or j not in required:
                continue
            pair = (min(i, j), max(i, j))
            if pair not in edge_for_pair:
                edge_for_pair[pair] = k
                graph.add_edge(*pair, weight=-k)
        if nx.is_bipartite(graph):
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import maximum_bipartite_matching

            color = nx.algorithms.bipartite.color(graph)
            left = sorted(i for i in graph if color[i] == 0)
            right = sorted(i for i in graph if color[i] == 1)
            li = {v: k for k, v in enumerate(left)}
            ri = {v: k for k, v in enumerate(right)}
            rr = []
            cc = []
            for i, j in graph.edges:
                if i not in li:
                    i, j = j, i
                rr.append(li[i])
                cc.append(ri[j])
            matrix = csr_matrix(
                (np.ones(len(rr)), (rr, cc)), shape=(len(left), len(right))
            )
            match = maximum_bipartite_matching(matrix, perm_type="column")
            matching = {(left[k], right[v]) for k, v in enumerate(match) if v >= 0}
        else:
            matching = nx.max_weight_matching(
                graph, maxcardinality=True, weight="weight"
            )
        if len(matching) * 2 != len(required):
            raise KekuleError(
                "no_periodic_kekule_matching",
                required_atoms=len(required),
                matched_atoms=2 * len(matching),
            )
        chosen = np.zeros(len(endpoints), dtype=np.int8)
        for i, j in matching:
            chosen[edge_for_pair[min(i, j), max(i, j)]] = 1
        return chosen, "matching"
 # Rare hypervalent/multidegree cases: exact bounded integer feasibility.
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_array

    count = len(endpoints)
    option_vars = [(i, v) for i in nodes for v in options[i]]
    ni = {i: k for k, i in enumerate(nodes)}
    a = np.zeros((2 * len(nodes), count + len(option_vars)))
    for k, (i, j) in enumerate(endpoints):
        a[ni[i], k] += 1
        a[ni[j], k] += 1
    for k, (i, v) in enumerate(option_vars):
        a[ni[i], count + k] = -v
        a[len(nodes) + ni[i], count + k] = 1
    target = np.r_[np.zeros(len(nodes)), np.ones(len(nodes))]
    cost = np.r_[
        np.arange(1, count + 1, dtype=float) / max(count, 1), np.zeros(len(option_vars))
    ]
    result = milp(
        cost,
        integrality=np.ones(len(cost)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(csc_array(a), target, target),
        options={"time_limit": 2.0, "mip_rel_gap": 0.0},
    )
    if result.x is None or not result.success:
        raise KekuleError(
            "no_periodic_valence_assignment", solver_status=int(result.status)
        )
    x = np.rint(result.x[:count]).astype(np.int8)
    return x, "integer_feasibility"


def kekulize_record(record):
    """Return a shallow copy plus audit; input arrays and all fixed labels stay intact."""
    types = np.asarray(record["edge_bond_type"])
    active = np.isin(types, ACTIVE_TYPES)
    if not active.any():
        return dict(record), {"status": "unchanged", "changed_edges": 0}
    if not np.asarray(record["edge_bond_type_known"]).all():
        raise KekuleError("unknown_bonds_in_active_record")
    bonds = physical_edges(record)
    targets = [(key, a, b) for key, a, b in bonds if types[a] in ACTIVE_TYPES]
    endpoints = [(key[0], key[1]) for key, a, b in targets]
    vertices = sorted({i for ij in endpoints for i in ij})
    z = np.asarray(record["atom_z"])
    q = np.asarray(record["atom_formal_charge"])
    nh = np.asarray(record["atom_nh"])
    if not np.asarray(record["atom_formal_charge_known"])[vertices].all():
        raise KekuleError("unknown_charge_on_active_atom")
    if not np.asarray(record["atom_nh_known"])[vertices].all():
        raise KekuleError("unknown_h_on_active_atom")
    edge = np.asarray(record["edge_index"])
    orders = np.choose(types, [0, 1, 2, 3, 1, 0, 1, 4, 0])
    base = nh.astype(float) + np.bincount(edge[0], weights=orders, minlength=len(z))
    active_degree = np.bincount(edge[0, active], minlength=len(z))
    options = {}
    failures = []
    for i in vertices:
        allowed = VALENCES.get(int(z[i]), {}).get(int(q[i]), ())
        needs = tuple(
            sorted(
                {
                    int(v - base[i])
                    for v in allowed
                    if v >= base[i]
                    and v - base[i] <= active_degree[i]
                    and int(v - base[i]) == v - base[i]
                }
            )
        )
        if not needs:
            failures.append(
                {
                    "atom": int(i),
                    "z": int(z[i]),
                    "q": int(q[i]),
                    "h": int(nh[i]),
                    "base_valence": float(base[i]),
                    "active_degree": int(active_degree[i]),
                }
            )
        options[i] = needs
    if failures:
        raise KekuleError(
            "fixed_identity_valence_incompatible",
            atoms=failures[:12],
            count=len(failures),
        )
    choice, solver = _binary_assignment(endpoints, options, [x[0] for x in targets])
 # Independent exact arithmetic check includes self-image multiplicity twice.
    actual = {i: 0 for i in vertices}
    for (i, j), value in zip(endpoints, choice):
        actual[i] += int(value)
        actual[j] += int(value)
    if any(actual[i] not in options[i] for i in vertices):
        raise AssertionError("Kekule degree postcondition")
    converted = types.copy()
    for (_, a, b), selected in zip(targets, choice):
        converted[a] = converted[b] = 1 + int(selected)
    if np.isin(converted, ACTIVE_TYPES).any():
        raise AssertionError("Kekule conversion left fractional/aromatic labels")
    out = dict(record)
    out["edge_bond_type"] = converted
    return out, {
        "status": "converted",
        "algorithm": ALGORITHM,
        "solver": solver,
        "changed_edges": int(active.sum()),
        "aromatic_edges": int((types == 4).sum()),
        "delocalized_edges": int((types == 6).sum()),
        "double_edges": int(choice.sum() * 2),
        "active_atoms": len(vertices),
    }


class KekuleFeatureStore:
    """Read-only sparse representation overlay on already enriched records."""

    def __init__(
        self,
        manifest_path,
        expected_sha256="",
        *,
        chemistry_manifest_sha256="",
        cache_size=8,
    ):
        self.path = Path(manifest_path).resolve()
        raw = self.path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        if expected_sha256 and expected_sha256 != self.manifest_sha256:
            raise ValueError("Kekule manifest checksum mismatch")
        self.manifest = json.loads(raw)
        if (
            self.manifest.get("schema") != SCHEMA
            or self.manifest.get("status") != "complete"
        ):
            raise ValueError("incomplete/unsupported Kekule manifest")
        if (
            chemistry_manifest_sha256
            and self.manifest.get("chemistry_manifest_sha256")
            != chemistry_manifest_sha256
        ):
            raise ValueError("Kekule overlay chemistry parent mismatch")
        self.shards = {row["record_shard"]: row for row in self.manifest["shards"]}
        self.cache = OrderedDict()
        self.cache_size = max(1, int(cache_size))

    def enrich(self, record, shard, item):
        if not np.isin(record["edge_bond_type"], ACTIVE_TYPES).any():
            return record
        shard = str(Path(shard).resolve())
        row = self.shards.get(shard)
        if row is None:
            raise KekuleError("unconverted_aromatic_record", id=record["id"])
        if shard not in self.cache:
            path = self.path.parent / row["overlay_shard"]
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["overlay_shard_sha256"]:
                raise ValueError("Kekule overlay shard checksum mismatch")
            self.cache[shard] = pickle.loads(raw)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(shard)
        value = self.cache[shard].get(int(item))
        if value is None:
            raise KekuleError("unconverted_aromatic_record", id=record["id"])
        if value["id"] != record["id"] or value[
            "chemical_graph_sha256"
        ] != chemical_graph_digest(record):
            raise ValueError("Kekule overlay record identity/graph mismatch")
        if value["status"] != "converted":
            raise KekuleError(value["reason"], id=record["id"])
        out = dict(record)
        out["edge_bond_type"] = np.asarray(record["edge_bond_type"]).copy()
        idx = value["edge_index"]
        out["edge_bond_type"][idx] = value["edge_value"]
        if "charge_index" in value:
            before = np.asarray(record["atom_formal_charge"])
            out["atom_formal_charge"] = before.copy()
            out["atom_formal_charge"][value["charge_index"]] = value["charge_value"]
            if int(out["atom_formal_charge"].sum()) != int(before.sum()):
                raise ValueError("Kekule overlay changed total formal charge")
            if "atom_formal_charge_source" in out:
                out["atom_formal_charge_source"] = np.asarray(
                    out["atom_formal_charge_source"]
                ).copy()
                out["atom_formal_charge_source"][value["charge_index"]] = 4
            out["kekule_representation"] = value.get("audit", {})
        if np.isin(out["edge_bond_type"], ACTIVE_TYPES).any():
            raise ValueError("incomplete Kekule overlay")
        return out


__all__ = [
    "KekuleError",
    "KekuleFeatureStore",
    "kekulize_record",
    "chemical_graph_digest",
    "physical_edges",
    "SCHEMA",
    "ALGORITHM",
]
