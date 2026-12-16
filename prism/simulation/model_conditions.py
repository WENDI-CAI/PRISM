"""Audited model-only chemistry overlays over an immutable PXRD observation bank.

Bank records retain their original complete digest. A separate checked receipt
binds the new model condition, exclusions, membership and fresh flow contract.
No receipt/private provenance is inserted in model-visible batch caches.
"""
from __future__ import annotations
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import pickle
import numpy as np

SCHEMA = "prism.model-conditions"
MEMBERSHIP_PROTOCOL = "sha256-ordered-id-record-family-split-v1"
MODEL_CONTRACT = {
    "architecture": "manifold_periodic",
    "input_contract": "complete_identity_v1",
    "periodic_representation": "partner_ports",
    "flow_design": "manifold_velocity",
    "endpoint_objective": "supercell_endpoint",
    "lattice_prior_type": "volume_prior",
}
# Includes every physical input actually consumed by observation generation.
PHYSICAL_FIELDS = (
    "atom_z", "atom_nh", "atom_nh_known", "atom_frac", "lattice", "cell",
    "atom_orbit", "atom_op", "atom_shift", "ops_rot", "ops_trans",
    "orbit_rep_frac", "orbit_basis", "orbit_dof", "orbit_mult", "orbit_site_pg",
    "edge_index", "edge_shift", "atom_component", "component_dim",
    "h_frac", "h_mass",
)

def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def _path(root, descriptor):
    path = (root / descriptor["file"]).resolve()
    if root != path and root not in path.parents:
        raise ValueError("condition artifact escapes its receipt directory")
    return path

def _artifact(root, descriptor):
    path = _path(root, descriptor)
    if not path.is_file() or path.stat().st_size != descriptor["bytes"] or file_sha256(path) != descriptor["sha256"]:
        raise ValueError("model condition artifact checksum mismatch: " + str(path))
    return path

def entry_key(entry):
    return str(Path(entry["shard"]).resolve()), int(entry["item"]), str(entry["id"])

def membership_digest(entries, split):
    h = hashlib.sha256()
    for e in entries:
        row = (str(e["id"]), str(e["record_sha256"]), str(e["family_id"]), split)
        h.update((json.dumps(row, separators=(",", ":"), ensure_ascii=True) + "\n").encode())
    return h.hexdigest()

def validate_model_conditions(receipt_path, expected_sha256, *, index_path=None,
                              dataset_manifest_sha256=None, observation_bank_sha256=None):
    if not receipt_path or not expected_sha256:
        raise ValueError("model conditions require a receipt and SHA256")
    path = Path(receipt_path).expanduser().resolve()
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("model conditions receipt checksum mismatch")
    doc = json.loads(raw)
    if doc.get("schema") != SCHEMA or doc.get("status") != "verified":
        raise ValueError("unsupported/unverified model conditions receipt")
    if doc.get("model_contract") != MODEL_CONTRACT:
        raise ValueError("model conditions use an incompatible model/flow contract")
    root = path.parent
    for name in ("overlay_manifest", "exclusions", "selected_membership", "copy_inventory"):
        _artifact(root, doc[name])
    if index_path and file_sha256(Path(index_path).expanduser()) != doc["dataset"]["index_sha256"]:
        raise ValueError("model conditions belong to a different source index")
    if dataset_manifest_sha256 is not None and dataset_manifest_sha256 != doc["dataset"]["manifest_sha256"]:
        raise ValueError("model conditions belong to a different dataset")
    if observation_bank_sha256 is not None and observation_bank_sha256 != doc["bank_binding"]["manifest_sha256"]:
        raise ValueError("model conditions belong to a different observation bank")
    if doc["selected_membership"].get("protocol") != MEMBERSHIP_PROTOCOL:
        raise ValueError("unknown condition membership protocol")
    if doc.get("audit", {}).get("physical_fields_unchanged") is not True:
        raise ValueError("model conditions lack full physical identity validation")
 # Runtime-only paths remain outside the saved receipt and outside batches.
    return dict(doc, _receipt_path=str(path), _receipt_sha256=expected_sha256)

@lru_cache(maxsize=8)
def _exclusion_keys(path, sha):
    if file_sha256(path) != sha:
        raise ValueError("model exclusions changed after receipt validation")
    doc = json.loads(Path(path).read_text())
    keys = frozenset(entry_key(e) for e in doc["exclusions"])
    if len(keys) != len(doc["exclusions"]):
        raise ValueError("duplicate model condition exclusions")
    return keys

def filter_model_condition_entries(entries, receipt):
    root = Path(receipt["_receipt_path"]).parent
    d = receipt["exclusions"]
    excluded = _exclusion_keys(str(_path(root, d)), d["sha256"])
 # Resolve repeated shard spellings once per call. Do not cache between
 # calls: the working directory or a symlink target may have changed.
    canonical = {}
    selected = []
    for entry in entries:
        spelling = str(entry["shard"])
        shard = canonical.get(spelling)
        if shard is None:
            shard = str(Path(entry["shard"]).resolve())
            canonical[spelling] = shard
        if (shard, int(entry["item"]), str(entry["id"])) not in excluded:
            selected.append(entry)
    return selected

def validate_model_condition_membership(index_splits, receipt):
    root = Path(receipt["_receipt_path"]).parent
    expected = json.loads(_artifact(root, receipt["selected_membership"]).read_text())
    max_atoms = int(receipt["bank_binding"]["source_identity"]["max_atoms"])
    actual = {}
    for split in ("train", "val", "test"):
        eligible = [e for e in index_splits[split] if int(e["n_atoms"]) <= max_atoms]
        selected = filter_model_condition_entries(eligible, receipt)
        row = {"count": len(selected), "sha256": membership_digest(selected, split)}
        if row != expected["splits"][split]:
            raise ValueError("model conditions selected membership mismatch: " + split)
        actual[split] = row["count"]
    return actual

STANDARD_DIT_MODEL_CONTRACT = {
    "architecture": "standard_orbit_dit",
    "input_contract": "deterministic_chemistry",
    "periodic_representation": "partner_ports",
    "flow_design": "manifold_velocity",
    "endpoint_objective": "supercell_endpoint",
    "lattice_prior_type": "volume_prior",
}

def validate_model_condition_contract(config, receipt):
    from prism.simulation.runtime import STANDARD_DIT_CORE_VERSION
    actual = {key: config.get("model", {}).get(key) for key in
              ("architecture", "input_contract", "periodic_representation")}
    actual.update({key: config.get("flow", {}).get(key) for key in
                   ("flow_design", "endpoint_objective", "lattice_prior_type")})
    expected = (
        STANDARD_DIT_MODEL_CONTRACT
        if config.get("core_version") == STANDARD_DIT_CORE_VERSION
        else receipt["model_contract"]
    )
    if actual != expected:
        raise ValueError("model/flow differs from the audited condition contract")

def verify_physical_identity(before, after):
    for name in PHYSICAL_FIELDS:
        if name not in before and name not in after:
            continue
        if name not in before or name not in after or not np.array_equal(before[name], after[name]):
            raise ValueError("model overlay changed observation physical input: " + name)

def apply_overlay_value(record, value):
    from prism.crystal_data.chemistry_kekule import chemical_graph_digest, ACTIVE_TYPES, KekuleError
    if value["id"] != record["id"] or value["chemical_graph_sha256"] != chemical_graph_digest(record):
        raise ValueError("model overlay record identity/graph mismatch")
    if value["status"] != "converted":
        raise KekuleError(value.get("reason", "unconverted"), id=record["id"])
    out = dict(record)
    out["edge_bond_type"] = np.asarray(record["edge_bond_type"]).copy()
    indices, values = np.asarray(value["edge_index"]), np.asarray(value["edge_value"])
    if indices.ndim != 1 or values.shape != indices.shape or len(np.unique(indices)) != len(indices):
        raise ValueError("invalid/duplicate overlay edge indices")
    if np.any(indices < 0) or np.any(indices >= out["edge_bond_type"].size):
        raise ValueError("model overlay edge index out of bounds")
    out["edge_bond_type"][indices] = values
    if "charge_index" in value:
        before = np.asarray(record["atom_formal_charge"])
        ci, cv = np.asarray(value["charge_index"]), np.asarray(value["charge_value"])
        if ci.ndim != 1 or cv.shape != ci.shape or len(np.unique(ci)) != len(ci):
            raise ValueError("invalid/duplicate overlay charge indices")
        if np.any(ci < 0) or np.any(ci >= before.size):
            raise ValueError("model overlay charge index out of bounds")
        out["atom_formal_charge"] = before.copy()
        out["atom_formal_charge"][ci] = cv
        if int(out["atom_formal_charge"].sum()) != int(before.sum()):
            raise ValueError("model overlay changed total formal charge")
        if "atom_formal_charge_source" in out:
            out["atom_formal_charge_source"] = np.asarray(out["atom_formal_charge_source"]).copy()
            out["atom_formal_charge_source"][ci] = 4
        out["kekule_representation"] = value.get("audit", {})
    if np.isin(out["edge_bond_type"], ACTIVE_TYPES).any():
        raise ValueError("model overlay left aromatic/delocalized bonds")
    verify_physical_identity(record, out)
    return out

class ModelConditionStore:
    def __init__(self, receipt_path, expected_sha256, cache_size=8):
        self.receipt = validate_model_conditions(receipt_path, expected_sha256)
        self.root = Path(self.receipt["_receipt_path"]).parent
        self.manifest = json.loads(_artifact(self.root, self.receipt["overlay_manifest"]).read_text())
        self.rows = {str(Path(row["target_shard"]).resolve()): row for row in self.manifest["shards"]}
        self.cache = OrderedDict()
        self.cache_size = max(1, int(cache_size))
        excluded = self.receipt["exclusions"]
        self.excluded = _exclusion_keys(str(_path(self.root, excluded)), excluded["sha256"])

    def enrich(self, record, entry):
        from prism.crystal_data.chemistry_kekule import ACTIVE_TYPES
        if str(record.get("id")) != str(entry["id"]):
            raise ValueError("model condition record/index ID mismatch")
        if entry_key(entry) in self.excluded:
            raise ValueError("excluded condition reached model dataset: " + str(entry["id"]))
 # No conversion needed for already integral chemistry.
        if not np.isin(record["edge_bond_type"], ACTIVE_TYPES).any():
            return record
        shard = str(Path(entry["shard"]).resolve())
        row = self.rows.get(shard)
        if row is None:
            raise ValueError("missing model condition shard: " + shard)
        if shard not in self.cache:
            self.cache[shard] = pickle.loads(_artifact(self.root, row["payload"]).read_bytes())
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(shard)
        source_item = row.get("target_item_to_source_item", {}).get(str(entry["item"]), entry["item"])
        value = self.cache[shard].get(int(source_item))
        if value is None:
            raise ValueError("missing model overlay record: " + str(entry["id"]))
        return apply_overlay_value(record, value)
