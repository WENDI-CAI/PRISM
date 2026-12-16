"""Split-specific chemical labels without changing the training data contract.

Heldout overlays are independently audited. Their identity affects validation
and checkpoint selection, while the training labels and fitted prior stay bound
to the original index.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from prism.periodic.chemical_features import APPROXIMATE_SCHEMA, sha256

IMMUTABILITY_FIELDS = (
    "training_features_unchanged",
    "raw_records_unchanged",
    "split_membership_unchanged",
)


def _read_bound_json(path, expected, label):
    if not path or not expected:
        raise ValueError(f"{label} requires a manifest path and SHA256")
    path = Path(path).expanduser()
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"{label} checksum mismatch")
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def resolve_heldout_chemistry(config: Mapping, *, index_path=None) -> dict | None:
    """Validate an optional heldout overlay against the exact training assets."""
    path = config.get("heldout_chemistry_features_manifest", "")
    digest = config.get("heldout_chemistry_features_sha256", "")
    if not path and not digest:
        return None
    manifest = _read_bound_json(path, digest, "heldout chemistry")
    if manifest.get("schema") != APPROXIMATE_SCHEMA or manifest.get("status") != "complete":
        raise ValueError("heldout chemistry requires a complete feature manifest")
    overlay = manifest.get("heldout_chemistry", {})
    if (not isinstance(overlay, dict)
            or overlay.get("schema") != "prism.heldout-chemistry-overlay"
            or overlay.get("splits") not in (["val", "test"], ["test", "val"])):
        raise ValueError("heldout chemistry overlay must declare exactly val and test")
    if overlay.get("complete") is not True or any(
        overlay.get(key) is not True for key in IMMUTABILITY_FIELDS
    ):
        raise ValueError("heldout chemistry overlay lacks complete immutable training bindings")

    parent_path = config.get("chemistry_features_manifest", "")
    parent_digest = config.get("chemistry_features_sha256", "")
    parent = _read_bound_json(parent_path, parent_digest, "training chemistry")
    if overlay.get("parent_training_manifest_sha256") != parent_digest:
        raise ValueError("heldout chemistry belongs to a different training manifest")
    _read_bound_json(
        overlay.get("parent_training_manifest_path"),
        overlay["parent_training_manifest_sha256"],
        "heldout parent training chemistry",
    )

    index_path = index_path or config.get("index")
    if not index_path:
        raise ValueError("heldout chemistry requires the training index")
    index_hashes = {}

    def index_hash(path):
        if not path:
            raise ValueError("heldout chemistry index path is missing")
        path = str(Path(path).expanduser().resolve())
        if path not in index_hashes:
            index_hashes[path] = sha256(path)
        return index_hashes[path]

    expected_index = index_hash(index_path)
    if any(value != expected_index for value in (
        manifest.get("index_sha256"), parent.get("index_sha256"),
        overlay.get("parent_index_sha256"),
        index_hash(manifest.get("index_path")),
        index_hash(overlay.get("parent_index_path")),
    )):
        raise ValueError("heldout chemistry belongs to a different dataset index")
    audit = _read_bound_json(
        overlay.get("audit_path"), overlay.get("audit_sha256"), "heldout chemistry audit",
    )
    if (audit.get("schema") != "prism.heldout-chemistry-integrity"
            or audit.get("status") != "verified"
            or not isinstance(audit.get("coverage"), dict)
            or audit["coverage"].get("complete") is not True
            or any(audit.get(key) is not True for key in IMMUTABILITY_FIELDS)):
        raise ValueError("heldout chemistry requires a verified complete immutability audit")
    return manifest


def chemistry_features_for_split(config: Mapping, split: str, *, index_path=None) -> dict:
    """Use the overlay only for val/test; legacy checkpoints retain their labels."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown chemistry split: {split}")
    prefix = ""
    if split in ("val", "test") and resolve_heldout_chemistry(config, index_path=index_path) is not None:
        prefix = "heldout_"
    result = {
        key: config.get(prefix + key, "")
        for key in ("chemistry_features_manifest", "chemistry_features_sha256")
    }
    if config.get("kekule_features_manifest") or config.get("kekule_features_sha256"):
        resolve_kekule_features(config, index_path=index_path)
        result.update({key: config.get(key, "") for key in (
            "kekule_features_manifest", "kekule_features_sha256",
        )})
    return result


def resolve_kekule_features(config: Mapping, *, index_path=None) -> dict | None:
    """Bind the integer-bond representation to the exact chemical labels/index."""
    path = config.get("kekule_features_manifest", "")
    digest = config.get("kekule_features_sha256", "")
    required = config.get("model", {}).get("architecture") == "manifold_periodic"
    if not path and not digest:
        if required:
            raise ValueError("manifold_periodic requires a verified Kekule representation manifest")
        return None
    _read_bound_json(path, digest, "Kekule representation")
    from prism.crystal_data.chemistry_kekule import KekuleFeatureStore
    store = KekuleFeatureStore(
        path, digest,
        chemistry_manifest_sha256=config.get("chemistry_features_sha256", ""),
    )
    index = index_path or config.get("index")
    if index and store.manifest.get("index_sha256") != sha256(Path(index).expanduser()):
        raise ValueError("Kekule representation belongs to a different dataset index")
    return store.manifest
