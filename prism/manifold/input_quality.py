"""Explicit, content-bound input exclusions before structure sampling.

Records stay in the immutable source index. Rejected conditions remain visible
in a manifest; training never catches data errors and randomly skips batches.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

SCHEMA = "prism.input-exclusions"


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).expanduser().open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=8192)
def _canonical_shard(path):
    return str(Path(path).expanduser().resolve())


def entry_key(entry):
    return _canonical_shard(str(entry["shard"])), int(entry["item"]), str(entry["id"])


def load_exclusions(
    path, expected_sha256, *, index=None, chemistry_sha256="", kekule_sha256=""
):
    if not path or not expected_sha256:
        raise ValueError("input exclusions require a manifest and SHA256")
    payload = Path(path).expanduser().read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("input exclusions checksum mismatch")
    manifest = json.loads(payload)
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "verified":
        raise ValueError("unsupported or unverified input exclusions")
    if index and manifest.get("index_sha256") != file_sha256(index):
        raise ValueError("input exclusions belong to a different index")
    if (
        chemistry_sha256
        and manifest.get("chemistry_manifest_sha256") != chemistry_sha256
    ):
        raise ValueError("input exclusions belong to different chemistry")
    if kekule_sha256 and manifest.get("kekule_manifest_sha256") != kekule_sha256:
        raise ValueError("input exclusions belong to a different Kekule representation")
    keys = {entry_key(e) for e in manifest["exclusions"]}
    if len(keys) != len(manifest["exclusions"]):
        raise ValueError("duplicate input exclusion entries")
    return manifest, keys


def exclusions_for_config(config):
    path = config.get("input_exclusions_manifest", "")
    digest = config.get("input_exclusions_sha256", "")
    if not path and not digest:
        return None, set()
    return load_exclusions(
        path,
        digest,
        index=config.get("index"),
        chemistry_sha256=config.get("chemistry_features_sha256", ""),
        kekule_sha256=config.get("kekule_features_sha256", ""),
    )
