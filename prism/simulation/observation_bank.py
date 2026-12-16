"""Immutable, stratified public-observation banks for supervised PXRD training.

Banks contain four FP32 public channels, never candidate feedback or truth HKLs.
Each regime has a finite view pool; the selector retains the online curriculum's
regime probabilities, not the exact historical CUDA RNG trajectory. Validation
and test use their own fixed mature-distribution observation for every record.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from threading import RLock
import hashlib
import json
import math
import os
import tempfile

import numpy as np
import torch
from torch import Tensor

from .contracts import GridSpec, SIMULATION_VERSION, Q_ADAPTER_VERSION
from .sampling import REGIMES, _regime_weights

BANK_VERSION = "pxrd.public-observation-bank.v1"
SELECTION_SEED_PROTOCOL = "sha256-bank-epoch-step-occurrence-record-regime-view-v1"
_DRAFT_SCHEMA = "pxrd.observation-bank-draft.v1"
_RECEIPT_SCHEMA = "pxrd.observation-bank-shard.v1"
_SEAL = object()


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()



def simulation_physics_document(simulation):
    """Canonical physical settings; execution-only cache sizes/paths are excluded.

 Instrument algorithms/options, all Q/support/chunk budgets, seeds, regime
 weights and high-fidelity settings remain bound. Worker counts/devices are
 external execution arguments and are not SimulationConfig fields.
 """
    from .engine import resolve_config
    config = asdict(resolve_config(simulation))
    for name in ("bragg_cache_bytes", "bragg_cache_entries", "replay_root", "replay_catalog"):
        config.pop(name, None)
    return {"schema": "pxrd.simulation-physics-fingerprint.v1", "config": config}


def simulation_physics_fingerprint(simulation):
    return hashlib.sha256(_json_bytes(simulation_physics_document(simulation))).hexdigest()


def _sha_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path(root, relative):
    root = Path(root).resolve()
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("bank paths must be relative and stay inside their bank")
    resolved = (root / value).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError("bank path escapes through a symlink")
    return resolved


def _publish(root, relative, write):
    """Publish a complete file without replacing an existing immutable file."""
    destination = _path(root, relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        digest = _sha_file(temporary)
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if _sha_file(destination) != digest:
                raise FileExistsError("refusing to overwrite different bank content: " + str(destination))
        return {"file": str(Path(relative)), "sha256": digest, "bytes": destination.stat().st_size}
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_json(path):
    with open(path) as handle:
        return json.load(handle)


def _record(record, split):
    result = {name: record[name] for name in ("id", "record_sha256", "family_id", "split")}
    if "cohort_id" in record:
        result["cohort_id"] = record["cohort_id"]
    if result["split"] != split or split not in ("train", "val", "test"):
        raise ValueError("record split differs from its bank partition")
    if any(not isinstance(value, str) or not value for value in result.values()):
        raise ValueError("bank records require nonempty string identities")
    if len(result["record_sha256"]) != 64 or any(c not in "0123456789abcdef" for c in result["record_sha256"]):
        raise ValueError("invalid record SHA256")
    return result


def _validate_spec(spec):
    spec = json.loads(_json_bytes(spec))
    required = {"identity", "seed", "regime_weights", "curriculum_steps", "train_views", "fixed_views", "grid", "partner_policy"}
    if required - spec.keys():
        raise ValueError("incomplete bank specification: " + str(sorted(required - spec.keys())))
    if not isinstance(spec["identity"], dict) or not spec["identity"]:
        raise ValueError("bank must bind source/configuration identity")
    if spec.get("coverage", {}).get("scope", "full") not in ("full", "all_eligible", "pilot"):
        raise ValueError("bank coverage must explicitly be full or pilot")
    if not isinstance(spec["partner_policy"], dict) or not spec["partner_policy"]:
        raise ValueError("bank must declare its frozen phase-partner policy")
    for name in ("seed", "curriculum_steps"):
        if not isinstance(spec[name], int) or isinstance(spec[name], bool) or spec[name] < 0:
            raise ValueError("bank seed and curriculum_steps must be nonnegative integers")
    if set(spec["train_views"]) != set(REGIMES) or any(
        not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in spec["train_views"].values()
    ):
        raise ValueError("every training regime must have at least one complete view")
    if spec["fixed_views"] != {"val": 1, "test": 1}:
        raise ValueError("validation and test each require one independent fixed view")
    grid = spec["grid"]
    if grid != {"q_min": .05, "q_max": 4.6, "n_bins": 8192, "channels": 4}:
        raise ValueError("bank public grid must be four channels on the exact 8192-bin grid")
    _regime_weights(SimpleNamespace(regime_weights=spec["regime_weights"], curriculum_steps=spec["curriculum_steps"]), 0, False)
    return spec


def create_bank_draft(root, *, spec, records):
    """Initialize a bank; identical interrupted/repeated initialization is safe.

 Records remain in source-index order. Producers may shard contiguous rows by
 original source shard, without creating one file per structure.
 """
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    spec = _validate_spec(spec)
    if set(records) != {"train", "val", "test"}:
        raise ValueError("all three dataset partitions must be explicitly supplied")
    descriptors = {}
    seen_ids, families = set(), {}
    for split in ("train", "val", "test"):
        count = [0]
        def write(handle, split=split):
            for value in records[split]:
                row = _record(value, split)
                if row["id"] in seen_ids:
                    raise ValueError("duplicate record ID across observation-bank partitions")
                seen_ids.add(row["id"])
                seen = families.setdefault(row["family_id"], set())
                if seen and split not in seen and (split == "train" or "train" in seen):
                    raise ValueError("phase family crosses train/holdout boundary")
                seen.add(split)
                handle.write(_json_bytes(row))
                count[0] += 1
        item = _publish(root, f"records/{split}.jsonl", write)
        descriptors[split] = dict(item, count=count[0])
    draft = {"schema": _DRAFT_SCHEMA, "bank_version": BANK_VERSION, "status": "draft",
             "simulation_version": SIMULATION_VERSION, "q_adapter_version": Q_ADAPTER_VERSION,
             "selection_seed_protocol": SELECTION_SEED_PROTOCOL, "spec": spec, "records": descriptors}
    _publish(root, "draft.json", lambda handle: handle.write(_json_bytes(draft)))
    return draft


def _draft(root):
    path = _path(root, "draft.json")
    stat = path.stat()
    return _cached_draft(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=12)
def _cached_draft(path, modified, size):
    value = _read_json(path)
    if (value.get("schema") != _DRAFT_SCHEMA or value.get("bank_version") != BANK_VERSION
            or value.get("status") != "draft" or value.get("simulation_version") != SIMULATION_VERSION
            or value.get("q_adapter_version") != Q_ADAPTER_VERSION
            or value.get("selection_seed_protocol") != SELECTION_SEED_PROTOCOL):
        raise ValueError("unsupported observation-bank draft")
    _validate_spec(value["spec"])
    return value


@lru_cache(maxsize=12)
def _records(root_string, split, digest):
    root = Path(root_string)
    path = _path(root, f"records/{split}.jsonl")
    h = hashlib.sha256()
    rows, lookup = [], {}
    with open(path, "rb") as handle:
        for line in handle:
            h.update(line)
            row = _record(json.loads(line), split)
            if row["id"] in lookup:
                raise ValueError("duplicate record ID in bank ledger")
            lookup[row["id"]] = len(rows)
            rows.append((row["id"], row["record_sha256"], row["family_id"], split))
    if h.hexdigest() != digest:
        raise ValueError("bank record ledger checksum changed")
    return tuple(rows), lookup


def _slot(spec, split, regime, view):
    if not isinstance(view, int) or isinstance(view, bool):
        raise ValueError("bank view index must be an integer")
    if split == "train":
        if regime not in REGIMES or not 0 <= view < spec["train_views"][regime]:
            raise ValueError("unknown training regime/view")
    elif split in ("val", "test"):
        if regime != "fixed" or view != 0:
            raise ValueError("holdout observations must use their fixed split-specific view")
    else:
        raise ValueError("unknown bank split")
    return (split, regime, view)


def _numpy(value, dtype):
    if isinstance(value, Tensor):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(value, dtype=dtype)


def _validate_channels(channels, scales, count):
    if channels.shape != (count, 4, 8192) or channels.dtype != np.float32:
        raise ValueError("bank channels must be float32 [B,4,8192]")
    if scales.shape != (count,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("bank public scales must be positive finite values")
    if not np.isfinite(channels).all():
        raise ValueError("nonfinite bank public channels")
    fractions = channels[:, 1:]
    if np.any((fractions < 0) | (fractions > 1)) or np.any(channels[:, 1] + channels[:, 2] > channels[:, 3] + 1.e-5):
        raise ValueError("invalid public observation fractions")


def _file_descriptor(root, descriptor, *, verify):
    path = _path(root, descriptor["file"])
    if not path.is_file() or path.stat().st_size != descriptor["bytes"]:
        raise ValueError("missing or truncated observation-bank file: " + str(path))
    if verify and _sha_file(path) != descriptor["sha256"]:
        raise ValueError("observation-bank file checksum changed: " + str(path))
    return path


def _check_receipt(root, receipt, *, verify):
    if receipt.get("schema") != _RECEIPT_SCHEMA or receipt.get("bank_version") != BANK_VERSION:
        raise ValueError("unsupported observation-bank shard receipt")
    for name in ("channels", "public_scales", "provenance"):
        _file_descriptor(root, receipt[name], verify=verify)
    return receipt



_COHORT_CACHE = OrderedDict()


def _cohort_info(root, draft):
    policy = draft["spec"]["partner_policy"]
    if not policy.get("cohorts"):
        return None
    key = (str(Path(root).resolve()), id(draft))
    if key not in _COHORT_CACHE:
        pools = {}
        for cohort in policy["cohorts"]:
            cid, split = cohort["id"], cohort["split"]
            if cid in pools or split not in ("train", "val", "test"):
                raise ValueError("invalid/duplicate phase cohort")
            pool = {}
            for item in cohort["pool"]:
                item = _record(item, split)
                identity = (item["id"], item["record_sha256"], item["family_id"], split)
                if item["id"] in pool:
                    raise ValueError("duplicate phase-pool record")
                pool[item["id"]] = identity
            pools[cid] = (split, pool)
        membership = {}
        for split in ("train", "val", "test"):
            with open(_path(root, draft["records"][split]["file"])) as handle:
                for line in handle:
                    row = json.loads(line)
                    cid = row.get("cohort_id")
                    if cid not in pools or pools[cid][0] != split:
                        raise ValueError("source row lacks its bound phase-cohort identity")
                    membership[row["id"]] = cid
        _COHORT_CACHE[key] = (draft, pools, membership)
        while len(_COHORT_CACHE) > 12:
            _COHORT_CACHE.popitem(last=False)
    _COHORT_CACHE.move_to_end(key)
    return _COHORT_CACHE[key][1:]


def _bound_pool(root, draft, expected, provenance):
    info = _cohort_info(root, draft)
    if info is None:
        return None
    pools, membership = info
    cid = membership.get(expected[0])
    if provenance.get("cohort_id") != cid:
        raise ValueError("observation provenance uses a different phase cohort")
    return pools[cid][1]


def _valid_partner(identity, expected, rows, lookup, pool, pilot):
    if identity[3] != expected[3] or any(identity[k] == expected[k] for k in (0, 1, 2)):
        return False
    if pool is not None and pool.get(identity[0]) != identity:
        return False
    if pilot and pool is not None:
        return True
    position = lookup.get(identity[0])
    return position is not None and identity == rows[position]


def write_bank_shard(root, *, split, regime, view, start, channels, public_scales, provenance, resume=False):
    """Atomically publish one contiguous source-row chunk for one bank view.

 The receipt is published last. A crash cannot make a partial chunk ready;
 resume verifies complete existing chunks instead of replacing their content.
 """
    root = Path(root).resolve()
    draft = _draft(root)
    _slot(draft["spec"], split, regime, view)
    channels, scales = _numpy(channels, np.float32), _numpy(public_scales, np.float64)
    count = len(channels)
    _validate_channels(channels, scales, count)
    if not isinstance(start, int) or isinstance(start, bool) or start < 0 or count < 1:
        raise ValueError("bank chunks need a nonnegative start and positive row count")
    rows, lookup = _records(str(root), split, draft["records"][split]["sha256"])
    if start + count > len(rows) or len(provenance) != count:
        raise ValueError("bank chunk falls outside its source-record ledger")
    checked = []
    for expected, raw in zip(rows[start:start + count], provenance):
        row = dict(raw)
        actual = (row.get("record_id"), row.get("record_sha256"), row.get("family_id"), row.get("split"))
        if actual != expected:
            raise ValueError("observation provenance is not bound to its exact source row")
        if not isinstance(row.get("scene_seed"), int) or not isinstance(row.get("scene_key"), str) or len(row["scene_key"]) != 64:
            raise ValueError("observation provenance needs a scene seed and scene key")
        if not isinstance(row.get("partners"), list):
            raise ValueError("every observation must declare its actual phase partners")
        pool = _bound_pool(root, draft, expected, row)
        pilot = draft["spec"].get("coverage", {}).get("scope") == "pilot"
        for partner in row["partners"]:
            identity = (partner.get("id"), partner.get("record_sha256"), partner.get("family_id"), partner.get("split"))
            if not _valid_partner(identity, expected, rows, lookup, pool, pilot):
                raise ValueError("phase partner violates same-split ledger/cohort/target identity")
        row.update(bank_regime=regime, bank_view=view)
        checked.append(row)
    prefix = f"shards/{split}/{regime}/view{view:03d}/{start:010d}-{start + count:010d}"
    receipt_path = _path(root, prefix + ".json")
    if receipt_path.exists():
        if not resume:
            raise FileExistsError("observation-bank chunk already exists")
        old = _check_receipt(root, _read_json(receipt_path), verify=True)
        if (old["split"], old["regime"], old["view"], old["start"], old["count"]) != (split, regime, view, start, count):
            raise ValueError("resume chunk identity mismatch")
        stored = np.load(_path(root, old["channels"]["file"]), mmap_mode="r", allow_pickle=False)
        stored_scales = np.load(_path(root, old["public_scales"]["file"]), mmap_mode="r", allow_pickle=False)
        if not np.array_equal(stored, channels) or not np.array_equal(stored_scales, scales):
            raise ValueError("resume would change an existing observation")
        if _read_json(_path(root, old["provenance"]["file"])) != checked:
            raise ValueError("resume would change observation provenance")
        return old
    if _path(root, "manifest.json").exists():
        raise ValueError("a completed observation bank is immutable")
    channel_file = _publish(root, prefix + ".channels.npy", lambda h: np.save(h, channels, allow_pickle=False))
    scale_file = _publish(root, prefix + ".scales.npy", lambda h: np.save(h, scales, allow_pickle=False))
    provenance_file = _publish(root, prefix + ".provenance.json", lambda h: h.write(_json_bytes(checked)))
    receipt = {"schema": _RECEIPT_SCHEMA, "bank_version": BANK_VERSION,
               "split": split, "regime": regime, "view": view, "start": start, "count": count,
               "records_sha256": draft["records"][split]["sha256"],
               "channels": channel_file, "public_scales": scale_file, "provenance": provenance_file}
    _publish(root, prefix + ".json", lambda h: h.write(_json_bytes(receipt)))
    return receipt



def _validate_stored_provenance(root, draft, receipt):
    split, start, count = receipt["split"], receipt["start"], receipt["count"]
    rows, lookup = _records(str(Path(root).resolve()), split, draft["records"][split]["sha256"])
    payload = _read_json(_path(root, receipt["provenance"]["file"]))
    if len(payload) != count or start < 0 or start + count > len(rows):
        raise ValueError("stored observation provenance has an invalid row span")
    for expected, item in zip(rows[start:start + count], payload):
        if (item.get("record_id"), item.get("record_sha256"), item.get("family_id"), item.get("split")) != expected:
            raise ValueError("stored observation provenance/source identity mismatch")
        if item.get("bank_regime") != receipt["regime"] or item.get("bank_view") != receipt["view"]:
            raise ValueError("stored observation provenance/view identity mismatch")
        if not isinstance(item.get("scene_seed"), int) or not isinstance(item.get("scene_key"), str) or len(item["scene_key"]) != 64:
            raise ValueError("stored observation lacks a scene identity")
        if not isinstance(item.get("partners"), list):
            raise ValueError("stored observation lacks partner provenance")
        pool = _bound_pool(root, draft, expected, item)
        pilot = draft["spec"].get("coverage", {}).get("scope") == "pilot"
        for partner in item["partners"]:
            identity = (partner.get("id"), partner.get("record_sha256"), partner.get("family_id"), partner.get("split"))
            if not _valid_partner(identity, expected, rows, lookup, pool, pilot):
                raise ValueError("stored observation contains an invalid phase partner")


def checked_bank_shard(root, *, split, regime, view, start, count):
    """Validate a completed chunk before rendering; None means not published."""
    root = Path(root).resolve()
    draft = _draft(root)
    _slot(draft["spec"], split, regime, view)
    if not isinstance(start, int) or not isinstance(count, int) or start < 0 or count < 1:
        raise ValueError("invalid bank shard interval")
    prefix = f"shards/{split}/{regime}/view{view:03d}/{start:010d}-{start + count:010d}"
    path = _path(root, prefix + ".json")
    if not path.exists():
        return None
    receipt = _check_receipt(root, _read_json(path), verify=True)
    if (receipt["split"], receipt["regime"], receipt["view"], receipt["start"], receipt["count"]) != (split, regime, view, start, count):
        raise ValueError("bank chunk receipt identity mismatch")
    if receipt.get("records_sha256") != draft["records"][split]["sha256"]:
        raise ValueError("bank shard source ledger changed")
    channels = np.load(_path(root, receipt["channels"]["file"]), mmap_mode="r", allow_pickle=False)
    scales = np.load(_path(root, receipt["public_scales"]["file"]), mmap_mode="r", allow_pickle=False)
    _validate_channels(channels, scales, count)
    _validate_stored_provenance(root, draft, receipt)
    return receipt


def _coverage(root, draft, receipts, *, verify):
    slots = {(split, regime, view): [] for split in ("train", "val", "test")
             for regime, count in (draft["spec"]["train_views"].items() if split == "train" else [("fixed", 1)])
             for view in range(count)}
    for value in receipts:
        receipt = _check_receipt(root, value, verify=verify)
        slot = _slot(draft["spec"], receipt["split"], receipt["regime"], receipt["view"])
        if receipt.get("records_sha256") != draft["records"][slot[0]]["sha256"]:
            raise ValueError("bank shard uses a different source-record ledger")
        if (not isinstance(receipt["start"], int) or isinstance(receipt["start"], bool)
                or not isinstance(receipt["count"], int) or isinstance(receipt["count"], bool)
                or receipt["start"] < 0 or receipt["count"] < 1):
            raise ValueError("invalid bank shard interval")
        channels = np.load(_path(root, receipt["channels"]["file"]), mmap_mode="r", allow_pickle=False)
        scales = np.load(_path(root, receipt["public_scales"]["file"]), mmap_mode="r", allow_pickle=False)
        if channels.shape != (receipt["count"], 4, 8192) or channels.dtype != np.float32 or scales.shape != (receipt["count"],) or scales.dtype != np.float64:
            raise ValueError("bank shard array header differs from its receipt")
        if verify:
            _validate_channels(channels, scales, receipt["count"])
            _validate_stored_provenance(root, draft, receipt)
        slots[slot].append(receipt)
    for slot, parts in slots.items():
        parts.sort(key=lambda p: p["start"])
        end = 0
        for part in parts:
            if part["start"] != end:
                raise ValueError("observation bank has a missing or overlapping row in " + repr(slot))
            end += part["count"]
        if end != draft["records"][slot[0]]["count"]:
            raise ValueError("observation bank does not cover every source record in " + repr(slot))
    return slots


def finalize_bank(root):
    """Verify every payload hash and every split/view row before marking ready."""
    root = Path(root).resolve()
    draft = _draft(root)
    for split, descriptor in draft["records"].items():
        _file_descriptor(root, descriptor, verify=True)
        rows, _ = _records(str(root), split, descriptor["sha256"])
        if len(rows) != descriptor["count"]:
            raise ValueError("record count differs from bank ledger")
    receipts = [_read_json(p) for p in sorted((root / "shards").rglob("*.json")) if not p.name.endswith(".provenance.json")]
    slots = _coverage(root, draft, receipts, verify=True)
    ordered = [r for slot in sorted(slots) for r in slots[slot]]
    manifest = dict(draft, schema=BANK_VERSION, status="complete", shards=ordered,
                    verification={"full_payload_sha256": True, "complete_view_coverage": True},
                    finite_view_policy="uniform-within-regime; curriculum-regime-probabilities-preserved; new-independent-seed-protocol")
    _publish(root, "manifest.json", lambda h: h.write(_json_bytes(manifest)))
    return manifest


def _seed(*values):
    return int.from_bytes(hashlib.sha256(_json_bytes(values)).digest()[:8], "big")


def view_seed(bank_seed, record_id, record_digest, split, regime, view):
    """Independent offline scene seed for a fixed record/regime/view identity."""
    return _seed(BANK_VERSION, "scene", int(bank_seed), record_id, record_digest, split, regime, int(view)) % (2**63 - 1)


def _unit(*values):
    return (_seed(*values) >> 11) / float(2**53)



def select_bank_view(spec, *, record_id, record_digest, split, step, epoch=0,
                     occurrence=0, training, seed=0):
    """Pure deterministic selection; uses no Python/NumPy/Torch RNG state."""
    for value in (step, epoch, occurrence, seed):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("observation-bank selection counters must be nonnegative integers")
    if split in ("val", "test"):
        return "fixed", 0
    if split != "train" or not training:
        raise ValueError("train-bank observations require training selection; use val/test for fixed evaluation")
    weights, _ = _regime_weights(SimpleNamespace(regime_weights=spec["regime_weights"], curriculum_steps=spec["curriculum_steps"]), step, False)
    state = (SELECTION_SEED_PROTOCOL, spec["seed"], seed, epoch, step, occurrence, record_id, record_digest)
    threshold = _unit(*state, "regime")
    total, regime = 0., REGIMES[-1]
    for candidate, weight in zip(REGIMES, weights):
        total += weight
        if threshold < total:
            regime = candidate
            break
    return regime, _seed(*state, "view", regime) % spec["train_views"][regime]


@dataclass(frozen=True)
class ValidatedTrainingObservationBatch:
    """Process-local validated input, issued by the training rank's CPU reader.

 The seal deliberately does not survive pickle/worker IPC. Keep validation
 on CPU, then transfer channels once through the flow's dedicated input path.
 """
    channels: Tensor
    public_scales: Tensor
    record_ids: tuple[str, ...]
    record_digests: tuple[str, ...]
    splits: tuple[str, ...]
    family_ids: tuple[str, ...]
    regimes: tuple[str, ...]
    views: tuple[int, ...]
    manifest_sha256: str
    selection_seed_protocol: str = SELECTION_SEED_PROTOCOL
    _seal: object = field(default=None, repr=False, compare=False)

    def pin_memory(self):
        """Return a process-local CPU batch ready for asynchronous H2D copy.

 Tensor contents remain mutable, so pinning never weakens the full
 identity/content checks performed when a training flow consumes them.
 Use fetch(pin_memory=True) to allocate the destination directly and
 avoid this extra host copy.
 """
        self.validate_binding(self.record_ids, self.record_digests, self.splits,
                              family_ids=self.family_ids)
        if self.channels.device.type != "cpu" or self.public_scales.device.type != "cpu":
            raise ValueError("only CPU observation batches can be pinned")
        if self.channels.is_pinned() and self.public_scales.is_pinned():
            return self
        return replace(self, channels=self.channels.pin_memory(),
                       public_scales=self.public_scales.pin_memory())

    def validate_binding(self, record_ids, record_digests, splits, *, family_ids=None,
                         expected_manifest_sha256=None, expected_selection_seed_protocol=None, grid=None):
        if self._seal is not _SEAL:
            raise ValueError("cached observation batch was not issued by a validated bank reader")
        if (tuple(record_ids), tuple(record_digests), tuple(splits)) != (self.record_ids, self.record_digests, self.splits):
            raise ValueError("cached observation batch/target identity mismatch")
        if family_ids is not None and tuple(family_ids) != self.family_ids:
            raise ValueError("cached observation family binding mismatch")
        if expected_manifest_sha256 is not None and expected_manifest_sha256 != self.manifest_sha256:
            raise ValueError("cached observations belong to a different bank manifest")
        if expected_selection_seed_protocol is not None and expected_selection_seed_protocol != self.selection_seed_protocol:
            raise ValueError("cached observation selection protocol mismatch")
        if grid is not None and (grid.q_min, grid.q_max, grid.n_bins) != (.05, 4.6, 8192):
            raise ValueError("cached observation grid mismatch")
        if self.channels.dtype != torch.float32 or self.channels.shape != (len(self.record_ids), 4, 8192):
            raise ValueError("invalid cached observation tensor")
        if self.public_scales.shape != (len(self.record_ids),) or not torch.isfinite(self.public_scales).all() or bool((self.public_scales <= 0).any()):
            raise ValueError("invalid cached observation public scales")
        fractions = self.channels[:, 1:]
        if not torch.isfinite(self.channels).all() or bool(((fractions < 0) | (fractions > 1)).any()) or bool((self.channels[:, 1] + self.channels[:, 2] > self.channels[:, 3] + 1.e-5).any()):
            raise ValueError("invalid cached public observation channels")
        return self


class ObservationBank:
    """Strict immutable-bank reader with bounded read-only mmap handles."""
    def __init__(self, root_or_manifest, *, expected_manifest_sha256=None, expected_identity=None,
                 max_open_shards=16, verify_shards=False, allow_pilot=False):
        supplied = Path(root_or_manifest).resolve()
        self.manifest_path = supplied / "manifest.json" if supplied.is_dir() else supplied
        if not self.manifest_path.is_file():
            raise FileNotFoundError("observation bank is not complete: missing manifest.json")
        self.root = self.manifest_path.parent
        self.manifest_sha256 = _sha_file(self.manifest_path)
        if expected_manifest_sha256 is not None and self.manifest_sha256 != expected_manifest_sha256:
            raise ValueError("observation bank manifest checksum mismatch")
        self.manifest = _read_json(self.manifest_path)
        if self.manifest.get("schema") != BANK_VERSION or self.manifest.get("bank_version") != BANK_VERSION or self.manifest.get("status") != "complete" or self.manifest.get("selection_seed_protocol") != SELECTION_SEED_PROTOCOL:
            raise ValueError("unsupported or incomplete observation bank")
        if self.manifest.get("simulation_version") != SIMULATION_VERSION or self.manifest.get("q_adapter_version") != Q_ADAPTER_VERSION:
            raise ValueError("observation bank simulation/grid version mismatch")
        if self.manifest.get("verification") != {"full_payload_sha256": True, "complete_view_coverage": True}:
            raise ValueError("observation bank was not fully verified before publication")
        self.spec = _validate_spec(self.manifest["spec"])
        if self.spec.get("coverage", {}).get("scope") == "pilot" and not allow_pilot:
            raise ValueError("pilot observation banks cannot satisfy the full training readiness gate")
        for key, value in (expected_identity or {}).items():
            if self.spec["identity"].get(key) != value:
                raise ValueError("observation-bank source/config identity mismatch: " + key)
        if not isinstance(max_open_shards, int) or max_open_shards < 1:
            raise ValueError("max_open_shards must be positive")
        self.max_open_shards = max_open_shards
 # The trainer may prefetch on one background thread. A single reader
 # owns its bounded mmap LRU; close/fetch cannot unmap another read.
        self._reader_lock = RLock()
        self._handles = OrderedDict()
        self._rows, self._lookup = {}, {}
        for split in ("train", "val", "test"):
            descriptor = self.manifest["records"][split]
            _file_descriptor(self.root, descriptor, verify=True)
            self._rows[split], self._lookup[split] = _records(str(self.root), split, descriptor["sha256"])
            if len(self._rows[split]) != descriptor["count"]:
                raise ValueError("observation bank record count mismatch")
        self._slots = _coverage(self.root, self.manifest, self.manifest["shards"], verify=verify_shards)
        self._ends = {slot: np.asarray([p["start"] + p["count"] for p in parts], dtype=np.int64)
                      for slot, parts in self._slots.items()}

    def validate_entries(self, index_splits):
        """Prove complete membership against the caller's authoritative index.

 This method does no atom-count filtering. The caller must explicitly
 supply the complete cohort it intends to train/evaluate.
 """
        counts = {}
        for split in ("train", "val", "test"):
            entries = index_splits[split]
            if len(entries) != len(self._rows[split]):
                raise ValueError("observation bank does not cover the full authoritative index: " + split)
            for expected, entry in zip(self._rows[split], entries):
                value = _record(entry, split)
                if (value["id"], value["record_sha256"], value["family_id"], value["split"]) != expected:
                    raise ValueError("bank membership/order differs from authoritative index: " + split)
            counts[split] = len(entries)
        return counts

    def _arrays(self, receipt):
        key = receipt["channels"]["file"]
        if key not in self._handles:
            arrays = (np.load(_path(self.root, key), mmap_mode="r", allow_pickle=False),
                      np.load(_path(self.root, receipt["public_scales"]["file"]), mmap_mode="r", allow_pickle=False))
            self._handles[key] = arrays
            while len(self._handles) > self.max_open_shards:
                _, removed = self._handles.popitem(last=False)
                for value in removed:
                    value._mmap.close()
        self._handles.move_to_end(key)
        return self._handles[key]

    def close(self):
        with self._reader_lock:
            for arrays in self._handles.values():
                for value in arrays:
                    value._mmap.close()
            self._handles.clear()

    def fetch(self, record_ids, record_digests, splits, *, family_ids=None, step, epoch=0,
              occurrence=0, training, seed=0, device=None, pin_memory=False):
        """Select identically to the serial reader; coalesce only payload I/O.

 A pinned CPU destination can overlap its later device transfer with
 training. Reader locking preserves the mmap lifetime during threaded
 prefetch, including concurrent close and ordinary synchronous fetch.
 """
        with self._reader_lock:
            return self._fetch_locked(
                record_ids, record_digests, splits, family_ids=family_ids, step=step,
                epoch=epoch, occurrence=occurrence, training=training, seed=seed,
                device=device, pin_memory=pin_memory,
            )

    def _fetch_locked(self, record_ids, record_digests, splits, *, family_ids, step,
                      epoch, occurrence, training, seed, device, pin_memory):
        ids, digests, splits = tuple(record_ids), tuple(record_digests), tuple(splits)
        if not (len(ids) == len(digests) == len(splits)) or (family_ids is not None and len(family_ids) != len(ids)):
            raise ValueError("observation bank batch identity arrays differ in length")
        for value in (step, epoch, occurrence, seed):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError("observation-bank selection counters must be nonnegative integers")
        if not isinstance(pin_memory, bool):
            raise TypeError("pin_memory must be boolean")
        if pin_memory:
            channel_tensor = torch.empty((len(ids), 4, 8192), dtype=torch.float32,
                                         device="cpu", pin_memory=True)
            scale_tensor = torch.empty(len(ids), dtype=torch.float64,
                                       device="cpu", pin_memory=True)
            channels, scales = channel_tensor.numpy(), scale_tensor.numpy()
        else:
            channels = np.empty((len(ids), 4, 8192), dtype=np.float32)
            scales = np.empty(len(ids), dtype=np.float64)
            channel_tensor, scale_tensor = torch.from_numpy(channels), torch.from_numpy(scales)
        regimes, views, families = [], [], []
        grouped = OrderedDict()
        for i, (rid, digest, split) in enumerate(zip(ids, digests, splits)):
            if split not in self._lookup or rid not in self._lookup[split]:
                raise KeyError("missing observation-bank record/split: " + rid)
            row = self._lookup[split][rid]
            identity = self._rows[split][row]
            if digest != identity[1] or (family_ids is not None and family_ids[i] != identity[2]):
                raise ValueError("observation bank record/chemical/family identity mismatch")
            regime, view = select_bank_view(self.spec, record_id=rid, record_digest=digest,
                                            split=split, step=step, epoch=epoch,
                                            occurrence=occurrence, training=training, seed=seed)
            slot = (split, regime, view)
            position = int(np.searchsorted(self._ends[slot], row, side="right"))
            if position >= len(self._slots[slot]):
                raise KeyError("missing observation-bank row")
            part = self._slots[slot][position]
            local = row - part["start"]
            if not 0 <= local < part["count"]:
                raise KeyError("missing observation-bank row interval")
 # Resolve every selection in original batch order. Only the I/O
 # order changes: read each payload once before its mmap is evicted.
 # This matters when a shuffled batch has more files than LRU slots.
            key = part["channels"]["file"]
            if key not in grouped:
                grouped[key] = (part, [])
            grouped[key][1].append((i, local))
            regimes.append(regime); views.append(view); families.append(identity[2])
        for part, selections in grouped.values():
            values, public_scales = self._arrays(part)
            for i, local in selections:
                channels[i] = values[local]
                scales[i] = public_scales[local]
        result = ValidatedTrainingObservationBatch(
            channel_tensor.to(device=device, non_blocking=pin_memory),
            scale_tensor.to(device=device, non_blocking=pin_memory),
            ids, digests, splits, tuple(families), tuple(regimes), tuple(views), self.manifest_sha256,
            _seal=_SEAL)
        return result.validate_binding(ids, digests, splits, family_ids=family_ids)
