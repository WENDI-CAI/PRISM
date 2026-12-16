"""Crystal samples paired with identity-checked diffraction and optional chemistry.

Legacy PXRD shards bind records by the ID in their per-shard summary. New
artifacts may additionally provide record_sha256. Legacy identity binding is
not a claim that historical diffraction contains a geometry content digest.
"""

from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
import pickle
import random
import warnings

import numpy as np
import torch

from prism.manifold.data import (
    PeriodicBatch, PeriodicCrystalDataset, ShardCache,
    collate as collate_crystals, record_to_sample,
)
from prism.simulation.simulate import Sticks


def _summary_rows(path: str) -> dict[int, dict]:
    rows = {}
    with open(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            item = int(row["item"])
            if item in rows:
                raise ValueError(f"duplicate diffraction summary item {item}: {path}")
            rows[item] = row
    return rows


def load_entries(index_path: str, pxrd_root: str, split: str, max_atoms: int = 768) -> list[dict]:
    """Select paired entries and bind the precompute summary's record ID."""

    with open(index_path, "rb") as handle:
        index = pickle.load(handle)
    out = []
    available: dict[str, dict[int, dict]] = {}
    for entry in index[split]:
        if entry["n_atoms"] > max_atoms:
            continue
        name = os.path.basename(entry["shard"])
        summary = os.path.join(pxrd_root, "summaries", name.replace(".pkl", ".jsonl"))
        if name not in available:
            available[name] = _summary_rows(summary) if os.path.exists(summary) else {}
        row = available[name].get(int(entry["item"]))
        if row is None or row.get("status") != "ok":
            continue
        if not row.get("id"):
            raise ValueError(f"diffraction summary lacks record identity: {summary}:{entry['item']}")
        if entry.get("id") is not None and entry["id"] != row["id"]:
            raise ValueError(f"index/diffraction identity mismatch: {entry['id']} != {row['id']}")
        pair = dict(entry, pxrd=os.path.join(pxrd_root, "shards", name), pxrd_id=row["id"])
        if row.get("record_sha256"):
            pair["pxrd_record_sha256"] = row["record_sha256"]
        out.append(pair)
    return out


class PXRDCrystalDataset(PeriodicCrystalDataset):
    """Compatible with int indices and StructureBatchSampler's (epoch, index).

 Chemistry sidecars are bound to the immutable geometry shard before index
 metadata is applied. A sidecar that changes H counts requires explicitly
 regenerated diffraction; silently combining it with historical f2 is invalid.
 """

    def __init__(
        self, entries: list[dict], *, augment: bool = False, seed: int = 0,
        cache_capacity: int = 24, chemistry_features_manifest: str = "",
        chemistry_features_sha256: str = "", allow_unbound_diffraction: bool = False,
    ):
        super().__init__(
            entries, augment=augment, seed=seed, cache_capacity=cache_capacity,
            chemistry_features_manifest=chemistry_features_manifest,
            chemistry_features_sha256=chemistry_features_sha256,
        )
        self.records = self.cache  # retain the historical public cache name
        self.diffraction = ShardCache(capacity=cache_capacity)
        self._summaries: OrderedDict[str, dict[int, dict]] = OrderedDict()
        self.allow_unbound_diffraction = allow_unbound_diffraction
        self._warned_unbound = False

    def _summary_identity(self, entry: dict) -> dict:
        if entry.get("pxrd_id"):
            return {"id": entry["pxrd_id"], "record_sha256": entry.get("pxrd_record_sha256")}
        shard = Path(entry["pxrd"])
        path = str(shard.parent.parent / "summaries" / (shard.stem + ".jsonl"))
        if path not in self._summaries:
            self._summaries[path] = _summary_rows(path) if os.path.exists(path) else {}
            while len(self._summaries) > self.records.capacity:
                self._summaries.popitem(last=False)
        self._summaries.move_to_end(path)
        row = self._summaries[path].get(int(entry["item"]))
        if row is not None and row.get("status") != "ok":
            raise ValueError(f"diffraction summary is not successful: {path}:{entry['item']}")
        return row or {}

    def get_record_and_diffraction(self, idx: int | tuple[int, int]) -> tuple[dict, dict]:
        """Read a verified, chemistry-enriched pair without symmetry augmentation.

 The returned record includes index category/template overrides. Cached
 source records are never modified. Used by evaluation case construction
 so training and evaluation have the same pairing/chemistry contract.
 """

        if isinstance(idx, tuple):
            if len(idx) != 2:
                raise ValueError("dataset index must be int or (epoch, index)")
            _, idx = idx
        entry = self.entries[idx]
        rec = self.records.get(entry["shard"])[entry["item"]]
        d = self.diffraction.get(entry["pxrd"])[entry["item"]]
        if not isinstance(rec, dict) or not isinstance(d, dict):
            raise ValueError(f"missing geometry/diffraction record at index {idx}")
        if entry.get("id") is not None and entry["id"] != rec.get("id"):
            raise ValueError(f"index/geometry identity mismatch at index {idx}")
        if int(entry["n_atoms"]) != len(rec["atom_z"]):
            raise ValueError(f"index/geometry atom count mismatch for {rec.get('id')}")
        summary = self._summary_identity(entry)
        identities = [value for value in (summary.get("id"), d.get("id")) if value is not None]
        if any(value != rec.get("id") for value in identities):
            raise ValueError(f"geometry/diffraction identity mismatch for {rec.get('id')}")
        digests = [value for value in (summary.get("record_sha256"), d.get("record_sha256")) if value]
        if digests:
            from prism.periodic.chemical_features import record_digest

            digest = record_digest(rec)
            if any(value != digest for value in digests):
                raise ValueError(f"geometry/diffraction record digest mismatch for {rec.get('id')}")
        if not identities and not digests:
            if not self.allow_unbound_diffraction:
                raise ValueError("diffraction lacks record binding; supply its summary or explicit ID/digest")
            if not self._warned_unbound:
                warnings.warn(
                    "allow_unbound_diffraction=True: legacy diffraction identity cannot be verified",
                    RuntimeWarning, stacklevel=2,
                )
                self._warned_unbound = True
        hkl = np.asarray(d["hkl"])
        mult, f2 = np.asarray(d["mult"]), np.asarray(d["f2"])
        if hkl.ndim != 2 or hkl.shape[1] != 3 or mult.shape != (len(hkl),) or f2.shape != (len(hkl),):
            raise ValueError(f"invalid diffraction array shapes for {rec.get('id')}")
        if (not np.isfinite(hkl).all() or not np.equal(hkl, np.round(hkl)).all()
                or not np.isfinite(mult).all() or np.any(mult <= 0)
                or not np.isfinite(f2).all() or np.any(f2 < 0)):
            raise ValueError(f"invalid diffraction values for {rec.get('id')}")
        diffraction_chemistry = d.get("chemistry_features_sha256")
        if diffraction_chemistry and (
            self.chemistry_features is None
            or self.chemistry_features.manifest_sha256 != diffraction_chemistry
        ):
            raise ValueError("diffraction requires its matching chemistry manifest")
        if self.chemistry_features is not None:
            enriched = self.chemistry_features.enrich(rec, entry["shard"], entry["item"])
            if not np.array_equal(enriched["atom_nh"], rec["atom_nh"]):
 # A record digest binds the original geometry, not the H overlay.
 # A newly computed diffraction artifact must name the same bound
 # chemistry manifest before its modified H scattering is used.
                if d.get("chemistry_features_sha256") != self.chemistry_features.manifest_sha256:
                    raise ValueError(
                        "chemistry changes hydrogen counts but diffraction is not bound to that chemistry manifest"
                    )
            rec = enriched
        rec = dict(
            rec, category=entry.get("category", rec.get("category")),
            lattice_template=entry.get("template", rec.get("lattice_template")),
        )
        return rec, d

    def __getitem__(self, idx: int | tuple[int, int]) -> dict:
        epoch, item = idx if isinstance(idx, tuple) else (self.epoch, idx)
        rec, d = self.get_record_and_diffraction(idx)
        rng = random.Random(hash((self.seed, epoch, item))) if self.augment else None
        sample = record_to_sample(rec, augment=self.augment, rng=rng)
        sample["hkl"] = np.asarray(d["hkl"], dtype=np.int64)
        sample["mult"] = np.asarray(d["mult"], dtype=np.float32)
        sample["f2"] = np.asarray(d["f2"], dtype=np.float32)
        return sample


def collate(samples: list[dict], compute_graph_mode: str = "legacy", *, entity_features: bool = False,
            periodic_port_features: bool = False, prepare_quotient_graph: bool = True) -> tuple[PeriodicBatch, Sticks]:
    batch = collate_crystals(samples, compute_graph_mode=compute_graph_mode, entity_features=entity_features,
                            periodic_port_features=periodic_port_features, prepare_quotient_graph=prepare_quotient_graph)
    rb = torch.cat([torch.full((len(s["hkl"]),), k, dtype=torch.long) for k, s in enumerate(samples)])
    sticks = Sticks(
        batch=rb,
        hkl=torch.from_numpy(np.concatenate([s["hkl"] for s in samples])).float(),
        mult=torch.from_numpy(np.concatenate([s["mult"] for s in samples])),
        f2=torch.from_numpy(np.concatenate([s["f2"] for s in samples])),
    )
    return batch, sticks
