"""Train-fitted diagonal priors in the existing constrained lattice q basis.

The table is embedded in FlowConfig/checkpoints. Category and graph topology
are available at generation time; source labels are used only for fit reports.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable

import torch
import torch.nn as nn

from prism.core.lattice_manifold import q_active_mask, lattice_template_mask_table
from prism.flow_matching.lattice_prior import LatticePriorBatchStats
from prism.manifold.data import CATEGORIES

SCHEMA = "prism.lattice-prior.fitted-q"


def prior_table_sha256(table: dict) -> str:
    payload = json.dumps(table, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def training_membership_sha256(entries: Iterable[dict]) -> str:
    """Bind the actual eligible records, addresses, labels and atom counts."""
    digest = hashlib.sha256()
    fields = ("shard", "item", "id", "n_atoms", "category", "template",
              "max_dim", "sg", "chemistry_key", "family_key")
    for entry in sorted(entries, key=lambda x: (x["shard"], x["item"], x["id"])):
        row = [entry.get(key) for key in fields]
        digest.update(json.dumps(row, separators=(",", ":"), allow_nan=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def validate_prior_table(table: dict, expected_sha256: str = "") -> str:
    if table.get("schema") != SCHEMA or table.get("categories") != CATEGORIES:
        raise ValueError("unsupported fitted lattice-prior schema/category order")
    if table.get("conditioning") != ["category", "max_component_dim", "lattice_template"]:
        raise ValueError("unsupported fitted lattice-prior conditioning")
    shape = (len(CATEGORIES), 4, 10, 6)
    mean = torch.as_tensor(table.get("mean_offset"), dtype=torch.float64)
    std = torch.as_tensor(table.get("std"), dtype=torch.float64)
    if tuple(mean.shape) != shape or tuple(std.shape) != shape:
        raise ValueError(f"fitted lattice-prior tables must have shape {shape}")
    if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
        raise ValueError("fitted lattice-prior location/scale must be finite with positive scale")
    mask = lattice_template_mask_table(dtype=torch.float64)[None, None, :, :]
    if bool((mean * (1 - mask)).abs().max() > 1e-12):
        raise ValueError("inactive fitted q offsets must be zero")
    if bool(((std - 1) * (1 - mask)).abs().max() > 1e-12):
        raise ValueError("inactive fitted q scales must be one")
    fit = table.get("fit", {})
    if fit.get("split") != "train" or int(fit.get("eligible_count", 0)) <= 0:
        raise ValueError("fitted lattice prior must identify a nonempty training cohort")
    for key in ("index_sha256", "membership_sha256"):
        if len(str(fit.get(key, ""))) != 64:
            raise ValueError(f"fitted lattice prior requires {key}")
    digest = prior_table_sha256(table)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("fitted lattice-prior table checksum mismatch")
    return digest


class IdentityLatticeCoordinates(nn.Module):
    """Raw constrained q, with no category, atom-count or fitted calibration.

 The standard Gaussian flow source and the crystallographic active mask
 remain. This class only removes empirical location/scale transformations.
 """
    def stats(self, batch) -> LatticePriorBatchStats:
        mask = q_active_mask(spacegroup=batch.sg, lattice_template_id=batch.template)
        return LatticePriorBatchStats(
            mean=torch.zeros_like(mask), std=torch.ones_like(mask),
            mask=mask, bias=torch.zeros_like(mask),
        )


class FittedLatticePrior(nn.Module):
    """A diagonal Gaussian q prior whose log lengths scale as log(N)/3.

 Empirical marginal q scales include volume/shape covariance. This remains
 a diagonal approximation; it does not assert independent or exactly
 matched generated volume and shape distributions.
 """
    def __init__(self, table: dict, expected_sha256: str = ""):
        super().__init__()
        self.table_sha256 = validate_prior_table(table, expected_sha256)
        self.register_buffer("mean_offset", torch.tensor(table["mean_offset"], dtype=torch.float32), persistent=False)
        self.register_buffer("scale", torch.tensor(table["std"], dtype=torch.float32), persistent=False)

    def stats(self, batch) -> LatticePriorBatchStats:
        category = batch.category.long()
        template = batch.template.long()
        topology = batch.atom_comp_dim.masked_fill(~batch.atom_valid, 0).amax(-1).long()
        valid = ((category >= 0) & (category < len(CATEGORIES))
                 & (topology >= 0) & (topology <= 3)
                 & (template >= 0) & (template < 10)
                 & (batch.n_atoms > 0))
        if valid.device.type == "cpu" and not bool(valid.all()):
            raise ValueError("invalid fitted lattice-prior conditioning")
        torch._assert_async(valid.all(), "invalid fitted lattice-prior conditioning")
        mask = q_active_mask(spacegroup=batch.sg, lattice_template_id=template)
        lengths = mask.clone()
        lengths[:, 3:] = 0
        offset = self.mean_offset.to(batch.sg.device)[category, topology, template]
        scale = self.scale.to(batch.sg.device)[category, topology, template]
        mean = offset + lengths * (batch.n_atoms.float().log() / 3)[:, None]
        return LatticePriorBatchStats(mean=mean, std=scale, mask=mask,
                                      bias=torch.zeros_like(mean))
