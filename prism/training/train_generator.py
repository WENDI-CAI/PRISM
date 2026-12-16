"""PXRD-SALA training: legacy microbatches or structure-weighted updates.

 torchrun --nproc_per_node 8 -m prism.training.train_generator --config conf/prism_jit.yaml
 Historical velocity recipe: conf/base.yaml; it never resumes a JiT run.

Reuses SALA 1.0's hybrid Muon/AdamW optimizer. Batches are token-budgeted
(``B * (N+3)^2``) and shard-local; checkpoints hold model, EMA, optimizer and
scheduler state and are resumed automatically from ``out_dir/last.pt``.
Set effective_batch_size for structure-count updates; zero keeps the
legacy mean-per-microbatch objective. Structure mode also checkpoints the
data cursor and rank RNG states, without claiming deterministic CUDA kernels.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from prism.training.optimizers import build_hybrid_muon_optimizer
from prism.manifold.data import StructureBatchSampler, TokenBudgetBatchSampler
from prism.manifold.flow import FlowConfig
from prism.manifold.gradient_reducer import PersistentGradientReducer
from prism.manifold.signal_stop import SignalStopRequest
from prism.simulation.legacy_data import PXRDCrystalDataset, collate
from prism.training.distributed_runtime import (assert_rank_consensus, collective_raise,
                                           synchronize_checkpoint)
from prism.simulation.pxrd_flow import PXRDFlow, PXRDFlowConfig, build_pxrd_flow
from prism.simulation.pxrd_model import PXRDConfig, build_pxrd_model
from prism.simulation.runtime import (CORE_VERSION, GENERATOR_CORE_VERSION, PERIODIC_GENERATOR_CORE_VERSION,
                               STANDARD_DIT_CORE_VERSION, validate_checkpoint_config, validate_simulation_resume)
from prism.manifold.stratified_sampler import StratifiedStructureBatchSampler, select_stratified_validation_entries

from prism.manifold.validation_monitor import JointValidationMonitor, has_clean_state_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PXRDValidationMonitor(JointValidationMonitor):
    """Optional Pareto monitor: no coordinate/lattice/pattern tradeoff is hidden."""
    METRICS = {**JointValidationMonitor.METRICS, "pattern": "ema/loss_pattern"}
    VERSION = "pxrd-clean-state-pattern-joint-v1"

    def __init__(self, cfg, *, rank: int, state: dict | None = None):
 # Upstream replaces its metric dict for the new endpoint objective.
 # Bind the full PXRD policy before comparing any resumed monitor state.
        super().__init__(cfg, rank=rank, state=None)
        if cfg.flow.get("endpoint_objective") == "supercell_endpoint":
            vel_primary = (
                float(cfg.flow.get("coordinate_loss_weight", 1.0)) == 0.0
                and float(cfg.flow.get("lattice_loss_weight", 1.0)) == 0.0
                and float(cfg.flow.get("velocity_loss_weight", 0.0)) > 0.0
            )
            if vel_primary:
                self.METRICS = {"coord": "ema/loss_velocity_w", "lattice": "ema/loss_lattice_velocity"}
                if float((cfg.pxrd_flow or {}).get("consistency_weight", 0.0)) > 0.0:
                    self.METRICS["pattern"] = "ema/loss_pattern"
                self.policy.update(
                    version="pxrd-standard-dit-velocity-joint-v1",
                    metrics=self.METRICS,
                )
            elif float((cfg.pxrd_flow or {}).get("consistency_weight", 0.2)) > 0.0:
                self.METRICS = {**self.METRICS, "pattern": "ema/loss_pattern"}
                self.policy.update(
                    version="prism-supercell-endpoint-joint",
                    metrics=self.METRICS,
                    pattern_metric="ema/loss_pattern",
                )
            else:
                self.policy.update(
                    version="pxrd-standard-dit-supercell-clean-endpoint-v1",
                    metrics=self.METRICS,
                )
        self.state["policy"] = self.policy
        if state and self.enabled:
            allow_cont = bool(getattr(cfg, "allow_recipe_continuation", False))
            if state.get("policy") != self.policy and not allow_cont:
                raise ValueError("validation-monitor policy changed on resume")
            self.state = copy.deepcopy(state)
            self.state["policy"] = self.policy
            if (allow_cont or not self.cfg.early_stopping_patience) and bool(self.state.get("stopped", False)):
                self.state["stopped"] = False
                self.state["bad_checks"] = 0
                if allow_cont:
                    self.state["joint"] = None
                    self.state["coord_bond_joint"] = None

    def observe(self, metrics: dict, step: int, raw_model, ema) -> bool:
        if not self.enabled:
            return False
        if any(key not in metrics for key in self.METRICS.values()):
            raise ValueError("joint validation monitoring is missing clean-state metrics")
        values = {name: float(metrics[key]) for name, key in self.METRICS.items()}
        valid = all(math.isfinite(value) and value >= 0 for value in values.values())
        self.state["checks"] += 1
        self.state["last_step"] = step
        saves = []
        accepted = False
        cb_accepted = False
        if valid:
            for name, value in values.items():
                prior = self.state["best"].get(name)
                if prior is None or self._improves(value, prior["value"]):
                    self.state["best"][name] = {"value": value, "step": step}
                    saves.append(name)
            for extra_name, extra_key in (
                ("bond", "ema/loss_bond_velocity"),
                ("clash", "ema/loss_clash"),
                ("bond_relerr", "ema/bond_relerr"),
            ):
                if extra_key in metrics:
                    ev = float(metrics[extra_key])
                    if math.isfinite(ev) and ev >= 0:
                        prior_e = self.state["best"].get(extra_name)
                        if prior_e is None or self._improves(ev, prior_e["value"]):
                            self.state["best"][extra_name] = {"value": ev, "step": step}
                            saves.append(extra_name)
            if "ema/loss_bond_velocity" in metrics:
                bv = float(metrics["ema/loss_bond_velocity"])
                if math.isfinite(bv) and bv >= 0:
                    if "coord" in values:
                        cb_vals = {"coord": values["coord"], "bond": bv}
                        cb_joint = self.state.get("coord_bond_joint")
                        if cb_joint is None:
                            cb_accepted = True
                        else:
                            prev_cb = cb_joint["values"]
                            cb_nonworse = all(
                                v <= prev_cb[k] + 1e-12 * max(1.0, abs(prev_cb[k]))
                                for k, v in cb_vals.items()
                            )
                            cb_accepted = cb_nonworse and any(
                                self._improves(v, prev_cb[k]) for k, v in cb_vals.items()
                            )
                        if cb_accepted:
                            self.state["coord_bond_joint"] = {"values": cb_vals, "step": step}
            joint = self.state["joint"]
            if joint is None:
                accepted = True
            else:
                previous = joint["values"]
                nonworse = all(
                    value <= previous[name] + 1e-12 * max(1.0, abs(previous[name]))
                    for name, value in values.items()
                )
                accepted = nonworse and any(
                    self._improves(value, previous[name]) for name, value in values.items()
                )
            if accepted:
                self.state["joint"] = {"values": values, "step": step}
                saves.append("joint")
        progressed = accepted or cb_accepted
        if progressed:
            self.state["bad_checks"] = 0
        elif step >= self.cfg.early_stopping_min_steps:
            self.state["bad_checks"] += 1
        self.state["stopped"] = bool(
            self.cfg.early_stopping_patience
            and step >= self.cfg.early_stopping_min_steps
            and self.state["bad_checks"] >= self.cfg.early_stopping_patience
        )
        for name in saves:
            self._save(name, raw_model, ema, step, metrics)
        if self.rank == 0:
            print(
                f"[monitor] step={step} joint_accepted={accepted} cb_accepted={cb_accepted} "
                f"bad_checks={self.state['bad_checks']} finite={valid} "
                f"stop={self.state['stopped']}",
                flush=True,
            )
        return self.stopped



@dataclass
class TrainConfig:
    index: str = "data/index.pkl"
    priors: str | None = "data/volume_priors.json"
    core_version: str | None = None  # absent on historical 160k checkpoints
    simulation_version: str | None = None
    q_adapter: dict | None = None
    simulation: dict = field(default_factory=dict)
    dataset_manifest: str = ""
    dataset_manifest_sha256: str = ""
    replay_catalog_sha256: str = ""
    observation_bank_manifest: str = ""
    observation_bank_sha256: str = ""
    observation_bank_seed: int = 0
    observation_bank_seed_protocol: str = ""
    observation_bank_prefetch: bool = True  # bounded CPU reader, same per-update selection
    legacy_resume_index_sha256: str = ""  # explicit, checked index relocation only
    allow_recipe_continuation: bool = False
    resume_from: str = ""
    lattice_lr_scale: float = 1.0
    lattice_wd_scale: float = 1.0
    lattice_merge_ckpt: str = ""
    lattice_merge_alpha: float = 0.0
    pattern: dict = field(default_factory=dict)
    pxrd_flow: dict = field(default_factory=dict)
    pattern_tokens: int = 256
    validation_full_curriculum: bool = False
    chemistry_features_manifest: str = ""
    chemistry_features_sha256: str = ""
    model_conditions_receipt: str = ""
    model_conditions_sha256: str = ""
    lattice_prior_path: str | None = None  # resolved into the checkpoint flow config
    out_dir: str = "runs/pxrd_base"
    max_atoms: int = 1024
    categories: list | None = None  # restrict training categories
    budget: int = 4_000_000
    max_batch: int = 32
 # 0 preserves legacy mean-per-microbatch updates. New runs should use
 # a fixed global structure count, e.g. 512, across every rank/microbatch.
    effective_batch_size: int = 0
    sampler_mode: str = "structure_equal"  # "structure_equal" | "stratified"
    sampling_temperature_alpha: float = 0.40
    epoch_structures: int | None = None
    val_stratified: bool = False
    val_structures: int = 2048  # deterministic ID-hash panel in structure mode
    val_seed: int = 1234  # independent of the training initialization seed
    shard_cache_capacity: int = 24  # per worker, not per rank
    shards_per_group: int = 8
    prefetch_factor: int = 4  # new large-corpus recipes can reduce this to 2
    num_workers: int = 8
    max_steps: int = 250_000
    stop_after_steps: int = 0  # absolute graceful run limit; does not change LR schedule
    warmup_steps: int = 3000
    min_lr_ratio: float = 0.05
    adamw_lr: float = 2.5e-5
    muon_lr: float = 5.0e-5
    weight_decay: float = 0.0
    grad_clip: float = 25.0
    optimizer_foreach: bool = False  # same states/update, fewer AdamW and EMA launches
    gradient_bucket_mb: float = 16_000_000 * 4 / (1024 ** 2)
    distributed_timeout_seconds: int = 1800
 # Preserve source collation by default; false is a guarded experiment.
    prepare_quotient_graph: bool | None = None
    ema_decay: float = 0.9995
    bf16: bool = True
    augment: bool = True
    log_every: int = 50
    val_every: int = 2000
    val_batches: int = 50
    validation_weights: str = "raw"  # raw, ema, or both on identical noise
    save_best_validation: bool = False
    early_stopping_patience: int = 0  # checks without joint clean-state progress
    early_stopping_min_steps: int = 20_000
    validation_min_delta: float = 0.001  # relative improvement in >=1 co-primary
    ckpt_every: int = 2000
    seed: int = 0
    compile: bool = False
    max_consecutive_skipped_updates: int = 20
    model: dict = field(default_factory=dict)
    flow: dict = field(default_factory=dict)


def load_config(path: str | None, overrides: list[str]) -> TrainConfig:
    cfg = TrainConfig()
    if path:
        import yaml

        with open(path) as handle:
            data = yaml.safe_load(handle) or {}
        for k, v in data.items():
            if k not in cfg.__dataclass_fields__:
                raise ValueError(f"Unknown training configuration key: {k}")
            setattr(cfg, k, v)
    for item in overrides:
        key, value = item.split("=", 1)
        target = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            target = getattr(target, p) if not isinstance(target, dict) else target.setdefault(p, {})
        import yaml

        parsed = yaml.safe_load(value)
        if isinstance(target, dict):
            target[parts[-1]] = parsed
        else:
            if not hasattr(target, parts[-1]):
                raise ValueError(f"Unknown training override: {key}")
            setattr(target, parts[-1], parsed)
    cfg.index = os.path.expanduser(cfg.index)
    output = Path(os.path.expanduser(cfg.out_dir))
    cfg.out_dir = str((output if output.is_absolute() else PROJECT_ROOT / output).resolve())
    if cfg.priors:
        cfg.priors = os.path.expanduser(cfg.priors)
    if cfg.lattice_prior_path:
        cfg.lattice_prior_path = os.path.expanduser(cfg.lattice_prior_path)
    if cfg.chemistry_features_manifest:
        cfg.chemistry_features_manifest = os.path.expanduser(cfg.chemistry_features_manifest)
    if cfg.observation_bank_manifest:
        cfg.observation_bank_manifest = os.path.expanduser(cfg.observation_bank_manifest)
    if cfg.model_conditions_receipt:
        cfg.model_conditions_receipt = os.path.expanduser(cfg.model_conditions_receipt)
    return cfg


def _resolve_model_conditions(cfg: TrainConfig) -> dict | None:
    """Resolve the audited model-only overlay without rewriting bank records."""
    from prism.simulation.runtime import model_conditions_contract
    digest = model_conditions_contract(asdict(cfg))
    if digest is None:
        return None
    path = Path(os.path.expanduser(cfg.model_conditions_receipt))
    cfg.model_conditions_receipt = str((path if path.is_absolute() else PROJECT_ROOT / path).resolve())
    cached = getattr(cfg, "_model_conditions", None)
    key = (cfg.model_conditions_receipt, digest, cfg.index,
           cfg.dataset_manifest_sha256, cfg.observation_bank_sha256)
    from prism.simulation.model_conditions import (
        validate_model_conditions, validate_model_condition_contract,
    )
    if cached is not None and getattr(cfg, "_model_conditions_key", None) == key:
        validate_model_condition_contract(asdict(cfg), cached)
        return cached
    receipt = validate_model_conditions(
        cfg.model_conditions_receipt, digest, index_path=cfg.index,
        dataset_manifest_sha256=cfg.dataset_manifest_sha256,
        observation_bank_sha256=cfg.observation_bank_sha256,
    )
    validate_model_condition_contract(asdict(cfg), receipt)
    cfg._model_conditions = receipt
    cfg._model_conditions_key = key
    return receipt


def select_entries(entries: list[dict], cfg: TrainConfig, *, apply_model_conditions=True) -> list[dict]:
    categories = set(cfg.categories) if cfg.categories else None
    selected = [
        e for e in entries
        if 1 <= e["n_atoms"] <= cfg.max_atoms
        and (categories is None or e["category"] in categories)
    ]
    receipt = _resolve_model_conditions(cfg) if apply_model_conditions else None
    if receipt is not None:
        from prism.simulation.model_conditions import filter_model_condition_entries
        selected = filter_model_condition_entries(selected, receipt)
    return selected

def load_entries(cfg: TrainConfig, split: str) -> list[dict]:
 # Public helper retained for membership/export tools.
    with open(cfg.index, "rb") as handle:
        index = pickle.load(handle)
    return select_entries(index[split], cfg)


def cosine_warmup(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_chemistry_features(cfg: TrainConfig) -> dict | None:
    """Bind audited chemical labels to this exact index before model creation."""
    if not cfg.chemistry_features_manifest:
        if cfg.chemistry_features_sha256:
            raise ValueError("chemistry_features_sha256 requires a manifest")
 # Chemical embeddings can be enabled with every label explicitly unknown.
 # An absent sidecar is never inferred from unrelated/source data paths.
        return None
    with open(cfg.chemistry_features_manifest, "rb") as handle:
        payload = handle.read()
    checksum = hashlib.sha256(payload).hexdigest()
    if cfg.chemistry_features_sha256 and checksum != cfg.chemistry_features_sha256:
        raise ValueError("chemistry feature manifest checksum mismatch")
    manifest = json.loads(payload)
    from prism.periodic.chemical_features import SUPPORTED_SCHEMAS
    if manifest.get("schema") not in SUPPORTED_SCHEMAS:
        raise ValueError("unsupported chemistry feature manifest schema")
    if manifest.get("index_sha256") != _file_sha256(cfg.index):
        raise ValueError("chemistry features belong to a different dataset index")
    from prism.periodic.chemical_features import INFERRED_SCHEMAS
    if manifest["schema"] in INFERRED_SCHEMAS:
        eligibility = manifest.get("training_eligibility", {})
        if eligibility.get("status") != "verified" or eligibility.get("training_ready") is not True:
            raise ValueError("inferred chemistry requires a verified training eligibility manifest")
        member_path = manifest.get("training_membership_path")
        member_sha = manifest.get("training_membership_sha256")
        if not member_path or not member_sha or _file_sha256(member_path) != member_sha:
            raise ValueError("inferred chemistry training membership checksum mismatch")
        with open(member_path) as handle:
            membership = json.load(handle)
        if membership.get("status") != "verified" or membership.get("training_index_sha256") != manifest["index_sha256"]:
            raise ValueError("inferred chemistry training membership belongs to a different index")
    cfg.chemistry_features_sha256 = checksum
    return manifest


def _step_limit(cfg: TrainConfig) -> int:
    if cfg.stop_after_steps < 0:
        raise ValueError("stop_after_steps must be nonnegative")
    return min(cfg.max_steps, cfg.stop_after_steps) if cfg.stop_after_steps else cfg.max_steps


def _resolve_lattice_prior(cfg: TrainConfig, train_entries: list[dict]) -> dict:
    """Load a train-bound calibration once and embed it in checkpoint config."""
    flow_kwargs = dict(cfg.flow)
    prior_type = flow_kwargs.get("lattice_prior_type", "legacy_volume")
    if prior_type == "fitted_q_v1":
        from prism.manifold.lattice_prior import training_membership_sha256, validate_prior_table

        table = flow_kwargs.get("lattice_prior_table", {})
        expected = flow_kwargs.get("lattice_prior_sha256", "")
        if cfg.lattice_prior_path:
            with open(cfg.lattice_prior_path) as handle:
                loaded = json.load(handle)
            loaded_sha = validate_prior_table(loaded, expected)
            if table and validate_prior_table(table, expected) != loaded_sha:
                raise ValueError("Configured and external lattice-prior tables disagree")
            table = loaded
        digest = validate_prior_table(table, expected)
        from prism.simulation.runtime import validate_lattice_setting_prior
        validate_lattice_setting_prior(asdict(cfg), table)
        fit = table["fit"]
        if fit["index_sha256"] != _file_sha256(cfg.index):
            raise ValueError("Lattice prior was fitted on a different index")
        if int(fit["max_atoms"]) != cfg.max_atoms or sorted(set(fit.get("categories") or [])) != sorted(set(cfg.categories or [])):
            raise ValueError("Lattice prior loader filters differ from the training recipe")
        if int(fit["eligible_count"]) != len(train_entries):
            raise ValueError("Lattice prior eligible training count differs")
        if fit["membership_sha256"] != training_membership_sha256(train_entries):
            raise ValueError("Lattice prior membership differs from the actual training dataset")
        if flow_kwargs.get("lattice_decode_mode", "legacy_clip") != "manifold":
            raise ValueError("fitted_q_v1 requires lattice_decode_mode=manifold")
        flow_kwargs["lattice_prior_table"] = table
        flow_kwargs["lattice_prior_sha256"] = digest
    elif prior_type == "volume_prior":
        if cfg.lattice_prior_path or flow_kwargs.get("lattice_prior_table") or flow_kwargs.get("lattice_prior_sha256"):
            raise ValueError("volume_prior forbids fitted prior assets")
        if flow_kwargs.get("flow_design") != "manifold_velocity" or flow_kwargs.get("lattice_decode_mode") != "manifold":
            raise ValueError("volume_prior requires flow_design=manifold_velocity and manifold decoding")
        if flow_kwargs.get("volume_per_atom"):
            raise ValueError("volume_prior uses the analytic atom-count prior, not category tables")
    elif prior_type == "none":
        if cfg.lattice_prior_path or flow_kwargs.get("lattice_prior_table") or flow_kwargs.get("lattice_prior_sha256"):
            raise ValueError("lattice_prior_type=none forbids fitted prior assets")
        if flow_kwargs.get("lattice_decode_mode", "legacy_clip") != "manifold":
            raise ValueError("lattice_prior_type=none requires lattice_decode_mode=manifold")
        if "volume_per_atom" in flow_kwargs:
            raise ValueError("Remove volume_per_atom when lattice_prior_type=none")
    elif prior_type == "legacy_volume":
        if cfg.lattice_prior_path or flow_kwargs.get("lattice_prior_table") or flow_kwargs.get("lattice_prior_sha256"):
            raise ValueError("A fitted lattice-prior asset requires lattice_prior_type=fitted_q_v1")
        priors_path = cfg.priors or cfg.index.replace(".pkl", "_volume_priors.json")
        if "volume_per_atom" not in flow_kwargs and os.path.exists(priors_path):
            from prism.manifold.flow import DEFAULT_VOLUME_PER_ATOM

            with open(priors_path) as handle:
                fitted = json.load(handle)
            flow_kwargs["volume_per_atom"] = {**DEFAULT_VOLUME_PER_ATOM, **fitted}
    else:
        raise ValueError("Unknown lattice_prior_type")
    cfg.flow = flow_kwargs
    return flow_kwargs


def _add_metric_totals(totals: dict, out: dict, structures: int) -> None:
    """Accumulate explicit numerator/denominator pairs, never batch means."""
    supplied = out.get("_metric_totals")
    for key, value in out.items():
        if key.startswith("_"):
            continue
        if supplied is not None and key in supplied:
            numerator, denominator = supplied[key]
        else:
            numerator, denominator = value.detach() * structures, structures
        pair = torch.stack((
            torch.as_tensor(numerator, device=value.device, dtype=torch.float64),
            torch.as_tensor(denominator, device=value.device, dtype=torch.float64),
        )).detach()
        totals[key] = totals.get(key, torch.zeros_like(pair)) + pair


def _reduce_metric_totals(totals: dict, device: torch.device, distributed: bool) -> dict:
 # Some conditional losses are absent on a rank (or a rank may have no
 # validation structures). Agree keys before issuing tensor collectives.
    keys = sorted(totals)
    if distributed:
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, keys)
        keys = sorted({key for rank_keys in gathered for key in rank_keys})
    if not keys:
        return {}
    result = torch.stack([
        totals.get(key, torch.zeros(2, device=device, dtype=torch.float64))
        for key in keys
    ])
    if distributed:
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return {
        key: float(result[i, 0] / result[i, 1]) if result[i, 1] > 0 else float("nan")
        for i, key in enumerate(keys)
    }



def _reduce_legacy_validation(totals: dict, count: int, device: torch.device, distributed: bool) -> dict:
    """Agree metric keys while retaining the historical equal-batch denominator.

 A conditional metric missing from a batch contributes zero to its numerator;
 every evaluated batch remains in the shared denominator, as in old runs.
 """
    keys = sorted(totals)
    if distributed:
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, keys)
        keys = sorted({key for rank_keys in gathered for key in rank_keys})
    result = torch.tensor([totals.get(key, 0.0) for key in keys] + [count],
                          device=device, dtype=torch.float64)
    if distributed:
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return {key: float(result[i] / max(1.0, result[-1])) for i, key in enumerate(keys)}


def _capture_rng(device: torch.device) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def _structure_resume_signature(cfg: TrainConfig, world: int) -> dict:
 # Worker counts, cache/prefetch depth, output and reporting frequency may
 # change on resume; data order, mathematical recipe and world size may not.
    resume_config = asdict(cfg)
    for key in (
        "out_dir", "index", "priors", "lattice_prior_path", "num_workers", "shard_cache_capacity",
        "legacy_resume_index_sha256",
        "prefetch_factor", "log_every", "val_every", "ckpt_every",
        "stop_after_steps", "chemistry_features_manifest", "optimizer_foreach",
        "observation_bank_manifest", "model_conditions_receipt", "observation_bank_prefetch",
        "gradient_bucket_mb", "distributed_timeout_seconds", "prepare_quotient_graph",
    ):
        resume_config.pop(key, None)
    if not cfg.chemistry_features_sha256:
        resume_config.pop("chemistry_features_sha256", None)
    if not cfg.model_conditions_receipt:
        resume_config.pop("model_conditions_sha256", None)
    if not cfg.observation_bank_manifest:
 # Newly introduced disabled fields must not break old online resumes.
        for key in ("observation_bank_sha256", "observation_bank_seed",
                    "observation_bank_seed_protocol"):
            resume_config.pop(key, None)
 # Validation cadence defines patience in the new monitor policy.
    if cfg.save_best_validation or cfg.early_stopping_patience:
        resume_config["val_every"] = cfg.val_every
    else:
        for key in ("validation_weights", "save_best_validation", "early_stopping_patience",
                    "early_stopping_min_steps", "validation_min_delta"):
 # Keep old structure-mode checkpoints compatible with defaults.
            if getattr(cfg, key) == getattr(TrainConfig(), key):
                resume_config.pop(key, None)
    for key in ("sampler_mode", "sampling_temperature_alpha", "epoch_structures", "val_stratified"):
        if getattr(cfg, key) == getattr(TrainConfig(), key):
            resume_config.pop(key, None)
    sampler_version = (
        StratifiedStructureBatchSampler.VERSION
        if cfg.sampler_mode == "stratified"
        else StructureBatchSampler.VERSION
    )
    signature = {
        "sampler": sampler_version,
        "index_sha256": _file_sha256(cfg.index),
        "world_size": world,
        "config": resume_config,
    }
    if cfg.simulation_version:
        from prism.simulation.replay import implementation_digest
 # Online observations are part of the mathematical training recipe.
 # Old signatures without this identity require a fresh run.
        signature["simulation_implementation_sha256"] = implementation_digest()
    return signature


def _fetch_bank_observations(bank, batch, context, *, step, epoch, training, seed,
                             pin_memory=False):
    from prism.simulation.contracts import SceneBatchMetadata
    if not isinstance(context, SceneBatchMetadata):
        raise TypeError("bank training requires chemistry-bound SceneBatchMetadata")
    return bank.fetch(
        batch.ids, context.record_digests, context.splits, family_ids=context.family_ids,
        step=step, epoch=epoch, occurrence=0, training=training, seed=seed,
        pin_memory=pin_memory,
    )


@contextmanager
def _prepared_update_batches(flow, batches, count, device, *, epoch, prefetch):
    """Overlap one immutable bank read with GPU work within a complete update.

 The single reader owns next(loader) and bank.fetch while active. It never
 crosses an optimizer boundary: a skipped update must keep the same Flow
 step for the next observation selection. Only bank selection/read runs in
 this thread, with captured step/epoch/seed; Flow RNG stays on the main thread.
 """
    bank = getattr(flow, "observation_bank", None)
    if not prefetch or bank is None:
        yield ((batch, context, None) for batch, context in
               (next(batches) for _ in range(count)))
        return
    step, training, seed = int(flow.step), bool(flow.training), flow.observation_bank_seed
    def read():
        batch, context = next(batches)
 # CUDA's current device is thread-local. Pinning on a new reader
 # thread must inherit this rank's device rather than initialize GPU 0.
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            cached = _fetch_bank_observations(
                bank, batch, context, step=step, epoch=epoch, training=training,
                seed=seed, pin_memory=device.type == "cuda",
            )
        return batch, context, cached
 # A bounded pending future plus the current batch. shutdown joins before a
 # checkpoint, validation, bank close or exception can reuse the reader.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pxrd-bank") as pool:
        def prepared():
            pending = pool.submit(read) if count else None
            for i in range(count):
                result = pending.result()
                pending = pool.submit(read) if i + 1 < count else None
                yield result
        yield prepared()


def training_loss_from_cpu_batch(flow, batch, context, device, *, generator=None,
                                 return_metric_totals=False, epoch=0,
                                 cached_observations=None):
    """Load a public bank view or prepare the original online observation.

 Selection uses the real optimizer step and dataset epoch, with an independent
 bank seed. It never consumes the model/noise generator. Candidate combs and
 self-condition spectra remain online inside the model.
 """
    kwargs = dict(return_metric_totals=return_metric_totals)
    if generator is not None:
        kwargs["generator"] = generator
    bank = getattr(flow, "observation_bank", None)
    if bank is not None:
        kwargs["cached_observations"] = (
            cached_observations if cached_observations is not None else
            _fetch_bank_observations(
                bank, batch, context, step=int(flow.step), epoch=epoch,
                training=flow.training, seed=flow.observation_bank_seed,
            )
        )
    elif cached_observations is not None:
        raise ValueError("prefetched observations require the bound observation bank")
    elif hasattr(flow, "prepare_training_observations"):
        kwargs["observations"] = flow.prepare_training_observations(
            batch, context, device=device, generator=generator,
        )
    return flow.training_loss(batch.to(device), context.to(device), **kwargs)


def _train_structure_weighted(
    cfg, flow, optimizer, scheduler, ema, train_set, sampler, loader,
    validate, monitor, all_reduce_gradients, writer, device, rank, world, resume_state, signature,
    zero_gradients=None, stop_request=None,
):
    """Optimize sum_i loss_i / N_global with one reduction/clip per update."""
    distributed = world > 1
    step_limit = _step_limit(cfg)
    step = int(resume_state["step"]) if resume_state else 0
    epoch, next_update = 0, 0
    seen_structures, optimized_structures, skipped_updates, data_updates = 0, 0, 0, 0
    if resume_state:
        saved = resume_state.get("training_state")
        if saved is None or saved.get("resume_signature") != signature:
            raise ValueError("Structure-mode checkpoint identity changed during setup")
        epoch, next_update = int(saved["epoch"]), int(saved["next_update"])
        seen_structures = int(saved["seen_structures"])
        optimized_structures = int(saved["optimized_structures"])
        skipped_updates = int(saved["skipped_updates"])
        data_updates = int(saved["data_updates"])
        if rank < len(saved.get("rng_by_rank", ())):
            _restore_rng(saved["rng_by_rank"][rank], device)
        else:
            random.seed(cfg.seed + 1000 * rank + step)
            np.random.seed((cfg.seed + 1000 * rank + step) % 2**32)
        if next_update >= len(sampler.updates):
            epoch, next_update = epoch + 1, 0
    else:
        random.seed(cfg.seed + 1000 * rank)
        np.random.seed((cfg.seed + 1000 * rank) % 2**32)

 # Epoch is transported in sampler indices; these workers/cache can persist.
    train_loader = loader(train_set, sampler)
    running: dict = {}
    t0 = time.time()
    logged_steps = step
    consecutive_skips = 0
    ckpt_path = os.path.join(cfg.out_dir, "last.pt")
    flow.train()

    def save_checkpoint(cursor_epoch: int, cursor_update: int) -> None:
        rng = _capture_rng(device)
        rng_by_rank = [None] * world if rank == 0 else None
        if distributed:
            dist.gather_object(rng, rng_by_rank, dst=0)
        else:
            rng_by_rank = [rng]
        if rank != 0:
            return
        training_state = {
            "version": 1,
            "resume_signature": signature,
            "epoch": cursor_epoch,
            "next_update": cursor_update,
            "seen_structures": seen_structures,
            "optimized_structures": optimized_structures,
            "skipped_updates": skipped_updates,
            "data_updates": data_updates,
            "rng_by_rank": rng_by_rank,
        }
        state = {
            "model": flow.model.state_dict(), "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "step": step, "config": asdict(cfg), "training_state": training_state,
            "validation_monitor": monitor.state_dict(),
        }
        torch.save(state, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        if step % (cfg.ckpt_every * 10) == 0:
            torch.save(
                {"ema": ema.state_dict(), "step": step, "config": asdict(cfg)},
                os.path.join(cfg.out_dir, f"ema_{step:07d}.pt"),
            )

    def save_update_checkpoint(update: int) -> None:
        cursor_epoch, cursor_update = epoch, update + 1
        if cursor_update == len(sampler.updates):
            cursor_epoch, cursor_update = epoch + 1, 0
        save_checkpoint(cursor_epoch, cursor_update)

    def interrupted() -> bool:
        return stop_request is not None and stop_request.synchronize(device, distributed)

    stop_requested = monitor.stopped
    while step < step_limit and not stop_requested:
        sampler.set_epoch(epoch, start_update=next_update)
        train_set.set_epoch(epoch)
        batches = iter(train_loader)
        for update in range(next_update, len(sampler.updates)):
            if zero_gradients is None:
                optimizer.zero_grad(set_to_none=True)
            else:
                zero_gradients()
            update_totals: dict = {}
            local_count = 0
            flow.step = step
            with _prepared_update_batches(
                flow, batches, len(sampler.updates[update]), device,
                epoch=epoch, prefetch=cfg.observation_bank_prefetch,
            ) as prepared:
                for batch, sticks, cached in prepared:
                    structures = batch.batch_size
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16):
                        out = training_loss_from_cpu_batch(
                            flow, batch, sticks, device, return_metric_totals=True, epoch=epoch,
                            cached_observations=cached,
                        )
 # Flow normalizes each crystal internally. Undo only its
 # final batch mean; do not reweight atoms/orbits/sources.
                    (out["loss"] * structures).backward()
                    local_count += structures
                    _add_metric_totals(update_totals, out, structures)
            counts = torch.tensor(local_count, device=device, dtype=torch.int64)
            if distributed:
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            global_count = int(counts)
            if global_count != sampler.update_sizes[update] or global_count < 1:
                raise RuntimeError("loader structure count disagrees with the global update plan")

 # This is manual distributed reduction, not DistributedDataParallel:
 # no microbatch synchronizations/no_sync context are required.
            all_reduce_gradients(divisor=global_count)
            grad_norm = torch.nn.utils.clip_grad_norm_(flow.parameters(), cfg.grad_clip)
            seen_structures += global_count
            data_updates += 1
            if not bool(torch.isfinite(grad_norm)):
                skipped_updates += 1
                consecutive_skips += 1
                if rank == 0:
                    print(f"[skip] update={data_updates} step={step} nonfinite_grad "
                          f"global_structures={global_count}", flush=True)
                stop_requested = interrupted()
                if stop_requested:
                    save_update_checkpoint(update)
                    break
                if consecutive_skips >= cfg.max_consecutive_skipped_updates:
                    raise FloatingPointError("too many consecutive nonfinite optimizer updates")
 # Data cursor advances; scheduler, EMA and optimizer step do not.
                continue

            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                if cfg.optimizer_foreach:
                    torch._foreach_lerp_(list(ema.parameters()), list(flow.model.parameters()), 1.0 - cfg.ema_decay)
                else:
                    for pe, pm in zip(ema.parameters(), flow.model.parameters()):
                        pe.lerp_(pm.detach(), 1.0 - cfg.ema_decay)
            step += 1
            optimized_structures += global_count
            consecutive_skips = 0
            for key, pair in update_totals.items():
                running[key] = running.get(key, torch.zeros_like(pair)) + pair
            norm_pair = torch.stack((grad_norm.detach().double(), grad_norm.new_ones(()).double()))
            running["grad_norm"] = running.get("grad_norm", torch.zeros_like(norm_pair)) + norm_pair
 # Expose the first successful fresh or restored update promptly.
            first_resumed_step = int(resume_state["step"]) + 1 if resume_state else 1
            if step == first_resumed_step or step % cfg.log_every == 0:
                msg = _reduce_metric_totals(running, device, distributed)
                if rank == 0:
                    rate = (step - logged_steps) / (time.time() - t0)
                    print(f"step {step} " + " ".join(f"{k}={v:.4f}" for k, v in msg.items())
                          + f" global_structures={global_count} seen={seen_structures}"
                          + f" skipped={skipped_updates} lr={scheduler.get_last_lr()[0]:.2e}"
                          + f" {rate:.6f} updates/s {1.0 / rate:.3f} s/update", flush=True)
                    for key, value in msg.items():
                        writer.add_scalar(f"train/{key}", value, step)
                    writer.add_scalar("train/global_structures", global_count, step)
                    writer.add_scalar("train/seen_structures", seen_structures, step)
                    writer.add_scalar("train/optimized_structures", optimized_structures, step)
                    writer.add_scalar("train/skipped_updates", skipped_updates, step)
                running = {}
                t0, logged_steps = time.time(), step
            stop_requested = interrupted()
 # A due validation must finish even after a stop request so paired
 # metrics, monitor state and restored RNG remain resumable.
            if step % cfg.val_every == 0:
                val = validate()
                if rank == 0:
                    print(f"[val] step {step} " + " ".join(f"{k}={v:.4f}" for k, v in val.items()), flush=True)
                    for key, value in val.items():
                        writer.add_scalar(f"val/{key}", value, step)
                stopped_by_monitor = monitor.observe(val, step, flow.model, ema)
                stop_requested = interrupted() or stopped_by_monitor
            if step % cfg.ckpt_every == 0 or step >= step_limit or stop_requested:
                save_update_checkpoint(update)
            if step >= step_limit or stop_requested:
                break
        epoch, next_update = epoch + 1, 0
    if stop_request is not None and stop_request.requested and rank == 0:
        print(f"[stop] saved complete checkpoint at step {step}: {ckpt_path}", flush=True)
    if writer is not None:
        writer.close()



def budget_view(entries: list[dict], extra: int) -> list[dict]:
    """Include PXRD tokens in both legacy and structure sampler attention costs."""
    if extra < 0:
        raise ValueError("pattern_tokens must be nonnegative")
    return [dict(entry, n_atoms=entry["n_atoms"] + extra) for entry in entries]


def _resolve_observation_bank(cfg: TrainConfig, *, index=None, verify_shards=False):
    """Bind the complete eligible corpus once, before allocating the model.

 Finalization hashes all payloads once before publishing the pinned manifest.
 Normal rank startup checks that attestation, ledger hashes, coverage and file
 metadata; it must not reread a terabyte on every rank or every batch.
 """
    from prism.simulation.runtime import observation_bank_contract
    contract = observation_bank_contract(asdict(cfg))
    if contract is None:
        return None
    from prism.simulation.observation_bank import ObservationBank, simulation_physics_fingerprint
    from prism.simulation.replay import implementation_digest
    from prism.simulation.sampling import REGIMES
    if index is None:
        with open(cfg.index, "rb") as handle:
            index = pickle.load(handle)
    selected = {split: select_entries(index.get(split, []), cfg, apply_model_conditions=False)
                for split in ("train", "val", "test")}
    receipt = _resolve_model_conditions(cfg)
    flow_kwargs = _resolve_lattice_prior(cfg, select_entries(index.get("train", []), cfg))
    bank_prior_sha256 = flow_kwargs.get("lattice_prior_sha256", "")
    if receipt is not None:
 # The bank was rendered from true lattices, independently of the new
 # generator noise prior. The receipt proves this explicit reuse.
        bank_prior_sha256 = receipt["bank_binding"]["source_identity"]["lattice_prior_sha256"]
    identity = dict(
        index_sha256=_file_sha256(cfg.index),
        dataset_manifest_sha256=cfg.dataset_manifest_sha256,
        simulation_config_sha256=simulation_physics_fingerprint(cfg.simulation),
        implementation_sha256=implementation_digest(),
        lattice_prior_sha256=bank_prior_sha256,
        source_commit=index.get("source_commit"),
        max_atoms=cfg.max_atoms, categories=cfg.categories,
    )
    path = Path(os.path.expanduser(cfg.observation_bank_manifest))
    cfg.observation_bank_manifest = str((path if path.is_absolute() else PROJECT_ROOT / path).resolve())
    bank = ObservationBank(
        cfg.observation_bank_manifest, expected_manifest_sha256=contract[0],
        expected_identity=identity, verify_shards=verify_shards,
    )
    try:
        counts = bank.validate_entries(selected)
        if receipt is not None:
            from prism.simulation.model_conditions import validate_model_condition_membership
            validate_model_condition_membership(index, receipt)
        if bank.spec["train_views"] != {regime: 2 for regime in REGIMES}:
            raise ValueError("this training bank recipe requires exactly two views per regime")
        if bank.spec["fixed_views"] != {"val": 1, "test": 1}:
            raise ValueError("bank validation/test require one fixed independent view")
        if (list(bank.spec["regime_weights"]) != list(cfg.simulation["regime_weights"])
                or bank.spec["curriculum_steps"] != cfg.simulation["curriculum_steps"]):
            raise ValueError("bank regime curriculum differs from the configured simulation")
    except BaseException:
        bank.close()
        raise
    previous = getattr(cfg, "_observation_bank", None)
    if previous is not None:
        previous.close()
    cfg._observation_bank = bank
    cfg._observation_bank_counts = counts
    return bank


def _validate_run_config(cfg: TrainConfig) -> None:
    """Every training artifact belongs to this PXRD checkout, never SALA workspaces."""
    root = (PROJECT_ROOT / "runs").resolve()
    out = Path(os.path.expanduser(cfg.out_dir))
    out = (out if out.is_absolute() else PROJECT_ROOT / out).resolve()
    if out == root or root not in out.parents:
        raise ValueError(f"Training out_dir must be a run directory under {root}")
    cfg.out_dir = str(out)
    validate_checkpoint_config(asdict(cfg))
    if cfg.simulation_version:
        if cfg.core_version not in {CORE_VERSION, GENERATOR_CORE_VERSION, PERIODIC_GENERATOR_CORE_VERSION, STANDARD_DIT_CORE_VERSION}:
            raise ValueError(" training requires the current core/data version; legacy versions are load-only")
        from prism.simulation.engine import resolve_config
        from prism.simulation.data import validate_dataset_manifest, file_sha256
        from prism.simulation.runtime import q_adapter_contract
        if cfg.categories:
            raise ValueError(" does not partition training by material category")
        if cfg.chemistry_features_manifest:
            raise ValueError(" requires finalized inline chemistry, not a runtime sidecar overlay")
        scfg = resolve_config(cfg.simulation)
        if cfg.observation_bank_manifest and scfg.high_fidelity_fraction != 0:
            raise ValueError("observation bank supports only high_fidelity_fraction=0; Debye quota coverage is not defined")
        expected = q_adapter_contract()
        if any(getattr(scfg.grid, k) != expected[k] for k in ("q_min", "q_max", "n_bins")):
            raise ValueError("simulation grid differs from the frozen model Q adapter")
        if scfg.replay_root:
            from dataclasses import replace
            scfg=replace(scfg,replay_root=str((PROJECT_ROOT / Path(os.path.expanduser(scfg.replay_root))).resolve()))
        if scfg.replay_catalog:
            from dataclasses import replace
            scfg=replace(scfg,replay_catalog=str((PROJECT_ROOT / Path(os.path.expanduser(scfg.replay_catalog))).resolve()))
        if scfg.high_fidelity_fraction > 0 and not cfg.observation_bank_manifest:
            from prism.simulation.replay import load_catalog
            if not scfg.replay_catalog:
                raise FileNotFoundError(" high-fidelity quota requires a prepared frozen replay_catalog")
            load_catalog(scfg.replay_catalog)
            catalog_digest=file_sha256(scfg.replay_catalog)
            if cfg.replay_catalog_sha256 and cfg.replay_catalog_sha256!=catalog_digest:
                raise ValueError("replay catalog changed")
            cfg.replay_catalog_sha256=catalog_digest
        cfg.simulation = asdict(scfg)
        cfg.index = str((PROJECT_ROOT / Path(os.path.expanduser(cfg.index))).resolve())
        if not cfg.dataset_manifest:
            raise ValueError(" requires a validated dataset_manifest after migration")
        cfg.dataset_manifest = str((PROJECT_ROOT / Path(os.path.expanduser(cfg.dataset_manifest))).resolve())
        validate_dataset_manifest(cfg.dataset_manifest, cfg.index)
        digest = file_sha256(cfg.dataset_manifest)
        if cfg.dataset_manifest_sha256 and cfg.dataset_manifest_sha256 != digest:
            raise ValueError("dataset manifest checksum mismatch")
        cfg.dataset_manifest_sha256 = digest
        _resolve_model_conditions(cfg)
        if cfg.observation_bank_manifest:
            _resolve_observation_bank(cfg)
    elif cfg.simulation:
        raise ValueError("simulation parameters require simulation_version")
    if cfg.effective_batch_size and cfg.core_version not in {CORE_VERSION, GENERATOR_CORE_VERSION, PERIODIC_GENERATOR_CORE_VERSION, STANDARD_DIT_CORE_VERSION}:
        raise ValueError("Structure-weighted PXRD runs require the explicit current core_version")
    if cfg.sampler_mode not in {"structure_equal", "stratified"}:
        raise ValueError("sampler_mode must be 'structure_equal' or 'stratified'")
    is_cond_only = (
        cfg.model.get("architecture") == "standard_orbit_dit"
        and cfg.model.get("pxrd_conditioning_mode", "condition_only") == "condition_only"
    )
    if is_cond_only:
        if cfg.pattern_tokens != 0:
            raise ValueError("condition_only PXRD mode appends 0 pattern tokens to the DiT sequence; set pattern_tokens=0")
    elif cfg.pattern_tokens != 256:
        raise ValueError("The current PXRD encoder emits 256 tokens; pattern_tokens must agree")


def _validate_resume_recipe(cfg: TrainConfig, state: dict) -> None:
    """Reject recipe changes before loading model or optimizer tensors."""
    saved = state.get("config")
    if not isinstance(saved, dict):
        raise ValueError("Resume checkpoint has no training config")
    validate_checkpoint_config(saved)
    if saved.get("core_version") != cfg.core_version:
        raise ValueError("core/data version changed; use a new run instead of resuming")
    validate_simulation_resume(saved, asdict(cfg))
    from prism.simulation.runtime import coordinate_loss_contract
    if coordinate_loss_contract(saved) != coordinate_loss_contract(asdict(cfg)):
        raise ValueError("coordinate loss mode/weight changed; use a new run instead of resuming")
    if cfg.effective_batch_size:
        return  # full configuration/index/RNG/cursor identity is checked separately
    if state.get("training_state"):
        raise ValueError("Cannot resume a structure-weighted checkpoint in legacy mode")
 # Legacy checkpoints have no cursor/RNG identity. Preserve their mathematical
 # recipe and strict tensor/optimizer load; do not promise exact replay.
    defaults = asdict(TrainConfig())
    resolve = lambda value: str(Path(os.path.expanduser(value)).resolve()) if value else ""
    saved_index = resolve(saved.get("index", defaults["index"]))
    requested_index = resolve(cfg.index)
    expected = cfg.legacy_resume_index_sha256.strip().lower()
    if saved_index != requested_index and not expected:
        raise ValueError("Legacy resume index path changed; supply legacy_resume_index_sha256 "
                         "for an explicit verified relocation")
    if expected:
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError("legacy_resume_index_sha256 must be a SHA-256 hex digest")
        if not Path(saved_index).is_file() or not Path(requested_index).is_file():
            raise ValueError("Both original and relocated legacy indexes must be available for verification")
        if _file_sha256(saved_index) != expected or _file_sha256(requested_index) != expected:
            raise ValueError("Legacy resume index checksum mismatch")
    saved_manifest = resolve(saved.get("chemistry_features_manifest", ""))
    if saved_manifest != resolve(cfg.chemistry_features_manifest):
        raise ValueError("Legacy resume chemistry feature manifest path changed")
    if saved.get("chemistry_features_sha256", "") != cfg.chemistry_features_sha256:
        raise ValueError("Legacy resume chemistry feature manifest checksum changed")
 # The historical TokenBudgetBatchSampler default was eight shards/group.
    if saved.get("shards_per_group", 8) != cfg.shards_per_group:
        raise ValueError("Legacy resume shards_per_group changed")
    fields = ("model", "flow", "pattern", "pxrd_flow", "pattern_tokens",
              "max_atoms", "categories", "budget", "max_batch", "max_steps",
              "warmup_steps", "min_lr_ratio", "adamw_lr", "muon_lr",
              "weight_decay", "grad_clip", "ema_decay", "bf16", "augment", "seed")
    changed = [key for key in fields
               if saved.get(key, defaults[key]) != getattr(cfg, key)]
    if changed:
        raise ValueError("Legacy resume recipe changed: " + ", ".join(changed)
                         + "; use a new run instead of silently migrating it")



def _create_summary_writer(log_dir: str):
 # Keep the dependency lazy, but include import errors in setup consensus.
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(log_dir)


def _initialize_training_writer(cfg: TrainConfig, rank: int, summary: str):
    """No rank may start loading/training after a rank-zero logging failure."""
    writer, setup_error = None, None
    temporary = None
    if rank == 0:
        try:
            writer = _create_summary_writer(os.path.join(cfg.out_dir, "tb"))
            config_path = Path(cfg.out_dir) / "config.json"
            temporary = config_path.with_name(f".config.json.{os.getpid()}.tmp")
            with temporary.open("w") as handle:
                json.dump(asdict(cfg), handle, indent=2)
            os.replace(temporary, config_path)
            print(summary, flush=True)
        except Exception as exc:
            setup_error = f"{type(exc).__name__}: {exc}"
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as exc:
                    setup_error = setup_error or f"{type(exc).__name__}: {exc}"
    try:
        collective_raise(setup_error, "training log initialization")
    except Exception:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass  # Cleanup must not replace the original collective error.
        raise
    return writer


def _prepare_quotient_graph(cfg: TrainConfig) -> bool:
    """Preserve source collation unless a guarded experiment opts out."""
    audited = (cfg.model.get("architecture") in {"manifold_periodic", "standard_orbit_dit"}
               and cfg.model.get("periodic_representation") == "partner_ports"
               and cfg.flow.get("flow_design") == "manifold_velocity"
               and cfg.flow.get("endpoint_objective") == "supercell_endpoint")
    if cfg.prepare_quotient_graph is None:
        return True
    if not isinstance(cfg.prepare_quotient_graph, bool):
        raise ValueError("prepare_quotient_graph must be true, false or null")
    if not cfg.prepare_quotient_graph and not audited:
        raise ValueError("prepare_quotient_graph=false requires the audited PRISM "
                         "supercell_endpoint partner_ports path")
    return cfg.prepare_quotient_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    distributed = "RANK" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
 # NCCL object collectives also use the current CUDA device.
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if (not isinstance(cfg.distributed_timeout_seconds, int)
            or cfg.distributed_timeout_seconds < 1):
        raise ValueError("distributed_timeout_seconds must be a positive integer")
    if distributed:
        dist.init_process_group("nccl", device_id=device,
                                timeout=timedelta(seconds=cfg.distributed_timeout_seconds))
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    startup_error = None
    try:
        step_limit = _step_limit(cfg)
        _validate_run_config(cfg)
        if cfg.effective_batch_size < 0 or cfg.num_workers < 0:
            raise ValueError("effective_batch_size and num_workers must be nonnegative")
        if min(cfg.log_every, cfg.val_every, cfg.ckpt_every, cfg.prefetch_factor,
               cfg.max_consecutive_skipped_updates) < 1:
            raise ValueError("intervals, prefetch_factor and skip limit must be positive")
        if cfg.effective_batch_size and cfg.val_structures < 1:
            raise ValueError("val_structures must be positive in structure mode")
        if cfg.validation_weights not in {"raw", "ema", "both"}:
            raise ValueError("validation_weights must be raw, ema, or both")
        if cfg.early_stopping_patience < 0 or cfg.early_stopping_min_steps < 0:
            raise ValueError("early-stopping counts must be nonnegative")
        if not 0 <= cfg.validation_min_delta < 1 or cfg.weight_decay < 0:
            raise ValueError("invalid validation_min_delta or weight_decay")
        if cfg.save_best_validation or cfg.early_stopping_patience:
            if not cfg.effective_batch_size or cfg.validation_weights not in {"ema", "both"}:
                raise ValueError("joint validation monitoring requires structure mode and EMA validation")
            if not has_clean_state_metrics(cfg.flow):
                raise ValueError("joint validation monitoring requires x prediction or fullcell_orbit_velocity diagnostics")
        if not math.isfinite(cfg.gradient_bucket_mb) or cfg.gradient_bucket_mb <= 0:
            raise ValueError("gradient_bucket_mb must be finite and positive")
        _prepare_quotient_graph(cfg)
        os.makedirs(cfg.out_dir, exist_ok=True)
    except Exception as exc:
        startup_error = f"{type(exc).__name__}: {exc}"
    collective_raise(startup_error, "training configuration")
    run_identity = assert_rank_consensus("training run configuration", {
        "config": asdict(cfg), "launch_run_id": os.environ.get("PXRD_RUN_ID", ""),
    })
    checkpoint_identity = synchronize_checkpoint(
        Path(cfg.out_dir) / "last.pt", local_rank, device,
        timeout_seconds=cfg.distributed_timeout_seconds,
    )
    if rank == 0:
        print(f"distributed startup: world={world} config={run_identity[:16]} "
              f"checkpoint={checkpoint_identity} "
              f"gradient_bucket_mib={cfg.gradient_bucket_mb:g} "
              f"quotient_graph={_prepare_quotient_graph(cfg)}", flush=True)
    if local_rank == 0:
        affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        print(f"node resources: rank={rank} cpu_affinity={affinity} "
              f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')} "
              f"dataloader_workers_per_rank={cfg.num_workers}", flush=True)
    torch.manual_seed(cfg.seed)  # identical initialization on every rank
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

 # Read the index once before resolving a data-dependent prior.
    with open(cfg.index, "rb") as handle:
        index = pickle.load(handle)
    train_entries = select_entries(index["train"], cfg)
    val_entries = select_entries(index["val"], cfg)
    del index
    if not train_entries or not val_entries:
        raise ValueError("training and validation splits must both be nonempty")
    chemistry_manifest = _resolve_chemistry_features(cfg)
    flow_kwargs = _resolve_lattice_prior(cfg, train_entries)
    if rank == 0 and cfg.model_conditions_receipt:
        print(f"audited model conditions: {cfg.model_conditions_sha256} "
              f"| eligible train={len(train_entries)} val={len(val_entries)} "
              "| original observation records/bank retained", flush=True)
    if rank == 0:
        if flow_kwargs.get("lattice_prior_type", "legacy_volume") == "fitted_q_v1":
            print(f"lattice prior fitted_q_v1: {flow_kwargs['lattice_prior_sha256']} "
                  f"| calibrated structures={len(train_entries)}", flush=True)
        elif flow_kwargs.get("lattice_prior_type") == "volume_prior":
            print("PRISM analytic lattice prior: volume=17.784423*N, log-length std=.30, angle std=.20", flush=True)
        elif flow_kwargs.get("lattice_prior_type") == "none":
            print("lattice prior disabled: raw constrained q, standard Gaussian flow source", flush=True)
        elif "volume_per_atom" in flow_kwargs:
            print(f"lattice prior volume/atom: {flow_kwargs['volume_per_atom']}", flush=True)
    if rank == 0 and cfg.model.get("chemical_features") and chemistry_manifest is None:
        print(("chemical features enabled from verified inline records" if cfg.simulation_version else "chemical features enabled with explicit unknown labels; no audited sidecar supplied"), flush=True)
    if rank == 0 and chemistry_manifest is not None:
        print(f"chemical features: {cfg.chemistry_features_sha256} "
              f"| manifest={cfg.chemistry_features_manifest}", flush=True)
    flow_cfg = FlowConfig(**flow_kwargs)
    model = build_pxrd_model(PXRDConfig(crystal=dict(cfg.model), simulation_version=cfg.simulation_version,
                                       q_adapter=cfg.q_adapter, **cfg.pattern))
    flow = build_pxrd_flow(model, flow_cfg, PXRDFlowConfig(**cfg.pxrd_flow), simulation=cfg.simulation).to(device)
    flow.step = 0
    if cfg.observation_bank_manifest:
        flow.bind_observation_bank(
            cfg._observation_bank, seed=cfg.observation_bank_seed,
            selection_seed_protocol=cfg.observation_bank_seed_protocol,
        )
    lat_param_prefixes = (
        "lattice_geom_proj.",
        "lattice_axis_emb.",
        "lattice_mixer.",
        "lattice_vel_head.",
        "spectral_pooler.to_lattice.",
        "axis_comb_proj.",
    )
    def _apply_lattice_param_scales(mod):
        if cfg.lattice_lr_scale != 1.0 or cfg.lattice_wd_scale != 1.0:
            for pname, param in mod.named_parameters():
                if any(pname.startswith(pfx) for pfx in lat_param_prefixes):
                    param._sala_lr_scale = float(cfg.lattice_lr_scale)
                    param._sala_wd_scale = float(cfg.lattice_wd_scale)

    _apply_lattice_param_scales(flow.model)
    n_params = sum(p.numel() for p in flow.parameters() if p.requires_grad)
    optimizer, audit = build_hybrid_muon_optimizer(
        flow.model,
        adamw_lr=cfg.adamw_lr,
        adamw_weight_decay=cfg.weight_decay,
        config={
            "lr": cfg.muon_lr,
            "momentum": 0.95,
            "nesterov": True,
            "ns_steps": 5,
            "weight_decay": cfg.weight_decay,
            "min_dim": 128,
            "max_aspect_ratio": 8.0,
            "adamw_betas": (0.9, 0.95),
            "adamw_eps": 1e-8,
            "foreach": cfg.optimizer_foreach,
        },
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: cosine_warmup(s, cfg.warmup_steps, cfg.max_steps, cfg.min_lr_ratio))
    ema = copy.deepcopy(flow.model).eval().requires_grad_(False)
    step = 0
    resume_state = None
    resume_signature = _structure_resume_signature(cfg, world) if cfg.effective_batch_size else None
    ckpt_path = os.path.join(cfg.out_dir, "last.pt")
    restore_error = None
    try:
        load_ckpt_path = ckpt_path if checkpoint_identity["exists"] else (
            str((PROJECT_ROOT / Path(os.path.expanduser(cfg.resume_from))).resolve())
            if cfg.resume_from else ""
        )
        if load_ckpt_path and os.path.isfile(load_ckpt_path):
            state = torch.load(load_ckpt_path, map_location="cpu", weights_only=False)
            _validate_resume_recipe(cfg, state)
            if bool(cfg.effective_batch_size) != bool(state.get("training_state")):
                raise ValueError("Cannot resume between legacy and structure modes; use a new out_dir")
            sig_changed = (
                cfg.effective_batch_size
                and state["training_state"].get("resume_signature") != resume_signature
            )
            if sig_changed and not cfg.allow_recipe_continuation:
                raise ValueError(
                    "Structure-mode resume requires a matching index, recipe, world "
                    "size and saved data cursor; use a new out_dir for a new recipe."
                )
            if (cfg.save_best_validation or cfg.early_stopping_patience) and not state.get("validation_monitor"):
                raise ValueError("Monitored training cannot resume without its saved validation-monitor state")
            if sig_changed:
                state["training_state"] = copy.deepcopy(state["training_state"])
                state["training_state"]["resume_signature"] = resume_signature
                if cfg.lattice_merge_ckpt and float(cfg.lattice_merge_alpha) > 0.0:
                    merge_p = Path(os.path.expanduser(cfg.lattice_merge_ckpt))
                    merge_p = (merge_p if merge_p.is_absolute() else PROJECT_ROOT / merge_p).resolve()
                    if merge_p.is_file():
                        m_state = torch.load(str(merge_p), map_location="cpu", weights_only=False)
                        alpha_m = float(cfg.lattice_merge_alpha)
                        for dict_key in ("model", "ema"):
                            if dict_key in state and dict_key in m_state:
                                for k, v in state[dict_key].items():
                                    if isinstance(v, torch.Tensor) and any(k.startswith(pfx) for pfx in lat_param_prefixes):
                                        if k in m_state[dict_key]:
                                            state[dict_key][k] = ((1.0 - alpha_m) * v.float() + alpha_m * m_state[dict_key][k].float()).to(v.dtype)
                        del m_state
                        if rank == 0:
                            print(f"merged lattice branch weights (alpha={alpha_m:.2f}) from {merge_p}", flush=True)
            resume_state = {"step": state["step"], "training_state": state.get("training_state"),
                            "validation_monitor": state.get("validation_monitor")}
            flow.model.load_state_dict(state["model"])
            _apply_lattice_param_scales(flow.model)
            ema.load_state_dict(state["ema"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            step = int(state["step"])
            del state  # release CPU checkpoint tensors after loading optimizer/model
            if rank == 0:
                print(f"resumed from step {step} (lattice_lr_scale={cfg.lattice_lr_scale}, lattice_wd_scale={cfg.lattice_wd_scale})", flush=True)
    except Exception as exc:
        restore_error = f"{type(exc).__name__}: {exc}"
    collective_raise(restore_error, "checkpoint restore")
    assert_rank_consensus("restored training state", {
        "checkpoint": checkpoint_identity, "step": step,
        "signature": resume_signature,
        "training_state": (resume_state or {}).get("training_state", {}).get("resume_signature")
                          if (resume_state or {}).get("training_state") else None,
    })
    if distributed:
        for p in flow.parameters():
            dist.broadcast(p.data, src=0)
        for p in ema.parameters():
            dist.broadcast(p.data, src=0)
    torch.manual_seed(cfg.seed + 1000 * rank + step)

 # Keep FP32 parameter gradients as persistent bucket views. All local
 # microbatches complete before collective calls; unused PXRD branches remain
 # zero entries, preserving the structure-weighted SUM / global count rule.
    all_reduce_gradients = (PersistentGradientReducer(
        flow.parameters(), bucket_numel=max(1, int(cfg.gradient_bucket_mb * 1024 ** 2 / 4)))
        if cfg.effective_batch_size or distributed else None)

    if cfg.effective_batch_size:
        if cfg.val_stratified:
            val_entries = select_stratified_validation_entries(
                val_entries, cfg.val_structures, seed=cfg.val_seed,
                alpha=cfg.sampling_temperature_alpha,
            )
        else:
            val_entries = sorted(
                val_entries,
                key=lambda e: hashlib.sha256(f"{cfg.val_seed}:{e['id']}".encode()).digest(),
            )[:cfg.val_structures]
    if cfg.simulation_version:
        from prism.simulation.data import PXRDDataset, collate_pxrd
        from prism.simulation.engine import resolve_config
        from prism.simulation.replay import schedule_replays
        simulation_config=resolve_config(cfg.simulation)
        if cfg.observation_bank_manifest:
            if rank == 0:
                print(f" public observation bank: {cfg.observation_bank_sha256} "
                      f"| complete eligible counts={cfg._observation_bank_counts} "
                      f"| selection={cfg.observation_bank_seed_protocol}; finite views use a new RNG contract", flush=True)
        else:
            train_entries, train_replay_plan=schedule_replays(train_entries,simulation_config,split="train",seed=cfg.seed)
            val_entries, val_replay_plan=schedule_replays(val_entries,simulation_config,split="val",seed=cfg.val_seed)
            if rank==0:
                print(f" frozen replay schedule: train={train_replay_plan} val={val_replay_plan}",flush=True)
        dataset_class, batch_collate = PXRDDataset, collate_pxrd
    else:
        dataset_class, batch_collate = PXRDCrystalDataset, collate
    condition_kwargs = dict(include_angles=bool(cfg.flow.get("angle_weight", 0.5) > 0))
    if cfg.model_conditions_receipt:
        condition_kwargs.update(model_conditions_receipt=cfg.model_conditions_receipt,
                                model_conditions_sha256=cfg.model_conditions_sha256)
    train_set = dataset_class(
        train_entries, augment=cfg.augment, seed=cfg.seed,
        cache_capacity=cfg.shard_cache_capacity,
        chemistry_features_manifest=cfg.chemistry_features_manifest,
        chemistry_features_sha256=cfg.chemistry_features_sha256,
        **condition_kwargs,
    )
    val_set = dataset_class(
        val_entries, augment=False, cache_capacity=cfg.shard_cache_capacity,
        chemistry_features_manifest=cfg.chemistry_features_manifest,
        chemistry_features_sha256=cfg.chemistry_features_sha256,
        **condition_kwargs,
    )
    sampler_kwargs = dict(
        budget=cfg.budget, max_batch=cfg.max_batch, seed=cfg.seed,
        rank=rank, world_size=world, shards_per_group=cfg.shards_per_group,
    )
    if cfg.effective_batch_size:
        if cfg.sampler_mode == "stratified":
            sampler = StratifiedStructureBatchSampler(
                budget_view(train_entries, cfg.pattern_tokens),
                global_batch_size=cfg.effective_batch_size,
                alpha=cfg.sampling_temperature_alpha,
                epoch_structures=cfg.epoch_structures,
                **sampler_kwargs,
            )
        else:
            sampler = StructureBatchSampler(
                budget_view(train_entries, cfg.pattern_tokens), global_batch_size=cfg.effective_batch_size, **sampler_kwargs,
            )
        val_sampler = StructureBatchSampler(
            budget_view(val_entries, cfg.pattern_tokens), global_batch_size=cfg.effective_batch_size,
            shuffle=False, **sampler_kwargs,
        )
    else:
        sampler = TokenBudgetBatchSampler(budget_view(train_entries, cfg.pattern_tokens), **sampler_kwargs)
        val_sampler = TokenBudgetBatchSampler(budget_view(val_entries, cfg.pattern_tokens), shuffle=False, **sampler_kwargs)

    def loader(dataset, batch_sampler, *, persistent=True):
 # Isolate worker base-seed generation from model/noise RNG. Augmentation
 # itself is seeded by (seed, epoch, record index) in the dataset.
        generator = None
        if cfg.effective_batch_size:
            generator = torch.Generator().manual_seed(cfg.seed + 1000 * rank + 17)
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=partial(
                batch_collate, compute_graph_mode=cfg.model.get("compute_geometry_mode", "legacy"),
                entity_features=cfg.model.get("entity_attention", False) or cfg.model.get("architecture") == "manifold_periodic",
                periodic_port_features=(cfg.model.get("periodic_representation") == "partner_ports" and cfg.model.get("architecture") != "standard_orbit_dit"),
                prepare_quotient_graph=_prepare_quotient_graph(cfg),
            ),
            num_workers=cfg.num_workers,
            pin_memory=True,
            persistent_workers=cfg.num_workers > 0 and persistent,
            prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
            generator=generator,
        )

    writer = _initialize_training_writer(
        cfg, rank,
        f"params {n_params / 1e6:.1f}M | train {len(train_entries)} val {len(val_entries)} "
        f"| {len(sampler)} batches/epoch/rank | muon {audit}",
    )

 # Do not retain an additional full worker/shard cache pool between checks.
    val_loader = loader(val_set, val_sampler, persistent=False) if cfg.effective_batch_size else None

    def validate_one(model) -> dict:
        raw_model, was_training = flow.model, flow.training
        model_was_training = model.training
 # Validation cannot consume the training RNG or leave EMA in train mode.
        rng = _capture_rng(device)
        prior_step = flow.step
        if cfg.validation_full_curriculum:
            flow.step = max(flow.step, flow.pcfg.curriculum_steps)
        flow.model = model
        flow.eval()
        totals = {}
        count = 0
        gen = torch.Generator(device=device)
        gen.manual_seed((cfg.val_seed if cfg.effective_batch_size else 1234) + rank)
        try:
            with torch.no_grad():
                for k, batch in enumerate(val_loader if val_loader is not None else loader(val_set, val_sampler)):
                    if not cfg.effective_batch_size and k >= cfg.val_batches:
                        break
                    batch, sticks = batch
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16):
                        out = training_loss_from_cpu_batch(
                            flow, batch, sticks, device, generator=gen,
                            return_metric_totals=bool(cfg.effective_batch_size),
                        )
                    if cfg.effective_batch_size:
                        _add_metric_totals(totals, out, batch.batch_size)
                    else:
                        for key, value in out.items():
                            totals[key] = totals.get(key, 0.0) + float(value)
                    count += 1
            if cfg.effective_batch_size:
                return _reduce_metric_totals(totals, device, distributed)
            return _reduce_legacy_validation(totals, count, device, distributed)
        finally:
            flow.model = raw_model
            flow.train(was_training)
            if model is not raw_model:
                model.train(model_was_training)
            flow.step = prior_step
            _restore_rng(rng, device)

    def validate() -> dict:
        values = {}
        if cfg.validation_weights in {"raw", "both"}:
            raw = validate_one(flow.model)
 # Keep historical val/loss* tags; explicit raw tags accompany EMA.
            values.update(raw)
            if cfg.validation_weights == "both":
                values.update({f"raw/{key}": value for key, value in raw.items()})
        if cfg.validation_weights in {"ema", "both"}:
            values.update({f"ema/{key}": value for key, value in validate_one(ema).items()})
        return values

    monitor = PXRDValidationMonitor(
        cfg, rank=rank,
        state=resume_state.get("validation_monitor") if resume_state else None,
    )

    if cfg.effective_batch_size:
        stop_request = SignalStopRequest().install()
        try:
            stop_setup_error = None
            if rank == 0:
                try:
                    stop_request.publish_ready(cfg.out_dir)
                except Exception as exc:
                    stop_setup_error = f"{type(exc).__name__}: {exc}"
            collective_raise(stop_setup_error, "training stop-control initialization")
            _train_structure_weighted(
                cfg, flow, optimizer, scheduler, ema, train_set, sampler, loader,
                validate, monitor, all_reduce_gradients, writer, device, rank, world, resume_state, resume_signature,
                zero_gradients=all_reduce_gradients.zero_grad, stop_request=stop_request,
            )
        except BaseException:
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
            raise
        finally:
            stop_request.close()
            if distributed:
                dist.destroy_process_group()
        return

    epoch = 0
    flow.train()
    t0 = time.time()
    running: dict[str, float] = {}
    while step < step_limit:
        sampler.set_epoch(epoch)
        train_set.set_epoch(epoch)
        for batch, sticks in loader(train_set, sampler):
            flow.step = step
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16):
                out = training_loss_from_cpu_batch(flow, batch, sticks, device, epoch=epoch)
            loss = out["loss"]
            if distributed:
                all_reduce_gradients.zero_grad()
            else:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if distributed:
                all_reduce_gradients()
            grad_norm = torch.nn.utils.clip_grad_norm_(flow.parameters(), cfg.grad_clip)
            if torch.isfinite(grad_norm):
                optimizer.step()
            scheduler.step()
            with torch.no_grad():
                if cfg.optimizer_foreach:
                    torch._foreach_lerp_(list(ema.parameters()), list(flow.model.parameters()), 1.0 - cfg.ema_decay)
                else:
                    for pe, pm in zip(ema.parameters(), flow.model.parameters()):
                        pe.lerp_(pm.detach(), 1.0 - cfg.ema_decay)
            step += 1
            for key, value in out.items():
                running[key] = running.get(key, 0.0) + float(value)
            running["grad_norm"] = running.get("grad_norm", 0.0) + float(grad_norm)
            running["n"] = running.get("n", 0.0) + 1
            if rank == 0 and step % cfg.log_every == 0:
                n = running.pop("n")
                msg = {k: v / n for k, v in running.items()}
                rate = cfg.log_every / (time.time() - t0)
                print(f"step {step} " + " ".join(f"{k}={v:.4f}" for k, v in msg.items()) + f" lr={scheduler.get_last_lr()[0]:.2e} {rate:.2f} it/s", flush=True)
                for k, v in msg.items():
                    writer.add_scalar(f"train/{k}", v, step)
                running = {}
                t0 = time.time()
            elif step % cfg.log_every == 0:
                running = {}
            if step % cfg.val_every == 0:
                val = validate()
                if rank == 0:
                    print(f"[val] step {step} " + " ".join(f"{k}={v:.4f}" for k, v in val.items()), flush=True)
                    for k, v in val.items():
                        writer.add_scalar(f"val/{k}", v, step)
            if rank == 0 and (step % cfg.ckpt_every == 0 or step >= step_limit):
                state = {
                    "model": flow.model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": step,
                    "config": asdict(cfg),
                }
                torch.save(state, ckpt_path + ".tmp")
                os.replace(ckpt_path + ".tmp", ckpt_path)
                if step % (cfg.ckpt_every * 10) == 0:
                    torch.save({"ema": ema.state_dict(), "step": step, "config": asdict(cfg)}, os.path.join(cfg.out_dir, f"ema_{step:07d}.pt"))
            if step >= step_limit:
                break
        epoch += 1
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
