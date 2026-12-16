"""SALA 2.0 training entry point (torchrun / single GPU).

 torchrun --nproc_per_node 8 -m prism.manifold.train --config configs/manifold_periodic.yaml
 python -m prism.manifold.train --config configs/smoke.yaml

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
from dataclasses import asdict, dataclass, field
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from prism.training.optimizers import build_hybrid_muon_optimizer
from prism.manifold.data import PeriodicCrystalDataset, StructureBatchSampler, TokenBudgetBatchSampler, collate
from prism.manifold.chemistry_input import chemistry_features_for_split
from prism.manifold.flow import FlowConfig, ManifoldFlow
from prism.manifold.gradient_reducer import PersistentGradientReducer
from prism.manifold.signal_stop import SignalStopRequest
from prism.manifold.model import build_model
from prism.manifold.validation_monitor import has_clean_state_metrics


@dataclass
class TrainConfig:
    index: str = "data/index.pkl"
    chemistry_features_manifest: str = ""
    chemistry_features_sha256: str = ""
    heldout_chemistry_features_manifest: str = ""
    heldout_chemistry_features_sha256: str = ""
    kekule_features_manifest: str = ""
    kekule_features_sha256: str = ""
    input_exclusions_manifest: str = ""
    input_exclusions_sha256: str = ""
    lattice_prior_path: str | None = None  # resolved into the checkpoint flow config
    out_dir: str = "data/runs/prism_base"
    max_atoms: int = 1024
    categories: list | None = None  # restrict training categories
    budget: int = 4_000_000
    max_batch: int = 32
 # 0 preserves legacy mean-per-microbatch updates. New runs should use
 # a fixed global structure count, e.g. 512, across every rank/microbatch.
    effective_batch_size: int = 0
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
    optimizer_foreach: bool = False  # same optimizer states/update, fewer AdamW/EMA kernels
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
            setattr(target, parts[-1], parsed)
    cfg.index = os.path.expanduser(cfg.index)
    cfg.out_dir = os.path.expanduser(cfg.out_dir)
    if cfg.lattice_prior_path:
        cfg.lattice_prior_path = os.path.expanduser(cfg.lattice_prior_path)
    for key in ("chemistry_features_manifest", "heldout_chemistry_features_manifest", "kekule_features_manifest", "input_exclusions_manifest"):
        if getattr(cfg, key):
            setattr(cfg, key, os.path.expanduser(getattr(cfg, key)))
    return cfg


def select_entries(entries: list[dict], cfg: TrainConfig) -> list[dict]:
    categories = set(cfg.categories) if cfg.categories else None
    from prism.manifold.input_quality import entry_key, exclusions_for_config
    _, rejected = exclusions_for_config(asdict(cfg))
    return [
        e for e in entries
        if 1 <= e["n_atoms"] <= cfg.max_atoms
        and (categories is None or e["category"] in categories)
        and (not rejected or entry_key(e) not in rejected)
    ]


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
        if cfg.chemistry_features_sha256 or cfg.model.get("chemical_features", False):
            raise ValueError("chemical_features requires an audited chemistry_features_manifest")
        return None
    with open(cfg.chemistry_features_manifest, "rb") as handle:
        payload = handle.read()
    checksum = hashlib.sha256(payload).hexdigest()
    if cfg.chemistry_features_sha256 and checksum != cfg.chemistry_features_sha256:
        raise ValueError("chemistry feature manifest checksum mismatch")
    manifest = json.loads(payload)
    from prism.periodic.chemical_features import INFERRED_SCHEMAS, SUPPORTED_SCHEMAS
    if manifest.get("schema") not in SUPPORTED_SCHEMAS:
        raise ValueError("unsupported chemistry feature manifest schema")
    if manifest.get("index_sha256") != _file_sha256(cfg.index):
        raise ValueError("chemistry features belong to a different dataset index")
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
        fit = table["fit"]
        if fit["index_sha256"] != _file_sha256(cfg.index):
            raise ValueError("Lattice prior was fitted on a different index")
        if int(fit["max_atoms"]) != cfg.max_atoms or sorted(set(fit.get("categories") or [])) != sorted(set(cfg.categories or [])):
            raise ValueError("Lattice prior loader filters differ from the training recipe")
        if int(fit["eligible_count"]) != len(train_entries):
            raise ValueError("Lattice prior eligible training count differs")
        if fit["membership_sha256"] != training_membership_sha256(train_entries):
            raise ValueError("Lattice prior membership differs from the actual training dataset")
        if fit.get("input_exclusions_sha256", "") != cfg.input_exclusions_sha256:
            raise ValueError("Lattice prior input exclusions differ from the training recipe")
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
            raise ValueError("volume_prior uses the original analytic atom-count prior, not category tables")
 # Do not read adjacent *_volume_priors.json files for this exact recipe.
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
        priors_path = cfg.index.replace(".pkl", "_volume_priors.json")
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


def _capture_rng(device: torch.device) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device),
    }


def _restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], device)


def _structure_resume_signature(cfg: TrainConfig, world: int) -> dict:
 # Worker counts, cache/prefetch depth, output and reporting frequency may
 # change on resume; data order, mathematical recipe and world size may not.
    resume_config = asdict(cfg)
    for key in (
        "out_dir", "index", "lattice_prior_path", "num_workers", "shard_cache_capacity",
        "prefetch_factor", "log_every", "val_every", "ckpt_every",
        "stop_after_steps", "chemistry_features_manifest", "optimizer_foreach",
        "heldout_chemistry_features_manifest", "kekule_features_manifest", "input_exclusions_manifest",
    ):
        resume_config.pop(key, None)
    if not cfg.chemistry_features_sha256:
        resume_config.pop("chemistry_features_sha256", None)
    if not cfg.heldout_chemistry_features_sha256:
        resume_config.pop("heldout_chemistry_features_sha256", None)
    if not cfg.kekule_features_sha256:
        resume_config.pop("kekule_features_sha256", None)
    if not cfg.input_exclusions_sha256:
        resume_config.pop("input_exclusions_sha256", None)
 # Validation cadence defines patience in the new monitor policy.
    if cfg.save_best_validation or cfg.early_stopping_patience:
        resume_config["val_every"] = cfg.val_every
    else:
        for key in ("validation_weights", "save_best_validation", "early_stopping_patience",
                    "early_stopping_min_steps", "validation_min_delta"):
 # Keep old structure-mode checkpoints compatible with defaults.
            if getattr(cfg, key) == getattr(TrainConfig(), key):
                resume_config.pop(key, None)
    return {
        "sampler": StructureBatchSampler.VERSION,
        "index_sha256": _file_sha256(cfg.index),
        "world_size": world,
        "config": resume_config,
    }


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
        _restore_rng(saved["rng_by_rank"][rank], device)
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
            for _ in sampler.updates[update]:
                batch = next(batches).to(device)
                structures = batch.batch_size
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
                    out = flow.training_loss(batch, return_metric_totals=True)
 # Flow already normalizes each crystal internally. Undo only
 # its final batch mean; do not reweight atoms, orbits or sources.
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
            if step % cfg.log_every == 0:
                msg = _reduce_metric_totals(running, device, distributed)
                if rank == 0:
                    rate = (step - logged_steps) / (time.time() - t0)
                    print(f"step {step} " + " ".join(f"{k}={v:.4f}" for k, v in msg.items())
                          + f" global_structures={global_count} seen={seen_structures}"
                          + f" skipped={skipped_updates} lr={scheduler.get_last_lr()[0]:.2e}"
                          + f" {rate:.2f} updates/s", flush=True)
                    for key, value in msg.items():
                        writer.add_scalar(f"train/{key}", value, step)
                    writer.add_scalar("train/global_structures", global_count, step)
                    writer.add_scalar("train/seen_structures", seen_structures, step)
                    writer.add_scalar("train/optimized_structures", optimized_structures, step)
                    writer.add_scalar("train/skipped_updates", skipped_updates, step)
                running = {}
                t0, logged_steps = time.time(), step
            stop_requested = interrupted()
 # Complete a due validation even when interrupted, so resume keeps
 # the same validation cadence, monitor state and restored RNG.
            if step % cfg.val_every == 0:
                val = validate()
                if rank == 0:
                    print(f"[val] step {step} " + " ".join(f"{k}={v:.4f}" for k, v in val.items()), flush=True)
                    for key, value in val.items():
                        writer.add_scalar(f"val/{key}", value, step)
                stopped_by_monitor = monitor.observe(val, step, flow.model, ema)
 # Signals during validation wait for the complete paired metric
 # result and restored RNG before saving a resumable checkpoint.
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    step_limit = _step_limit(cfg)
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

    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(cfg.seed)  # identical initialization on every rank
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(cfg.out_dir, exist_ok=True)

 # Read the index once before resolving a data-dependent prior.
    with open(cfg.index, "rb") as handle:
        index = pickle.load(handle)
    train_entries = select_entries(index["train"], cfg)
    val_entries = select_entries(index["val"], cfg)
    if rank == 0 and cfg.input_exclusions_manifest:
        from prism.manifold.input_quality import exclusions_for_config
        manifest, _ = exclusions_for_config(asdict(cfg))
        print("audited input exclusions: " + json.dumps(manifest["counts"], sort_keys=True), flush=True)
        print(f"eligible structures: train={len(train_entries)} val={len(val_entries)} "
              f"(source index retained; exclusions are explicit, not runtime skips)", flush=True)
    del index
    if not train_entries or not val_entries:
        raise ValueError("training and validation splits must both be nonempty")
    chemistry_manifest = _resolve_chemistry_features(cfg)
    from prism.manifold.chemistry_input import resolve_kekule_features
    resolve_kekule_features(asdict(cfg), index_path=cfg.index)
    validation_features = chemistry_features_for_split(asdict(cfg), "val")
    flow_kwargs = _resolve_lattice_prior(cfg, train_entries)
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
    if rank == 0 and chemistry_manifest is not None:
        print(f"chemical features: {cfg.chemistry_features_sha256} "
              f"| manifest={cfg.chemistry_features_manifest}", flush=True)
    if rank == 0 and cfg.heldout_chemistry_features_manifest:
        print(f"heldout chemical features: {cfg.heldout_chemistry_features_sha256} "
              f"| manifest={cfg.heldout_chemistry_features_manifest}", flush=True)
    flow_cfg = FlowConfig(**flow_kwargs)
    flow = ManifoldFlow(build_model(cfg.model), flow_cfg).to(device)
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
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if bool(cfg.effective_batch_size) != bool(state.get("training_state")):
            raise ValueError("Cannot resume between legacy and structure modes; use a new out_dir")
        if cfg.effective_batch_size and state["training_state"].get("resume_signature") != resume_signature:
            raise ValueError(
                "Structure-mode resume requires a matching index, recipe, world "
                "size and saved data cursor; use a new out_dir for a new recipe."
            )
        if (cfg.save_best_validation or cfg.early_stopping_patience) and not state.get("validation_monitor"):
            raise ValueError("Monitored training cannot resume without its saved validation-monitor state")
        resume_state = {"step": state["step"], "training_state": state.get("training_state"),
                        "validation_monitor": state.get("validation_monitor")}
        flow.model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = int(state["step"])
        del state  # release CPU checkpoint tensors after loading optimizer/model
        if rank == 0:
            print(f"resumed from step {step}", flush=True)
    if distributed:
        for p in flow.parameters():
            dist.broadcast(p.data, src=0)
    torch.manual_seed(cfg.seed + 1000 * rank + step)

 # FP32 gradients accumulate directly into persistent bucket views. All
 # microbatches finish before asynchronous collectives, so unequal local
 # microbatch counts and conditional/unused branches stay rank-safe.
    all_reduce_gradients = (PersistentGradientReducer(flow.parameters())
                            if cfg.effective_batch_size or distributed else None)

    if cfg.effective_batch_size:
        val_entries = sorted(
            val_entries,
            key=lambda e: hashlib.sha256(f"{cfg.val_seed}:{e['id']}".encode()).digest(),
        )[:cfg.val_structures]
    train_set = PeriodicCrystalDataset(
        train_entries, augment=cfg.augment, seed=cfg.seed,
        cache_capacity=cfg.shard_cache_capacity,
        chemistry_features_manifest=cfg.chemistry_features_manifest,
        chemistry_features_sha256=cfg.chemistry_features_sha256,
        kekule_features_manifest=cfg.kekule_features_manifest,
        kekule_features_sha256=cfg.kekule_features_sha256,
    )
    val_set = PeriodicCrystalDataset(
        val_entries, augment=False, cache_capacity=cfg.shard_cache_capacity,
        **validation_features,
    )
    sampler_kwargs = dict(
        budget=cfg.budget, max_batch=cfg.max_batch, seed=cfg.seed,
        rank=rank, world_size=world, shards_per_group=cfg.shards_per_group,
    )
    if cfg.effective_batch_size:
        sampler = StructureBatchSampler(
            train_entries, global_batch_size=cfg.effective_batch_size, **sampler_kwargs,
        )
        val_sampler = StructureBatchSampler(
            val_entries, global_batch_size=cfg.effective_batch_size,
            shuffle=False, **sampler_kwargs,
        )
    else:
        sampler = TokenBudgetBatchSampler(train_entries, **sampler_kwargs)
        val_sampler = TokenBudgetBatchSampler(val_entries, shuffle=False, **sampler_kwargs)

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
                collate, compute_graph_mode=cfg.model.get("compute_geometry_mode", "legacy"),
                entity_features=cfg.model.get("entity_attention", False) or cfg.model.get("architecture") == "manifold_periodic",
                periodic_port_features=cfg.model.get("periodic_representation") == "partner_ports",
            ),
            num_workers=cfg.num_workers,
            pin_memory=True,
            persistent_workers=cfg.num_workers > 0 and persistent,
            prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
            generator=generator,
        )

    writer = None
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(os.path.join(cfg.out_dir, "tb"))
        with open(os.path.join(cfg.out_dir, "config.json"), "w") as handle:
            json.dump(asdict(cfg), handle, indent=2)
        print(f"params {n_params / 1e6:.1f}M | train {len(train_entries)} val {len(val_entries)} | {len(sampler)} batches/epoch/rank | muon {audit}", flush=True)

 # Do not retain an additional full worker/shard cache pool between checks.
    val_loader = loader(val_set, val_sampler, persistent=False) if cfg.effective_batch_size else None

    def validate_one(model) -> dict:
        raw_model, was_training = flow.model, flow.training
        model_was_training = model.training
 # Validation cannot consume the training RNG or leave EMA in train mode.
        rng = _capture_rng(device)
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
                    batch = batch.to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
                        out = flow.training_loss(batch, generator=gen, return_metric_totals=bool(cfg.effective_batch_size))
                    if cfg.effective_batch_size:
                        _add_metric_totals(totals, out, batch.batch_size)
                    else:
                        for key, value in out.items():
                            totals[key] = totals.get(key, 0.0) + float(value)
                    count += 1
            if cfg.effective_batch_size:
                return _reduce_metric_totals(totals, device, distributed)
            keys = sorted(totals)
            result = torch.tensor([totals[key] for key in keys] + [count], device=device, dtype=torch.float64)
            if distributed:
                dist.all_reduce(result)
            return {key: float(result[i] / max(1.0, result[-1])) for i, key in enumerate(keys)}
        finally:
            flow.model = raw_model
            flow.train(was_training)
            if model is not raw_model:
                model.train(model_was_training)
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

    from prism.manifold.validation_monitor import JointValidationMonitor

    monitor = JointValidationMonitor(
        cfg, rank=rank,
        state=resume_state.get("validation_monitor") if resume_state else None,
    )

    if cfg.effective_batch_size:
        stop_request = SignalStopRequest().install()
        try:
            if rank == 0:
                stop_request.publish_ready(cfg.out_dir)
            _train_structure_weighted(
                cfg, flow, optimizer, scheduler, ema, train_set, sampler, loader,
                validate, monitor, all_reduce_gradients, writer, device, rank, world, resume_state, resume_signature,
                zero_gradients=all_reduce_gradients.zero_grad, stop_request=stop_request,
            )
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
        for batch in loader(train_set, sampler):
            batch = batch.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
                out = flow.training_loss(batch)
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
