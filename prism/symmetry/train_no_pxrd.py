"""Train the independent P-noPXRD predictor from an identity-bound graph cache.

No observation-bank path or spectral input is accepted. Validation selects raw
versus EMA and the earliest minimum-loss checkpoint using a fixed prefix of the
original validation split. Test records are never loaded by this trainer.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import signal
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Sampler

from prism.symmetry.dataset import PUBLIC_GRAPH_KEYS
from prism.symmetry.predictor_no_pxrd import (
    NO_PXRD_PREDICTOR_VERSION, ChemistryOnlySymmetryConfig, ChemistryOnlySymmetryPredictor,
)
from prism.symmetry.train_predictor import (
    collate_np_symmetry_wyckoff, compute_wyckoff_predictor_losses,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "data/predictor_graph_cache/manifest.json"
DEFAULT_OUT = ROOT / "runs/symmetry_wyckoff_no_pxrd_r6_20261117"
RECIPE_VERSION = "prism-chemistry-only-training"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temp, path)


def capture_rng():
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state["torch_cuda"] is not None:
        torch.cuda.set_rng_state(state["torch_cuda"].cpu())


def load_graph_cache(manifest_path, *, verify_shards=True):
    """Bind cache metadata/index and optionally hash each unique graph shard."""
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status", "complete") != "complete":
        raise ValueError("Graph-cache validation is incomplete")
    if manifest.get("schema") != "prism.predictor-graph-cache.v1":
        raise ValueError("Unsupported graph-cache schema")
    index_path = Path(manifest["index"]["path"])
    if not index_path.is_absolute():
        index_path = manifest_path.parent / index_path
    if file_sha256(index_path) != manifest["index"]["sha256"]:
        raise ValueError("Graph-cache index hash mismatch")
    with index_path.open("rb") as stream:
        index = pickle.load(stream)
    known_shards = set()
    for row in manifest["graph_shards"]:
        path = Path(row["path"])
        if not path.is_absolute():
            path = manifest_path.parent / path
        path = path.resolve()
        known_shards.add(str(path))
        if not path.is_file() or path.stat().st_size != row["bytes"]:
            raise ValueError(f"Graph shard missing or wrong size: {path}")
        if verify_shards and file_sha256(path) != row["sha256"]:
            raise ValueError(f"Graph shard SHA256 mismatch: {path}")
    for split in ("train", "val"):
        entries = index[split]
        if len(entries) != int(manifest["splits"][split]):
            raise ValueError(f"Graph-cache count mismatch: {split}")
        for entry in entries:
            if entry["split"] != split or str(Path(entry["graph_shard"]).resolve()) not in known_shards:
                raise ValueError("Unbound shard or split in graph index")
            if not (1 <= int(entry["n_atoms"]) <= 1024):
                raise ValueError("Graph index violates the frozen atom-count filter")
    return index, {
        "manifest": str(manifest_path), "manifest_sha256": file_sha256(manifest_path),
        "index": str(index_path), "index_sha256": manifest["index"]["sha256"],
        "source_index": manifest["source_index"],
        "splits": manifest["splits"], "shards": len(known_shards),
        "full_shard_hashing": verify_shards,
        "engineering_only": bool(manifest.get("engineering_only", False)),
    }


class GraphOnlyDataset(Dataset):
    def __init__(self, entries, *, cache_capacity=8):
        self.entries = entries
        self.cache_capacity = int(cache_capacity)
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, item):
        entry = self.entries[int(item)]
        path = entry["graph_shard"]
        if path not in self.cache:
            with open(path, "rb") as stream:
                self.cache[path] = pickle.load(stream)
            if len(self.cache) > self.cache_capacity:
                self.cache.popitem(last=False)
        self.cache.move_to_end(path)
        graph, labels = self.cache[path][int(entry["item"])]
        if set(graph) != PUBLIC_GRAPH_KEYS - {"mol_batch"}:
            raise ValueError("Cached graph contains a missing, private or spectral field")
        required_labels = {
            "sg", "system", "z", "z_valid", "n_heavy_formula", "log_vpa",
            "comp_dof", "comp_site_pg", "comp_placements",
        }
        if not required_labels <= set(labels):
            raise ValueError("Incomplete cached supervision")
        if len(graph["stoich"]) != len(labels["comp_dof"]):
            raise ValueError("Component supervision is misaligned")
        return {
            "id": entry["id"], "record_sha256": entry["record_sha256"],
            "family_id": entry["family_id"], "split": entry["split"],
            "graph": graph, "labels": labels,
        }


class GlobalShardBatches(Sampler):
    """Identical deterministic global batches split evenly across all ranks."""
    def __init__(self, entries, *, per_rank_batch, world, rank, seed, epoch=0, cursor=0):
        self.batch_size, self.world, self.rank = per_rank_batch, world, rank
        self.seed, self.epoch, self.cursor = seed, epoch, cursor
        by_shard = defaultdict(list)
        for i, entry in enumerate(entries):
            by_shard[entry["graph_shard"]].append(i)
        self.by_shard = dict(by_shard)
        self.global_batch = per_rank_batch * world
        self.total_batches = len(entries) // self.global_batch
        if self.total_batches < 1:
            raise ValueError("Training split is smaller than one global batch")

    def __len__(self):
        return self.total_batches - self.cursor

    def __iter__(self):
        rng = random.Random(self.seed + 7919 * self.epoch)
        shards = sorted(self.by_shard)
        rng.shuffle(shards)
        indices = []
        for start in range(0, len(shards), 4):
            group = [i for shard in shards[start:start + 4] for i in self.by_shard[shard]]
            rng.shuffle(group)
            indices.extend(group)
        offset = self.rank * self.batch_size
        for batch_id in range(self.cursor, self.total_batches):
            start = batch_id * self.global_batch + offset
            yield indices[start:start + self.batch_size]


class ValidationBatches(Sampler):
    def __init__(self, entries, batch_size, rank, world):
        self.batches = [
            list(range(start, min(start + batch_size, len(entries))))
            for i, start in enumerate(range(0, len(entries), batch_size)) if i % world == rank
        ]

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)


def make_loader(entries, sampler, workers, seed):
    return DataLoader(
        GraphOnlyDataset(entries), batch_sampler=sampler,
        collate_fn=collate_np_symmetry_wyckoff, num_workers=workers,
        pin_memory=False, persistent_workers=workers > 0,
        prefetch_factor=3 if workers else None,
        generator=torch.Generator().manual_seed(seed),
    )


def to_device(batch, device):
    meta, graph, labels = batch
    convert = lambda mapping: {
        key: torch.as_tensor(value).to(device, non_blocking=True) for key, value in mapping.items()
    }
    return meta, convert(graph), convert(labels)


class SupervisedModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, graph, labels):
        out = self.model(graph, target_sg=labels["sg"])
        return compute_wyckoff_predictor_losses(self.model, out, labels)


@torch.no_grad()
def evaluate(model, loader, device, *, distributed=False):
    rng = capture_rng()
    was_training = model.training
    model.eval()
    sums, n = {}, 0
    try:
        for batch in loader:
            meta, graph, labels = to_device(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(graph, target_sg=labels["sg"])
                _, metrics = compute_wyckoff_predictor_losses(model, out, labels, label_smoothing=0.0)
            bs = len(meta["ids"])
            n += bs
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + value * bs
 # Fixed metric schema also supports ranks with zero validation batches.
        keys = [
            "loss", "loss_sg", "loss_z", "loss_sys", "loss_dof", "loss_pg", "loss_vpa",
            "sys_acc", "sg_top1", "sg_top5", "sg_top10", "z_acc", "joint_top5",
            "dof_acc", "pg_acc", "place_acc", "vpa_mae",
        ]
        vec = torch.tensor([sums.get(k, 0.0) for k in keys] + [n], dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        vec = vec.cpu().tolist()
        if not all(math.isfinite(value) for value in vec):
            raise FloatingPointError("Nonfinite validation metrics; checkpoint selection rejected")
        if vec[-1] <= 0:
            raise ValueError("Empty validation set")
        return {**{key: vec[i] / vec[-1] for i, key in enumerate(keys)}, "n": int(vec[-1])}
    finally:
        model.train(was_training)
        restore_rng(rng)


def lr_multiplier(step, *, steps, warmup):
    return min(1.0, (step + 1) / float(warmup)) * (
        0.08 + 0.92 * 0.5 * (
            1.0 + math.cos(math.pi * min(1.0, max(0, step - warmup) / max(1, steps - warmup)))
        )
    )


def finite_or_raise(value, device, label):
    flag = torch.isfinite(value.detach()).all().to(device=device, dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if not bool(flag):
        raise FloatingPointError(f"Nonfinite {label}; no optimizer update was made")


class StopRequest:
    def __init__(self):
        self.requested = False
        for name in ("SIGTERM", "SIGINT", "SIGUSR1"):
            signal.signal(getattr(signal, name), self._handle)

    def _handle(self, signum, frame):
        self.requested = True

    def collective(self, path, device, rank):
        requested = self.requested or (rank == 0 and path.exists())
        flag = torch.tensor(int(requested), device=device)
        if dist.is_initialized():
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag)


def save_checkpoint(out, model, ema, opt, sched, *, recipe, step, epoch, cursor,
                    seen, best_loss, best_step, selected_source, val_metrics, rank, world,
                    save_best=False):
    local_rng = capture_rng()
    rank_rng = [None] * world if rank == 0 else None
    if world > 1:
        dist.gather_object(local_rng, rank_rng, dst=0)
    else:
        rank_rng = [local_rng]
    if rank == 0:
        payload = {
            "predictor_version": NO_PXRD_PREDICTOR_VERSION, "config": asdict(model.cfg),
            "recipe": recipe, "model": model.state_dict(), "ema_training": ema.state_dict(),
            "ema": model.state_dict() if selected_source == "raw" else ema.state_dict(),
            "selected_source": selected_source,
            "opt": opt.state_dict(), "sched": sched.state_dict(),
            "step": step, "epoch": epoch, "batch_cursor": cursor,
            "seen_structures": seen, "best_val_loss": best_loss, "best_step": best_step,
            "val_metrics": val_metrics, "world_size": world, "rank_rng": rank_rng,
        }
        temporary = out / "checkpoint.tmp"
        torch.save(payload, temporary)
        os.replace(temporary, out / "last.pt")
        if save_best:
 # Copy the immutable serialization; do not serialize a second tensor graph.
            import shutil
            shutil.copyfile(out / "last.pt", out / "best.pt.tmp")
            os.replace(out / "best.pt.tmp", out / "best.pt")
    if world > 1:
        dist.barrier()


def train(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    out = Path(args.out).resolve()
    lock = None
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        lock = (out / ".training.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume and any(p.name not in (".training.lock",) for p in out.iterdir()):
            raise ValueError("Fresh training requires an empty output directory")
    if world > 1:
        dist.barrier()
    index, identity = load_graph_cache(args.cache, verify_shards=rank == 0)
    if world > 1:
        dist.barrier()
    if identity["engineering_only"] and not (args.smoke_model or args.stop_after_steps or args.train_samples):
        raise ValueError("Engineering-only cache cannot be used for a formal training run")
    train_entries = index["train"]
    val_entries = index["val"][:args.val_samples]
    if args.train_samples:
        train_entries = train_entries[:args.train_samples]
    if args.smoke_model:
        cfg = ChemistryOnlySymmetryConfig(d_model=64, graph_layers=1, fusion_layers=2, fusion_ffn=128, heads=4)
    else:
        cfg = ChemistryOnlySymmetryConfig()
    recipe = {
        "version": RECIPE_VERSION, "model": asdict(cfg),
        "initialization": "independent_random_from_scratch",
        "input_contract": "PUBLIC_GRAPH_KEYS only; no observation or diffraction-derived inputs",
        "cache": {k: v for k, v in identity.items() if k != "full_shard_hashing"},
        "train_count": len(train_entries), "validation_selection_count": len(val_entries),
        "validation_order": "first eligible entries of original val split, unchanged",
        "global_batch": args.batch_size * world, "per_rank_batch": args.batch_size, "world_size": world,
        "steps": args.steps, "optimizer": "AdamW", "lr": args.lr,
        "weight_decay": 0.015, "betas": [0.9, 0.98], "warmup": args.warmup,
        "lr_schedule": "warmup then cosine to 0.08 of base lr",
        "ema_decay": args.ema_decay, "clip_grad_norm": 2.0, "seed": args.seed,
        "val_every": args.val_every,
        "selection_metric": "canonical validation loss, same batch-weighted formula as train_predictor",
        "raw_ema_tie_rule": "EMA when losses are equal",
        "checkpoint_tie_rule": "strictly lower loss only; retain earliest best",
        "early_stopping": False,
        "objective": "same Wyckoff supervised and auxiliary losses; no two-view spectral KL",
        "sampling": "global shard-grouped deterministic batches, randomized dropped tail each epoch",
        "test_access": "none",
        "implementation_sha256": {p: file_sha256(ROOT / p) for p in (
            "prism/symmetry/predictor_no_pxrd.py", "prism/symmetry/train_no_pxrd.py",
            "prism/symmetry/predictor.py", "prism/symmetry/train_predictor.py",
            "prism/symmetry/dataset.py",
        )},
    }
    if rank == 0:
        print(json.dumps({"event": "cache_verified", **identity}), flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = ChemistryOnlySymmetryPredictor(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.015, betas=(0.9, 0.98), foreach=cuda,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, steps=args.steps, warmup=args.warmup),
    )
    step, epoch, cursor, seen, best_step = 0, 0, 0, 0, None
    best_loss = float("inf")
    selected_source, val_metrics = "ema", None
    resume_state = None
    if args.resume:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if resume_state["recipe"] != recipe:
            raise ValueError("Resume recipe/data/model/world-size differs from checkpoint")
        model.load_state_dict(resume_state["model"], strict=True)
        ema.load_state_dict(resume_state["ema_training"], strict=True)
        optimizer.load_state_dict(resume_state["opt"])
        scheduler.load_state_dict(resume_state["sched"])
        step, epoch, cursor = (resume_state[k] for k in ("step", "epoch", "batch_cursor"))
        seen, best_loss, best_step = (resume_state[k] for k in ("seen_structures", "best_val_loss", "best_step"))
        selected_source, val_metrics = resume_state["selected_source"], resume_state["val_metrics"]
    if rank == 0:
        atomic_json(out / "recipe.json", recipe)
    wrapped = SupervisedModel(model)
    if world > 1:
        wrapped = DistributedDataParallel(
            wrapped, device_ids=[local_rank] if cuda else None,
            broadcast_buffers=False, gradient_as_bucket_view=True,
        )
 # Each rank gets an independent dropout stream after identical model initialization.
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    val_loader = make_loader(
        val_entries, ValidationBatches(val_entries, args.batch_size, rank, world),
        min(args.workers, 2), args.seed + 317 + rank,
    )
    sampler = GlobalShardBatches(
        train_entries, per_rank_batch=args.batch_size, world=world, rank=rank,
        seed=args.seed, epoch=epoch, cursor=cursor,
    )
    train_loader = make_loader(train_entries, sampler, args.workers, args.seed + 719 + rank)
    if resume_state is not None:
        restore_rng(resume_state["rank_rng"][rank])
        del resume_state
    stop = StopRequest()
    start_step, started, log_started = step, time.monotonic(), time.monotonic()
    log_count, running = 0, {}
    train_times = []
    if rank == 0:
        print(json.dumps({
            "event": "training_start", "step": step, "target_steps": args.steps,
            "parameters": sum(p.numel() for p in model.parameters()), "world": world,
            "per_rank_batch": args.batch_size, "global_batch": args.batch_size * world,
        }), flush=True)
    halted = False
    while step < args.steps and not halted:
        sampler.epoch, sampler.cursor = epoch, cursor
        model.train()
        for batch in train_loader:
            tick = time.monotonic()
            meta, graph, labels = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                loss, metrics = wrapped(graph, labels)
            finite_or_raise(loss, device, "loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            finite_or_raise(norm, device, "gradient norm")
            optimizer.step()
            with torch.no_grad():
                decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - decay)
            scheduler.step()
            step += 1
            cursor += 1
            seen += args.batch_size * world
            if cursor == sampler.total_batches:
                epoch += 1
                cursor = 0
            train_times.append(time.monotonic() - tick)
            log_count += 1
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + value
            if step == start_step + 1 or step % args.log_every == 0:
                elapsed = time.monotonic() - log_started
                if rank == 0:
                    row = {
                        "event": "train", "step": step, "epoch": epoch, "batch_cursor": cursor,
                        "seen_structures": seen, "lr": scheduler.get_last_lr()[0],
                        "updates_per_second": log_count / max(1e-9, elapsed),
                        "structures_per_second": log_count * args.batch_size * world / max(1e-9, elapsed),
                        "gradient_norm": float(norm),
                        **{key: value / log_count for key, value in running.items()},
                    }
                    print(json.dumps(row), flush=True)
                    with (out / "train_history.jsonl").open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
                running, log_count, log_started = {}, 0, time.monotonic()
            validation_due = step % args.val_every == 0 or step == args.steps
            stop_due = (args.stop_after_steps and step - start_step >= args.stop_after_steps) or stop.collective(out / "STOP", device, rank)
            if validation_due:
                val_ema = evaluate(ema, val_loader, device, distributed=world > 1)
                val_raw = evaluate(model, val_loader, device, distributed=world > 1)
                use_raw = val_raw["loss"] < val_ema["loss"]
                selected_source, val_metrics = ("raw", val_raw) if use_raw else ("ema", val_ema)
                new_best = val_metrics["loss"] < best_loss
                if new_best:
                    best_loss, best_step = val_metrics["loss"], step
                if rank == 0:
                    row = {
                        "event": "validation", "step": step, "raw": val_raw, "ema": val_ema,
                        "selected_source": selected_source, "best_step": best_step,
                        "best_val_loss": best_loss, "new_best": new_best,
                    }
                    print(json.dumps(row), flush=True)
                    with (out / "val_history.jsonl").open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
                save_checkpoint(
                    out, model, ema, optimizer, scheduler, recipe=recipe, step=step,
                    epoch=epoch, cursor=cursor, seen=seen, best_loss=best_loss, best_step=best_step,
                    selected_source=selected_source, val_metrics=val_metrics, rank=rank, world=world,
                    save_best=new_best,
                )
                log_started = time.monotonic()
            elif stop_due:
                save_checkpoint(
                    out, model, ema, optimizer, scheduler, recipe=recipe, step=step,
                    epoch=epoch, cursor=cursor, seen=seen, best_loss=best_loss, best_step=best_step,
                    selected_source=selected_source, val_metrics=val_metrics, rank=rank, world=world,
                )
            if stop_due or step == args.steps:
                halted = True
                break
 # Sampler normalizes epoch/cursor at the final global batch above.
    final_validation = None
    if step == args.steps:
        best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        ema.load_state_dict(best["ema"], strict=True)
        del best
        full_val = index["val"]
        final_loader = make_loader(
            full_val, ValidationBatches(full_val, args.batch_size, rank, world),
            min(args.workers, 2), args.seed + 1931 + rank,
        )
        final_validation = evaluate(ema, final_loader, device, distributed=world > 1)
        if rank == 0:
            atomic_json(out / "full_validation_best.json", {
                "best_step": best_step, "selection_was_frozen": True,
                "n": len(full_val), "metrics": final_validation,
                "note": "Post-training descriptive evaluation; does not change checkpoint selection",
            })
    summary = {
        "status": "completed" if step == args.steps else "checkpointed_stop",
        "step": step, "target_steps": args.steps, "best_step": best_step,
        "best_val_loss": best_loss if math.isfinite(best_loss) else None,
        "seen_structures": seen, "wall_seconds": time.monotonic() - started,
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_update_seconds_median": float(np.median(train_times)) if train_times else None,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "final_validation": final_validation,
    }
    if rank == 0:
        atomic_json(out / "status.json", summary)
        print(json.dumps({"event": "finished", **summary}), flush=True)
    if world > 1:
        dist.destroy_process_group()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--steps", type=int, default=12600)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--val-samples", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--resume", default="")
    parser.add_argument("--stop-after-steps", type=int, default=0)
    parser.add_argument("--train-samples", type=int, default=0, help="Engineering smoke only")
    parser.add_argument("--smoke-model", action="store_true", help="Small model for engineering checks only")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.warmup, args.val_every, args.val_samples, args.log_every) < 1:
        parser.error("Steps, batches, warmup and validation intervals must be positive")
    train(args)


if __name__ == "__main__":
    main()
