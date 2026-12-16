"""High-Throughput Shard-Grouped 8-GPU Trainer for SymmetryWyckoffPredictor.

Optimizations:
 1. Zero-FD NumPy Worker Collate (`collate_np_symmetry_wyckoff`) + `/dev/shm/symmetry_parsed_shards`
 in-memory shard cache + Background Thread Dual-View ObservationBank Prefetching
 (`_iter_prefetched_bank_batches`), delivering two independent diffraction views
 per crystal with zero main-thread I/O wait.
 2. Shared Graph Encoding (`model.encode_graph` + `model.forward_from_encoding`) across
 dual diffraction views + Symmetric KL Consistency Loss on (SG, System, Z|SG, Wyckoff).
 3. Multi-Level Crystallographic Hierarchy Supervision (System + Bravais + Laue + Centrosymmetry),
 Unit-Cell Volume Physical Closure (`log_cell_vol` -> `est_z_from_vol`), Exposure-Bias
 Mitigation on predicted-SG Wyckoff heads, Fused Single-Buffer DDP All-Reduce, and
 Differential Learning Rates for newly added physical/cross-attention modules.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import resource
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
except Exception:
    pass

from prism.manifold.data import ShardCache
from prism.simulation.observation_bank import ObservationBank
from prism.symmetry.dataset import PUBLIC_GRAPH_KEYS
from prism.symmetry.predictor import (
    WYCKOFF_PREDICTOR_VERSION,
    SymmetryWyckoffConfig,
    SymmetryWyckoffPredictor,
    public_graph_with_wyckoff,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ShardGroupedBatchSampler(Sampler):
    """Yields fixed-size batches from contiguous shard groups to maximize ShardCache hit rate."""

    def __init__(
        self,
        entries: list[dict],
        *,
        batch_size: int = 128,
        shards_per_group: int = 8,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        self.entries = entries
        self.batch_size = int(batch_size)
        self.shards_per_group = int(shards_per_group)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

        by_shard: dict[str, list[int]] = defaultdict(list)
        for i, e in enumerate(entries):
            by_shard[e["shard"]].append(i)
        self.shards = sorted(by_shard.keys())
        self.by_shard = dict(by_shard)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return max(1, len(self.entries) // self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + 7919 * self.epoch)
        shards = list(self.shards)
        if self.shuffle:
            rng.shuffle(shards)
        ordered_indices: list[int] = []
        for g_start in range(0, len(shards), self.shards_per_group):
            grp_shards = shards[g_start : g_start + self.shards_per_group]
            grp_idx: list[int] = []
            for sh in grp_shards:
                grp_idx.extend(self.by_shard[sh])
            if self.shuffle:
                rng.shuffle(grp_idx)
            ordered_indices.extend(grp_idx)

        n_full = (len(ordered_indices) // self.batch_size) * self.batch_size
        for start in range(0, n_full, self.batch_size):
            yield ordered_indices[start : start + self.batch_size]


class SymmetryWyckoffBankDataset(Dataset):
    """Dataset yielding public chemical graph, Wyckoff labels, and bank identity metadata."""

    def __init__(self, entries: list[dict], cache_capacity: int = 24, parsed_cache_size: int = 65536) -> None:
        self.entries = entries
        self.cache = ShardCache(capacity=cache_capacity)
        self._parsed_shard_cache: OrderedDict[str, dict] = OrderedDict()
        self._parsed_shard_cap = max(16, int(cache_capacity))
        self._shm_dir = Path("/dev/shm/symmetry_parsed_shards")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        sh_path = entry["shard"]
        item_idx = int(entry["item"])
        parsed_sh = self._parsed_shard_cache.get(sh_path)
        if parsed_sh is not None:
            self._parsed_shard_cache.move_to_end(sh_path)
            pair = parsed_sh.get(item_idx)
            if pair is not None:
                graph, labels = pair
                return {
                    "id": entry["id"],
                    "record_sha256": entry["record_sha256"],
                    "family_id": entry["family_id"],
                    "split": entry["split"],
                    "graph": graph,
                    "labels": labels,
                }
        shm_file = self._shm_dir / f"{hashlib.md5(sh_path.encode()).hexdigest()}.pkl"
        if shm_file.is_file():
            with open(shm_file, "rb") as f:
                parsed_sh = pickle.load(f)
            self._parsed_shard_cache[sh_path] = parsed_sh
            if len(self._parsed_shard_cache) > self._parsed_shard_cap:
                self._parsed_shard_cache.popitem(last=False)
            pair = parsed_sh.get(item_idx)
            if pair is not None:
                graph, labels = pair
                return {
                    "id": entry["id"],
                    "record_sha256": entry["record_sha256"],
                    "family_id": entry["family_id"],
                    "split": entry["split"],
                    "graph": graph,
                    "labels": labels,
                }
        shard = self.cache.get(sh_path)
        rec = shard[item_idx]
        graph, labels = public_graph_with_wyckoff(rec)
        return {
            "id": entry["id"],
            "record_sha256": entry["record_sha256"],
            "family_id": entry["family_id"],
            "split": entry["split"],
            "graph": graph,
            "labels": labels,
        }


def collate_symmetry_wyckoff(samples: list[dict]) -> tuple[dict, dict, dict]:
    nodes = np.cumsum([0] + [len(s["graph"]["z"]) for s in samples])
    mols = np.cumsum([0] + [len(s["graph"]["stoich"]) for s in samples])
    graph_out = {}
    for name in samples[0]["graph"]:
        values = [
            s["graph"][name] + (nodes[i] if name == "edges" else mols[i] if name == "mol" else 0)
            if name in ("edges", "mol")
            else s["graph"][name]
            for i, s in enumerate(samples)
        ]
        graph_out[name] = torch.from_numpy(
            np.concatenate(values, axis=1 if name == "edges" else 0)
        )
    graph_out["mol_batch"] = torch.from_numpy(
        np.concatenate(
            [np.full(len(s["graph"]["stoich"]), i, dtype=np.int64) for i, s in enumerate(samples)]
        )
    )
    assert set(graph_out) == PUBLIC_GRAPH_KEYS

    scalar_keys = ("sg", "system", "z", "z_valid", "n_heavy_formula", "log_vpa")
    labels = {
        k: torch.tensor(
            [s["labels"][k] for s in samples],
            dtype=torch.bool
            if k == "z_valid"
            else torch.float32
            if k in ("log_vpa", "n_heavy_formula")
            else torch.long,
        )
        for k in scalar_keys
    }
    for comp_key in ("comp_dof", "comp_site_pg", "comp_placements"):
        labels[comp_key] = torch.from_numpy(
            np.concatenate([s["labels"][comp_key] for s in samples], axis=0)
        ).long()

    meta = {
        "ids": [s["id"] for s in samples],
        "record_digests": [s["record_sha256"] for s in samples],
        "family_ids": [s["family_id"] for s in samples],
        "splits": [s["split"] for s in samples],
    }
    return meta, graph_out, labels


def collate_np_symmetry_wyckoff(samples: list[dict]) -> tuple[dict, dict, dict]:
    """Pure NumPy worker collate: zero PyTorch shared-memory file descriptors across IPC."""
    nodes = np.cumsum([0] + [len(s["graph"]["z"]) for s in samples])
    mols = np.cumsum([0] + [len(s["graph"]["stoich"]) for s in samples])
    graph_np = {}
    for name in samples[0]["graph"]:
        values = [
            s["graph"][name] + (nodes[i] if name == "edges" else mols[i] if name == "mol" else 0)
            if name in ("edges", "mol")
            else s["graph"][name]
            for i, s in enumerate(samples)
        ]
        graph_np[name] = np.concatenate(values, axis=1 if name == "edges" else 0)
    graph_np["mol_batch"] = np.concatenate(
        [np.full(len(s["graph"]["stoich"]), i, dtype=np.int64) for i, s in enumerate(samples)]
    )
    scalar_keys = ("sg", "system", "z", "z_valid", "n_heavy_formula", "log_vpa")
    labels_np = {
        k: np.asarray(
            [s["labels"][k] for s in samples],
            dtype=np.bool_
            if k == "z_valid"
            else np.float32
            if k in ("log_vpa", "n_heavy_formula")
            else np.int64,
        )
        for k in scalar_keys
    }
    for comp_key in ("comp_dof", "comp_site_pg", "comp_placements"):
        labels_np[comp_key] = np.concatenate([s["labels"][comp_key] for s in samples], axis=0).astype(np.int64)
    meta = {
        "ids": [s["id"] for s in samples],
        "record_digests": [s["record_sha256"] for s in samples],
        "family_ids": [s["family_id"] for s in samples],
        "splits": [s["split"] for s in samples],
    }
    return meta, graph_np, labels_np


def open_fast_observation_bank(bank_manifest: str, max_open_shards: int = 64) -> ObservationBank:
    from threading import RLock
    resolved = str((PROJECT_ROOT / Path(bank_manifest)).resolve())
    for cache_path in (Path("/dev/shm/obs_bank_fast_cache.pkl"), Path("/tmp/obs_bank_fast_cache.pkl")):
        if cache_path.is_file():
            try:
                with open(cache_path, "rb") as f:
                    cached = pickle.load(f)
                bank = ObservationBank.__new__(ObservationBank)
                bank.manifest_path = Path(resolved)
                bank.root = bank.manifest_path.parent
                bank.manifest_sha256 = cached["manifest_sha256"]
                bank.manifest = cached["manifest"]
                bank.spec = cached["spec"]
                bank.max_open_shards = int(max_open_shards)
                bank._reader_lock = RLock()
                bank._handles = OrderedDict()
                bank._rows = cached["rows"]
                bank._lookup = cached["lookup"]
                bank._slots = cached["slots"]
                bank._ends = cached["ends"]
                return bank
            except Exception:
                pass
    return ObservationBank(resolved, max_open_shards=max_open_shards, verify_shards=False)


class BankWorkerCollate:
    """DataLoader collate_fn that fetches ObservationBank channels in worker processes."""

    def __init__(self, bank_manifest: str, *, training: bool, seed: int = 0) -> None:
        self.bank_manifest = str((PROJECT_ROOT / Path(bank_manifest)).resolve())
        self.training = bool(training)
        self.seed = int(seed)
        self._bank: ObservationBank | None = None
        self._call_count = 0

    def __call__(self, samples: list[dict]):
        if self._bank is None:
            self._bank = open_fast_observation_bank(self.bank_manifest, max_open_shards=64)
        meta, graph_out, labels = collate_symmetry_wyckoff(samples)
        step_val = self._call_count if self.training else 0
        self._call_count += 1
        cached = self._bank.fetch(
            meta["ids"],
            meta["record_digests"],
            meta["splits"],
            family_ids=meta["family_ids"],
            step=step_val,
            epoch=0,
            occurrence=0,
            training=self.training,
            seed=self.seed,
        )
        return cached.channels, graph_out, labels


def _iter_prefetched_dual_bank_batches(
    loader: DataLoader,
    bank: ObservationBank,
    *,
    training: bool,
    seed: int,
    epoch: int = 0,
    two_views: bool = True,
):
    """Prefetch 1 or 2 independent ObservationBank views in a background thread."""
    call_idx = 0

    def _fetch_one(batch_tuple, step_val: int):
        meta, graph_raw, labels_raw = batch_tuple
        graph_out = {k: (v if isinstance(v, torch.Tensor) else torch.from_numpy(v)) for k, v in graph_raw.items()}
        labels = {k: (v if isinstance(v, torch.Tensor) else torch.from_numpy(v)) for k, v in labels_raw.items()}
        obs1 = bank.fetch(
            meta["ids"],
            meta["record_digests"],
            meta["splits"],
            family_ids=meta["family_ids"],
            step=step_val if training else 0,
            epoch=epoch if training else 0,
            occurrence=0,
            training=training,
            seed=seed,
            pin_memory=True,
        )
        if training and two_views:
            obs2 = bank.fetch(
                meta["ids"],
                meta["record_digests"],
                meta["splits"],
                family_ids=meta["family_ids"],
                step=step_val + 17 if training else 0,
                epoch=epoch if training else 0,
                occurrence=1,
                training=training,
                seed=seed + 7919,
                pin_memory=True,
            )
            return obs1.channels, obs2.channels, graph_out, labels
        return obs1.channels, None, graph_out, labels

    with ThreadPoolExecutor(max_workers=1) as pool:
        it = iter(loader)
        try:
            first_raw = next(it)
        except StopIteration:
            return
        fut = pool.submit(_fetch_one, first_raw, call_idx)
        call_idx += 1
        for raw in it:
            ready = fut.result()
            fut = pool.submit(_fetch_one, raw, call_idx)
            call_idx += 1
            yield ready
        yield fut.result()


def _symmetric_kl_logits(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Symmetric KL divergence KL(p||q)/2 + KL(q||p)/2 between two logit tensors."""
    log_p = F.log_softmax(logits_a.float(), dim=-1)
    log_q = F.log_softmax(logits_b.float(), dim=-1)
    return 0.5 * (
        F.kl_div(log_p, log_q, log_target=True, reduction="batchmean")
        + F.kl_div(log_q, log_p, log_target=True, reduction="batchmean")
    )


def compute_wyckoff_predictor_losses(
    model: nn.Module,
    out: dict,
    labels: dict,
    *,
    label_smoothing: float = 0.03,
) -> tuple[torch.Tensor, dict[str, float]]:
    z_valid = labels["z_valid"].bool()
    is_train_balanced = label_smoothing > 0.0
    if is_train_balanced:
 # Mild high-symmetry boost without over-weighting periodic samples (already 18.4% in train vs 10.0% in val/test)
        sys_w = torch.where(labels["system"] >= 3, 1.12, 1.0)
        cryst_w = sys_w / sys_w.mean().clamp_min(1.0e-6)
        l_sg_vec = F.cross_entropy(out["sg"].float(), labels["sg"], label_smoothing=label_smoothing, reduction="none")
        l_sys_vec = F.cross_entropy(out["system"].float(), labels["system"], reduction="none")
        l_sg = (l_sg_vec * cryst_w).mean()
        l_sys = (l_sys_vec * cryst_w).mean()
    else:
        l_sg = F.cross_entropy(out["sg"].float(), labels["sg"], label_smoothing=label_smoothing)
        l_sys = F.cross_entropy(out["system"].float(), labels["system"])

    z_logits_true_sg = model.z_logits(out, labels["sg"]).float()
    if bool(z_valid.any()):
        l_z = F.cross_entropy(
            z_logits_true_sg[z_valid], labels["z"][z_valid], label_smoothing=label_smoothing
        )
    else:
        l_z = z_logits_true_sg.sum() * 0.0

    pred_vpa = out["log_vpa"].float()
    pred_std = out.get("log_vpa_std", torch.full_like(pred_vpa, 0.10)).float().clamp(0.02, 2.0)
    true_vpa = labels["log_vpa"].float()
    l_vpa_huber = F.smooth_l1_loss(pred_vpa, true_vpa, beta=0.04)
    l_vpa_nll = 0.5 * (((pred_vpa - true_vpa) / pred_std).square() + 2.0 * torch.log(pred_std)).mean()
    l_vpa = l_vpa_huber + 0.10 * l_vpa_nll

    l_dof = F.cross_entropy(out["comp_dof"].float(), labels["comp_dof"], label_smoothing=label_smoothing * 0.5)
    l_pg = F.cross_entropy(out["comp_site_pg"].float(), labels["comp_site_pg"], label_smoothing=label_smoothing * 0.5)
    l_place = F.cross_entropy(out["comp_placements"].float(), labels["comp_placements"])

    canonical_total = (
        1.0 * l_sg
        + 0.8 * l_z
        + 0.35 * l_sys
        + 0.65 * l_dof
        + 0.65 * l_pg
        + 0.35 * l_place
        + 0.50 * l_vpa
    )

    aux_loss = canonical_total * 0.0
    if is_train_balanced:
        if "laue" in out and hasattr(model, "sg_to_laue"):
            true_laue = model.sg_to_laue[labels["sg"].clamp(0, 230)]
            aux_loss = aux_loss + 0.20 * F.cross_entropy(out["laue"].float(), true_laue)
        if "bravais" in out and hasattr(model, "sg_to_bravais"):
            true_bravais = model.sg_to_bravais[labels["sg"].clamp(0, 230)]
            aux_loss = aux_loss + 0.20 * F.cross_entropy(out["bravais"].float(), true_bravais)
        if "centro" in out and hasattr(model, "sg_to_centro"):
            true_centro = model.sg_to_centro[labels["sg"].clamp(0, 230)]
            aux_loss = aux_loss + 0.10 * F.cross_entropy(out["centro"].float(), true_centro)
        if "log_cell_vol" in out and "n_heavy_formula" in labels:
            z_mult = torch.where(z_valid, (labels["z"] + 1).float(), torch.ones_like(true_vpa))
            true_cell_vol = (
                true_vpa
                + torch.log(labels["n_heavy_formula"].float().clamp_min(1.0))
                + torch.log(z_mult.clamp_min(1.0))
            )
            valid_vol = (~z_valid) | (labels["z"] < 31)
            if bool(valid_vol.any()):
                l_cvol = F.smooth_l1_loss(
                    out["log_cell_vol"].float()[valid_vol],
                    true_cell_vol[valid_vol],
                    beta=0.08,
                )
                aux_loss = aux_loss + 0.20 * l_cvol
        mb = out.get("mol_batch")
        if mb is not None and hasattr(model, "wyckoff_logits_for_sg"):
            pred_sg = out["sg"].detach().argmax(dim=-1)
            w_pred = model.wyckoff_logits_for_sg(out, pred_sg, mb)
            l_w_pred = (
                F.cross_entropy(w_pred["comp_dof"].float(), labels["comp_dof"], label_smoothing=label_smoothing * 0.5)
                + F.cross_entropy(w_pred["comp_site_pg"].float(), labels["comp_site_pg"], label_smoothing=label_smoothing * 0.5)
                + 0.5 * F.cross_entropy(w_pred["comp_placements"].float(), labels["comp_placements"])
            )
            aux_loss = aux_loss + 0.12 * l_w_pred

    total = canonical_total + aux_loss

    with torch.no_grad():
        sg_prob = out["sg"].float()
        sys_acc = float((out["system"].argmax(dim=-1) == labels["system"]).float().mean().item())
        sg_top1 = float((sg_prob.argmax(dim=-1) == labels["sg"]).float().mean().item())
        sg_top5 = float(
            (sg_prob.topk(5, dim=-1).indices == labels["sg"][:, None]).any(dim=-1).float().mean().item()
        )
        sg_top10 = float(
            (sg_prob.topk(10, dim=-1).indices == labels["sg"][:, None]).any(dim=-1).float().mean().item()
        )
        z_acc = (
            float((z_logits_true_sg[z_valid].argmax(dim=-1) == labels["z"][z_valid]).float().mean().item())
            if bool(z_valid.any())
            else 1.0
        )
        sg_idx12, psg12, pz12 = model.joint(out, top_sg=12)
        joint_p = (psg12[:, :, None] * pz12).flatten(1)
        top5_flat = joint_p.topk(5, dim=-1).indices
        zc = pz12.shape[-1]
        sg_pred5 = sg_idx12.gather(1, top5_flat // zc)
        z_pred5 = top5_flat % zc
        joint_hit5 = (sg_pred5 == labels["sg"][:, None]) & (
            (~z_valid[:, None]) | (z_pred5 == labels["z"][:, None])
        )
        joint_top5 = float(joint_hit5.any(dim=-1).float().mean().item())

        dof_acc = float((out["comp_dof"].argmax(dim=-1) == labels["comp_dof"]).float().mean().item())
        pg_acc = float((out["comp_site_pg"].argmax(dim=-1) == labels["comp_site_pg"]).float().mean().item())
        place_acc = float((out["comp_placements"].argmax(dim=-1) == labels["comp_placements"]).float().mean().item())
        vpa_mae = float((pred_vpa - true_vpa).abs().mean().item())

    metrics = {
        "loss": float(canonical_total.detach().item()),
        "loss_sg": float(l_sg.detach().item()),
        "loss_z": float(l_z.detach().item()),
        "loss_sys": float(l_sys.detach().item()),
        "loss_dof": float(l_dof.detach().item()),
        "loss_pg": float(l_pg.detach().item()),
        "loss_vpa": float(l_vpa.detach().item()),
        "sys_acc": sys_acc,
        "sg_top1": sg_top1,
        "sg_top5": sg_top5,
        "sg_top10": sg_top10,
        "z_acc": z_acc,
        "joint_top5": joint_top5,
        "dof_acc": dof_acc,
        "pg_acc": pg_acc,
        "place_acc": place_acc,
        "vpa_mae": vpa_mae,
    }
    return total, metrics


def evaluate_predictor_split(
    model: nn.Module,
    loader,
    device: torch.device,
    *,
    distributed: bool = False,
) -> dict[str, float]:
    model.eval()
    val_sums: dict[str, float] = {}
    val_cnt = 0
    with torch.no_grad():
        for v_ch, v_graph, v_labels in loader:
            v_ch = v_ch.to(device, non_blocking=True)
            vg_d = {k: v.to(device, non_blocking=True) for k, v in v_graph.items()}
            vl_d = {k: v.to(device, non_blocking=True) for k, v in v_labels.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v_out = model(v_ch, vg_d, target_sg=vl_d["sg"])
                _, v_m = compute_wyckoff_predictor_losses(model, v_out, vl_d, label_smoothing=0.0)
            bs = int(v_ch.shape[0])
            for k, v in v_m.items():
                val_sums[k] = val_sums.get(k, 0.0) + float(v) * bs
            val_cnt += bs
    keys = sorted(val_sums.keys())
    vec = torch.tensor(
        [val_sums[k] for k in keys] + [float(val_cnt)],
        device=device,
        dtype=torch.float64,
    )
    if distributed:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    return {k: float(vec[i].item() / max(1.0, vec[-1].item())) for i, k in enumerate(keys)}


def _perturb_public_channels(pub_ch: torch.Tensor, q_lin: torch.Tensor) -> torch.Tensor:
    """Apply realistic instrument scale, smooth background tilt, and slight shot noise on GPU."""
    bsz, _, _ = pub_ch.shape
    dev = pub_ch.device
    out = pub_ch.clone()
    scale = 1.0 + 0.06 * (2.0 * torch.rand((bsz, 1), device=dev) - 1.0)
    tilt = 1.0 + 0.03 * (2.0 * torch.rand((bsz, 1), device=dev) - 1.0) * q_lin
    cov_mask = (out[:, 3] > 0.0).float()
    out[:, 0] = (out[:, 0] * scale * tilt).clamp_min(0.0) * cov_mask
    return out


def train_wyckoff_predictor(
    *,
    index_path: str = "data/training/index.pkl",
    bank_manifest: str = "data/observation_bank/manifest.json",
    out_dir: str = "runs/symmetry_wyckoff_r6_v2",
    steps: int = 12000,
    batch_size: int = 256,
    lr: float = 3.0e-4,
    val_every: int = 200,
    val_samples: int = 4096,
    workers: int = 4,
    ema_decay: float = 0.995,
    two_views: bool = True,
    consistency_weight: float = 0.25,
    seed: int = 0,
) -> dict:
    distributed = "RANK" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")
    if distributed:
        dist.init_process_group("nccl", device_id=device)
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1

    out_p = Path(out_dir)
    if rank == 0:
        out_p.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed + rank)

    with open(index_path, "rb") as f:
        index = pickle.load(f)
    train_entries = [e for e in index["train"] if 1 <= e["n_atoms"] <= 1024]
    val_entries = [e for e in index["val"] if 1 <= e["n_atoms"] <= 1024][:val_samples]
    test_entries = [e for e in index["test"] if 1 <= e["n_atoms"] <= 1024][:val_samples]

    cfg = SymmetryWyckoffConfig()
    model = SymmetryWyckoffPredictor(cfg).to(device)

    ckpt_path = out_p / "last.pt"
    best_path = out_p / "best.pt"
    step = 0
    best_val_loss = float("inf")
    init_path = ckpt_path if ckpt_path.is_file() else (best_path if best_path.is_file() else None)
    loaded_keys: set[str] = set()
    if init_path is not None:
        state = torch.load(str(init_path), map_location="cpu", weights_only=False)
        sd_to_load = state.get("ema", state["model"])
        loaded_keys = set(sd_to_load.keys())
        model.load_state_dict(sd_to_load, strict=False)
        step = int(state.get("step", 0))
        best_val_loss = float(state.get("best_val_loss", float("inf")))

    if distributed:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

 # Separate parameter groups so newly introduced physical/hierarchy/cross-attention modules learn rapidly
    base_params = []
    new_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if loaded_keys and name not in loaded_keys:
            new_params.append(p)
        else:
            base_params.append(p)

    param_groups = [{"params": base_params, "lr": lr, "weight_decay": 0.015}]
    if new_params:
        param_groups.append({"params": new_params, "lr": lr * 2.5, "weight_decay": 0.01})

    opt = torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=(0.9, 0.98),
        foreach=device.type == "cuda",
    )
    start_step = step
    rem_steps = max(1, steps - start_step)
    warmup = min(200, max(50, rem_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / float(warmup))
        * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0, s - warmup) / max(1, rem_steps - warmup))))),
    )

    by_shard: dict[str, list[dict]] = defaultdict(list)
    for e in train_entries:
        by_shard[e["shard"]].append(e)
    all_shards = sorted(by_shard.keys())
    rank_shards = all_shards[rank::world]
    train_sub = [e for sh in rank_shards for e in by_shard[sh]]

    train_sampler = ShardGroupedBatchSampler(
        train_sub,
        batch_size=batch_size,
        shards_per_group=4,
        shuffle=True,
        seed=seed + 101 * rank,
    )
    train_loader = DataLoader(
        SymmetryWyckoffBankDataset(train_sub, cache_capacity=32),
        batch_sampler=train_sampler,
        collate_fn=collate_np_symmetry_wyckoff,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )
    bank = open_fast_observation_bank(bank_manifest, max_open_shards=48)

    shm_val = Path("/dev/shm/symmetry_val_batches_4096_b256.pt")
    shm_test = Path("/dev/shm/symmetry_test_batches_4096_b256.pt")
    if shm_val.is_file() and shm_test.is_file() and val_samples == 4096:
        val_all = torch.load(str(shm_val), map_location="cpu", weights_only=False)
        test_all = torch.load(str(shm_test), map_location="cpu", weights_only=False)
        val_loader = val_all[rank::world]
        test_loader = test_all[rank::world]
    else:
        val_sub = val_entries[rank::world]
        test_sub = test_entries[rank::world]
        val_loader = DataLoader(
            SymmetryWyckoffBankDataset(val_sub, cache_capacity=16),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=BankWorkerCollate(bank_manifest, training=False, seed=1234),
            num_workers=max(1, workers // 2),
            pin_memory=device.type == "cuda",
            persistent_workers=workers > 0,
        )
        test_loader = DataLoader(
            SymmetryWyckoffBankDataset(test_sub, cache_capacity=16),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=BankWorkerCollate(bank_manifest, training=False, seed=1234),
            num_workers=max(1, workers // 2),
            pin_memory=device.type == "cuda",
            persistent_workers=workers > 0,
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable_params)

 # Evaluate initial loaded checkpoint on validation & test splits to anchor best_val_loss
    init_val = evaluate_predictor_split(ema, val_loader, device, distributed=distributed)
    best_val_loss = min(best_val_loss, init_val["loss"])
    if rank == 0:
        print(
            f"[wyckoff-predictor] world={world} params={n_params/1e6:.2f}M (new_params={sum(p.numel() for p in new_params)/1e6:.2f}M) "
            f"global_batch={batch_size * world} two_views={two_views} start_step={step} -> target={steps} "
            f"init_val_loss={init_val['loss']:.4f} init_val_sg_top1={init_val['sg_top1']:.4f} "
            f"init_val_joint_top5={init_val['joint_top5']:.4f}",
            flush=True,
        )

    q_lin = torch.linspace(-1.0, 1.0, 8192, device=device).unsqueeze(0)
    epoch = step // max(1, len(train_sampler))
    t0 = time.time()
    running: dict[str, float] = {}
    running_n = 0
    history_log: list[dict] = []
    model.train()

    while step < steps:
        train_sampler.set_epoch(epoch)
        for pub_ch1_cpu, pub_ch2_cpu, graph, labels in _iter_prefetched_dual_bank_batches(
            train_loader,
            bank,
            training=True,
            seed=seed + 13 * rank + epoch,
            epoch=epoch,
            two_views=two_views,
        ):
            if step >= steps:
                break
            pub_ch1 = _perturb_public_channels(pub_ch1_cpu.to(device, non_blocking=True), q_lin)
            graph_d = {k: v.to(device, non_blocking=True) for k, v in graph.items()}
            labels_d = {k: v.to(device, non_blocking=True) for k, v in labels.items()}

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if two_views and pub_ch2_cpu is not None and hasattr(model, "encode_graph"):
                    pub_ch2 = _perturb_public_channels(pub_ch2_cpu.to(device, non_blocking=True), q_lin)
                    enc = model.encode_graph(graph_d, len(pub_ch1))
                    out1 = model.forward_from_encoding(pub_ch1, enc, target_sg=labels_d["sg"])
                    out2 = model.forward_from_encoding(pub_ch2, enc, target_sg=labels_d["sg"])
                    loss1, metrics1 = compute_wyckoff_predictor_losses(model, out1, labels_d)
                    loss2, metrics2 = compute_wyckoff_predictor_losses(model, out2, labels_d)
                    cons_sg = _symmetric_kl_logits(out1["sg"][:, 1:], out2["sg"][:, 1:])
                    cons_sys = _symmetric_kl_logits(out1["system"], out2["system"])
                    cons_dof = _symmetric_kl_logits(out1["comp_dof"], out2["comp_dof"])
                    cons_pg = _symmetric_kl_logits(out1["comp_site_pg"], out2["comp_site_pg"])
                    cons_loss = cons_sg + 0.3 * cons_sys + 0.3 * (cons_dof + cons_pg)
                    loss = 0.5 * (loss1 + loss2) + consistency_weight * cons_loss
                    metrics = {k: 0.5 * (metrics1[k] + metrics2[k]) for k in metrics1}
                    metrics["cons_loss"] = float(cons_loss.detach().item())
                else:
                    out1 = model(pub_ch1, graph_d, target_sg=labels_d["sg"])
                    loss, metrics = compute_wyckoff_predictor_losses(model, out1, labels_d)

            loss.backward()
            if distributed:
                grads = []
                for p in trainable_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    grads.append(p.grad)
                flat_grad = torch._utils._flatten_dense_tensors(grads)
                dist.all_reduce(flat_grad, op=dist.ReduceOp.AVG)
                for g_dst, g_src in zip(grads, torch._utils._unflatten_dense_tensors(flat_grad, grads)):
                    g_dst.copy_(g_src)

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            if bool(torch.isfinite(grad_norm)):
                opt.step()
                with torch.no_grad():
                    local_s = step - start_step
                    eff_decay = min(ema_decay, (1.0 + local_s) / (10.0 + local_s))
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - eff_decay)
            sched.step()
            step += 1

            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + float(v)
            running_n += 1

            if rank == 0 and (step == start_step + 1 or step % 50 == 0):
                dt = time.time() - t0
                avg_m = {k: v / max(1, running_n) for k, v in running.items()}
                rate = running_n / max(1e-6, dt)
                print(
                    f"[pred] step {step} "
                    + " ".join(f"{k}={v:.4f}" for k, v in avg_m.items())
                    + f" lr={sched.get_last_lr()[0]:.2e} {rate:.2f} updates/s ({rate * batch_size * world:.0f} struct/s)",
                    flush=True,
                )
                running.clear()
                running_n = 0
                t0 = time.time()
            elif rank != 0 and (step == start_step + 1 or step % 50 == 0):
                running.clear()
                running_n = 0
                t0 = time.time()

            if step % val_every == 0 or step >= steps:
                val_ema = evaluate_predictor_split(ema, val_loader, device, distributed=distributed)
                val_raw = evaluate_predictor_split(model, val_loader, device, distributed=distributed)
                use_raw = val_raw["loss"] < val_ema["loss"]
                val_avg = val_raw if use_raw else val_ema
                chosen_sd = model.state_dict() if use_raw else ema.state_dict()
                if rank == 0:
                    print(
                        f"[val-pred] step {step} ({'raw' if use_raw else 'ema'}) "
                        + " ".join(f"{k}={v:.4f}" for k, v in val_avg.items()),
                        flush=True,
                    )
                    history_log.append({"step": step, "source": "raw" if use_raw else "ema", **val_avg})
                    (out_p / "val_history.json").write_text(json.dumps(history_log, indent=2))
                    payload = {
                        "predictor_version": WYCKOFF_PREDICTOR_VERSION,
                        "config": asdict(cfg),
                        "model": model.state_dict(),
                        "ema": chosen_sd,
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "step": step,
                        "best_val_loss": min(best_val_loss, val_avg["loss"]),
                        "val_metrics": val_avg,
                    }
                    torch.save(payload, str(ckpt_path) + ".tmp")
                    os.replace(str(ckpt_path) + ".tmp", str(ckpt_path))
                    if val_avg["loss"] < best_val_loss:
                        best_val_loss = val_avg["loss"]
                        best_p = out_p / "best.pt"
                        torch.save(payload, str(best_p) + ".tmp")
                        os.replace(str(best_p) + ".tmp", str(best_p))
                        print(f"[val-pred] NEW BEST at step {step}: val_loss={best_val_loss:.4f} sg_top1={val_avg['sg_top1']:.4f} joint_top5={val_avg['joint_top5']:.4f}", flush=True)
                model.train()
                t0 = time.time()
        epoch += 1

 # Final evaluation on held-out test split using best checkpoint weights
    best_p = out_p / "best.pt"
    if best_p.is_file():
        b_state = torch.load(str(best_p), map_location="cpu", weights_only=False)
        ema.load_state_dict(b_state.get("ema", b_state["model"]), strict=False)
    test_avg = evaluate_predictor_split(ema, test_loader, device, distributed=distributed)
    if rank == 0:
        print(
            f"[test-pred] step {step} "
            + " ".join(f"{k}={v:.4f}" for k, v in test_avg.items()),
            flush=True,
        )
        (out_p / "test_metrics.json").write_text(json.dumps(test_avg, indent=2))

    if distributed:
        dist.destroy_process_group()
    return test_avg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="data/training/index.pkl")
    parser.add_argument("--bank", default="data/observation_bank/manifest.json")
    parser.add_argument("--out", default="runs/symmetry_wyckoff_r6_v2")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--val-samples", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train_wyckoff_predictor(
        index_path=args.index,
        bank_manifest=args.bank,
        out_dir=args.out,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        val_every=args.val_every,
        val_samples=args.val_samples,
        workers=args.workers,
        ema_decay=args.ema_decay,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
