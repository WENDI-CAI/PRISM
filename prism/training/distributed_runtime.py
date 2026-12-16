"""Distributed startup checks and bounded node-local checkpoint replication.

Only global rank zero owns the checkpoint. Before any model/optimizer restore,
LOCAL_RANK=0 on each node verifies or atomically receives that file. Payloads
travel in fixed-size tensors between node leaders, never as a pickled object.
All ranks observe leader I/O failures before entering training collectives.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def _gather(value, group=None):
    if not dist.is_initialized():
        return [value]
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def collective_raise(error: str | None, stage: str, *, group=None) -> None:
    """Propagate a caught local setup/I/O error before the next collective."""
    errors = _gather(error, group)
    failures = [f"rank {rank}: {message}" for rank, message in enumerate(errors) if message]
    if failures:
        raise RuntimeError(f"{stage} failed collectively: " + "; ".join(failures))


def assert_rank_consensus(stage: str, value) -> str:
    """Compare a small canonical identity; never gather model/checkpoint data."""
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    digests = _gather(digest)
    if len(set(digests)) != 1:
        raise RuntimeError(f"{stage} differs across ranks: " +
                           ", ".join(f"{rank}={item[:16]}" for rank, item in enumerate(digests)))
    return digest


def checkpoint_metadata(path: Path) -> dict:
    try:
        handle = path.open("rb")
    except FileNotFoundError:
        return {"exists": False}
    with handle:
        before = os.fstat(handle.fileno())
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("checkpoint changed while calculating its identity")
    return {"exists": True, "size": before.st_size, "sha256": digest.hexdigest()}


def _open_temporary(path: Path):
    return path.open("xb")


def _read_chunk(handle, destination) -> None:
    """Read exactly one bounded chunk, including short-read capable streams."""
    offset = 0
    while offset < len(destination):
        count = handle.readinto(destination[offset:])
        if not count:
            raise EOFError("source checkpoint ended during replication")
        offset += count


def _leader_chunk_check(error, flag, group, stage):
    flag.fill_(int(error is not None))
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
    if bool(flag):
        collective_raise(error, stage, group=group)


def _replicate_on_leaders(path, leaders, group, device, chunk_bytes):
    rank = dist.get_rank()
    metadata, error = None, None
    try:
        metadata = checkpoint_metadata(path)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    collective_raise(error, "checkpoint identity", group=group)
    identities = _gather(metadata, group)
    authoritative = identities[0]
    if not authoritative["exists"]:
        if any(value["exists"] for value in identities[1:]):
            raise RuntimeError("global rank 0 has no checkpoint but another node does; "
                               "restore the authoritative checkpoint on node 0 or use a fresh out_dir")
        return authoritative
    needs_copy = metadata != authoritative
    if not any(value != authoritative for value in identities[1:]):
        return authoritative

    temporary = path.with_name(f".{path.name}.replica-{os.getpid()}.tmp")
    source = destination = None
    error = None
    try:
        if rank == 0:
            source = path.open("rb")
        elif needs_copy:
            path.parent.mkdir(parents=True, exist_ok=True)
            destination = _open_temporary(temporary)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    try:
        collective_raise(error, "checkpoint file open", group=group)
 # Each leader uses O(chunk_bytes) memory regardless of checkpoint size.
        error = None
        try:
            host = torch.empty(chunk_bytes, dtype=torch.uint8, pin_memory=device.type == "cuda")
            wire = torch.empty(chunk_bytes, dtype=torch.uint8, device=device) if device.type == "cuda" else host
            host_view = memoryview(host.numpy())
            flag = torch.zeros((), dtype=torch.int32, device=device)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        collective_raise(error, "checkpoint transfer buffers", group=group)
        digest = hashlib.sha256()
        offset = 0
        while offset < authoritative["size"]:
            count = min(chunk_bytes, authoritative["size"] - offset)
            error = None
            if rank == 0:
                try:
                    _read_chunk(source, host_view[:count])
                    if device.type == "cuda":
                        wire[:count].copy_(host[:count])
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            _leader_chunk_check(error, flag, group, "checkpoint read")
            dist.broadcast(wire[:count], src=0, group=group)
            error = None
            try:
                if rank != 0 and device.type == "cuda":
                    host[:count].copy_(wire[:count])
                digest.update(host_view[:count])
                if destination is not None:
                    written = destination.write(host_view[:count])
                    if written != count:
                        raise OSError(f"short checkpoint write: {written}/{count}")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            _leader_chunk_check(error, flag, group, "checkpoint write")
            offset += count
        error = None
        try:
            if digest.hexdigest() != authoritative["sha256"]:
                raise RuntimeError("checkpoint SHA-256 changed during replication")
            if source is not None and source.read(1):
                raise RuntimeError("source checkpoint grew during replication")
            if destination is not None:
                destination.flush()
                os.fsync(destination.fileno())
                destination.close()
                destination = None
 # Verify the published bytes from disk, not only the wire.
                if checkpoint_metadata(temporary) != authoritative:
                    raise RuntimeError("replicated checkpoint SHA-256 mismatch")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        collective_raise(error, "checkpoint verification", group=group)
        error = None
        try:
            if rank != 0 and needs_copy:
                os.replace(temporary, path)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        collective_raise(error, "checkpoint atomic publish", group=group)
        return authoritative
    finally:
        for handle in (source, destination):
            if handle is not None:
                handle.close()
 # A failed transfer leaves any previous usable last.pt untouched.
        temporary.unlink(missing_ok=True)


def synchronize_checkpoint(path: str | Path, local_rank: int, device: torch.device,
                           *, chunk_bytes: int = 16 * 1024 * 1024,
                           timeout_seconds: int = 1800) -> dict:
    """Return one identity after every node's leader has published last.pt.

 Checkpoint absence on all nodes means a fresh run. A stale/missing replica
 is repaired from global rank zero; a checkpoint existing only elsewhere is
 rejected. Workers on a node share the path and wait for their leader.
 """
    path = Path(path)
    if chunk_bytes < 1:
        raise ValueError("checkpoint chunk_bytes must be positive")
    if not dist.is_initialized():
        return checkpoint_metadata(path)
    local_ranks = _gather(int(local_rank))
    leaders = [rank for rank, value in enumerate(local_ranks) if value == 0]
    if not leaders or leaders[0] != 0:
        raise ValueError("global rank zero must also be a node's local rank zero")
    group = dist.new_group(ranks=leaders, timeout=timedelta(seconds=timeout_seconds))
    result, error = None, None
    if local_rank == 0:
        try:
            result = _replicate_on_leaders(path, leaders, group, device, chunk_bytes)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            dist.destroy_process_group(group)
 # Nonleaders wait here while node leaders perform bounded transfers.
    collective_raise(error, "node checkpoint synchronization")
    results = _gather(result)
    authoritative = results[0]
    if authoritative is None or any(results[rank] != authoritative for rank in leaders):
        raise RuntimeError("node checkpoint identities failed to reach consensus")
    return authoritative
