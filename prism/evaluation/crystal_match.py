"""Reference-only crystal matching for archived agent and traditional selections.

Top-1 remains the archived public-score selection. Oracle remains the one
candidate chosen by the existing full-pool packing evaluator. This supplement
does not infer graph correspondence or call any predictor, generator or refiner.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sqlite3
import time
import traceback

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = "prism.selected-crystal-match-supplement.v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def safe(value):
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe(v) for v in value]
    return value


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending-" + str(os.getpid()))
    pending.write_text(json.dumps(safe(value), sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.link(pending, path)
    pending.unlink()


def initialize(references, output, traditional):
    from prism.evaluation import geometry_metrics as metrics
    global REFERENCES, OUTPUT, TRADITIONAL, ROWS, CACHE, PROVENANCE, ENGINE
    REFERENCES, OUTPUT = Path(references), Path(output)
    TRADITIONAL = Path(traditional) if traditional else None
    manifest = read(REFERENCES / "manifest.json")
    assert manifest["schema"] == "prism.core-independent-reference-bundle.v1"
    assert manifest["status"] == "complete" and manifest["targets"] == 1000
    ROWS = {row["target_id"]: row for row in manifest["rows"]}
    assert len(ROWS) == 1000
    CACHE, ENGINE = OrderedDict(), metrics
    PROVENANCE = {
        "consumer_sha256": sha(__file__),
        "geometry_engine_sha256": sha(metrics.__file__),
        "reference_manifest_sha256": sha(REFERENCES / "manifest.json"),
        "package_versions": {name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "pymatgen", "spglib")},
        "scope": "selected lattice and full-periodic match; no reference graph correspondence assumed",
        "cif_parser": {"frac_tolerance": 0, "site_tolerance": 1e-6,
            "occupancy_tolerance": 1, "primitive": False},
    }


def reference(target_id, record_sha):
    row = ROWS[target_id]
    assert row["record_sha256"] == record_sha
    if target_id not in CACHE:
        path = REFERENCES / row["file"]
        assert sha(path) == row["sha256"] and path.stat().st_size == row["bytes"]
        with np.load(path, allow_pickle=False) as data:
            CACHE[target_id] = {key: data[key].copy() for key in ("raw_frac", "lattice", "atom_z")}
        while len(CACHE) > 4:
            CACHE.popitem(last=False)
    CACHE.move_to_end(target_id)
    return CACHE[target_id]


def selected(ref, candidate, *, generated=False):
    if candidate is None:
        return {"status": "no_selected_candidate", "aligned_lattice": None,
                "periodic_structure_match": None}
    suffix = "_generated" if generated else ""
    z = np.asarray(candidate.get("atom_z", []))
    frac = np.asarray(candidate.get("frac" + suffix, []))
    lattice = np.asarray(candidate.get("lattice" + suffix, []))
    value = {"candidate_id": candidate.get("id"), "hypothesis_id": candidate.get("hypothesis_id"),
             "geometry": "immutable_generated" if generated else "archived_state",
             "generated_atoms": len(z), "reference_atoms": len(ref["atom_z"]),
             "element_multiset_equal": Counter(map(int, z)) == Counter(map(int, ref["atom_z"]))}
    if (not len(z) or frac.shape != (len(z), 3) or lattice.shape != (3, 3)
        or not np.isfinite(frac).all() or not np.isfinite(lattice).all()
        or abs(float(np.linalg.det(lattice))) <= 1e-9):
        return {**value, "status": "invalid_or_missing_geometry",
                "aligned_lattice": None, "periodic_structure_match": None}
    outputs = {}
    operations = {
        "aligned_lattice": lambda: ENGINE.aligned_lattice(ref["lattice"], lattice),
        "periodic_structure_match": lambda: ENGINE.periodic_structure_match(
            ref["raw_frac"], ref["lattice"], ref["atom_z"], frac, lattice, z),
    }
    for name, operation in operations.items():
        try:
            outputs[name] = operation()
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            outputs[name] = {"status": "measurement_error", "error_type": type(exc).__name__,
                             "error": str(exc)}
    return safe({**value, "status": "evaluated", **outputs})


def agent_selections(packing):
    path = Path(packing["result_path"])
    assert sha(path) == packing["result_sha256"]
    result = read(path)
    assert result["identity"] == packing["identity"]
    assert result.get("top1_candidate_id") == packing["top1_candidate_id"]
    for name, desc in result.get("artifacts", {}).items():
        candidate_path = path.parent / name
        assert candidate_path.stat().st_size == desc["bytes"] and sha(candidate_path) == desc["sha256"]
    candidates, snapshots = {}, {}
    if "pool.pkl.gz" in result.get("artifacts", {}):
        pool = pickle.loads(gzip.decompress(path.with_name("pool.pkl.gz").read_bytes()))
        assert pool["reference_record_present"] is False
        assert len(pool["candidates"]) == pool["candidate_count"] == packing["candidate_count"]
        candidates = {c["id"]: c for c in pool["candidates"]}
        assert len(candidates) == len(pool["candidates"])
        ranked = pool["ranked_candidate_ids"]
        assert (ranked[0] if ranked else None) == packing["top1_candidate_id"]
    if "snapshots.pkl.gz" in result.get("artifacts", {}):
        snapshots = pickle.loads(gzip.decompress(path.with_name("snapshots.pkl.gz").read_bytes()))
        assert snapshots["identity"] == result["identity"]
    rows = {r["candidate_id"]: r for r in packing["candidates"]}
    if candidates:
        assert set(rows) == set(candidates)
    ids = [packing["top1_candidate_id"], packing["oracle_candidate_id"]]
    assert all(cid is None or cid in candidates for cid in ids)
    oracle_rows = [r for r in rows.values() if r.get("metrics") is not None]
    expected = min(oracle_rows, key=lambda r: (r["metrics"]["pack_rmsd"], r["candidate_id"])) if oracle_rows else None
    assert (None if expected is None else expected["candidate_id"]) == ids[1]
    return {role: candidates.get(cid) for role, cid in zip(("top1", "oracle"), ids)}, snapshots


def traditional_selections(packing):
    from pymatgen.io.cif import CifParser
    assert TRADITIONAL is not None
    root = TRADITIONAL / "formal/results" / packing["job_id"]
    result_path = root / "result.json"
    assert sha(result_path) == packing["result_sha256"]
    result = read(result_path)
    assert result["case_id"] == packing["case_id"] and result["truth_used_for_solving_or_ranking"] is False
    best = result.get("best_candidate")
    assert (best["candidate_id"] if best else None) == packing["top1_candidate_id"]
    listing = root / "candidates.jsonl"
    rows = [json.loads(line) for line in listing.read_text().splitlines() if line.strip()] if listing.exists() else []
    assert len(rows) == len(packing["candidates"]) == result["candidate_count"] == packing["candidate_count"]
    candidates = {row["candidate_id"]: row for row in rows}
    scores = {row["source_candidate_id"]: row for row in packing["candidates"]}
    assert len(candidates) == len(rows) and set(candidates) == set(scores)
    valid = [r for r in scores.values() if r.get("metrics") is not None]
    expected = min(valid, key=lambda r: (r["metrics"]["pack_rmsd"], r["source_candidate_id"])) if valid else None
    assert (None if expected is None else expected["source_candidate_id"]) == packing["oracle_candidate_id"]
    selected_rows, unavailable = {}, {}
    for role in ("top1", "oracle"):
        cid = packing[role + "_candidate_id"]
        if cid is None:
            selected_rows[role] = None
            continue
        item, scored = candidates[cid], scores[cid]
        if "cif_sha256" not in scored:
            selected_rows[role] = None
            unavailable[role] = {"candidate_id": cid, "status": "source_geometry_parse_failed",
                                 "source_reason": scored.get("reason")}
            continue
        path = (root / item["cif"]).resolve()
        assert path.is_relative_to(root.resolve()) and sha(path) == scored["cif_sha256"]
        structure = CifParser(str(path), frac_tolerance=0, site_tolerance=1e-6,
                              occupancy_tolerance=1).parse_structures(
                              primitive=False, check_occu=True, on_error="raise")[0]
        assert structure.is_ordered and len(structure) == item["atom_count"]
        selected_rows[role] = {"id": cid, "atom_z": np.asarray([site.specie.Z for site in structure]),
                              "frac": np.asarray(structure.frac_coords),
                              "lattice": np.asarray(structure.lattice.matrix)}
    return selected_rows, unavailable


def evaluate(packing_path):
    path = Path(packing_path)
    packing = read(path)
    identity = packing.get("identity") or {
        "target_id": packing["target_id"], "record_sha256": packing["record_sha256"],
        "view": packing["view"], "job_id": packing["job_id"]}
    binding = {"packing_path": str(path.resolve()), "packing_sha256": sha(path),
               "provenance": PROVENANCE}
    key = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:24]
    destination = OUTPUT / "objects" / key / "crystal_match.json"
    if destination.exists():
        prior = read(destination)
        assert all(prior[k] == v for k, v in binding.items())
        return str(destination)
    started = time.time()
    ref = reference(identity["target_id"], identity["record_sha256"])
    stages, pair, generated, unavailable = {}, {}, {}, {}
    if packing["schema"] == "prism.agent-independent-full-packing.v1":
        candidates, snapshots = agent_selections(packing)
        for role, c in candidates.items():
            generated[role] = selected(ref, c, generated=True)
        for name, stage in snapshots.get("stages", {}).items():
            stages[name] = {"status": stage.get("status"), "round": stage.get("round"),
                            "elapsed_seconds": stage.get("elapsed_seconds"),
                            "selection": selected(ref, stage.get("top1"))}
        for name, value in snapshots.get("first_warmstart_pair", {}).items():
            pair[name] = selected(ref, value) if isinstance(value, dict) and "frac" in value else safe(value)
    elif packing["schema"] == "prism.traditional-independent-full-packing.v1":
        candidates, unavailable = traditional_selections(packing)
    else:
        raise ValueError("unsupported source packing schema")
    result = {role: unavailable[role] if role in unavailable else selected(ref, candidate)
              for role, candidate in candidates.items()}
    payload = {"schema": SCHEMA, "status": "complete", **binding, "identity": identity,
        "source_schema": packing["schema"], "source_solver_status": packing["solver_status"],
        "source_candidate_count": packing["candidate_count"],
        "top1_candidate_id": packing["top1_candidate_id"], "oracle_candidate_id": packing["oracle_candidate_id"],
        **result, "immutable_generated": generated, "stages": stages, "first_warmstart_pair": pair,
        "selection": "unchanged archived public Top1 and existing full-pool packing Oracle",
        "evaluation_only": True, "new_model_forwards": 0, "new_refinements": 0,
        "reference_returned_to_inference": False, "scientific_failures_retained": True,
        "scope": ["aligned_lattice", "periodic_structure_match"],
        "graph_metrics": "not evaluated here; no atom or bond correspondence inferred",
        "elapsed_seconds": time.time() - started}
    publish(destination, payload)
    return str(destination)


def connection(out):
    db = sqlite3.connect(Path(out) / "queue.sqlite", timeout=120)
    db.row_factory = sqlite3.Row
    return db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", default=str(ROOT / "data/formal_core_evaluation_references_20261118"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--packing-roots", nargs="+", required=True)
    parser.add_argument("--traditional")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "consumer.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with connection(out) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS jobs(path TEXT PRIMARY KEY,status TEXT,artifact TEXT,error TEXT)")
        db.execute("UPDATE jobs SET status='pending' WHERE status='running'")
    active, last_scan = {}, 0.0
    completed = failed = 0
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
            initializer=initialize, initargs=(args.references, args.output, args.traditional)) as pool:
        while True:
            if time.time() - last_scan > 30:
                paths = [str(path.resolve()) for root in args.packing_roots
                         for path in Path(root).glob("objects/*/packing.json")]
                with connection(out) as db:
                    db.executemany("INSERT OR IGNORE INTO jobs(path,status) VALUES (?,'pending')",
                                   [(path,) for path in paths])
                last_scan = time.time()
            with connection(out) as db:
                pending = db.execute("SELECT path FROM jobs WHERE status='pending' ORDER BY path LIMIT ?",
                                     (max(0, 2 * args.workers - len(active)),)).fetchall()
                for row in pending:
                    active[pool.submit(evaluate, row["path"])] = row["path"]
                    db.execute("UPDATE jobs SET status='running' WHERE path=?", (row["path"],))
            if active:
                done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    path = active.pop(future)
                    try:
                        artifact, error, state = future.result(), None, "complete"
                        completed += 1
                    except Exception:
                        artifact, error, state = None, traceback.format_exc(), "failed"
                        failed += 1
                        print(error, flush=True)
                    with connection(out) as db:
                        db.execute("UPDATE jobs SET status=?,artifact=?,error=? WHERE path=?",
                                   (state, artifact, error, path))
            with connection(out) as db:
                counts = {row[0]: row[1] for row in db.execute("SELECT status,count(*) FROM jobs GROUP BY status")}
            status = {"status": "running", "counts": counts, "active": len(active),
                      "workers": args.workers, "completed_this_invocation": completed,
                      "failed_this_invocation": failed, "updated_unix": time.time()}
            temp = out / "status.pending"
            temp.write_text(json.dumps(status, indent=2) + "\n")
            os.replace(temp, out / "status.json")
            if not active and args.once:
                break
            if not active:
                time.sleep(5)


if __name__ == "__main__":
    main()
