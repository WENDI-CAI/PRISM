"""Shared anytime evaluation and aggregation helpers (zero pyobjcryst/torch dependency)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from .evaluator import evaluate_candidate


def wilson_ci(k: int, n: int, z: float = 1.959964) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)]


def atom_bin(n_atoms: int) -> str:
    if n_atoms <= 32:
        return "<=32"
    if n_atoms <= 64:
        return "33-64"
    if n_atoms <= 128:
        return "65-128"
    if n_atoms <= 256:
        return "129-256"
    return ">256"


def evaluate_anytime_pool(
    ref,
    cands: List[Dict[str, Any]],
    checkpoints: List[float],
    idx_seconds: float,
    solver_seconds: float,
    cpu_seconds: float,
    n_rounds: int,
    n_runs: int,
    status: str,
) -> Dict[str, Any]:
    total_actual_s = float(idx_seconds + solver_seconds)

    eval_cache: List[Dict[str, Any]] = []
    for c in cands:
        ev = evaluate_candidate(ref, c["atom_z"], c["frac"], c["lattice"], run_sm=True)
        eval_cache.append({
            "candidate_id": c["candidate_id"],
            "completed_at_s": float(c.get("completed_at_s", total_actual_s)),
            "public_score": float(c["public_score"]),
            "public_rwp": float(c["public_rwp"]),
            "sg_number": int(c["sg_number"]),
            "mode": c.get("mode"),
            "stoich_ok": bool(ev["composition_match"]),
            "pack_rmsd": ev["pack_rmsd"],
            "pack_rmsd_raw": ev.get("pack_rmsd_raw"),
            "pack_success": bool(ev["pack_success"]),
            "pack_success_raw": bool(ev.get("pack_rmsd_raw") is not None and ev["pack_rmsd_raw"] < 2.0),
            "sm_matched": bool(ev["sm_matched"]),
            "d_min_heavy": float(ev["d_min_heavy"]),
            "clash_free": bool(ev["clash_free"]),
        })

    sorted_by_time = sorted(eval_cache, key=lambda x: x["completed_at_s"])
    t_first_oracle = None
    t_first_top1 = None
    best_pub_so_far = 1e18
    cur_top1 = None
    for item in sorted_by_time:
        if item["pack_success"] and t_first_oracle is None:
            t_first_oracle = round(item["completed_at_s"], 2)
        if item["public_score"] < best_pub_so_far:
            best_pub_so_far = item["public_score"]
            cur_top1 = item
        if cur_top1 is not None and cur_top1["pack_success"] and t_first_top1 is None:
            t_first_top1 = round(item["completed_at_s"], 2)

    ckpt_map: Dict[str, Any] = {}
    for T in checkpoints:
        avail = [x for x in eval_cache if x["completed_at_s"] <= T + 1e-6]
        eff_wall = min(float(T), total_actual_s) if avail else min(float(T), float(idx_seconds) if not cands else float(T))
        if not avail:
            ckpt_map[str(int(T))] = {
                "n_avail": 0,
                "eff_wall_s": round(eff_wall, 2),
                "top1_pack_rmsd": None,
                "top1_pack_rmsd_raw": None,
                "top1_pack_success": False,
                "top1_pack_success_raw": False,
                "top1_sm_matched": False,
                "top1_clash_free": False,
                "top1_stoich_ok": False,
                "oracle_pack_rmsd": None,
                "oracle_pack_success": False,
                "oracle_sm_matched": False,
            }
        else:
            top1_T = min(avail, key=lambda x: x["public_score"])
            rmsds_a = [x["pack_rmsd"] for x in avail if x["pack_rmsd"] is not None]
            ckpt_map[str(int(T))] = {
                "n_avail": len(avail),
                "eff_wall_s": round(eff_wall, 2),
                "top1_sg": top1_T["sg_number"],
                "top1_rwp": round(top1_T["public_rwp"], 4),
                "top1_pack_rmsd": None if top1_T["pack_rmsd"] is None else round(float(top1_T["pack_rmsd"]), 4),
                "top1_pack_rmsd_raw": None if top1_T["pack_rmsd_raw"] is None else round(float(top1_T["pack_rmsd_raw"]), 4),
                "top1_pack_success": bool(top1_T["pack_success"]),
                "top1_pack_success_raw": bool(top1_T["pack_success_raw"]),
                "top1_sm_matched": bool(top1_T["sm_matched"]),
                "top1_clash_free": bool(top1_T["clash_free"]),
                "top1_stoich_ok": bool(top1_T["stoich_ok"]),
                "oracle_pack_rmsd": round(min(rmsds_a), 4) if rmsds_a else None,
                "oracle_pack_success": any(x["pack_success"] for x in avail),
                "oracle_sm_matched": any(x["sm_matched"] for x in avail),
            }

    top1_all = min(eval_cache, key=lambda x: x["public_score"]) if eval_cache else None
    rmsds_all = [x["pack_rmsd"] for x in eval_cache if x["pack_rmsd"] is not None]
    return {
        "status": status,
        "n_candidates": len(eval_cache),
        "n_rounds": int(n_rounds),
        "n_runs": int(n_runs),
        "solver_seconds": round(float(solver_seconds), 3),
        "total_seconds": round(total_actual_s, 3),
        "cpu_seconds": round(float(cpu_seconds), 3),
        "time_to_first_oracle_s": t_first_oracle,
        "time_to_first_top1_s": t_first_top1,
        "top1_mode": None if top1_all is None else top1_all["mode"],
        "top1_sg": None if top1_all is None else top1_all["sg_number"],
        "top1_rwp": None if top1_all is None else round(top1_all["public_rwp"], 4),
        "top1_stoich_ok": False if top1_all is None else bool(top1_all["stoich_ok"]),
        "top1_pack_rmsd": None if (top1_all is None or top1_all["pack_rmsd"] is None) else round(float(top1_all["pack_rmsd"]), 4),
        "top1_pack_rmsd_raw": None if (top1_all is None or top1_all["pack_rmsd_raw"] is None) else round(float(top1_all["pack_rmsd_raw"]), 4),
        "top1_pack_success": False if top1_all is None else bool(top1_all["pack_success"]),
        "top1_pack_success_raw": False if top1_all is None else bool(top1_all["pack_success_raw"]),
        "top1_sm_matched": False if top1_all is None else bool(top1_all["sm_matched"]),
        "top1_d_min_heavy": None if top1_all is None else round(float(top1_all["d_min_heavy"]), 3),
        "top1_clash_free": False if top1_all is None else bool(top1_all["clash_free"]),
        "oracle_pack_rmsd": round(min(rmsds_all), 4) if rmsds_all else None,
        "oracle_pack_success": any(x["pack_success"] for x in eval_cache),
        "oracle_sm_matched": any(x["sm_matched"] for x in eval_cache),
        "checkpoints": ckpt_map,
    }


def summarize_rows(rows: List[Dict[str, Any]], methods: List[str], checkpoints: List[float]) -> Dict[str, Any]:
    n = len(rows)
    summary: Dict[str, Any] = {
        "n_targets": n,
        "indexed_count": sum(1 for r in rows if r.get("n_hypotheses", 0) > 0),
        "indexing_vol_hit_5pct": sum(1 for r in rows if r["indexing_best_vol_err_pct"] is not None and r["indexing_best_vol_err_pct"] < 5.0),
        "indexing_sg_hit": sum(1 for r in rows if r["indexing_sg_hit"]),
        "median_indexing_s": round(float(np.median([r["indexing_seconds"] for r in rows])), 2) if rows else 0.0,
    }
    for m in methods:
        mrows = [r[m] for r in rows if m in r]
        nm = len(mrows)
        t1_ok = sum(1 for x in mrows if x["top1_pack_success"])
        t1_raw_ok = sum(1 for x in mrows if x.get("top1_pack_success_raw"))
        t1_sm = sum(1 for x in mrows if x["top1_sm_matched"])
        t1_cf = sum(1 for x in mrows if x["top1_pack_success"] and x["top1_clash_free"])
        orc_ok = sum(1 for x in mrows if x["oracle_pack_success"])
        orc_sm = sum(1 for x in mrows if x["oracle_sm_matched"])
        stoich_ok = sum(1 for x in mrows if x["top1_stoich_ok"])
        rmsds = [x["top1_pack_rmsd"] for x in mrows if x["top1_pack_rmsd"] is not None]
        times = [x["total_seconds"] for x in mrows]
        cpus = [x["cpu_seconds"] for x in mrows]

        curve = {}
        for T in checkpoints:
            tk = str(int(T))
            c_list = [x["checkpoints"][tk] for x in mrows if tk in x.get("checkpoints", {})]
            if not c_list:
                continue
            k_t1 = sum(1 for c in c_list if c["top1_pack_success"])
            k_t1_raw = sum(1 for c in c_list if c["top1_pack_success_raw"])
            k_cf = sum(1 for c in c_list if c["top1_pack_success"] and c["top1_clash_free"])
            k_sm = sum(1 for c in c_list if c["top1_sm_matched"])
            k_orc = sum(1 for c in c_list if c["oracle_pack_success"])
            walls = [c["eff_wall_s"] for c in c_list]
            curve[tk] = {
                "budget_s": int(T),
                "median_wall_s": round(float(np.median(walls)), 2),
                "mean_wall_s": round(float(np.mean(walls)), 2),
                "top1_pack_ok": k_t1,
                "top1_pack_pct": round(100.0 * k_t1 / max(1, nm), 2),
                "top1_pack_ci95": wilson_ci(k_t1, nm),
                "top1_raw_ok": k_t1_raw,
                "top1_raw_pct": round(100.0 * k_t1_raw / max(1, nm), 2),
                "top1_clashfree_ok": k_cf,
                "top1_sm_ok": k_sm,
                "top1_sm_pct": round(100.0 * k_sm / max(1, nm), 2),
                "oracle_pack_ok": k_orc,
                "oracle_pack_pct": round(100.0 * k_orc / max(1, nm), 2),
            }

        def _group_breakdown(key_name: str, allowed_keys: Optional[List[str]] = None) -> Dict[str, Any]:
            keys = allowed_keys or sorted(set(r[key_name] for r in rows))
            out_g = {}
            for kv in keys:
                sub = [r[m] for r in rows if r[key_name] == kv and m in r]
                if not sub:
                    continue
                k_ok = sum(1 for x in sub if x["top1_pack_success"])
                k_raw = sum(1 for x in sub if x.get("top1_pack_success_raw"))
                k_sm = sum(1 for x in sub if x["top1_sm_matched"])
                k_orc = sum(1 for x in sub if x["oracle_pack_success"])
                out_g[str(kv)] = {
                    "n": len(sub),
                    "top1_pack_ok": k_ok,
                    "top1_pack_pct": round(100.0 * k_ok / len(sub), 2),
                    "top1_raw_ok": k_raw,
                    "top1_raw_pct": round(100.0 * k_raw / len(sub), 2),
                    "top1_sm_ok": k_sm,
                    "top1_sm_pct": round(100.0 * k_sm / len(sub), 2),
                    "oracle_pack_ok": k_orc,
                    "oracle_pack_pct": round(100.0 * k_orc / len(sub), 2),
                }
            return out_g

        summary[m] = {
            "n": nm,
            "top1_pack_ok": t1_ok,
            "top1_pack_pct": round(100.0 * t1_ok / max(1, nm), 2),
            "top1_pack_ci95": wilson_ci(t1_ok, nm),
            "top1_raw_ok": t1_raw_ok,
            "top1_raw_pct": round(100.0 * t1_raw_ok / max(1, nm), 2),
            "top1_clashfree_ok": t1_cf,
            "top1_sm_ok": t1_sm,
            "top1_sm_pct": round(100.0 * t1_sm / max(1, nm), 2),
            "oracle_pack_ok": orc_ok,
            "oracle_pack_pct": round(100.0 * orc_ok / max(1, nm), 2),
            "oracle_sm_ok": orc_sm,
            "stoich_match_ok": stoich_ok,
            "median_pack_rmsd": round(float(np.median(rmsds)), 3) if rmsds else None,
            "median_total_s": round(float(np.median(times)), 2) if times else None,
            "mean_total_s": round(float(np.mean(times)), 2) if times else None,
            "median_cpu_s": round(float(np.median(cpus)), 2) if cpus else None,
            "convergence_curve": curve,
            "by_class": _group_breakdown("material_class_4", ["0D Organic", "0D Inorganic", "1D Polymer", "2D/3D Framework"]),
            "by_crystal_system": _group_breakdown("crystal_system"),
            "by_atom_bin": _group_breakdown("atom_bin", ["<=32", "33-64", "65-128", "129-256", ">256"]),
        }
    return summary
