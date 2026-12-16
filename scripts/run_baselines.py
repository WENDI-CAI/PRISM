#!/usr/bin/env python3
"""Run traditional direct-space baselines (FOX-PT or GALLOP-Pawley) on COD-206."""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FOX-PT or GALLOP-Pawley traditional baselines on COD-206")
    parser.add_argument("--method", choices=["fox_pt", "gallop_pawley"], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/cod206"))
    parser.add_argument("--cod-id", type=str, required=True, help="COD entry identifier (e.g. 1546047)")
    parser.add_argument("--wall-budget", type=float, default=1800.0, help="Per-target wall-clock limit in seconds")
    parser.add_argument("--device", type=str, default="cuda", help="Device for GALLOP-Pawley GPU solver")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from prism.baselines.indexing import propose_hypotheses
    from prism.baselines.input_adapter import build_blind_input_from_record

    with gzip.open(args.data_dir / "inputs/cod206_blind_inputs.pkl.gz", "rb") as f:
        records = pickle.load(f)
    rec_map = {str(r["cod_id"]): r for r in records}
    if args.cod_id not in rec_map:
        raise SystemExit(f"COD ID {args.cod_id} not found in {args.data_dir}")

    entry = rec_map[args.cod_id]
    blind = build_blind_input_from_record(entry)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.method == "fox_pt":
        from prism.baselines.fox_pt import solve_target_fox_pt

        res = solve_target_fox_pt(blind, wall_budget_s=args.wall_budget)
    else:
        from prism.baselines.gallop_pawley import solve_target_gallop_gpu

        res = solve_target_gallop_gpu(blind, wall_budget_s=args.wall_budget, device=args.device)

    (args.out / f"{args.method}_{args.cod_id}.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    print(f"Completed {args.method} on COD {args.cod_id} -> {args.out}")


if __name__ == "__main__":
    main()
