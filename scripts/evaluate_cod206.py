#!/usr/bin/env python3
"""Evaluate PRISM on the unseen experimental COD-206 benchmark dataset."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from prism.evaluation.statistics import cluster_bootstrap_ci


def load_cod206_catalog(data_dir: Path) -> list[dict]:
    with open(data_dir / "metadata/cod206_catalog.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PRISM or summarize COD-206 benchmark predictions")
    parser.add_argument("--data-dir", type=Path, default=Path("data/cod206"), help="Path to COD-206 dataset directory")
    parser.add_argument("--results-ledger", type=Path, default=None, help="Existing per-target ledger JSON to score with DOI-cluster bootstrap")
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    catalog = load_cod206_catalog(args.data_dir)
    doi_by_id = {row["cod_id"]: (row["doi"] if row["doi"] else f"singleton_{row['cod_id']}") for row in catalog}
    print(f"Loaded COD-206 catalog: {len(catalog)} experimental patterns across {len(set(doi_by_id.values()))} DOI clusters.")

    if args.results_ledger is not None:
        ledger = json.loads(args.results_ledger.read_text(encoding="utf-8"))
        rows = ledger["targets"] if isinstance(ledger, dict) and "targets" in ledger else ledger
        clusters = [doi_by_id[str(r["cod_id"])] for r in rows]
        for label, key in [
            ("PRISM Unknown Top-1", "prism_unk_top1_rmsd"),
            ("PRISM Unknown Oracle", "prism_unk_oracle_rmsd"),
            ("PRISM Known Top-1", "prism_known_top1_rmsd"),
            ("PRISM Known Oracle", "prism_known_oracle_rmsd"),
        ]:
            if key not in rows[0]:
                continue
            solved = [r[key] is not None and float(r[key]) < 2.0 for r in rows]
            ci = cluster_bootstrap_ci(solved, clusters, n_resamples=args.bootstrap_repeats, seed=args.seed)
            print(
                f"  {label:22s}: {100.0 * ci['estimate']:5.2f}% "
                f"({sum(solved):3d}/{len(solved)}) "
                f"95% DOI-cluster CI [{100.0 * ci['ci_low']:5.2f}%, {100.0 * ci['ci_high']:5.2f}%]"
            )


if __name__ == "__main__":
    main()
