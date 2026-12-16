#!/usr/bin/env python3
"""Solve a crystal structure from a 1D PXRD pattern and chemical identity using PRISM.

Examples
--------
Solve an organic molecular crystal from SMILES and a two-column (2theta, intensity) pattern:
 python scripts/solve_crystal.py \
 --predictor checkpoints/P-PXRD/model.pt \
 --generator checkpoints/G-PXRD/model.pt \
 --smiles "CC(=O)Nc1ccc(O)cc1" \
 --pattern pattern.xy --wavelength 1.5406 \
 --regime standard --budget 1024 --out outputs/paracetamol

Solve an experimental scan under the high-budget regime (K <= 20,480 / 1,800 s):
 python scripts/solve_crystal.py \
 --predictor checkpoints/P-PXRD/model.pt \
 --generator checkpoints/G-PXRD/model.pt \
 --smiles "O=c1ccc2ccccc2o1" \
 --pattern data/cod206/spectra_xy/1546047.xy --wavelength 1.5406 \
 --regime high_budget --budget 20480 --wall-budget 1800 --out outputs/cod_1546047
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from prism.agent.controller import (
    PRISMResolutionAgent,
    SearchBudget,
)
from prism.agent.hypotheses import Molecule, molecules_from_formula
from prism.agent.policy import (
    CalibratedDiffractionRanker,
    OneShotPolicy,
    OneShotPostRefPolicy,
    PRISMAdaptivePolicy,
    PRISMHighBudgetPolicy,
)
from prism.agent.runner import pattern_on_grid
from prism.checkpoints import load_structure_generator, load_symmetry_predictor


def load_xy_pattern(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 10:
        raise ValueError(f"Could not parse two-column (2theta, intensity) data from {path}")
    return arr[:, 0], arr[:, 1]


def build_public_channels(tth: np.ndarray, intensity: np.ndarray, wavelength: float) -> np.ndarray:
    obs_norm, mask = pattern_on_grid(tth, intensity, wavelength)
    valid = mask > 0.5
    pos = obs_norm[valid & (obs_norm > 0)]
    scale = float(np.percentile(pos, 90)) if pos.size else 1.0
    scale = max(scale, 1.0e-6)
    ch0 = np.where(valid, np.arcsinh(np.clip(obs_norm, 0.0, None) / scale), 0.0).astype(np.float32)
    ch1 = mask.astype(np.float32)
    ch2 = np.zeros_like(ch0, dtype=np.float32)
    ch3 = mask.astype(np.float32)
    return np.stack([ch0, ch1, ch2, ch3], axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="PRISM crystal structure determination CLI")
    parser.add_argument("--predictor", type=Path, required=True, help="Path to P-PXRD checkpoint")
    parser.add_argument("--generator", type=Path, required=True, help="Path to G-PXRD checkpoint")
    parser.add_argument("--pattern", type=Path, required=True, help="Two-column (2theta_deg, intensity) .xy file")
    parser.add_argument("--wavelength", type=float, default=1.5406, help="X-ray wavelength in Angstrom")
    parser.add_argument("--smiles", nargs="*", default=[], help="Component SMILES strings (0D molecular solids)")
    parser.add_argument("--stoich", nargs="*", type=int, default=[], help="Stoichiometric counts matching --smiles")
    parser.add_argument("--formula", type=str, default=None, help="Chemical formula (inorganic solids)")
    parser.add_argument("--known-sg", type=int, default=None, help="Optional known space group number (1..230)")
    parser.add_argument("--enantiopure", action="store_true", help="Restrict search to Sohncke chiral space groups")
    parser.add_argument(
        "--regime",
        choices=["standard", "high_budget", "oneshot", "oneshot_postref"],
        default="standard",
        help="Search policy regime",
    )
    parser.add_argument("--budget", type=int, default=1024, help="Maximum candidate generation budget K")
    parser.add_argument("--wall-budget", type=float, default=0.0, help="Optional wall-clock limit in seconds (0=off)")
    parser.add_argument("--q-max", type=float, default=3.60, help="Upper Q cutoff (A^-1) for physical scoring")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--top", type=int, default=10, help="Number of top ranked CIFs to export")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (e.g. cuda, cpu)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    os.environ["PRISM_Q_MAX"] = str(args.q_max)
    if args.regime == "high_budget":
        os.environ["PRISM_HIGH_BUDGET_0D_RANKER"] = "1"
        os.environ["PRISM_RICH_HYPOTHESIS_TREE"] = "1"
        os.environ["PRISM_EXTENDED_REFINEMENT"] = "1"
    if args.wall_budget > 0:
        os.environ["PRISM_WALL_BUDGET_S"] = str(args.wall_budget)

    if args.smiles:
        stoich = args.stoich if args.stoich else [1] * len(args.smiles)
        molecules = [Molecule.from_smiles(smi, stoich=s) for smi, s in zip(args.smiles, stoich)]
    elif args.formula:
        molecules = molecules_from_formula(args.formula)
    else:
        raise SystemExit("Specify either --smiles or --formula.")

    tth, intensity = load_xy_pattern(args.pattern)
    public_channels = build_public_channels(tth, intensity, args.wavelength)

    predictor = load_symmetry_predictor(args.predictor, device=args.device)
    generator = load_structure_generator(args.generator, device=args.device)

    eval_mode = "known_sg" if args.known_sg is not None else "unknown_sg"
    budget = SearchBudget.from_total_generations(args.budget)
    if args.regime == "high_budget":
        policy = PRISMHighBudgetPolicy()
    elif args.regime == "oneshot":
        policy = OneShotPolicy()
    elif args.regime == "oneshot_postref":
        policy = OneShotPostRefPolicy()
    else:
        policy = PRISMAdaptivePolicy()

    agent = PRISMResolutionAgent(
        flow=generator,
        predictor=predictor,
        policy=policy,
        budget=budget,
        confidence=CalibratedDiffractionRanker(),
        device=args.device,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    result = agent.resolve(
        molecules=molecules,
        observation=public_channels,
        out_dir=args.out,
        evaluation_mode=eval_mode,
        known_sg=args.known_sg,
        enantiopure=args.enantiopure,
        top_export=args.top,
        seed=args.seed,
    )
    print(f"Finished PRISM search -> exported Top-{args.top} structures and trace to {args.out}")


if __name__ == "__main__":
    main()
