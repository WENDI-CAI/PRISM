"""End-to-end PXRD Crystal Structure Determination Agent Entry Point.

Supports:
 1. New 0D molecular problems from SMILES or inorganic/SBU problems from chemical formula
 + measured (2theta, intensity, wavelength) or Observation / public_channels.
 2. Benchmark cases from `training_r6_open_20261107/index.pkl` + `observation_bank`
 across all 4 explicit evaluation tracks (`unknown_sg`, `known_sg`, `true_symmetry`, `fixed_lattice`)
 with strict reference-truth isolation in blind tracks.
 3. Pluggable policies: `CrystallographicDiagnosticPolicy` (deterministic expert + PUCT),
 `OneShotAllocationPolicy`, `FixedScheduleMultiRoundPolicy`, `UniformRoundRobinPolicy`, `GreedyTop1Policy`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch

from prism.manifold.generate import write_cifs
from prism.agent.controller import (
    CrystallographicDiagnosticPolicy,
    FixedScheduleMultiRoundPolicy,
    GreedyTop1Policy,
    MultiCriteriaConfidenceModel,
    OneShotAllocationPolicy,
    UniformRoundRobinPolicy,
    PRISMAgentController,
    SearchBudget,
    Candidate,
    PRISMResolutionAgent,
    PRISMWorkbench,
)
from prism.agent.policy import (
    CalibratedDiffractionRanker,
    OneShotPolicy,
    PRISMAdaptivePolicy,
)
from prism.agent.hypotheses import (
    CrystalHypothesis,
    molecules_from_formula,
    public_molecules_from_record,
)
from prism.checkpoints import load_structure_generator as load_flow
from prism.simulation.contracts import GridSpec
from prism.simulation.simulate import Q_MIN, Q_MAX, N_BINS

def pattern_on_grid(tth: np.ndarray, intensity: np.ndarray, wavelength: float):
    """Measured (2θ°, I) → model Q grid, measured-window mask, max-normalised."""

    order = np.argsort(tth)
    tth, intensity = tth[order], np.clip(intensity[order], 0, None)
    q = 4 * math.pi * np.sin(np.radians(tth) / 2) / wavelength
    grid = np.linspace(Q_MIN, Q_MAX, N_BINS)
    mask = (grid >= q.min()) & (grid <= q.max())
    obs = np.where(mask, np.interp(grid, q, intensity), 0.0)
    return (obs / max(obs.max(), 1e-12)).astype(np.float32), mask.astype(np.float32)

from prism.symmetry.predictor import load_symmetry_predictor



def _json_budget_safe(value):
    """Render mathematical infinity as the explicit unbounded JSON null marker."""
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _json_budget_safe(value.tolist())
    if isinstance(value, dict):
        return {key: _json_budget_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_budget_safe(item) for item in value]
    return value


def raw_xy_to_public_channels(
    tth: np.ndarray, intensity: np.ndarray, wavelength: float = 1.5406
) -> np.ndarray:
    """Convert raw (2theta_deg, I) pattern into [4, 8192] public channels."""
    grid = GridSpec()
    order = np.argsort(tth)
    tth = np.asarray(tth, dtype=np.float64)[order]
    intensity = np.clip(np.asarray(intensity, dtype=np.float64)[order], 0.0, None)
    q = 4.0 * np.pi * np.sin(np.radians(tth) / 2.0) / float(wavelength)
    q_centers = np.linspace(grid.q_min, grid.q_max, grid.n_bins, dtype=np.float64)
    in_win = (q_centers >= float(q.min())) & (q_centers <= float(q.max()))
    interp_i = np.where(in_win, np.interp(q_centers, q, intensity), 0.0)
    pos = interp_i[in_win & (interp_i > 0)]
    scale = float(np.percentile(pos, 90)) if len(pos) > 0 else 1.0
    scale = max(scale, 1.0e-6)
    ch0 = np.arcsinh(interp_i / scale).astype(np.float32)
    ch1 = in_win.astype(np.float32)
    ch2 = np.zeros_like(ch1)
    ch3 = in_win.astype(np.float32)
    return np.stack([ch0, ch1, ch2, ch3], axis=0)


def export_candidate_cif(
    wb: PRISMWorkbench,
    cand: Candidate,
    out_prefix: str,
    *,
    use_generated_state: bool = False,
) -> None:
    sample = wb._get_compiled_sample(cand.hypothesis_id)
    frac_arr = (
        cand.frac_generated
        if (use_generated_state and cand.frac_generated is not None)
        else cand.frac
    )
    lat_arr = (
        cand.lattice_generated
        if (use_generated_state and cand.lattice_generated is not None)
        else cand.lattice
    )
    rep = np.zeros((len(sample["orbit_z"]), 3), dtype=np.float64)
    for a in np.flatnonzero(np.asarray(sample["atom_op"]) == 0):
        rep[sample["atom_orbit"][a]] = frac_arr[a]
    write_cifs(out_prefix, sample, lat_arr, rep, frac_arr)


def run_agent_on_case(
    *,
    flow,
    predictor,
    molecules: list[Molecule],
    observation,
    out_dir: str | Path,
    budget: SearchBudget | None = None,
    policy=None,
    confidence: MultiCriteriaConfidenceModel | None = None,
    evaluation_mode: str = "unknown_sg",
    known_sg: int | None = None,
    fixed_lattice: np.ndarray | None = None,
    true_hypotheses: list[CrystalHypothesis] | None = None,
    enable_basin_hopping: bool = True,
    enantiopure: bool = False,
    reference_record: dict | None = None,
    allow_periodic_quotient: bool = False,
    use_calibrated_physics: bool | None = None,
    middle_projection: bool | None = None,
    top_export: int = 8,
    seed: int = 0,
    device: str = "cuda",
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    active_policy = policy or CrystallographicDiagnosticPolicy()
    is_adaptive_policy = isinstance(active_policy, (PRISMAdaptivePolicy, OneShotPolicy))
    use_calibrated_physics_eff = (
        (is_adaptive_policy or isinstance(confidence, CalibratedDiffractionRanker))
        if use_calibrated_physics is None
        else bool(use_calibrated_physics)
    )
    active_confidence = confidence or (
        CalibratedDiffractionRanker() if use_calibrated_physics_eff else MultiCriteriaConfidenceModel()
    )
    wb = PRISMWorkbench(
        molecules,
        observation,
        flow=flow,
        predictor=predictor,
        device=device,
        enantiopure=enantiopure,
        reference_record=reference_record,
        evaluation_mode=evaluation_mode,
        known_sg=known_sg,
        fixed_lattice=fixed_lattice,
        true_hypotheses=true_hypotheses,
        enable_basin_hopping=enable_basin_hopping,
        seed=seed,
        allow_periodic_quotient=allow_periodic_quotient,
        use_calibrated_physics=use_calibrated_physics_eff,
        middle_projection=middle_projection,
    )
    ctrl = PRISMAgentController(
        wb,
        policy=active_policy,
        budget=budget or SearchBudget(),
        confidence=active_confidence,
    )
    ranked = ctrl.run()
    rows = []
    cif_dir = out_path / "cifs"
    cif_dir.mkdir(parents=True, exist_ok=True)
    for rank_i, c in enumerate(ranked[:top_export], start=1):
        h = wb.hypotheses[c.hypothesis_id]
        cif_prefix = str(cif_dir / f"rank{rank_i:02d}_cand{c.id:03d}_sg{h.sg}")
        export_candidate_cif(wb, c, cif_prefix)
        rows.append(
            {
                "rank": rank_i,
                "candidate_id": c.id,
                "parent_id": c.parent_id,
                "created_round": c.created_round,
                "refined_round": c.refined_round,
                "hypothesis_id": h.id,
                "spacegroup": h.sg,
                "z": h.z,
                "mode": h.mode,
                "hypothesis": h.describe(wb.molecules),
                "generation_mode": c.generation_mode,
                "rwp": round(c.rwp, 4),
                "rwp_generated": round(c.rwp_generated, 4),
                "rwp_linear": round(c.rwp_linear, 4),
                "cosine_q36": round(c.cosine, 4),
                "cosine_generated": round(c.cosine_generated, 4),
                "cosine_linear": round(c.cosine_linear, 4),
                "r_pos": round(c.r_pos, 4),
                "q_shift": round(c.q_shift, 5),
                "low_q_recall": round(c.low_q_recall, 4),
                "abn_bond_rate": round(c.abn_bond_rate, 4),
                "bond_strain": round(c.bond_strain, 4),
                "clash_score": round(c.clash_score, 4),
                "no_information": bool(c.no_information),
                "structural_consensus": round(c.structural_consensus, 4),
                "vdw_packing_score": round(c.vdw_packing_score, 4),
                "confidence": round(float(c.confidence or 0.0), 4),
                "peak_diagnostics": c.peak_diagnostics,
            }
        )
    summary = wb.diagnostic_summary()
    snapshots_payload = {
        "evaluation_mode": wb.evaluation_mode,
        "stage_snapshots": wb.stage_snapshots,
        "first_warmstart_pair": wb.first_warmstart_pair,
    }
    (out_path / "ranked.json").write_text(json.dumps(_json_budget_safe(rows), indent=2, allow_nan=False))
    (out_path / "trace.json").write_text(json.dumps(_json_budget_safe(ctrl.trace), indent=2, allow_nan=False))
    (out_path / "diagnostics.json").write_text(json.dumps(_json_budget_safe(summary), indent=2, allow_nan=False))
    (out_path / "snapshots.json").write_text(json.dumps(_json_budget_safe(snapshots_payload), indent=2, allow_nan=False))
    return {
        "ranked": rows,
        "trace": ctrl.trace,
        "diagnostics": summary,
        "stage_snapshots": wb.stage_snapshots,
        "first_warmstart_pair": wb.first_warmstart_pair,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", required=True, help="PXRDStandardOrbitDiT checkpoint")
    parser.add_argument("--predictor", default=None, help="SymmetryWyckoffPredictor checkpoint")
    parser.add_argument("--smiles", nargs="*", default=[], help="0D molecular component SMILES")
    parser.add_argument("--stoich", nargs="*", type=int, default=[], help="Stoichiometric ratios for --smiles")
    parser.add_argument("--formula", default=None, help="Empirical formula for inorganic/periodic blind resolution (e.g. TiO2)")
    parser.add_argument("--pattern", required=True, help="2-column (2theta_deg, intensity) file")
    parser.add_argument("--wavelength", type=float, default=1.5406)
    parser.add_argument("--enantiopure", action="store_true")
    parser.add_argument(
        "--evaluation-mode",
        choices=("unknown_sg", "known_sg", "true_symmetry", "fixed_lattice"),
        default="unknown_sg",
    )
    parser.add_argument("--known-sg", type=int, default=None)
    parser.add_argument("--generations", type=int, default=64)
    parser.add_argument("--pawley-refinements", type=int, default=None)
    parser.add_argument("--rietveld-refinements", type=int, default=None)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument(
        "--proportional-budget",
        action="store_true",
        help="Cap only K; Pawley, Rietveld, and tool-step counts remain unbounded",
    )
    parser.add_argument(
        "--policy",
        choices=(
            "adaptive",
            "prism_standard",
            "prism_early_stop",
            "prism_no_realloc",
            "prism_no_mutation",
            "prism_no_anchor",
            "prism_no_rietveld",
            "oneshot",
            "post_refine",
            "oneshot",
            "fixed_schedule",
            "uniform",
            "greedy",
            "llm",
        ),
        default="prism_standard",
    )
    parser.add_argument("--allow-periodic-quotient", action="store_true")
    parser.add_argument("--use-calibrated-physics", action="store_true")
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    flow = load_flow(args.flow, device=device)
    predictor = load_symmetry_predictor(args.predictor, device=device) if args.predictor else None
    if args.smiles:
        stoich = args.stoich or [1] * len(args.smiles)
        molecules = [Molecule.from_smiles(s, n) for s, n in zip(args.smiles, stoich)]
    elif args.formula:
        molecules = molecules_from_formula(args.formula)
    else:
        raise ValueError("Provide either --smiles or --formula")

    data = np.loadtxt(args.pattern, comments="#", usecols=(0, 1))
    pub_ch = raw_xy_to_public_channels(data[:, 0], data[:, 1], args.wavelength)

    if (args.policy == "llm") or (args.llm_api_base and args.llm_api_key and args.policy == "adaptive"):
        policy = LLMCrystallographicPolicy(
            api_base=args.llm_api_base,
            api_key=args.llm_api_key,
            model=args.llm_model,
            strict_no_fallback=args.llm_strict_no_fallback,
        )
    elif args.policy == "prism_standard":
        policy = PRISMAdaptivePolicy(enable_early_stop=False)
    elif args.policy == "prism_early_stop":
        policy = PRISMAdaptivePolicy(enable_early_stop=True)
    elif args.policy == "prism_no_realloc":
        policy = PRISMAdaptivePolicy(enable_reallocation=False)
    elif args.policy == "prism_no_mutation":
        policy = PRISMAdaptivePolicy(enable_mutation=False)
    elif args.policy == "prism_no_anchor":
        policy = PRISMAdaptivePolicy(enable_gentle_anchor=False)
    elif args.policy == "prism_no_rietveld":
        policy = PRISMAdaptivePolicy(enable_rietveld=False)
    elif args.policy == "oneshot":
        policy = OneShotPolicy(post_refine_elites=0)
    elif args.policy == "post_refine":
        policy = OneShotPolicy(post_refine_elites=12)
    elif args.policy == "oneshot":
        policy = OneShotAllocationPolicy()
    elif args.policy == "fixed_schedule":
        policy = FixedScheduleMultiRoundPolicy()
    elif args.policy == "uniform":
        policy = UniformRoundRobinPolicy()
    elif args.policy == "greedy":
        policy = GreedyTop1Policy()
    else:
        policy = CrystallographicDiagnosticPolicy()
    budget = (
        SearchBudget.from_total_generations(args.generations)
        if args.proportional_budget
        else SearchBudget(
            generations=args.generations,
            pawley_refinements=args.pawley_refinements,
            rietveld_refinements=args.rietveld_refinements,
            max_rounds=args.max_rounds,
        )
    )
    run_agent_on_case(
        flow=flow,
        predictor=predictor,
        molecules=molecules,
        observation=pub_ch,
        out_dir=args.out,
        budget=budget,
        policy=policy,
        evaluation_mode=args.evaluation_mode,
        known_sg=args.known_sg,
        enantiopure=args.enantiopure,
        allow_periodic_quotient=args.allow_periodic_quotient,
        use_calibrated_physics=(True if args.use_calibrated_physics else None),
        top_export=args.top,
        seed=args.seed,
        device=device,
    )


if __name__ == "__main__":
    main()
