"""Closed-Loop PXRD Resolution Workbench, Diagnostic Policies, Controller, and Agent.

Implements the 6 orthogonal agent tools + terminal consensus ranking over
`PXRDStandardOrbitDiT`, `SymmetryWyckoffPredictor`, and Two-Stage Differentiable Refinement:
 1. `predict_hypotheses`: initialize (SG, Z, Wyckoff) hypotheses from predictor with strict truth isolation
 2. `generate_structures`: de-novo PXRD-conditioned flow sampling
 3. `refine_lattice_pawley`: Stage-1 dual-seed Bragg-comb lattice, Q-shift & extinction fit
 4. `generate_anchored_or_warmstart`: closed-loop annealed lattice-anchored / warm-start + basin-hopping sampling
 5. `refine_full_rietveld`: Stage-2 composite-elitist joint PXRD + covalent + 3x3x3 clash refinement
 6. `propose_symmetry_mutation`: algebraic 230-group subgroup / supergroup / extinction / Wyckoff / Z mutation
 7. `finish` & `ranked`: cross-hypothesis 36-dim 3x3x3 supercell KDE consensus + MultiCriteriaConfidenceModel
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import itertools
import math
import os
from pathlib import Path
import time
from typing import Any
import urllib.request

import numpy as np
import torch
from torch import Tensor

from prism.periodic.elements import atomic_number, is_metal
from prism.manifold.data import NH_UNKNOWN, collate as collate_v1_dict
from prism.manifold.flow import _vdw_table
from prism.manifold.periodic_ports import direct_nonbonded_clash_loss

from prism.agent.hypotheses import SOHNCKE, Molecule
from prism.agent.diagnostics import (
    analyze_spectrum_match,
    classify_hypothesis_regime,
    compute_hypothesis_progress,
    suggest_spacegroup_mutations,
)
from prism.agent.hypotheses import (
    CrystalHypothesis,
    bonded_sbu_molecules_from_record,
    build_hypothesis_tree,
    compile_condition_sample,
    enumerate_alternative_wyckoff_or_z_hypotheses,
    enumerate_hypotheses,
    is_periodic_quotient_compatible,
    public_molecules_from_record,
)
from prism.agent.policy import (
    CalibratedDiffractionRanker,
    OneShotPolicy,
    PRISMAdaptivePolicy,
)
from prism.simulation.contracts import GridSpec, ModelObservation, Observation
from prism.simulation.diffraction_metrics import (
    blind_severe_clash_loss,
    multiscale_diffraction_metrics,
    prepare_obs_profile,
)
from prism.simulation.refinement import (
    PawleyRefineConfig,
    RietveldConfig,
    _cosine_and_rwp,
    _extract_obs_and_valid,
    _intramolecular_restraint_loss,
    _shift_spectrum_1d,
    compute_abnormal_bond_rate,
    compute_cross_hypothesis_consensus,
    compute_pool_structural_consensus,
    linear_diffraction_metrics,
    refine_full_rietveld,
    refine_lattice_pawley,
    torsional_basin_hop_w,
)
from prism.simulation.orbit_dit_adapter import (
    gpu_differentiable_bragg_comb,
    gpu_fast_structure_factor_pattern,
)

VALID_EVALUATION_MODES: frozenset[str] = frozenset(
    {"unknown_sg", "known_sg", "true_symmetry", "fixed_lattice"}
)

ANNEALED_WARMSTART_SCHEDULE: tuple[tuple[float, float, float], ...] = (
 # (t_start, anchor_strength, cfg_multiplier)
    (0.72, 0.80, 1.08),
    (0.46, 0.88, 1.16),
    (0.22, 0.94, 1.22),
)


@dataclass
class SearchBudget:
    generations: int = 64
    pawley_refinements: int | None = None
    rietveld_refinements: int | None = None
    max_rounds: int | None = None

    @classmethod
    def from_total_generations(cls, k: int) -> "SearchBudget":
        """Cap only generated candidate attempts; refinement/tool counts are unbounded."""
        return cls(generations=max(1, int(k)), pawley_refinements=None,
                   rietveld_refinements=None, max_rounds=None)



@dataclass
class Candidate:
    id: int
    hypothesis_id: int
    frac: np.ndarray
    lattice: np.ndarray
    w: np.ndarray
    rwp_generated: float
    cosine_generated: float
    r_pos: float
    bond_strain: float
    clash_score: float
    rwp_refined: float | None = None
    cosine_refined: float | None = None
    q_shift: float = 0.0
    generation_mode: str = "de_novo"
    confidence: float | None = None
    structural_consensus: float = 0.0
    vdw_packing_score: float = 0.5
    peak_diagnostics: dict = field(default_factory=dict)
 # Immutable pre-refinement snapshot & lineage metadata
    frac_generated: np.ndarray | None = field(default=None, repr=False)
    lattice_generated: np.ndarray | None = field(default=None, repr=False)
    w_generated: np.ndarray | None = field(default=None, repr=False)
    r_pos_generated: float | None = None
    bond_strain_generated: float | None = None
    clash_score_generated: float | None = None
    parent_id: int | None = None
    created_round: int = 0
    refined_round: int | None = None
 # high-fidelity linear diffraction & stereochemical diagnostics (backward-compatible)
    rwp_linear_generated: float | None = None
    cosine_linear_generated: float | None = None
    rwp_linear_refined: float | None = None
    cosine_linear_refined: float | None = None
    abn_bond_rate: float = 0.0
    abn_bond_rate_generated: float | None = None
    low_q_recall: float = 0.0
    low_q_recall_generated: float | None = None
    no_information: bool = False
 # multi-scale profile-adaptive diffraction & Occam refinement diagnostics (backward-compatible)
    rwp_broad_sqrt_generated: float | None = None
    rwp_broad_sqrt_refined: float | None = None
    rwp_broad_lin_generated: float | None = None
    rwp_broad_lin_refined: float | None = None
    rwp_lin_bg_generated: float | None = None
    rwp_lin_bg_refined: float | None = None
    rwp_asinh_bg_generated: float | None = None
    rwp_asinh_bg_refined: float | None = None
    rms_coord_delta_A: float = 0.0
    vol_drift: float = 0.0

    def __post_init__(self) -> None:
        if self.frac_generated is None:
            self.frac_generated = np.asarray(self.frac).copy()
        if self.lattice_generated is None:
            self.lattice_generated = np.asarray(self.lattice).copy()
        if self.w_generated is None:
            self.w_generated = np.asarray(self.w).copy()
        if self.r_pos_generated is None:
            self.r_pos_generated = float(self.r_pos)
        if self.bond_strain_generated is None:
            self.bond_strain_generated = float(self.bond_strain)
        if self.clash_score_generated is None:
            self.clash_score_generated = float(self.clash_score)
        if self.abn_bond_rate_generated is None:
            self.abn_bond_rate_generated = float(self.abn_bond_rate)
        if self.low_q_recall_generated is None:
            self.low_q_recall_generated = float(self.low_q_recall)

    @property
    def rwp(self) -> float:
        return self.rwp_refined if self.rwp_refined is not None else self.rwp_generated

    @property
    def cosine(self) -> float:
        return self.cosine_refined if self.cosine_refined is not None else self.cosine_generated

    @property
    def rwp_linear(self) -> float:
        if self.rwp_linear_refined is not None:
            return self.rwp_linear_refined
        if self.rwp_linear_generated is not None:
            return self.rwp_linear_generated
        return self.rwp

    @property
    def cosine_linear(self) -> float:
        if self.cosine_linear_refined is not None:
            return self.cosine_linear_refined
        if self.cosine_linear_generated is not None:
            return self.cosine_linear_generated
        return self.cosine

    @property
    def rwp_broad_sqrt(self) -> float | None:
        return self.rwp_broad_sqrt_refined if self.rwp_broad_sqrt_refined is not None else self.rwp_broad_sqrt_generated

    @property
    def rwp_broad_lin(self) -> float | None:
        return self.rwp_broad_lin_refined if self.rwp_broad_lin_refined is not None else self.rwp_broad_lin_generated

    @property
    def rwp_lin_bg(self) -> float | None:
        return self.rwp_lin_bg_refined if self.rwp_lin_bg_refined is not None else self.rwp_lin_bg_generated

    @property
    def rwp_asinh_bg(self) -> float | None:
        return self.rwp_asinh_bg_refined if self.rwp_asinh_bg_refined is not None else self.rwp_asinh_bg_generated


@dataclass
class MultiCriteriaConfidenceModel:
    """Composite physical, cross-hypothesis structural consensus & diffraction confidence score in (0, 1)."""

    w_rwp: float = -6.0
    w_cosine: float = 5.5
    w_rpos: float = -3.0
    w_strain: float = -8.0
    w_clash: float = -6.0
    w_support: float = 1.6
    w_consensus: float = 2.2
    w_vdw: float = 1.4
    w_prior: float = 0.35
    w_vol_dev: float = -1.8
    w_gap_to_best: float = -5.0
    bias: float = 0.5
    use_consensus: bool = True
    pure_rwp: bool = False
    no_pxrd_mode: bool = False

    def score_candidate(
        self,
        cand: Candidate,
        wb: "PRISMWorkbench",
        best_rwp: float,
        *,
        use_generated_state: bool = False,
    ) -> float:
        rwp_raw = cand.rwp_generated if use_generated_state else cand.rwp
        cos_raw = cand.cosine_generated if use_generated_state else cand.cosine
        rpos_raw = (
            cand.r_pos_generated
            if (use_generated_state and cand.r_pos_generated is not None)
            else cand.r_pos
        )
        strain_raw = (
            cand.bond_strain_generated
            if (use_generated_state and cand.bond_strain_generated is not None)
            else cand.bond_strain
        )
        clash_raw = (
            cand.clash_score_generated
            if (use_generated_state and cand.clash_score_generated is not None)
            else cand.clash_score
        )
        lat_mat = (
            cand.lattice_generated
            if (use_generated_state and cand.lattice_generated is not None)
            else cand.lattice
        )

        rwp = min(rwp_raw, 2.0) if math.isfinite(rwp_raw) else 2.0
        if self.pure_rwp:
            logit_rwp = -6.0 * rwp + 2.0
            return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_rwp)))))

        h = wb.hypotheses[cand.hypothesis_id]
        prior = max(h.prior, 1.0e-6)
        strain = min(strain_raw, 1.0) if math.isfinite(strain_raw) else 1.0
        clash = min(clash_raw, 1.0) if math.isfinite(clash_raw) else 1.0
        cons = max(0.0, min(1.0, cand.structural_consensus)) if self.use_consensus else 0.0
        vdw_s = max(0.0, min(1.0, cand.vdw_packing_score))

        vol_dev = 0.0
        log_vpa = h.expected_log_vpa if h.expected_log_vpa is not None else wb.log_vpa
        if log_vpa is not None and math.isfinite(log_vpa):
            n_atoms = max(1, len(cand.frac))
            pred_vol = math.exp(float(log_vpa)) * float(n_atoms)
            cand_vol = float(abs(np.linalg.det(lat_mat)))
            if math.isfinite(cand_vol) and pred_vol > 1.0:
                vol_dev = min(1.0, abs(cand_vol - pred_vol) / pred_vol)

        if self.no_pxrd_mode:
            logit_nopxrd = (
                self.w_strain * strain
                + self.w_clash * clash
                + self.w_consensus * cons
                + self.w_vdw * vdw_s
                + self.w_prior * math.log(prior)
                + self.w_vol_dev * vol_dev
                + self.bias
            )
            return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_nopxrd)))))

        same_h = [c for c in wb.candidates if c.hypothesis_id == cand.hypothesis_id]
        peers = [c for c in same_h if c.id != cand.id]
        if peers and self.use_consensus:
            raw_support = float(
                np.mean(
                    [
                        abs((c.rwp_generated if use_generated_state else c.rwp) - rwp_raw) < 0.035
                        for c in peers
                    ]
                )
            )
            support = raw_support * (len(peers) / (len(peers) + 2.0))
        else:
            support = 0.0

        cos = max(0.0, min(1.0, cos_raw)) if math.isfinite(cos_raw) else 0.0
        rpos = min(rpos_raw, 1.5) if math.isfinite(rpos_raw) else 1.0
        gap = max(0.0, rwp - best_rwp)

        logit = (
            self.w_rwp * rwp
            + self.w_cosine * cos
            + self.w_rpos * rpos
            + self.w_strain * strain
            + self.w_clash * clash
            + self.w_support * support
            + self.w_consensus * cons
            + self.w_vdw * vdw_s
            + self.w_prior * math.log(prior)
            + self.w_vol_dev * vol_dev
            + self.w_gap_to_best * gap
            + self.bias
        )
        return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))


def build_model_observation_from_channels(
    channels_4x8192: Tensor | np.ndarray, device: str | torch.device = "cuda"
) -> ModelObservation:
    """Wrap a [4, 8192] public channel tensor into a validated ModelObservation."""
    grid = GridSpec()
    ch = torch.as_tensor(channels_4x8192, dtype=torch.float32, device=device)
    if ch.ndim == 3:
        ch = ch[0]
    if ch.shape != (4, grid.n_bins):
        raise ValueError(f"Expected [4, {grid.n_bins}] public channels, got {tuple(ch.shape)}")
    ch = ch.clone()
    ch[0] = ch[0].clamp_min(0.0)
    ch[1:] = ch[1:].clamp(0.0, 1.0)
    ch[3] = torch.maximum(ch[3], (ch[1] + ch[2]).clamp(0.0, 1.0))
    intensity = torch.sinh(ch[0].clamp(-12.0, 12.0)).clamp_min(0.0)
    valid_frac = ch[1]
    sat_frac = ch[2]
    cov_frac = ch[3]
    ch = torch.stack([torch.asinh(intensity), valid_frac, sat_frac, cov_frac], dim=0)
    return ModelObservation(ch, grid, intensity, cov_frac, valid_frac, sat_frac, 1.0)


class PRISMWorkbench:
    """Manages problem inputs, models, candidate pool, stage snapshots, and the 6 closed-loop tools.

 Enforces strict input isolation across 4 explicit `evaluation_mode` tracks:
 - `'unknown_sg'` (default): strictly blind resolution; never reads `sg_number`, `lattice`,
 `Wyckoff`, or coordinates from `reference_record`. Periodic >0D crystals automatically
 compile via GCD-reduced `sbu_assembly` + predictor outputs.
 - `'known_sg'`: restricts hypotheses to `known_sg` while inferring Z, Wyckoff, lattice & coords.
 - `'true_symmetry'`: uses explicitly supplied `true_hypothesis` (or authorized reference symmetry
 without reading reference lattice or coordinates).
 - `'fixed_lattice'`: locks `anchor_lattice = fixed_lattice`, skips Stage-1 Pawley, and freezes
 unit-cell parameters during Stage-2 Rietveld refinement.
 """

    def __init__(
        self,
        molecules: list[Molecule],
        observation: Observation | ModelObservation | Tensor | np.ndarray,
        *,
        flow,
        predictor=None,
        device: str | torch.device = "cuda",
        category: str | None = None,
        enantiopure: bool = False,
        reference_record: dict | None = None,
        evaluation_mode: str = "unknown_sg",
        known_sg: int | None = None,
        fixed_lattice: np.ndarray | None = None,
        true_hypotheses: list[CrystalHypothesis] | None = None,
        enable_basin_hopping: bool = True,
        seed: int = 0,
        allow_periodic_quotient: bool = False,
        use_calibrated_physics: bool = False,
        middle_projection: bool | None = None,
    ) -> None:
        if evaluation_mode not in VALID_EVALUATION_MODES:
            raise ValueError(
                f"Invalid evaluation_mode={evaluation_mode!r}; expected one of {sorted(VALID_EVALUATION_MODES)}"
            )
        self.evaluation_mode = evaluation_mode
        self.known_sg = int(known_sg) if known_sg is not None else None
        self.fixed_lattice = (
            np.asarray(fixed_lattice, dtype=np.float32).copy()
            if fixed_lattice is not None
            else None
        )
        self.true_hypotheses = list(true_hypotheses) if true_hypotheses else None
        self.enable_basin_hopping = bool(enable_basin_hopping)
        self.allow_periodic_quotient = bool(allow_periodic_quotient)
        self.use_calibrated_physics = bool(use_calibrated_physics)
        self.middle_projection = False if (use_calibrated_physics and middle_projection is None) else middle_projection
        self._bonded_sbu_molecules: list[Molecule] | None = None

        self._default_hyp_mode = "molecular_0d"
        if not molecules and reference_record is not None:
            molecules, self._default_hyp_mode = public_molecules_from_record(reference_record)
        elif reference_record is not None and np.any(
            np.asarray(reference_record.get("component_dim", [0])) > 0
        ):
            if not molecules:
                molecules, self._default_hyp_mode = public_molecules_from_record(reference_record)
            else:
                self._default_hyp_mode = "sbu_assembly"

        self.molecules = list(molecules)
        self.device = torch.device(device)
        self.flow = flow
        self.predictor = predictor
        self.enantiopure = bool(enantiopure)
        self.reference_record = reference_record
        self.category = category or self._infer_category()

        if self.evaluation_mode == "fixed_lattice" and self.fixed_lattice is None:
            if reference_record is not None and "lattice" in reference_record:
                self.fixed_lattice = np.asarray(reference_record["lattice"], dtype=np.float32).copy()
            else:
                raise ValueError("evaluation_mode='fixed_lattice' requires fixed_lattice")

        if self.evaluation_mode == "known_sg" and self.known_sg is None:
            if reference_record is not None and "sg_number" in reference_record:
                self.known_sg = int(reference_record["sg_number"])
            else:
                raise ValueError("evaluation_mode='known_sg' requires known_sg")

        grid = GridSpec()
        if isinstance(observation, Observation):
            from prism.simulation.observation import adapt_observation

            self.model_obs = adapt_observation(observation, grid).to(self.device)
        elif isinstance(observation, ModelObservation):
            self.model_obs = observation.to(self.device)
        else:
            self.model_obs = build_model_observation_from_channels(observation, device=self.device)

        self.public_channels = self.model_obs.channels.unsqueeze(0)  # [1, 4, 8192]
        self.obs_asinh, self.obs_valid = _extract_obs_and_valid(
            self.public_channels, 1, self.device, q_max=float(os.environ.get('PRISM_Q_MAX', '3.60'))
        )
        self.obs_no_information = bool(
            (self.obs_asinh * self.obs_valid).square().sum().item() <= 1.0e-12
        )
        self.obs_np = self.obs_asinh[0].detach().cpu().numpy()
        self.obs_profile = prepare_obs_profile(
            self.obs_asinh[0],
            self.obs_valid[0],
            raw_ch0_1d=self.public_channels[0, 0, :],
            grid=grid,
        )

        self.generated = 0
        self.pawley_refined = 0
        self.pawley_actual_evals = 0
        self.rietveld_refined = 0
        self.current_round = 0
        self.candidates: list[Candidate] = []
        self.hypotheses: dict[int, CrystalHypothesis] = {}
        self._compiled_samples: dict[int, dict] = {}
        self._batch_cache: dict[tuple[int, int], Any] = {}
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.log_vpa: float | None = None
        self._vdw_table = _vdw_table().to(self.device)
        self.stage_snapshots: dict[str, dict[str, Any]] = {}
        self.first_warmstart_pair: dict[str, Any] | None = None

    def _infer_category(self) -> str:
        if self.reference_record is not None and "category" in self.reference_record:
            return str(self.reference_record["category"])
        elements = {e for m in self.molecules for e in m.elements}
        if any(is_metal(e) for e in elements):
            return "molecular_metal"
        return "molecular_salt" if len(self.molecules) > 1 else "molecular_organic"

    def _allow_reference_quotient(self) -> bool:
        return bool(self.allow_periodic_quotient) or self.evaluation_mode in ("true_symmetry", "fixed_lattice")

    def _shifted_model_obs(self, q_shift: float) -> ModelObservation:
        if abs(float(q_shift)) <= 1.0e-4:
            return self.model_obs
        grid = GridSpec()
        ch_s = self.public_channels.clone()
 # If candidate spectrum shifted by +q_shift matches obs(Q), then unshifted generator
 # should condition on obs(Q + q_shift) == _shift_spectrum_1d(obs, -q_shift)
        dq_t = torch.tensor([-float(q_shift)], device=self.device, dtype=torch.float32)
        ch_s[:, 0] = _shift_spectrum_1d(ch_s[:, 0], dq_t, grid)
        return build_model_observation_from_channels(ch_s[0], device=self.device)

    def record_stage_snapshot(self, stage_name: str) -> None:
        if stage_name in self.stage_snapshots or not self.candidates:
            return
        best_c = min(self.candidates, key=lambda c: c.rwp)
        self.stage_snapshots[stage_name] = {
            "stage": stage_name,
            "round": int(self.current_round),
            "generated": int(self.generated),
            "pawley_refined": int(self.pawley_refined),
            "rietveld_refined": int(self.rietveld_refined),
            "n_candidates": len(self.candidates),
            "best_rwp_candidate_id": int(best_c.id),
            "best_rwp": round(float(best_c.rwp), 4),
            "best_cosine_q36": round(float(best_c.cosine), 4),
            "best_r_pos": round(float(best_c.r_pos), 4),
        }

    def public_graph_tensors(self) -> dict[str, Tensor]:
 # Only use full-cell reference quotient graph in authorized true_symmetry / fixed_lattice modes;
 # in blind unknown_sg / known_sg modes, build strictly from GCD-reduced public `self.molecules`!
        if self.reference_record is not None and self._allow_reference_quotient():
            from prism.symmetry.predictor import public_graph_with_wyckoff

            g_np, _ = public_graph_with_wyckoff(self.reference_record)
            out = {k: torch.as_tensor(v, device=self.device) for k, v in g_np.items()}
            out["mol_batch"] = torch.zeros(len(g_np["stoich"]), dtype=torch.long, device=self.device)
            return out

        z, nh, nh_count, nh_known, hyb, charge, charge_known = [], [], [], [], [], [], []
        mol_idx, edges, bond_type, bond_known, stoich = [], [], [], [], []
        offset = 0
        for k, m in enumerate(self.molecules):
            n = len(m.elements)
            z.extend(atomic_number(e) for e in m.elements)
            raw_nh = m.n_h or [0] * n
            for x in raw_nh:
                val = 0 if (x is None or x == NH_UNKNOWN) else int(x)
                nh.append(min(4, val))
                nh_count.append(val)
                nh_known.append(True)
            hyb.extend(min(4, int(x)) for x in (m.hybridization or [0] * n))
            raw_fc = m.formal_charges or [0] * n
            for fc in raw_fc:
                charge.append(0 if fc is None else int(fc))
                charge_known.append(True)
            mol_idx.extend([k] * n)
            raw_bt = m.bond_types or [1] * len(m.bonds)
            for (a, b), bt in zip(m.bonds, raw_bt):
                bt_int = 1 if (bt is None or bt == 0 or bt == "unknown") else int(bt)
                edges.extend([(a + offset, b + offset), (b + offset, a + offset)])
                bond_type.extend([bt_int, bt_int])
                bond_known.extend([True, True])
            stoich.append(int(m.stoich))
            offset += n

        edge_t = (
            torch.tensor(edges, dtype=torch.long, device=self.device).T
            if edges
            else torch.zeros((2, 0), dtype=torch.long, device=self.device)
        )
        return {
            "z": torch.tensor(z, dtype=torch.long, device=self.device),
            "nh": torch.tensor(nh, dtype=torch.long, device=self.device),
            "nh_count": torch.tensor(nh_count, dtype=torch.long, device=self.device),
            "nh_known": torch.tensor(nh_known, dtype=torch.bool, device=self.device),
            "hyb": torch.tensor(hyb, dtype=torch.long, device=self.device),
            "charge": torch.tensor(charge, dtype=torch.long, device=self.device),
            "charge_known": torch.tensor(charge_known, dtype=torch.bool, device=self.device),
            "edges": edge_t,
            "bond_type": torch.tensor(bond_type, dtype=torch.long, device=self.device),
            "bond_known": torch.tensor(bond_known, dtype=torch.bool, device=self.device),
            "mol": torch.tensor(mol_idx, dtype=torch.long, device=self.device),
            "mol_batch": torch.zeros(len(self.molecules), dtype=torch.long, device=self.device),
            "stoich": torch.tensor(stoich, dtype=torch.long, device=self.device),
        }

    def add_hypothesis(self, h: CrystalHypothesis) -> CrystalHypothesis:
        for existing in self.hypotheses.values():
            if existing.key == h.key:
                return existing
        h.id = len(self.hypotheses)
        if self.evaluation_mode == "fixed_lattice" and self.fixed_lattice is not None:
            h.anchor_lattice = self.fixed_lattice.copy()
            h.pawley_r_pos = 0.0
            h.extinction_violation = 0.0
        self.hypotheses[h.id] = h
        return h

    def _get_compiled_sample(self, hypothesis_id: int) -> dict:
        if hypothesis_id not in self._compiled_samples:
            h = self.hypotheses[hypothesis_id]
            mols_use = self.molecules
            if h.mode == "bonded_sbu_assembly" and self.reference_record is not None:
                if self._bonded_sbu_molecules is None:
                    self._bonded_sbu_molecules, _ = bonded_sbu_molecules_from_record(self.reference_record)
                mols_use = self._bonded_sbu_molecules
            self._compiled_samples[hypothesis_id] = compile_condition_sample(
                h,
                mols_use,
                category=self.category,
                reference_record=self.reference_record if self._allow_reference_quotient() else None,
                allow_reference_quotient=self._allow_reference_quotient(),
            )
        return self._compiled_samples[hypothesis_id]

    def _make_periodic_batch(self, sample: dict, k: int, hypothesis_id: int | None = None):
        if hypothesis_id is not None:
            cache_key = (int(hypothesis_id), int(k))
            cached = self._batch_cache.get(cache_key)
            if cached is not None:
                if isinstance(getattr(cached, "cache", None), dict):
                    for transient_key in (
                        "state_version",
                        "_ode_t_now",
                        "ode_total_steps",
                        "cfg_scale",
                        "_pxrd_last_state_ver",
                        "_pxrd_spec_step_cnt",
                        "_pxrd_spec_cached_out",
                    ):
                        cached.cache.pop(transient_key, None)
                return cached
        batch = collate_v1_dict(
            [sample] * k,
            compute_graph_mode="optimized",
            entity_features=False,
            periodic_port_features=False,
        ).to(self.device)
        if hypothesis_id is not None and len(self._batch_cache) < 24:
            self._batch_cache[(int(hypothesis_id), int(k))] = batch
        return batch

    def _expected_cell_volume(self, hypothesis_id: int) -> float | None:
        h = self.hypotheses[hypothesis_id]
        log_vpa = h.expected_log_vpa if h.expected_log_vpa is not None else self.log_vpa
        if log_vpa is None or not math.isfinite(log_vpa):
            return None
        sample = self._get_compiled_sample(hypothesis_id)
        n_atoms = max(1, len(sample["atom_z"]))
        return float(math.exp(float(log_vpa)) * float(n_atoms))

    def _update_hypothesis_best_rwp(self, hypothesis_id: int) -> None:
        cands = [c for c in self.candidates if c.hypothesis_id == hypothesis_id and math.isfinite(c.rwp)]
        if cands:
            self.hypotheses[hypothesis_id].record_rwp(min(c.rwp for c in cands))

    def _select_diverse_elites(self, hypothesis_id: int, n_pick: int) -> list[Candidate]:
        """Select diverse elite candidates balancing multi-scale loss, diffraction fit, and Pawley r_pos."""
        h_cands = [c for c in self.candidates if c.hypothesis_id == hypothesis_id]
        conf = getattr(self, "confidence_model", None)
        use_calibrated_loss = conf is not None and hasattr(conf, "raw_loss")
        def _k_main(c: Candidate) -> float:
            if use_calibrated_loss:
                return float(conf.raw_loss(c, self))
            return float(c.rwp_broad_sqrt if c.rwp_broad_sqrt is not None else c.rwp)
        if len(h_cands) <= n_pick:
            return sorted(h_cands, key=_k_main)
        by_comp = sorted(h_cands, key=_k_main)
        by_rwp = sorted(
            h_cands,
            key=lambda c: float(c.rwp_broad_sqrt if c.rwp_broad_sqrt is not None else c.rwp),
        )
        by_rpos = sorted(h_cands, key=lambda c: (c.r_pos, _k_main(c)))
        picked: list[Candidate] = []
        seen_ids: set[int] = set()
        for ranking in (by_comp, by_rwp, by_rpos):
            for cand in ranking:
                if cand.id not in seen_ids:
                    seen_ids.add(cand.id)
                    picked.append(cand)
                    if len(picked) >= n_pick:
                        return picked
        return picked

 # ------------------------------------------------------------------ 6 Agent Tools
    @torch.no_grad()
    def predict_hypotheses(
        self, top_sg: int = 8, top_z: int = 3, max_hypotheses: int = 12
    ) -> list[CrystalHypothesis]:
        """Tool 1: Predict (SG, Z, Wyckoff) hypotheses from PXRD + chemistry with strict mode isolation."""
        if self.true_hypotheses:
            hyps = [self.add_hypothesis(h) for h in self.true_hypotheses[:max_hypotheses]]
            tot_p = sum(h.prior for h in hyps)
            if tot_p > 0:
                for h in hyps:
                    h.prior = float(h.prior / tot_p)
            return hyps

 # unified tree builder: supports periodic_quotient + subgroup unfolding in unknown_sg/known_sg/fixed_lattice,
 # SG-diversity-first Top-K coverage, and guaranteed 0% empty pool.
        if self.use_calibrated_physics or self.allow_periodic_quotient:
            sg_probs_np = None
            z_probs_by_sg: dict[int, np.ndarray] = {}
            wyck_by_sg: dict[int, tuple] = {}
            eff_top_sg = max(int(top_sg), 10)
            eff_top_z = max(int(top_z), 5)
            eff_max_h = max(int(max_hypotheses), 16)
            if self.predictor is not None:
                g = self.public_graph_tensors()
                out = self.predictor(self.public_channels, g)
                self.log_vpa = float(out["log_vpa"][0].item())
                sg_logits = out["sg"][0].float().clone()
                sg_logits[0] = -1.0e9
                sg_probs_np = torch.softmax(sg_logits, dim=-1).detach().cpu().numpy()
                sg_idx_all, _, pz_all = self.predictor.joint(out, top_sg=230)
                sg_list = sg_idx_all[0].tolist()
                has_wyck = hasattr(self.predictor, "wyckoff_logits_for_sg")
                n_mols_g = int(g["mol_batch"].shape[0])
                target_sgs = (
                    [int(self.known_sg)]
                    if (self.evaluation_mode == "known_sg" and self.known_sg is not None)
                    else sg_list[:eff_top_sg]
                )
                for sg_v in target_sgs:
                    if sg_v in sg_list:
                        pos = sg_list.index(sg_v)
                        z_probs_by_sg[int(sg_v)] = pz_all[0, pos].detach().cpu().numpy()
                    if has_wyck and n_mols_g == len(self.molecules):
                        sg_t = torch.tensor([int(sg_v)], dtype=torch.long, device=self.device)
                        w_out = self.predictor.wyckoff_logits_for_sg(out, sg_t, g["mol_batch"])
                        if int(w_out["comp_dof"].shape[0]) == len(self.molecules):
                            wyck_by_sg[int(sg_v)] = (
                                w_out["comp_dof"].float().softmax(dim=-1).detach().cpu().numpy(),
                                w_out["comp_site_pg"].float().softmax(dim=-1).detach().cpu().numpy(),
                                w_out["comp_placements"].float().softmax(dim=-1).detach().cpu().numpy(),
                            )
            built = build_hypothesis_tree(
                self.molecules,
                sg_probs=sg_probs_np,
                z_probs_by_sg=z_probs_by_sg or None,
                wyckoff_priors_by_sg=wyck_by_sg or None,
                log_vpa=self.log_vpa,
                evaluation_mode=self.evaluation_mode,
                known_sg=self.known_sg,
                enantiopure=self.enantiopure,
                reference_record=self.reference_record,
                allow_periodic_quotient=self._allow_reference_quotient(),
                top_sg=eff_top_sg,
                top_z=eff_top_z,
                max_hypotheses=eff_max_h,
                default_mode=self._default_hyp_mode,
            )
            return [self.add_hypothesis(h) for h in built]

 # Legacy path: authorized true_symmetry / fixed_lattice quotient track ONLY
        if (
            self._allow_reference_quotient()
            and self.reference_record is not None
            and (
                self.evaluation_mode == "true_symmetry"
                or np.any(np.asarray(self.reference_record.get("component_dim", [0])) > 0)
            )
            and "sg_number" in self.reference_record
        ):
            sg_true = int(self.reference_record["sg_number"])
            h0 = self.add_hypothesis(
                CrystalHypothesis(
                    sg=sg_true,
                    z=1,
                    placements=(),
                    prior=1.0,
                    source="authorized_true_symmetry",
                    mode="periodic_quotient",
                )
            )
            return [h0]

        if self.predictor is None:
            if self.evaluation_mode == "known_sg" and self.known_sg is not None:
                default_pairs = [(self.known_sg, z_c, 1.0 / (idx_z + 1)) for idx_z, z_c in enumerate((1, 2, 4, 8, 3, 6))]
            else:
                default_pairs = [
                    (14, 4, 0.32),
                    (14, 2, 0.20),
                    (2, 2, 0.18),
                    (19, 4, 0.12),
                    (15, 4, 0.08),
                    (4, 2, 0.06),
                    (61, 8, 0.04),
                ]
            hyps: list[CrystalHypothesis] = []
            for sg, z, p in default_pairs:
                if self.enantiopure and sg not in SOHNCKE:
                    continue
                for h in enumerate_hypotheses(
                    sg, z, self.molecules, base_prior=p, max_per_sg_z=2, mode=self._default_hyp_mode
                ):
                    hyps.append(self.add_hypothesis(h))
                    if len(hyps) >= max_hypotheses:
                        break
                if len(hyps) >= max_hypotheses:
                    break
            tot_p = sum(h.prior for h in hyps)
            if tot_p > 0:
                for h in hyps:
                    h.prior = float(h.prior / tot_p)
            return hyps

        g = self.public_graph_tensors()
        out = self.predictor(self.public_channels, g)
        self.log_vpa = float(out["log_vpa"][0].item())

        joint_candidates: list[tuple[float, int, int]] = []
        if self.evaluation_mode == "known_sg" and self.known_sg is not None:
            sg_only = int(self.known_sg)
            sg_idx_all, _, pz_all = self.predictor.joint(out, top_sg=230)
            sg_list = sg_idx_all[0].tolist()
            if sg_only in sg_list:
                pos = sg_list.index(sg_only)
                pz_vec = pz_all[0, pos]
            else:
                pz_vec = torch.ones(32, device=self.device) / 32.0
            zp, zi = pz_vec.topk(min(max(top_z, 6), pz_vec.shape[-1]))
            for p_z, z_i in zip(zp.tolist(), zi.tolist()):
                joint_candidates.append((float(max(p_z, 1.0e-4)), sg_only, int(z_i) + 1))
        else:
            sg_idx, psg, pz = self.predictor.joint(out, top_sg=top_sg)
            sg_idx, psg, pz = sg_idx[0], psg[0], pz[0]
            if self.enantiopure:
                keep = torch.tensor([int(s) in SOHNCKE for s in sg_idx], device=self.device)
                psg = psg * keep.float()
            psg = psg / psg.sum().clamp_min(1.0e-12)
            for k in range(len(sg_idx)):
                sg_val = int(sg_idx[k].item())
                if self.enantiopure and sg_val not in SOHNCKE:
                    continue
                zp, zi = pz[k].topk(min(top_z, pz.shape[-1]))
                for p_z, z_i in zip(zp.tolist(), zi.tolist()):
                    joint_candidates.append((float(psg[k].item() * p_z), sg_val, int(z_i) + 1))
        joint_candidates.sort(reverse=True)

        hyps = []
        has_wyck_heads = hasattr(self.predictor, "wyckoff_logits_for_sg")
        n_mols = len(self.molecules)
        for base_p, sg_val, z_val in joint_candidates:
            dof_p = pg_p = pl_p = None
            if has_wyck_heads:
                sg_t = torch.tensor([sg_val], dtype=torch.long, device=self.device)
                w_out = self.predictor.wyckoff_logits_for_sg(out, sg_t, g["mol_batch"])
                if int(w_out["comp_dof"].shape[0]) == n_mols:
                    dof_p = w_out["comp_dof"].float().softmax(dim=-1).detach().cpu().numpy()
                    pg_p = w_out["comp_site_pg"].float().softmax(dim=-1).detach().cpu().numpy()
                    pl_p = w_out["comp_placements"].float().softmax(dim=-1).detach().cpu().numpy()
            enum_list = enumerate_hypotheses(
                sg_val,
                z_val,
                self.molecules,
                base_prior=base_p,
                comp_dof_probs=dof_p,
                comp_pg_probs=pg_p,
                comp_place_probs=pl_p,
                max_per_sg_z=4 if self.evaluation_mode == "known_sg" else 3,
                mode=self._default_hyp_mode,
            )
            for h in enum_list:
                h.expected_log_vpa = self.log_vpa
                hyps.append(self.add_hypothesis(h))
                if len(hyps) >= max_hypotheses:
                    break
            if len(hyps) >= max_hypotheses:
                break

 # Public, truth-isolated low-symmetry fallback (NEVER reads reference_record['sg_number']!)
        if not hyps and self.molecules:
            fallback_sgs = (
                [self.known_sg]
                if (self.evaluation_mode == "known_sg" and self.known_sg is not None)
                else ([4, 1, 19] if self.enantiopure else [2, 1, 4, 14])
            )
            for fb_sg in fallback_sgs:
                for fb_z in (1, 2, 4):
                    for h in enumerate_hypotheses(
                        int(fb_sg),
                        fb_z,
                        self.molecules,
                        base_prior=0.10,
                        max_per_sg_z=2,
                        mode=self._default_hyp_mode,
                    ):
                        h.expected_log_vpa = self.log_vpa
                        h.source = "public_low_sym_fallback"
                        hyps.append(self.add_hypothesis(h))
                        if len(hyps) >= max_hypotheses:
                            break
                    if hyps:
                        break
                if hyps:
                    break

        tot_p = sum(h.prior for h in hyps)
        if tot_p > 0:
            for h in hyps:
                h.prior = float(h.prior / tot_p)
        return hyps

    @torch.no_grad()
    def _evaluate_and_store_batch(
        self,
        hypothesis_id: int,
        sample: dict,
        batch,
        w_batch: Tensor,
        lattice_batch: Tensor,
        frac_batch: Tensor,
        *,
        generation_mode: str,
        q_shift: float = 0.0,
        parent_ids: list[int | None] | None = None,
    ) -> list[Candidate]:
        k = batch.batch_size
        grid = GridSpec()
        obs_exp = self.obs_asinh.expand(k, -1)
        val_exp = self.obs_valid.expand(k, -1)
        q_shift_f = float(q_shift)
        shift_t = (
            torch.full((k,), q_shift_f, device=self.device, dtype=torch.float32)
            if abs(q_shift_f) > 1.0e-6
            else None
        )

        eff_max_h = None if self.use_calibrated_physics else 6
        eff_sigma = float(self.obs_profile["sigma_est"]) if self.use_calibrated_physics else 0.008
        eff_qcut = float(os.environ.get('PRISM_Q_MAX', '3.60')) if self.use_calibrated_physics else None
        pred_spec_raw = gpu_fast_structure_factor_pattern(
            batch, lattice_batch, frac_batch, grid, max_h=eff_max_h, sigma=eff_sigma, q_cutoff=eff_qcut
        )
        pred_spec = (
            _shift_spectrum_1d(pred_spec_raw, shift_t, grid)
            if shift_t is not None
            else pred_spec_raw
        )
        _, rwp, cos_sim = _cosine_and_rwp(pred_spec, obs_exp, val_exp)
        _, rwp_lin, cos_lin, no_info_t = linear_diffraction_metrics(pred_spec, obs_exp, val_exp)
        ms_metrics = (
            multiscale_diffraction_metrics(pred_spec, self.obs_profile, grid=grid, allow_shift_search=True)
            if self.use_calibrated_physics
            else None
        )

        comb_raw = gpu_differentiable_bragg_comb(
            batch, lattice_batch, grid, max_h=eff_max_h, sigma=max(0.010, eff_sigma), q_cutoff=eff_qcut
        )
        comb = _shift_spectrum_1d(comb_raw, shift_t, grid) if shift_t is not None else comb_raw
        obs_norm = obs_exp / obs_exp.amax(dim=-1, keepdim=True).clamp_min(1.0e-8)
        r_pos, _, _ = _cosine_and_rwp(comb, obs_norm, val_exp)

        cov_strain = _intramolecular_restraint_loss(batch, frac_batch, lattice_batch)
        abn_bond = compute_abnormal_bond_rate(batch, frac_batch, lattice_batch)
        active_all = torch.ones(k, device=self.device, dtype=torch.bool)
        clash = (
            blind_severe_clash_loss(batch, frac_batch, lattice_batch, vdw_table=self._vdw_table)
            if self.use_calibrated_physics
            else direct_nonbonded_clash_loss(
                batch, frac_batch, lattice_batch, lattice_batch, active_graphs=active_all, vdw_table=self._vdw_table
            )
        )

        n_atoms = len(sample["atom_z"])
        n_orbits = len(sample["orbit_z"])
        w_np = w_batch.float().detach().cpu().numpy()
        lat_np = lattice_batch.float().detach().cpu().numpy()
        frac_np = frac_batch.float().detach().cpu().numpy()
        pred_raw_np = pred_spec_raw.float().detach().cpu().numpy()
        comb_raw_np = comb_raw.float().detach().cpu().numpy()

        created: list[Candidate] = []
        for b in range(k):
            diag = analyze_spectrum_match(
                self.obs_np, pred_raw_np[b], comb_raw_np[b], q_shift=q_shift_f
            )
            pid = parent_ids[b] if (parent_ids is not None and b < len(parent_ids)) else None
            cand = Candidate(
                id=len(self.candidates),
                hypothesis_id=hypothesis_id,
                frac=frac_np[b, :n_atoms].copy(),
                lattice=lat_np[b].copy(),
                w=w_np[b * n_orbits : (b + 1) * n_orbits].copy(),
                rwp_generated=float(rwp[b].item()),
                cosine_generated=float(cos_sim[b].item()),
                r_pos=float(r_pos[b].item()),
                bond_strain=float(cov_strain[b].item()),
                clash_score=float(clash[b].item()),
                q_shift=q_shift_f,
                generation_mode=generation_mode,
                peak_diagnostics=diag,
                parent_id=pid,
                created_round=int(self.current_round),
                rwp_linear_generated=float(rwp_lin[b].item()),
                cosine_linear_generated=float(cos_lin[b].item()),
                abn_bond_rate=float(abn_bond[b].item()),
                low_q_recall=float(diag.get("low_q_peak_recall", diag.get("peak_recall", 0.0))),
                no_information=bool(no_info_t[b].item()),
                rwp_broad_sqrt_generated=(float(ms_metrics["rwp_broad_sqrt"][b].item()) if ms_metrics is not None else None),
                rwp_broad_lin_generated=(float(ms_metrics["rwp_broad_lin"][b].item()) if ms_metrics is not None else None),
                rwp_lin_bg_generated=(float(ms_metrics["rwp_lin_bg"][b].item()) if ms_metrics is not None else None),
                rwp_asinh_bg_generated=(float(ms_metrics["rwp_asinh_bg"][b].item()) if ms_metrics is not None else None),
            )
            self.candidates.append(cand)
            created.append(cand)
        self._update_hypothesis_best_rwp(hypothesis_id)
        return created

    @torch.no_grad()
    def generate_structures(
        self,
        hypothesis_id: int,
        n: int = 4,
        *,
        cfg_scale: float = 1.5,
        steps: int = 24,
        chunk: int = 8,
    ) -> list[Candidate]:
        """Tool 2: De-novo PXRD-conditioned flow sampling for hypothesis_id."""
        h = self.hypotheses[hypothesis_id]
        sample = self._get_compiled_sample(hypothesis_id)
        anchor_t = (
            torch.tensor(h.anchor_lattice, dtype=torch.float32, device=self.device)
            if (self.evaluation_mode == "fixed_lattice" and h.anchor_lattice is not None)
            else None
        )
        eta_anchor = 0.98 if anchor_t is not None else 0.0
        obs_cond = self._shifted_model_obs(h.anchor_q_shift)
        made: list[Candidate] = []
        for start in range(0, n, chunk):
            k = min(chunk, n - start)
            batch = self._make_periodic_batch(sample, k, hypothesis_id=hypothesis_id)
            if self.use_calibrated_physics and isinstance(getattr(batch, "cache", None), dict):
                batch.cache["cfg_t_max"] = 0.68
            obs_list = [obs_cond] * k
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                res = self.flow.sample_conditioned(
                    batch,
                    observations=obs_list,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    generator=self.gen,
                    anchor_lattice=anchor_t,
                    anchor_strength=eta_anchor,
                    fixed_lattice=anchor_t if self.evaluation_mode == "fixed_lattice" else None,
                    middle_projection=self.middle_projection,
                )
            frac_out = res.get("frac_cell", res["frac"])
            made.extend(
                self._evaluate_and_store_batch(
                    hypothesis_id,
                    sample,
                    batch,
                    res["w"],
                    res["lattice"],
                    frac_out,
                    generation_mode="de_novo",
                    q_shift=h.anchor_q_shift,
                )
            )
        self.generated += n
        self.record_stage_snapshot("stage_0_de_novo")
        return made

    def refine_lattice_pawley(
        self,
        hypothesis_id: int,
        top_k: int = 4,
        cfg: PawleyRefineConfig | None = None,
    ) -> dict[str, Any]:
        """Tool 3: Stage-1 dual-seed Pawley lattice, zero-point Q-shift & extinction refinement."""
        h = self.hypotheses[hypothesis_id]
        if self.evaluation_mode == "fixed_lattice" and self.fixed_lattice is not None:
            h.anchor_lattice = self.fixed_lattice.copy()
            h.pawley_r_pos = 0.0
            h.extinction_violation = 0.0
            return {
                "hypothesis_id": hypothesis_id,
                "pawley_r_pos": 0.0,
                "extinction_violation": 0.0,
                "q_shift": 0.0,
            }
        pool = sorted(
            [c for c in self.candidates if c.hypothesis_id == hypothesis_id],
            key=lambda c: c.r_pos,
        )[: max(1, int(top_k))]
        if not pool:
            return {"status": "no_candidates"}
        sample = self._get_compiled_sample(hypothesis_id)
        k = len(pool)
        batch = self._make_periodic_batch(sample, k, hypothesis_id=hypothesis_id)
        lat0 = torch.tensor(np.stack([c.lattice for c in pool]), dtype=torch.float32, device=self.device)
        eff_pawley_cfg = cfg or (PawleyRefineConfig(dynamic_max_h=True, max_h_cap=12) if self.use_calibrated_physics else None)
        obs_ch = self.public_channels.expand(k, -1, -1)
        pred_vol_A3 = self._expected_cell_volume(hypothesis_id)
        res_a = refine_lattice_pawley(batch, lat0, obs_ch, cfg=eff_pawley_cfg, pred_volume_A3=pred_vol_A3)
        actual_evals = k

        res_lat = res_a["lattice"]
        res_rpos = res_a["r_pos"]
        res_ext = res_a["extinction_violation"]
        res_shift = res_a["q_shift"]
        if pred_vol_A3 is not None and pred_vol_A3 > 1.0:
            with torch.no_grad():
                cur_vols = torch.linalg.det(lat0).abs().clamp_min(1.0)
                rel_vol_diff = ((cur_vols - pred_vol_A3).abs() / pred_vol_A3).amax().item()
                scale_v = (pred_vol_A3 / cur_vols).pow(1.0 / 3.0).clamp(0.86, 1.16)[:, None, None]
                lat_vseed = lat0 * scale_v
            if rel_vol_diff > 0.04:
                res_b = refine_lattice_pawley(batch, lat_vseed, obs_ch, cfg=eff_pawley_cfg, pred_volume_A3=pred_vol_A3)
                actual_evals += k
                use_b = res_b["r_pos"] + 0.003 < res_rpos
                res_lat = torch.where(use_b[:, None, None], res_b["lattice"], res_lat)
                res_rpos = torch.where(use_b, res_b["r_pos"], res_rpos)
                res_ext = torch.where(use_b, res_b["extinction_violation"], res_ext)
                res_shift = torch.where(use_b, res_b["q_shift"], res_shift)

        best_idx = int(torch.argmin(res_rpos).item())
        h.anchor_lattice = res_lat[best_idx].detach().cpu().numpy().copy()
        h.anchor_q_shift = float(res_shift[best_idx].item())
        h.pawley_r_pos = float(res_rpos[best_idx].item())
        h.extinction_violation = float(res_ext[best_idx].item())
        for b, c in enumerate(pool):
            c.r_pos = min(c.r_pos, float(res_rpos[b].item()))
            c.q_shift = float(res_shift[b].item())
        self.pawley_refined += k
        self.pawley_actual_evals += actual_evals
        self.record_stage_snapshot("stage_1_pawley")
        return {
            "hypothesis_id": hypothesis_id,
            "pawley_r_pos": round(h.pawley_r_pos, 4),
            "extinction_violation": round(h.extinction_violation, 4),
            "q_shift": round(h.anchor_q_shift, 5),
        }

    @torch.no_grad()
    def generate_anchored_or_warmstart(
        self,
        hypothesis_id: int,
        n: int = 4,
        *,
        t_start: float | None = None,
        anchor_strength: float | None = None,
        cfg_scale: float = 1.5,
        steps: int = 18,
        chunk: int = 16,
        base_candidate_id: int | None = None,
    ) -> list[Candidate]:
        """Tool 4: Closed-loop lattice-anchored or multi-stage warm-start + basin-hopping resampling."""
        h = self.hypotheses[hypothesis_id]
        sample = self._get_compiled_sample(hypothesis_id)

        stage_idx = min(h.warmstart_stage, len(ANNEALED_WARMSTART_SCHEDULE) - 1)
        sched_t, sched_anchor, sched_cfg_mult = ANNEALED_WARMSTART_SCHEDULE[stage_idx]
        t0 = float(t_start) if t_start is not None else float(sched_t)
        eta_anchor = (
            0.98
            if self.evaluation_mode == "fixed_lattice"
            else (float(anchor_strength) if anchor_strength is not None else float(sched_anchor))
        )
        cfg_eff = float(cfg_scale) * (float(sched_cfg_mult) if t0 < 1.0 else 1.0)

        elites = self._select_diverse_elites(hypothesis_id, n_pick=max(1, n))
        if base_candidate_id is not None and 0 <= base_candidate_id < len(self.candidates):
            explicit_c = self.candidates[base_candidate_id]
            if explicit_c.hypothesis_id == hypothesis_id:
                elites = [explicit_c] + [c for c in elites if c.id != explicit_c.id]

        anchor_np = (
            h.anchor_lattice
            if h.anchor_lattice is not None
            else (elites[0].lattice if elites else None)
        )
        anchor_t = (
            torch.tensor(anchor_np, dtype=torch.float32, device=self.device)
            if anchor_np is not None
            else None
        )
        obs_cond = self._shifted_model_obs(h.anchor_q_shift)
        n_orbits = len(sample["orbit_z"])

        pre_best_c = min(
            [c for c in self.candidates if c.hypothesis_id == hypothesis_id],
            key=lambda c: c.rwp,
            default=None,
        )

        made: list[Candidate] = []
        for start in range(0, n, max(1, int(chunk))):
            k = min(int(chunk), n - start)
            batch = self._make_periodic_batch(sample, k, hypothesis_id=hypothesis_id)
            init_w_t = None
            init_lat_t = None
            parent_ids: list[int | None] = [None] * k
            if elites and t0 < 1.0:
                chosen_elites = [elites[(start + i) % len(elites)] for i in range(k)]
                parent_ids = [c.id for c in chosen_elites]
                init_w_t = torch.tensor(
                    np.concatenate([c.w for c in chosen_elites], axis=0),
                    dtype=torch.float32,
                    device=self.device,
                )
                init_lat_t = torch.tensor(
                    np.stack(
                        [
                            h.anchor_lattice
                            if (self.evaluation_mode == "fixed_lattice" and h.anchor_lattice is not None)
                            else c.lattice
                            for c in chosen_elites
                        ],
                        axis=0,
                    ),
                    dtype=torch.float32,
                    device=self.device,
                )

            if (
                self.enable_basin_hopping
                and init_w_t is not None
                and init_lat_t is not None
                and k >= 2
                and t0 <= (0.72 if os.environ.get('PRISM_EXTENDED_REFINEMENT', '0') == '1' else 0.65)
            ):
                n_hop = k // 2
                w_3d = init_w_t.view(k, n_orbits, 3)
                sub_b = self._make_periodic_batch(sample, n_hop, hypothesis_id=hypothesis_id)
                hop_scale = 1.0 if t0 >= 0.40 else 0.75
                w_hopped = torsional_basin_hop_w(
                    sub_b,
                    w_3d[k - n_hop :].reshape(-1, 3),
                    init_lat_t[k - n_hop :],
                    seed=self.generated + start + h.warmstart_stage * 17,
                    step_scale=hop_scale,
                ).view(n_hop, n_orbits, 3)
                init_w_t = torch.cat([w_3d[: k - n_hop], w_hopped], dim=0).reshape(-1, 3)

            obs_list = [obs_cond] * k
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                res = self.flow.sample_conditioned(
                    batch,
                    observations=obs_list,
                    steps=steps,
                    cfg_scale=cfg_eff,
                    generator=self.gen,
                    anchor_lattice=anchor_t,
                    anchor_strength=eta_anchor,
                    fixed_lattice=anchor_t if self.evaluation_mode == "fixed_lattice" else None,
                    init_w=init_w_t,
                    init_lattice=init_lat_t,
                    t_start=t0,
                    middle_projection=self.middle_projection,
                )
            frac_out = res.get("frac_cell", res["frac"])
            lat_out = (
                anchor_t.unsqueeze(0).expand(k, -1, -1)
                if (self.evaluation_mode == "fixed_lattice" and anchor_t is not None)
                else res["lattice"]
            )
            made.extend(
                self._evaluate_and_store_batch(
                    hypothesis_id,
                    sample,
                    batch,
                    res["w"],
                    lat_out,
                    frac_out,
                    generation_mode=f"anchored_t{t0:.2f}",
                    q_shift=h.anchor_q_shift,
                    parent_ids=parent_ids,
                )
            )

        h.warmstart_stage += 1
        self.generated += n
        if h.warmstart_stage == 1:
            self.record_stage_snapshot("stage_2_warmstart_1")
            if self.first_warmstart_pair is None and pre_best_c is not None and made:
                self.first_warmstart_pair = {
                    "hypothesis_id": int(hypothesis_id),
                    "pre_candidate_id": int(pre_best_c.id),
                    "pre_rwp": round(float(pre_best_c.rwp), 4),
                    "warmstart_candidate_ids": [int(c.id) for c in made],
                    "post_rietveld_candidate_id": None,
                    "post_rwp": None,
                }
        else:
            self.record_stage_snapshot("stage_3_warmstart_2_or_mutation")
        return made

    def refine_full_rietveld(
        self,
        candidate_ids: list[int],
        cfg: RietveldConfig | None = None,
    ) -> list[Candidate]:
        """Tool 5: Stage-2 composite-elitist joint Rietveld + covalent + 3x3x3 clash refinement."""
        if cfg is not None:
            eff_cfg = cfg
        elif self.use_calibrated_physics:
            _obs_prof = self.obs_profile
            _is_noisy_or_cod = bool(
                _obs_prof.get("no_info", False)
                or float(_obs_prof.get("q_eff_max", 3.6)) < 2.5
                or float(_obs_prof.get("neg_noise", 0.0)) >= 0.030
                or float(_obs_prof.get("bg_ratio", 0.0)) >= 0.010
                or float(_obs_prof.get("sigma_est", 0.0075)) > 0.0085
            )
            eff_cfg = RietveldConfig(
                steps=(24 if _is_noisy_or_cod else 40),
                n_cycles=1,
                sigma_q=float(self.obs_profile["sigma_est"]),
                sigma_q_coarse=max(0.009, float(self.obs_profile["sigma_est"]) * 1.35),
                covalent_weight=0.45,
                clash_weight=0.35,
                trust_weight=0.030,
                use_linear_intensity=True,
                dynamic_max_h=True,
                max_h_cap=12,
                vol_prior_weight=0.12,
                fixed_lattice=(self.evaluation_mode == "fixed_lattice"),
                use_multiscale=True,
            )
        else:
            eff_cfg = RietveldConfig()
        if self.evaluation_mode == "fixed_lattice" and not eff_cfg.fixed_lattice:
            eff_cfg = replace(eff_cfg, fixed_lattice=True)

        by_h: dict[int, list[Candidate]] = {}
        for cid in candidate_ids:
            if 0 <= cid < len(self.candidates):
                c = self.candidates[cid]
                by_h.setdefault(c.hypothesis_id, []).append(c)

        refined_list: list[Candidate] = []
        for hid, cands in by_h.items():
            sample = self._get_compiled_sample(hid)
            k = len(cands)
            batch = self._make_periodic_batch(sample, k, hypothesis_id=hid)
            w0 = torch.tensor(np.concatenate([c.w for c in cands], axis=0), dtype=torch.float32, device=self.device)
            h = self.hypotheses[hid]
            lat_stack = [
                self.fixed_lattice
                if (self.evaluation_mode == "fixed_lattice" and self.fixed_lattice is not None)
                else (
                    h.anchor_lattice
                    if (
                        h.anchor_lattice is not None
                        and h.pawley_r_pos is not None
                        and float(h.pawley_r_pos) <= 0.22
                        and c.r_pos > float(h.pawley_r_pos) + 0.08
                    )
                    else c.lattice
                )
                for c in cands
            ]
            lat0 = torch.tensor(np.stack(lat_stack, axis=0), dtype=torch.float32, device=self.device)
            init_shifts = torch.tensor(
                [c.q_shift if abs(c.q_shift) > 1.0e-6 else h.anchor_q_shift for c in cands],
                dtype=torch.float32,
                device=self.device,
            )
            obs_ch = self.public_channels.expand(k, -1, -1)
            pred_vol_h = self._expected_cell_volume(hid) if self.use_calibrated_physics else None
            h_cfg = replace(eff_cfg, is_molecular_0d=(h.mode == "molecular_0d")) if eff_cfg.use_multiscale else eff_cfg
            res = refine_full_rietveld(
                batch, w0, lat0, obs_ch, cfg=h_cfg, init_q_shift=init_shifts, pred_volume_A3=pred_vol_h,
                obs_profile=(self.obs_profile if h_cfg.use_multiscale else None),
            )

            n_atoms = len(sample["atom_z"])
            n_orbits = len(sample["orbit_z"])
            w_np = res["w"].detach().cpu().numpy()
            lat_np = res["lattice"].detach().cpu().numpy()
            frac_np = res["frac_cell"].detach().cpu().numpy()
            for b, c in enumerate(cands):
                rwp_pre = c.rwp
                cos_pre = c.cosine
                rwp_lin_pre = c.rwp_linear
                cos_lin_pre = c.cosine_linear
                abn_pre = c.abn_bond_rate
                strain_pre = c.bond_strain
                clash_pre = c.clash_score

                rwp_new = float(res["rwp"][b].item())
                cos_new = float(res["cosine_q36"][b].item())
                rwp_lin_new = float(res["rwp_linear"][b].item()) if "rwp_linear" in res else rwp_new
                cos_lin_new = float(res["cosine_linear"][b].item()) if "cosine_linear" in res else cos_new
                rpos_new = float(res["r_pos"][b].item())
                strain_new = float(res["bond_strain"][b].item())
                abn_new = float(res["abn_bond_rate"][b].item()) if "abn_bond_rate" in res else abn_pre
                clash_new = float(res["clash_score"][b].item())
                qshift_new = float(res["q_shift"][b].item())

                rbs_new = float(res["rwp_broad_sqrt"][b].item()) if "rwp_broad_sqrt" in res else None
                rbl_new = float(res["rwp_broad_lin"][b].item()) if "rwp_broad_lin" in res else None
                rlbg_new = float(res["rwp_lin_bg"][b].item()) if "rwp_lin_bg" in res else None
                rasbg_new = float(res["rwp_asinh_bg"][b].item()) if "rwp_asinh_bg" in res else None
                rms_disp_new = float(res["rms_coord_delta_A"][b].item()) if "rms_coord_delta_A" in res else 0.0
                vol_drift_new = float(res["vol_drift"][b].item()) if "vol_drift" in res else 0.0

                if self.use_calibrated_physics:
 # multi-scale Occam-regularized non-degrading acceptance gate
                    rbs_pre = float(c.rwp_broad_sqrt) if c.rwp_broad_sqrt is not None else rwp_pre
                    rbl_pre = float(c.rwp_broad_lin) if c.rwp_broad_lin is not None else rwp_lin_pre
                    rlbg_pre = float(c.rwp_lin_bg) if c.rwp_lin_bg is not None else rwp_lin_pre
                    rasbg_pre = float(c.rwp_asinh_bg) if c.rwp_asinh_bg is not None else rwp_pre
                    _high_budget_0d = (os.environ.get("PRISM_HIGH_BUDGET_0D_RANKER", "0") == "1") and (h.mode in (None, "molecular_0d"))  
                    if _high_budget_0d:
                        d_pre = (
                            0.45 * rasbg_pre
                            + 0.35 * rlbg_pre
                            + 0.20 * rbs_pre
                            - 0.10 * cos_lin_pre
                            + 0.28 * min(1.0, clash_pre)
                        )
                        d_new = (
                            0.45 * (rasbg_new if rasbg_new is not None else rwp_new)
                            + 0.35 * (rlbg_new if rlbg_new is not None else rwp_lin_new)
                            + 0.20 * (rbs_new if rbs_new is not None else rwp_new)
                            - 0.10 * cos_lin_new
                            + 0.28 * min(1.0, clash_new)
                        )
                    else:
                        d_pre = (
                            0.40 * rasbg_pre
                            + 0.25 * rlbg_pre
                            + 0.35 * rbs_pre
                            - 0.10 * cos_lin_pre
                            + 0.16 * min(1.0, clash_pre)
                        )
                        d_new = (
                            0.40 * (rasbg_new if rasbg_new is not None else rwp_new)
                            + 0.25 * (rlbg_new if rlbg_new is not None else rwp_lin_new)
                            + 0.35 * (rbs_new if rbs_new is not None else rwp_new)
                            - 0.10 * cos_lin_new
                            + 0.16 * min(1.0, clash_new)
                        )
 # Adaptive Occam & Dual Sharp+Hybrid Acceptance Guard:
 # - Noisy/COD/degraded: strict Occam 0.35 + min_gain 0.012 (proven zero-regression on COD!)
 # - Clean high-res: light Occam 0.08 + require BOTH hybrid AND sharp linear/asinh non-degradation!
                    noisy_regime = bool(
                        self.obs_profile.get("neg_noise", 0.0) >= 0.030
                        or self.obs_profile.get("bg_ratio", 0.0) >= 0.010
                        or self.obs_profile.get("q_eff_max", 3.6) < 2.5
                        or d_pre > 0.78
                    )
                    min_gain = 0.012 if noisy_regime else 0.001
                    occam_w = 0.35 if noisy_regime else 0.08
                    if os.environ.get("PRISM_HIGH_BUDGET_0D_RANKER", "0") == "1" and (h.mode != "molecular_0d"):
                        min_gain = max(min_gain, 0.025)
                        occam_w = max(occam_w, 0.50)
                    occam_pen = occam_w * rms_disp_new + 0.06 * vol_drift_new
                    sharp_pre = 0.50 * rasbg_pre + 0.50 * rlbg_pre
                    sharp_new = 0.50 * (rasbg_new if rasbg_new is not None else rwp_new) + 0.50 * (rlbg_new if rlbg_new is not None else rwp_lin_new)
                    sharp_ok = True if noisy_regime else (sharp_new <= sharp_pre + 0.003)
                    diffraction_improved = (
                        (d_new + occam_pen <= d_pre - min_gain)
                        and sharp_ok
                        and (vol_drift_new <= 0.085)
                    )
                    is_0d_m = (h.mode == "molecular_0d")
                    geometry_safe = (
                        (not is_0d_m or (abn_new <= abn_pre + 0.008 and strain_new <= max(strain_pre + 0.008, 0.025)))
                        and clash_new <= max(clash_pre + 0.010, 0.040)
                    )
                    geometry_healed = (
                        (not noisy_regime)
                        and ((is_0d_m and (abn_new < abn_pre - 0.02 or strain_new < strain_pre - 0.012)) or clash_new < clash_pre - 0.025)
                        and d_new <= d_pre + 0.003
                        and vol_drift_new <= 0.06
                    )
                else:
                    diffraction_improved = (rwp_new <= rwp_pre + 1.0e-4) or (
                        cos_new >= cos_pre + 0.008 and rwp_new <= rwp_pre + 0.006
                    )
                    geometry_safe = (
                        strain_new <= max(strain_pre + 0.008, 0.025)
                        and clash_new <= max(clash_pre + 0.015, 0.060)
                    )
                    geometry_healed = (
                        (strain_new < strain_pre - 0.010 or clash_new < clash_pre - 0.020)
                        and rwp_new <= rwp_pre + 0.008
                    )

 # Stage 4 physical distance rollback guard (prevents atom-collapse Rietveld overfit!)
                if os.environ.get("PRISM_EXTENDED_REFINEMENT", "0") == "1" and ((diffraction_improved and geometry_safe) or geometry_healed):
                    try:
                        def _fast_dmin(f_in: np.ndarray, l_in: np.ndarray) -> float:
                            f_mod = np.mod(np.asarray(f_in, dtype=np.float64), 1.0)
                            if len(f_mod) <= 1 or len(f_mod) > 600:
                                return 9.9
                            df = f_mod[:, None, :] - f_mod[None, :, :]
                            df -= np.round(df)
                            cart = df @ np.asarray(l_in, dtype=np.float64)
                            d2 = np.sum(cart * cart, axis=-1)
                            np.fill_diagonal(d2, 1e9)
                            return float(np.sqrt(max(0.0, float(d2.min()))))
                        _dmin_pre = _fast_dmin(c.frac, c.lattice)
                        _dmin_new = _fast_dmin(frac_np[b, :n_atoms], lat_np[b])
                        if _dmin_new < min(1.05, _dmin_pre - 0.03):
                            geometry_safe = False
                            geometry_healed = False
                    except Exception:
                        pass
 # Note: c.frac_generated / c.lattice_generated / c.w_generated remain untouched!
                if (diffraction_improved and geometry_safe) or geometry_healed:
                    c.w = w_np[b * n_orbits : (b + 1) * n_orbits].copy()
                    c.lattice = (
                        self.fixed_lattice.copy()
                        if (self.evaluation_mode == "fixed_lattice" and self.fixed_lattice is not None)
                        else lat_np[b].copy()
                    )
                    c.frac = frac_np[b, :n_atoms].copy()
                    c.rwp_refined = rwp_new
                    c.cosine_refined = cos_new
                    c.rwp_linear_refined = rwp_lin_new
                    c.cosine_linear_refined = cos_lin_new
                    if rbs_new is not None:
                        c.rwp_broad_sqrt_refined = rbs_new
                    if rbl_new is not None:
                        c.rwp_broad_lin_refined = rbl_new
                    if rlbg_new is not None:
                        c.rwp_lin_bg_refined = rlbg_new
                    if rasbg_new is not None:
                        c.rwp_asinh_bg_refined = rasbg_new
                    c.rms_coord_delta_A = rms_disp_new
                    c.vol_drift = vol_drift_new
                    c.r_pos = rpos_new
                    c.bond_strain = strain_new
                    c.abn_bond_rate = abn_new
                    c.clash_score = clash_new
                    c.q_shift = qshift_new
                    c.peak_diagnostics = analyze_spectrum_match(
                        self.obs_np,
                        gpu_fast_structure_factor_pattern(
                            self._make_periodic_batch(sample, 1, hypothesis_id=hid),
                            torch.tensor(c.lattice[None], dtype=torch.float32, device=self.device),
                            torch.tensor(c.frac[None], dtype=torch.float32, device=self.device),
                            GridSpec(),
                            max_h=(None if self.use_calibrated_physics else 6),
                            sigma=(0.006 if self.use_calibrated_physics else 0.008),
                            q_cutoff=(float(os.environ.get('PRISM_Q_MAX', '3.60')) if self.use_calibrated_physics else None),
                        )[0]
                        .detach()
                        .cpu()
                        .numpy(),
                        q_shift=qshift_new,
                    )
                    c.low_q_recall = float(c.peak_diagnostics.get("low_q_peak_recall", c.low_q_recall))
                else:
                    if c.rwp_refined is None:
                        c.rwp_refined = c.rwp_generated
                        c.cosine_refined = c.cosine_generated
                    if c.rwp_linear_refined is None:
                        c.rwp_linear_refined = c.rwp_linear_generated
                        c.cosine_linear_refined = c.cosine_linear_generated
                    if c.rwp_broad_sqrt_refined is None:
                        c.rwp_broad_sqrt_refined = c.rwp_broad_sqrt_generated
                    if c.rwp_broad_lin_refined is None:
                        c.rwp_broad_lin_refined = c.rwp_broad_lin_generated
                    if c.rwp_lin_bg_refined is None:
                        c.rwp_lin_bg_refined = c.rwp_lin_bg_generated
                    if c.rwp_asinh_bg_refined is None:
                        c.rwp_asinh_bg_refined = c.rwp_asinh_bg_generated
                c.refined_round = int(self.current_round)
                refined_list.append(c)

            self._update_hypothesis_best_rwp(hid)
            self.rietveld_refined += k
            if (
                self.first_warmstart_pair is not None
                and self.first_warmstart_pair["post_rietveld_candidate_id"] is None
                and int(hid) == int(self.first_warmstart_pair["hypothesis_id"])
            ):
                ws_ids = set(self.first_warmstart_pair["warmstart_candidate_ids"])
                if any(c.id in ws_ids for c in cands):
                    best_post = min(
                        [x for x in self.candidates if x.hypothesis_id == hid],
                        key=lambda x: x.rwp,
                    )
                    self.first_warmstart_pair["post_rietveld_candidate_id"] = int(best_post.id)
                    self.first_warmstart_pair["post_rwp"] = round(float(best_post.rwp), 4)
        return refined_list

    def propose_symmetry_mutation(
        self,
        base_hypothesis_id: int,
        *,
        target_sg: int | None = None,
        target_z: int | None = None,
        reason: str = "",
    ) -> list[CrystalHypothesis]:
        """Tool 6: Propose mutated (SG, Z, Wyckoff) hypotheses from diffraction diagnostics."""
        base_h = self.hypotheses[base_hypothesis_id]
        if self.evaluation_mode in ("true_symmetry", "fixed_lattice"):
            return []
        if base_h.mode == "periodic_quotient" and not (self.evaluation_mode == "unknown_sg" and self._allow_reference_quotient()):
            return []
        existing_keys = {h.key for h in self.hypotheses.values()}
        sg_new = int(target_sg) if target_sg is not None else base_h.sg
        if self.evaluation_mode == "known_sg" and self.known_sg is not None:
            sg_new = int(self.known_sg)
        z_new = int(target_z) if target_z is not None else base_h.z

        if (
            self._allow_reference_quotient()
            and self.reference_record is not None
            and np.any(np.asarray(self.reference_record.get("component_dim", [0])) > 0)
            and sg_new != base_h.sg
        ):
            if is_periodic_quotient_compatible(self.reference_record, sg_new):
                cand_h = CrystalHypothesis(
                    sg=sg_new,
                    z=1,
                    placements=(),
                    prior=max(base_h.prior * 0.90, 0.12),
                    source=f"mutation_pq_from_h{base_hypothesis_id}",
                    mode="periodic_quotient",
                    expected_log_vpa=base_h.expected_log_vpa or self.log_vpa,
                )
                alt_hyps = [cand_h] if cand_h.key not in existing_keys else []
            else:
                if self._bonded_sbu_molecules is None:
                    self._bonded_sbu_molecules, _ = bonded_sbu_molecules_from_record(self.reference_record)
                n_cell_atoms = len(self.reference_record.get("atom_z", []))
                f_atoms = max(1, sum(len(m.elements) * int(m.stoich) for m in self._bonded_sbu_molecules))
                z_est = max(1, int(round(n_cell_atoms / f_atoms)))
                raw_hyps = enumerate_hypotheses(
                    sg_new,
                    z_est,
                    self._bonded_sbu_molecules,
                    base_prior=max(base_h.prior * 0.85, 0.10),
                    max_per_sg_z=2,
                    mode="bonded_sbu_assembly",
                )
                alt_hyps = [h for h in raw_hyps if h.key not in existing_keys]
        elif sg_new == base_h.sg and z_new == base_h.z:
            alt_hyps = enumerate_alternative_wyckoff_or_z_hypotheses(
                base_h, self.molecules, existing_keys, max_variants=3
            )
        else:
            eff_mut_mode = "sbu_assembly" if base_h.mode == "periodic_quotient" else base_h.mode
            eff_z_new = z_new
            if base_h.mode == "periodic_quotient" and base_hypothesis_id in self._compiled_samples and self.molecules:
                n_cell = len(self._compiled_samples[base_hypothesis_id]["atom_z"])
                f_atoms = max(1, sum(len(m.elements) * int(m.stoich) for m in self.molecules))
                eff_z_new = max(1, int(round(n_cell / f_atoms)))
            raw_hyps = enumerate_hypotheses(
                sg_new,
                eff_z_new,
                self.molecules,
                base_prior=max(base_h.prior * 0.90, 0.12),
                max_per_sg_z=3,
                mode=eff_mut_mode,
            )
            alt_hyps = [h for h in raw_hyps if h.key not in existing_keys]
            if not alt_hyps:
                alt_hyps = enumerate_alternative_wyckoff_or_z_hypotheses(
                    base_h, self.molecules, existing_keys, max_variants=2
                )

        added: list[CrystalHypothesis] = []
        for h in alt_hyps:
            if not h.source.startswith("mutation_"):
                h.source = f"mutation_from_h{base_hypothesis_id}"
            h.expected_log_vpa = base_h.expected_log_vpa or self.log_vpa
            if reason:
                h.notes.append(reason)
            before_n = len(self.hypotheses)
            reg = self.add_hypothesis(h)
            if reg.id >= before_n:
                added.append(reg)
        if added:
            self.record_stage_snapshot("stage_3_warmstart_2_or_mutation")
        return added

    def diagnostic_summary(self) -> dict[str, Any]:
        """Build the structured crystallographic diagnostic card for LLM / Expert Policy."""
        total_sampled = len(self.candidates)
        hyp_cards = []
        for h in self.hypotheses.values():
            cands = sorted(
                [c for c in self.candidates if c.hypothesis_id == h.id],
                key=lambda c: c.rwp,
            )
            best_c = cands[0] if cands else None
            best_rwp = best_c.rwp if best_c else None
            best_cos = best_c.cosine if best_c else None
            best_rpos = h.pawley_r_pos if h.pawley_r_pos is not None else (best_c.r_pos if best_c else None)
            best_strain = best_c.bond_strain if best_c else None
            best_clash = best_c.clash_score if best_c else None
            unexplained = best_c.peak_diagnostics.get("unexplained_obs_peaks_Q", []) if best_c else []
            spurious = best_c.peak_diagnostics.get("spurious_pred_peaks_Q", []) if best_c else []
            progress = compute_hypothesis_progress(h.rwp_history)
            regime, rec = classify_hypothesis_regime(
                n_candidates=len(cands),
                best_rwp=best_rwp,
                best_cosine=best_cos,
                best_r_pos=best_rpos,
                extinction_violation=h.extinction_violation,
                unexplained_peaks=unexplained,
                spurious_peaks=spurious,
                best_bond_strain=best_strain,
                best_clash_score=best_clash,
                warmstart_stage=h.warmstart_stage,
                stagnation_rounds=int(progress["stagnation_rounds"]),
            )
            sg_mutations = (
                []
                if self.evaluation_mode in ("known_sg", "true_symmetry", "fixed_lattice")
                else suggest_spacegroup_mutations(
                    h.sg,
                    regime=regime,
                    enantiopure=self.enantiopure,
                    has_spurious_peaks=len(spurious) >= 3,
                )
            )
            n_refined = sum(c.rwp_refined is not None for c in cands)

            if best_rwp is not None:
                exploit = (
                    -float(best_rwp)
                    - 0.35 * float(best_rpos if best_rpos is not None else best_rwp)
                    - 0.25 * float(h.extinction_violation or 0.0)
                    + 0.40 * float(progress["marginal_gain"])
                    - 0.08 * float(progress["stagnation_rounds"])
                )
            else:
                exploit = -0.65
            explore = 0.45 * float(max(h.prior, 0.05)) * math.sqrt(1.0 + total_sampled) / (1.0 + len(cands))
            puct_score = round(exploit + explore, 4)

 # hypothesis evidence & Pawley volume-Z verification
            calibrated_ranker = CalibratedDiffractionRanker(no_pxrd_mode=self.obs_no_information)
            best_rwp_lin = None
            best_cos_lin = None
            best_low_q = None
            best_abn = None
            evidence_score = None
            if cands:
                c_losses = sorted(calibrated_ranker.raw_loss(c, self) for c in cands)
                top2_mean_loss = float(np.mean(c_losses[:2]))
                evidence_score = round(-top2_mean_loss, 4)
                best_c_lin = min(cands, key=lambda c: (calibrated_ranker.raw_loss(c, self), c.id))
                best_rwp_lin = round(float(best_c_lin.rwp_linear), 4)
                best_cos_lin = round(float(best_c_lin.cosine_linear), 4)
                best_low_q = round(float(max(c.low_q_recall for c in cands)), 4)
                best_abn = round(float(best_c_lin.abn_bond_rate), 4)
                best_rwp_bs = round(float(best_c_lin.rwp_broad_sqrt), 4) if best_c_lin.rwp_broad_sqrt is not None else best_rwp_lin
                best_rwp_bl = round(float(best_c_lin.rwp_broad_lin), 4) if best_c_lin.rwp_broad_lin is not None else best_rwp_lin
                best_rwp_lbg = round(float(best_c_lin.rwp_lin_bg), 4) if best_c_lin.rwp_lin_bg is not None else best_rwp_lin
            else:
                best_rwp_bs = None
                best_rwp_bl = None
                best_rwp_lbg = None
            pawley_vol_ratio = None
            pawley_verified = False
            if h.anchor_lattice is not None:
                anc_vol = float(abs(np.linalg.det(h.anchor_lattice)))
                pred_vol_h = self._expected_cell_volume(h.id)
                if pred_vol_h is not None and pred_vol_h > 1.0 and math.isfinite(anc_vol):
                    pawley_vol_ratio = round(anc_vol / pred_vol_h, 4)
                vol_ok = (pawley_vol_ratio is None) or (0.78 <= pawley_vol_ratio <= 1.24)
                rpos_ok = (h.pawley_r_pos is not None) and (float(h.pawley_r_pos) <= 0.24)
                lowq_ok = (best_low_q is not None) and (best_low_q >= 0.70)
                pawley_verified = bool(rpos_ok and lowq_ok and vol_ok)

            hyp_cards.append(
                {
                    "id": h.id,
                    "sg": h.sg,
                    "z": h.z,
                    "mode": h.mode,
                    "description": h.describe(self.molecules),
                    "prior": round(h.prior, 4),
                    "source": h.source,
                    "n_candidates": len(cands),
                    "n_refined": n_refined,
                    "has_anchor_lattice": h.anchor_lattice is not None,
                    "anchor_q_shift": round(float(h.anchor_q_shift), 5),
                    "warmstart_stage": h.warmstart_stage,
                    "pawley_r_pos": round(best_rpos, 4) if best_rpos is not None else None,
                    "pawley_volume_ratio": pawley_vol_ratio,
                    "pawley_verified": pawley_verified,
                    "extinction_violation": round(h.extinction_violation, 4) if h.extinction_violation is not None else None,
                    "best_rwp": round(best_rwp, 4) if best_rwp is not None else None,
                    "best_cosine_q36": round(best_cos, 4) if best_cos is not None else None,
                    "best_rwp_linear": best_rwp_lin,
                    "best_cosine_linear": best_cos_lin,
                    "best_rwp_broad_sqrt": best_rwp_bs,
                    "best_rwp_broad_lin": best_rwp_bl,
                    "best_rwp_lin_bg": best_rwp_lbg,
                    "best_low_q_recall": best_low_q,
                    "best_abn_bond_rate": best_abn,
                    "evidence_score": evidence_score,
                    "best_bond_strain": round(best_strain, 4) if best_strain is not None else None,
                    "best_clash_score": round(best_clash, 4) if best_clash is not None else None,
                    "marginal_gain": progress["marginal_gain"],
                    "stagnation_rounds": progress["stagnation_rounds"],
                    "puct_score": puct_score,
                    "unexplained_obs_peaks_Q": unexplained,
                    "spurious_pred_peaks_Q": spurious,
                    "diagnostic_regime": regime,
                    "recommended_move": rec,
                    "suggested_sg_mutations": [
                        {"target_sg": g, "reason": r} for g, r in sg_mutations[:6]
                    ],
                }
            )
        return {
            "evaluation_mode": self.evaluation_mode,
            "no_information": self.obs_no_information,
            "obs_bg_ratio": round(float(self.obs_profile.get("bg_ratio", 0.0)), 4),
            "obs_neg_noise": round(float(self.obs_profile.get("neg_noise", 0.0)), 4),
            "obs_q_eff_max": round(float(self.obs_profile.get("q_eff_max", 3.6)), 4),
            "generated": self.generated,
            "pawley_refined": self.pawley_refined,
            "pawley_actual_evals": self.pawley_actual_evals,
            "rietveld_refined": self.rietveld_refined,
            "hypotheses": hyp_cards,
        }


class CrystallographicDiagnosticPolicy:
    """Deterministic crystallographic expert policy with PUCT scheduling, ablation toggles & per-run reset."""

    def __init__(
        self,
        initial_hypotheses: int = 4,
        batch_per_round: int = 4,
        *,
        enable_pawley: bool = True,
        enable_warmstart: bool = True,
        enable_rietveld: bool = True,
        enable_mutation: bool = True,
        enable_early_stop: bool = True,
    ) -> None:
        self.initial_hypotheses = initial_hypotheses
        self.batch_per_round = batch_per_round
        self.enable_pawley = bool(enable_pawley)
        self.enable_warmstart = bool(enable_warmstart)
        self.enable_rietveld = bool(enable_rietveld)
        self.enable_mutation = bool(enable_mutation)
        self.enable_early_stop = bool(enable_early_stop)
        self.mutated_sg_edges: set[tuple[int, int]] = set()
        self.wyckoff_mutated_from: set[int] = set()

    def reset(self) -> None:
        """Clear per-problem mutation tracking before starting a new resolution run."""
        self.mutated_sg_edges.clear()
        self.wyckoff_mutated_from.clear()

    def _adaptive_batch_sizes(self, state: dict, budget_left: dict) -> tuple[int, int, int]:
        """Return (b_explore, b_warmstart, top_k_refine) scaled to total generation budget."""
        total_gen = int(state.get("generated", 0)) + int(budget_left.get("generations", 0))
        if total_gen <= 64:
            return self.batch_per_round, self.batch_per_round, 2
        b_exp = max(self.batch_per_round, min(64, total_gen // 32))
        b_ws = max(self.batch_per_round, min(128, total_gen // 16))
        k_ref = max(2, min(16, b_ws // 4))
        return b_exp, b_ws, k_ref

    @staticmethod
    def _puct_sort_key(h: dict) -> float:
        return -float(
            h.get(
                "puct_score",
                -(h["best_rwp"] if h.get("best_rwp") is not None else 9.0)
                - 0.4 * (h["pawley_r_pos"] if h.get("pawley_r_pos") is not None else 1.0),
            )
        )

    def decide(self, state: dict, budget_left: dict) -> dict:
        b_explore, b_warmstart, k_refine = self._adaptive_batch_sizes(state, budget_left)
        total_gen = int(state.get("generated", 0)) + int(budget_left.get("generations", 0))
        eff_init_hyps = (
            min(self.initial_hypotheses, max(2, total_gen // 8))
            if 0 < total_gen < 32
            else self.initial_hypotheses
        )
        hyps = state["hypotheses"]
        pawley_left = budget_left["pawley_refinements"] if self.enable_pawley else 0
        rietveld_left = budget_left["rietveld_refinements"] if self.enable_rietveld else 0
        if not hyps or (budget_left["generations"] <= 0 and pawley_left <= 0 and rietveld_left <= 0):
            return {
                "crystallographic_reasoning": "Budgets exhausted or no hypotheses available; finishing resolution.",
                "action": "finish",
            }

 # ------------------------------------------------------------------
 # Convergence Gate: stereochemically validated high-confidence convergence
 # ------------------------------------------------------------------
        if self.enable_early_stop:
            for h in sorted(hyps, key=self._puct_sort_key):
                if h["diagnostic_regime"] == "converged_high_confidence":
                    if h["n_refined"] == 0 and h["n_candidates"] > 0 and rietveld_left > 0:
                        return {
                            "crystallographic_reasoning": f"Hypothesis {h['id']} ({h['description']}) achieved stereochemically valid low Rwp={h['best_rwp']} and Cosine={h['best_cosine_q36']}; running Stage-2 Rietveld polish before termination.",
                            "action": "refine_full_rietveld",
                            "hypothesis_id": h["id"],
                            "top_k": min(k_refine, rietveld_left),
                        }
                    return {
                        "crystallographic_reasoning": f"Hypothesis {h['id']} ({h['description']}) converged with stereochemically valid Rwp={h['best_rwp']} and Cosine={h['best_cosine_q36']}; structure determination complete.",
                        "action": "finish",
                    }

 # ------------------------------------------------------------------
 # Complete current Iter for sampled hypotheses in PUCT priority order
 # ------------------------------------------------------------------
        sampled = sorted([h for h in hyps if h["n_candidates"] > 0], key=self._puct_sort_key)

 # Step 2: Stage-1 Pawley lattice, zero-point Q-shift & extinction refinement
        if pawley_left > 0:
            for h in sampled:
                if not h["has_anchor_lattice"]:
                    return {
                        "crystallographic_reasoning": f"Iter Step 2 (Stage-1 Pawley): fitting Bragg comb on hypothesis {h['id']} ({h['description']}) to lock anchor_lattice, calibrate delta_Q, and measure extinction_violation.",
                        "action": "refine_lattice_pawley",
                        "hypothesis_id": h["id"],
                        "top_k": min(4, h["n_candidates"], pawley_left),
                    }

 # Step 3: Stage-2 Joint Rietveld refinement on top unrefined candidates
        if rietveld_left > 0:
            for h in sampled:
                n_unref = max(0, int(h["n_candidates"]) - int(h["n_refined"]))
                target_refined = min(h["n_candidates"], k_refine * (int(h.get("warmstart_stage", 0)) + 1))
                if n_unref > 0 and h["n_refined"] < target_refined:
                    return {
                        "crystallographic_reasoning": f"Iter Step 3 (Stage-2 Rietveld): joint diffraction + stereochemical refinement on top unrefined candidates of hypothesis {h['id']} ({h['description']}, best Rwp={h['best_rwp']}) to purify elite seeds.",
                        "action": "refine_full_rietveld",
                        "hypothesis_id": h["id"],
                        "top_k": min(k_refine, n_unref, rietveld_left),
                    }

 # ------------------------------------------------------------------
 # Step 4 & Next Iter Step 1: Diagnostics, Symmetry Mutation & Next Pool Generation
 # ------------------------------------------------------------------
 # Priority 1: Immediately sample newly mutated hypotheses (zero starvation)
        if budget_left["generations"] > 0:
            for h in hyps:
                if str(h.get("source", "")).startswith("mutation_") and h["n_candidates"] == 0:
                    n_gen = min(b_explore, budget_left["generations"])
                    return {
                        "crystallographic_reasoning": f"Iter Step 1A (Mutated Hypothesis Exploration): sampling newly mutated hypothesis {h['id']} ({h['description']}, source={h['source']}).",
                        "action": "generate_structures",
                        "hypothesis_id": h["id"],
                        "n": n_gen,
                    }

 # Priority 2: Extinction conflict or severe spurious reflections on top hypothesis -> SG mutation
        if self.enable_mutation and sampled and budget_left["generations"] >= 4:
            best_h = sampled[0]
            has_spurious_conflict = (
                len(best_h.get("spurious_pred_peaks_Q", [])) >= 3
                and int(best_h.get("warmstart_stage", 0)) >= 1
            )
            if (
                best_h["diagnostic_regime"] == "extinction_or_centering_conflict"
                or has_spurious_conflict
            ) and best_h.get("suggested_sg_mutations"):
                existing_sgs = {int(x["sg"]) for x in hyps}
                for mut in best_h["suggested_sg_mutations"]:
                    edge = (int(best_h["id"]), int(mut["target_sg"]))
                    if edge not in self.mutated_sg_edges and int(mut["target_sg"]) not in existing_sgs:
                        self.mutated_sg_edges.add(edge)
                        return {
                            "crystallographic_reasoning": f"Iter Step 4 (Space-Group Mutation): hypothesis {best_h['id']} exhibits diffraction reflection conflict; mutating space group to SG {mut['target_sg']} ({mut['reason']}).",
                            "action": "propose_symmetry_mutation",
                            "base_hypothesis_id": best_h["id"],
                            "target_sg": mut["target_sg"],
                            "target_z": best_h["z"],
                            "reason": mut["reason"],
                        }

 # Priority 3: Initial exploration of top-prior hypotheses (Step 1 Branch A: De Novo)
        ranked_by_prior = sorted(hyps, key=lambda x: -x["prior"])
        if budget_left["generations"] > 0:
            for h in ranked_by_prior[:eff_init_hyps]:
                if h["n_candidates"] == 0:
                    n_gen = min(b_explore, budget_left["generations"])
                    return {
                        "crystallographic_reasoning": f"Iter Step 1A (Initial De Novo Exploration): sampling top prior hypothesis {h['id']} ({h['description']}, prior={h['prior']}).",
                        "action": "generate_structures",
                        "hypothesis_id": h["id"],
                        "n": n_gen,
                    }

        if not sampled:
            return {
                "crystallographic_reasoning": "No sampled hypotheses available and generation budget is zero; finishing.",
                "action": "finish",
            }

 # Priority 4: Locked-lattice conformation plateau -> Wyckoff site or Z-multiple mutation
        best_h = sampled[0]
        if (
            self.enable_mutation
            and best_h["diagnostic_regime"] == "lattice_locked_conformation_mismatch"
            and (
                int(best_h.get("warmstart_stage", 0)) >= 2
                or int(best_h.get("stagnation_rounds", 0)) >= 2
            )
            and best_h["id"] not in self.wyckoff_mutated_from
            and budget_left["generations"] >= 4
        ):
            self.wyckoff_mutated_from.add(best_h["id"])
            return {
                "crystallographic_reasoning": f"Iter Step 4 (Wyckoff/Z Mutation): hypothesis {best_h['id']} locked unit cell (r_pos={best_h['pawley_r_pos']}) but Rwp={best_h['best_rwp']} plateaued; proposing alternative Wyckoff site or Z multiple.",
                "action": "propose_symmetry_mutation",
                "base_hypothesis_id": best_h["id"],
                "target_sg": best_h["sg"],
                "target_z": best_h["z"],
                "reason": "explore alternative Wyckoff site placement or Z multiple under locked lattice",
            }

 # Priority 5: Next Iter Step 1 Branch B — Annealed Warm-Start & Torsional Basin-Hopping Resampling
        active_window = sampled[: max(2, min(3, len(sampled)))]
        if budget_left["generations"] > 0:
            if not self.enable_warmstart:
 # Ablation (- Warm-Start): allocate remaining generations as de-novo sampling on active PUCT window
                target_h = min(active_window, key=lambda x: int(x["n_candidates"]))
                n_gen = min(b_warmstart, budget_left["generations"])
                return {
                    "crystallographic_reasoning": f"Warm-start disabled (ablation): running de-novo sampling on PUCT-selected hypothesis {target_h['id']}.",
                    "action": "generate_structures",
                    "hypothesis_id": target_h["id"],
                    "n": n_gen,
                }

            for stage_target in range(len(ANNEALED_WARMSTART_SCHEDULE)):
                t_s, anc_s, _ = ANNEALED_WARMSTART_SCHEDULE[stage_target]
                eff_anc = anc_s if self.enable_pawley else 0.0
                for h in active_window:
                    if (h["has_anchor_lattice"] or not self.enable_pawley) and int(
                        h.get("warmstart_stage", 0)
                    ) == stage_target:
                        n_gen = min(b_warmstart, budget_left["generations"])
                        return {
                            "crystallographic_reasoning": f"Iter Step 1B (Annealed Warm-Start Stage {stage_target + 1}): resampling hypothesis {h['id']} ({h['description']}) with t_start={t_s:.2f}, anchor_strength={eff_anc:.2f}.",
                            "action": "generate_anchored_or_warmstart",
                            "hypothesis_id": h["id"],
                            "n": n_gen,
                            "t_start": t_s,
                            "anchor_strength": eff_anc,
                        }

 # Priority 6: Expand remaining unexplored hypotheses from predictor tree if budget allows
            for h in ranked_by_prior:
                if h["n_candidates"] == 0:
                    n_gen = min(b_explore, budget_left["generations"])
                    return {
                        "crystallographic_reasoning": f"Iter Step 1A (Secondary Hypothesis Expansion): sampling unexplored hypothesis {h['id']} ({h['description']}, prior={h['prior']}).",
                        "action": "generate_structures",
                        "hypothesis_id": h["id"],
                        "n": n_gen,
                    }

 # Priority 7: Cyclic deep exploitation (warmstart_stage >= 3) when large generation budget remains
            min_stage = min(int(h.get("warmstart_stage", 0)) for h in active_window)
            for h in active_window:
                st = int(h.get("warmstart_stage", 0))
                if st <= min_stage:
                    t_cyc = 0.36 if (st % 2 == 1) else 0.18
                    anc_cyc = (0.92 if (st % 2 == 1) else 0.96) if self.enable_pawley else 0.0
                    n_gen = min(b_warmstart, budget_left["generations"])
                    return {
                        "crystallographic_reasoning": f"Iter Step 1B (Deep Cyclic Exploitation Stage {st + 1}, t_start={t_cyc:.2f}, anchor={anc_cyc:.2f}) on hypothesis {h['id']} ({h['description']}).",
                        "action": "generate_anchored_or_warmstart",
                        "hypothesis_id": h["id"],
                        "n": n_gen,
                        "t_start": t_cyc,
                        "anchor_strength": anc_cyc,
                    }

 # Priority 8: Polish every remaining unrefined candidate after K is used.
        if rietveld_left > 0:
            for h in sampled:
                n_unref = max(0, int(h["n_candidates"]) - int(h["n_refined"]))
                if n_unref > 0:
                    return {
                        "crystallographic_reasoning": f"Final Stage-2 Rietveld polish on remaining unrefined candidates of hypothesis {h['id']}.",
                        "action": "refine_full_rietveld",
                        "hypothesis_id": h["id"],
                        "top_k": min(k_refine, n_unref, rietveld_left),
                    }

        return {
            "crystallographic_reasoning": "All promising hypotheses have completed iterative generation, Pawley indexing, and Rietveld refinement; finishing.",
            "action": "finish",
        }


class OneShotAllocationPolicy:
    """Prior-proportional single-round generation baseline (optionally followed by post-hoc refinement)."""

    def __init__(self, max_initial_hypotheses: int = 8, post_refine: bool = False) -> None:
        self.max_initial_hypotheses = max_initial_hypotheses
        self.post_refine = bool(post_refine)

    def reset(self) -> None:
        pass

    def decide(self, state: dict, budget_left: dict) -> dict:
        hyps = sorted(state["hypotheses"], key=lambda h: -float(h["prior"]))[: self.max_initial_hypotheses]
        if not hyps:
            return {"crystallographic_reasoning": "No hypotheses available.", "action": "finish"}

        total_gen = int(state.get("generated", 0)) + int(budget_left.get("generations", 0))
        if budget_left["generations"] > 0:
            priors = np.asarray([max(float(h["prior"]), 1.0e-3) for h in hyps], dtype=np.float64)
            priors /= priors.sum()
            quotas = np.maximum(1, np.round(priors * total_gen).astype(int))
            for idx_h, h in enumerate(hyps):
                rem_h = int(quotas[idx_h]) - int(h["n_candidates"])
                if rem_h > 0:
                    return {
                        "crystallographic_reasoning": f"One-shot prior-proportional sampling on hypothesis {h['id']}.",
                        "action": "generate_structures",
                        "hypothesis_id": h["id"],
                        "n": min(rem_h, budget_left["generations"]),
                    }
            return {
                "crystallographic_reasoning": "Allocating remaining one-shot generation quota to top-prior hypothesis.",
                "action": "generate_structures",
                "hypothesis_id": hyps[0]["id"],
                "n": budget_left["generations"],
            }

        if self.post_refine:
            sampled = sorted(
                [h for h in state["hypotheses"] if h["n_candidates"] > 0],
                key=lambda h: float(h["best_rwp"] if h["best_rwp"] is not None else 9.0),
            )
            if budget_left["pawley_refinements"] > 0:
                for h in sampled:
                    if not h["has_anchor_lattice"]:
                        return {
                            "crystallographic_reasoning": f"Post-hoc Stage-1 Pawley on hypothesis {h['id']}.",
                            "action": "refine_lattice_pawley",
                            "hypothesis_id": h["id"],
                            "top_k": min(4, h["n_candidates"], budget_left["pawley_refinements"]),
                        }
            if budget_left["rietveld_refinements"] > 0:
                for h in sampled:
                    n_unref = max(0, int(h["n_candidates"]) - int(h["n_refined"]))
                    if n_unref > 0:
                        return {
                            "crystallographic_reasoning": f"Post-hoc Stage-2 Rietveld on hypothesis {h['id']}.",
                            "action": "refine_full_rietveld",
                            "hypothesis_id": h["id"],
                            "top_k": min(8, n_unref, budget_left["rietveld_refinements"]),
                        }
        return {"crystallographic_reasoning": "One-shot protocol complete.", "action": "finish"}


class FixedScheduleMultiRoundPolicy:
    """Fixed 4-round uniform allocation over Top-4 hypotheses without diagnostics, PUCT, or mutations."""

    def __init__(self, n_hypotheses: int = 4, n_rounds: int = 4) -> None:
        self.n_hypotheses = n_hypotheses
        self.n_rounds = n_rounds

    def reset(self) -> None:
        pass

    def decide(self, state: dict, budget_left: dict) -> dict:
        hyps = sorted(state["hypotheses"], key=lambda h: -float(h["prior"]))[: self.n_hypotheses]
        if not hyps:
            return {"crystallographic_reasoning": "No hypotheses.", "action": "finish"}
        total_gen = int(state.get("generated", 0)) + int(budget_left.get("generations", 0))
        per_slot = max(1, total_gen // max(1, len(hyps) * self.n_rounds))

        for r_idx in range(self.n_rounds):
            target_n = (r_idx + 1) * per_slot
            for h in hyps:
                if h["n_candidates"] < target_n and budget_left["generations"] > 0:
                    n_add = min(target_n - int(h["n_candidates"]), budget_left["generations"])
                    if r_idx == 0:
                        return {
                            "crystallographic_reasoning": f"Fixed-schedule round 1 de-novo on hypothesis {h['id']}.",
                            "action": "generate_structures",
                            "hypothesis_id": h["id"],
                            "n": n_add,
                        }
                    t_s, anc_s, _ = ANNEALED_WARMSTART_SCHEDULE[min(r_idx - 1, len(ANNEALED_WARMSTART_SCHEDULE) - 1)]
                    return {
                        "crystallographic_reasoning": f"Fixed-schedule round {r_idx + 1} warm-start on hypothesis {h['id']}.",
                        "action": "generate_anchored_or_warmstart",
                        "hypothesis_id": h["id"],
                        "n": n_add,
                        "t_start": t_s,
                        "anchor_strength": anc_s,
                    }
                if not h["has_anchor_lattice"] and h["n_candidates"] > 0 and budget_left["pawley_refinements"] > 0:
                    return {
                        "crystallographic_reasoning": f"Fixed-schedule Pawley on hypothesis {h['id']}.",
                        "action": "refine_lattice_pawley",
                        "hypothesis_id": h["id"],
                        "top_k": min(4, h["n_candidates"], budget_left["pawley_refinements"]),
                    }
                n_unref = max(0, int(h["n_candidates"]) - int(h["n_refined"]))
                if n_unref > 0 and budget_left["rietveld_refinements"] > 0:
                    return {
                        "crystallographic_reasoning": f"Fixed-schedule Rietveld on hypothesis {h['id']}.",
                        "action": "refine_full_rietveld",
                        "hypothesis_id": h["id"],
                        "top_k": min(max(1, per_slot // 2), n_unref, budget_left["rietveld_refinements"]),
                    }
        if budget_left["generations"] > 0:
            return {
                "crystallographic_reasoning": "Consuming remainder generation budget uniformly.",
                "action": "generate_anchored_or_warmstart",
                "hypothesis_id": hyps[0]["id"],
                "n": budget_left["generations"],
            }
        return {"crystallographic_reasoning": "Fixed multi-round schedule complete.", "action": "finish"}


class UniformRoundRobinPolicy(FixedScheduleMultiRoundPolicy):
    """Uniform round-robin baseline across all initial hypotheses (Exp 6C)."""

    def __init__(self, n_hypotheses: int = 8, n_rounds: int = 4) -> None:
        super().__init__(n_hypotheses=n_hypotheses, n_rounds=n_rounds)


class GreedyTop1Policy(CrystallographicDiagnosticPolicy):
    """Single-hypothesis greedy policy concentrating all budget on the top-1 prior hypothesis (Exp 6C)."""

    def __init__(self, batch_per_round: int = 4) -> None:
        super().__init__(
            initial_hypotheses=1,
            batch_per_round=batch_per_round,
            enable_mutation=False,
        )

    def decide(self, state: dict, budget_left: dict) -> dict:
        hyps = sorted(state["hypotheses"], key=lambda h: -float(h["prior"]))
        restricted_state = dict(state, hypotheses=hyps[:1])
        return super().decide(restricted_state, budget_left)


V2_LLM_SYSTEM_PROMPT = """You are an expert X-ray crystallographer steering an autonomous PXRD crystal structure determination agent.
At each step you receive the structured diffraction & stereochemical diagnostic card for all hypotheses:
- `pawley_r_pos`: Stage-1 Bragg peak-position misfit (< 0.15 means unit cell and extinctions match observed peak positions).
- `extinction_violation` and `unexplained_obs_peaks_Q`: observed peaks missing from the space group's allowed reflections (high values mean overly restrictive screw/glide/centering extinctions or Z too small -> mutate to maximal subgroup or extinction variant).
- `spurious_pred_peaks_Q`: extra strong predicted peaks in silent observed windows (missing screw/glide extinction -> mutate to higher-extinction variant or supergroup).
- `best_rwp`, `best_cosine_q36`, `best_bond_strain`, `best_clash_score`: full-pattern intensity match and stereochemical validity (never finish on a high-clash false minimum!).
- `warmstart_stage`, `marginal_gain`, `stagnation_rounds`, `puct_score`: track multi-stage annealed warm-start progress.
- If `pawley_r_pos` is low but `best_rwp` is high, use `generate_anchored_or_warmstart` with annealed `t_start` (0.72 -> 0.46 -> 0.22), or `propose_symmetry_mutation` with `target_sg = current_sg` to toggle special Wyckoff sites!
Respond with a single JSON object containing "crystallographic_reasoning" and "action" from:
 {"crystallographic_reasoning": "...", "action": "generate_structures", "hypothesis_id": ID, "n": N}
 {"crystallographic_reasoning": "...", "action": "refine_lattice_pawley", "hypothesis_id": ID, "top_k": K}
 {"crystallographic_reasoning": "...", "action": "generate_anchored_or_warmstart", "hypothesis_id": ID, "n": N, "t_start": 0.46, "anchor_strength": 0.88}
 {"crystallographic_reasoning": "...", "action": "refine_full_rietveld", "hypothesis_id": ID, "top_k": K}
 {"crystallographic_reasoning": "...", "action": "propose_symmetry_mutation", "base_hypothesis_id": ID, "target_sg": SG, "target_z": Z, "reason": "..."}
 {"crystallographic_reasoning": "...", "action": "finish"}"""






class PRISMAgentController:
    """Executes the budgeted predict -> generate -> Pawley -> anchored-resample -> Rietveld closed loop."""

    def __init__(
        self,
        workbench: PRISMWorkbench,
        policy: Any | None = None,
        budget: SearchBudget | None = None,
        confidence: MultiCriteriaConfidenceModel | None = None,
    ) -> None:
        self.wb = workbench
        self.policy = policy or CrystallographicDiagnosticPolicy()
        self.budget = budget or SearchBudget()
        self.confidence = confidence or MultiCriteriaConfidenceModel()
        self.trace: list[dict] = []

    def budget_left(self) -> dict[str, int | float]:
        return {
            "generations": max(0, self.budget.generations - self.wb.generated),
            "pawley_refinements": (math.inf if self.budget.pawley_refinements is None
                                    else max(0, self.budget.pawley_refinements - self.wb.pawley_refined)),
            "rietveld_refinements": (math.inf if self.budget.rietveld_refinements is None
                                      else max(0, self.budget.rietveld_refinements - self.wb.rietveld_refined)),
        }

    def validate_proposal(
        self, proposal: dict | Any, left: dict[str, int]
    ) -> tuple[dict | None, str | None]:
        """Validate and normalize a policy proposal; reject silent no-ops and out-of-budget calls."""
        if not isinstance(proposal, dict) or "action" not in proposal:
            return None, "proposal must be a dict containing 'action'"
        kind = str(proposal.get("action", ""))
        if kind == "finish":
            return dict(proposal), None

        if kind in ("generate_structures", "generate_anchored_or_warmstart"):
            if left["generations"] <= 0:
                return None, f"{kind} requested with 0 generation budget left"
            try:
                hid = int(proposal["hypothesis_id"])
            except (KeyError, TypeError, ValueError):
                return None, f"{kind} missing valid integer 'hypothesis_id'"
            if hid not in self.wb.hypotheses:
                return None, f"hypothesis_id {hid} does not exist"
            n_req = max(1, min(int(proposal.get("n", 4)), left["generations"]))
            norm = dict(proposal)
            norm["hypothesis_id"] = hid
            norm["n"] = n_req
            if kind == "generate_anchored_or_warmstart":
                if "t_start" in norm and norm["t_start"] is not None:
                    norm["t_start"] = float(max(0.08, min(1.0, float(norm["t_start"]))))
                if "anchor_strength" in norm and norm["anchor_strength"] is not None:
                    norm["anchor_strength"] = float(max(0.0, min(1.0, float(norm["anchor_strength"]))))
            return norm, None

        if kind == "refine_lattice_pawley":
            if left["pawley_refinements"] <= 0:
                return None, "refine_lattice_pawley requested with 0 pawley budget left"
            try:
                hid = int(proposal["hypothesis_id"])
            except (KeyError, TypeError, ValueError):
                return None, "refine_lattice_pawley missing valid integer 'hypothesis_id'"
            if hid not in self.wb.hypotheses:
                return None, f"hypothesis_id {hid} does not exist"
            h_cands = [c for c in self.wb.candidates if c.hypothesis_id == hid]
            if not h_cands:
                return None, f"hypothesis_id {hid} has 0 candidates for Pawley refinement"
            norm = dict(proposal)
            norm["hypothesis_id"] = hid
            norm["top_k"] = max(1, min(int(proposal.get("top_k", 4)), len(h_cands), left["pawley_refinements"]))
            return norm, None

        if kind == "refine_full_rietveld":
            if left["rietveld_refinements"] <= 0:
                return None, "refine_full_rietveld requested with 0 rietveld budget left"
            try:
                hid = int(proposal["hypothesis_id"])
            except (KeyError, TypeError, ValueError):
                return None, "refine_full_rietveld missing valid integer 'hypothesis_id'"
            if hid not in self.wb.hypotheses:
                return None, f"hypothesis_id {hid} does not exist"
            unrefined = [
                c for c in self.wb.candidates
                if c.hypothesis_id == hid and c.rwp_refined is None
            ]
            if not unrefined:
                return None, f"hypothesis_id {hid} has no unrefined candidates left"
            norm = dict(proposal)
            norm["hypothesis_id"] = hid
            norm["top_k"] = max(1, min(int(proposal.get("top_k", 2)), len(unrefined), left["rietveld_refinements"]))
            return norm, None

        if kind == "propose_symmetry_mutation":
            try:
                bhid = int(proposal["base_hypothesis_id"])
            except (KeyError, TypeError, ValueError):
                return None, "propose_symmetry_mutation missing valid integer 'base_hypothesis_id'"
            if bhid not in self.wb.hypotheses:
                return None, f"base_hypothesis_id {bhid} does not exist"
            if self.wb.evaluation_mode in ("true_symmetry", "fixed_lattice"):
                return None, f"base_hypothesis_id {bhid} cannot mutate in mode={self.wb.evaluation_mode}"
            if self.wb.hypotheses[bhid].mode == "periodic_quotient" and not (
                self.wb.evaluation_mode == "unknown_sg" and self.wb._allow_reference_quotient()
            ):
                return None, f"base_hypothesis_id {bhid} cannot mutate periodic_quotient without unknown_sg quotient mode"
            norm = dict(proposal)
            norm["base_hypothesis_id"] = bhid
            if norm.get("target_sg") is not None:
                sg_t = int(norm["target_sg"])
                if not (1 <= sg_t <= 230):
                    return None, f"invalid target_sg={sg_t}"
                norm["target_sg"] = sg_t
            if norm.get("target_z") is not None:
                z_t = int(norm["target_z"])
                if not (1 <= z_t <= 64):
                    return None, f"invalid target_z={z_t}"
                norm["target_z"] = z_t
            return norm, None

        return None, f"unknown action '{kind}'"

    def run(self, *, top_sg: int = 8, top_z: int = 3, max_hypotheses: int = 12) -> list[Candidate]:
        self.trace.clear()
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        if not self.wb.hypotheses:
            self.wb.predict_hypotheses(top_sg=top_sg, top_z=top_z, max_hypotheses=max_hypotheses)
        fallback_policy = getattr(self.policy, "fallback", None) or CrystallographicDiagnosticPolicy()

 # None is genuinely unbounded. Explicit legacy finite budgets remain
 # accepted for compatibility; formal experiments use None for all P/R/round caps.
        rounds = itertools.count() if self.budget.max_rounds is None else range(int(self.budget.max_rounds))
        seen_no_progress = set()
        for round_idx in rounds:
            self.wb.current_round = round_idx
            state = self.wb.diagnostic_summary()
            left = self.budget_left()
            raw_proposal = self.policy.decide(state, left)
            llm_internal_fb = (
                raw_proposal.pop("_llm_internal_fallback_reason", None)
                if isinstance(raw_proposal, dict)
                else None
            )
            proposal, val_err = self.validate_proposal(raw_proposal, left)

            if proposal is None:
                if hasattr(self.policy, "record_feedback") and val_err:
                    self.policy.record_feedback(f"Round {round_idx} rejected proposal: {val_err}")
                fb_proposal = fallback_policy.decide(state, left)
                proposal, _ = self.validate_proposal(fb_proposal, left)
                if proposal is None:
                    proposal = {
                        "crystallographic_reasoning": f"Fallback after validation error ({val_err}); finishing.",
                        "action": "finish",
                    }

            kind = proposal.get("action", "finish")
            event: dict[str, Any] = {
                "round": round_idx,
                "proposal": proposal,
                "budget_before": left,
            }
            if val_err is not None:
                event["validation_fallback_reason"] = val_err
            elif llm_internal_fb is not None:
                event["llm_fallback_reason"] = llm_internal_fb

            if kind == "finish":
                self.trace.append(event)
                break
            elif kind == "generate_structures":
                hid = int(proposal["hypothesis_id"])
                n = int(proposal["n"])
                cands = self.wb.generate_structures(hid, n=n)
                event["best_rwp"] = round(min(c.rwp for c in cands), 4)
            elif kind == "refine_lattice_pawley":
                hid = int(proposal["hypothesis_id"])
                top_k = int(proposal["top_k"])
                res = self.wb.refine_lattice_pawley(hid, top_k=top_k)
                event["pawley_result"] = res
            elif kind == "generate_anchored_or_warmstart":
                hid = int(proposal["hypothesis_id"])
                n = int(proposal["n"])
                cands = self.wb.generate_anchored_or_warmstart(
                    hid,
                    n=n,
                    t_start=proposal.get("t_start"),
                    anchor_strength=proposal.get("anchor_strength"),
                )
                event["best_rwp"] = round(min(c.rwp for c in cands), 4)
            elif kind == "refine_full_rietveld":
                hid = int(proposal["hypothesis_id"])
                top_k = int(proposal["top_k"])
                unrefined = sorted(
                    [
                        c for c in self.wb.candidates
                        if c.hypothesis_id == hid and c.rwp_refined is None
                    ],
                    key=lambda c: (
                        self.confidence.raw_loss(c, self.wb)
                        if hasattr(self.confidence, "raw_loss")
                        else c.rwp,
                        c.id,
                    ),
                )[:top_k]
                if unrefined:
                    refined = self.wb.refine_full_rietveld([c.id for c in unrefined])
                    event["best_rwp_refined"] = round(min(c.rwp for c in refined), 4)
            elif kind == "propose_symmetry_mutation":
                bhid = int(proposal["base_hypothesis_id"])
                added = self.wb.propose_symmetry_mutation(
                    bhid,
                    target_sg=proposal.get("target_sg"),
                    target_z=proposal.get("target_z"),
                    reason=proposal.get("reason", ""),
                )
                event["added_hypotheses"] = [h.id for h in added]
                if not added and hasattr(self.policy, "record_feedback"):
                    self.policy.record_feedback(
                        f"Mutation from hypothesis {bhid} yielded no new distinct hypotheses."
                    )
            after = self.wb.diagnostic_summary()
            if after == state and self.budget_left() == left:
                signature = json.dumps({"state":state,"action":{k:v for k,v in proposal.items()
                    if k not in ("reason","crystallographic_reasoning")}},sort_keys=True)
                if signature in seen_no_progress:
                    event["termination_reason"] = "repeated_action_without_state_or_budget_progress"
                    self.trace.append(event)
                    break
                seen_no_progress.add(signature)
            else:
                seen_no_progress.clear()
            self.trace.append(event)

        self.wb.record_stage_snapshot("stage_4_rietveld_final")
        return self.ranked()

    def ranked(self, top: int = 20, *, use_generated_state: bool = False) -> list[Candidate]:
        """Rank candidates across all hypotheses using 36-dim cross-hypothesis supercell KDE consensus."""
        if not self.wb.candidates:
            return []
        structures: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        rwp_list: list[float] = []
        for c in self.wb.candidates:
            sample = self.wb._get_compiled_sample(c.hypothesis_id)
            atom_z = np.asarray(sample["atom_z"], dtype=np.int64)
            f_use = (
                c.frac_generated
                if (use_generated_state and c.frac_generated is not None)
                else c.frac
            )
            l_use = (
                c.lattice_generated
                if (use_generated_state and c.lattice_generated is not None)
                else c.lattice
            )
            structures.append((f_use, l_use, atom_z))
            rwp_list.append(c.rwp_generated if use_generated_state else c.rwp)

        if getattr(self.confidence, "use_consensus", True):
            rwp_pool = None if self.confidence.no_pxrd_mode else np.asarray(rwp_list, dtype=np.float64)
            cons_arr, vdw_arr = compute_cross_hypothesis_consensus(structures, rwp_pool=rwp_pool)
            for idx_c, c in enumerate(self.wb.candidates):
                c.structural_consensus = float(cons_arr[idx_c])
                c.vdw_packing_score = float(vdw_arr[idx_c])

        best_rwp = min((r for r in rwp_list if math.isfinite(r)), default=1.0)
        if hasattr(self.confidence, "score_pool_with_margin"):
            rank_scores, conf_scores = self.confidence.score_pool_with_margin(
                self.wb.candidates, self.wb, use_generated_state=use_generated_state
            )
            if not use_generated_state:
                for c, cf in zip(self.wb.candidates, conf_scores):
                    c.confidence = cf
            indexed = list(zip(rank_scores, rwp_list, self.wb.candidates))
            indexed.sort(key=lambda item: (-float(item[0]), float(item[1]), item[2].id))
            return [item[2] for item in indexed[:top]]
        scores = [
            self.confidence.score_candidate(
                c, self.wb, best_rwp, use_generated_state=use_generated_state
            )
            for c in self.wb.candidates
        ]
        if not use_generated_state:
            for c, sc in zip(self.wb.candidates, scores):
                c.confidence = sc
        indexed = list(zip(scores, rwp_list, self.wb.candidates))
        indexed.sort(key=lambda item: (-float(item[0]), float(item[1]), item[2].id))
        return [item[2] for item in indexed[:top]]


class PRISMResolutionAgent:
    """High-level autonomous closed-loop PXRD crystal structure determination agent."""

    def __init__(
        self,
        *,
        flow,
        predictor=None,
        policy: Any | None = None,
        budget: SearchBudget | None = None,
        confidence: MultiCriteriaConfidenceModel | None = None,
        device: str | torch.device = "cuda",
    ) -> None:
        self.flow = flow
        self.predictor = predictor
        self.policy = policy or CrystallographicDiagnosticPolicy()
        self.budget = budget or SearchBudget()
        self.confidence = confidence or MultiCriteriaConfidenceModel()
        self.device = device

    def resolve(
        self,
        molecules: list[Molecule],
        observation: Observation | ModelObservation | Tensor | np.ndarray,
        *,
        out_dir: str | Path | None = None,
        evaluation_mode: str = "unknown_sg",
        known_sg: int | None = None,
        fixed_lattice: np.ndarray | None = None,
        true_hypotheses: list[CrystalHypothesis] | None = None,
        enable_basin_hopping: bool = True,
        enantiopure: bool = False,
        reference_record: dict | None = None,
        allow_periodic_quotient: bool = True,
        use_calibrated_physics: bool | None = None,
        top_export: int = 8,
        seed: int = 0,
    ) -> dict[str, Any]:
        from prism.agent.runner import run_agent_on_case

        if out_dir is not None:
            return run_agent_on_case(
                flow=self.flow,
                predictor=self.predictor,
                molecules=molecules,
                observation=observation,
                out_dir=out_dir,
                budget=self.budget,
                policy=self.policy,
                confidence=self.confidence,
                evaluation_mode=evaluation_mode,
                known_sg=known_sg,
                fixed_lattice=fixed_lattice,
                true_hypotheses=true_hypotheses,
                enable_basin_hopping=enable_basin_hopping,
                enantiopure=enantiopure,
                reference_record=reference_record,
                top_export=top_export,
                seed=seed,
                device=str(self.device),
            )

        eff_calibrated = (
            isinstance(self.policy, (PRISMAdaptivePolicy, OneShotPolicy))
            or isinstance(self.confidence, CalibratedDiffractionRanker)
        ) if use_calibrated_physics is None else bool(use_calibrated_physics)
        wb = PRISMWorkbench(
            molecules,
            observation,
            flow=self.flow,
            predictor=self.predictor,
            device=self.device,
            enantiopure=enantiopure,
            reference_record=reference_record,
            evaluation_mode=evaluation_mode,
            known_sg=known_sg,
            fixed_lattice=fixed_lattice,
            true_hypotheses=true_hypotheses,
            enable_basin_hopping=enable_basin_hopping,
            seed=seed,
            allow_periodic_quotient=allow_periodic_quotient and (eff_calibrated or evaluation_mode in ("true_symmetry", "fixed_lattice")),
            use_calibrated_physics=eff_calibrated,
        )
        ctrl = PRISMAgentController(
            wb, policy=self.policy, budget=self.budget, confidence=self.confidence
        )
        ranked = ctrl.run()
        return {
            "ranked_candidates": ranked[:top_export],
            "workbench": wb,
            "controller": ctrl,
            "trace": ctrl.trace,
            "diagnostics": wb.diagnostic_summary(),
            "stage_snapshots": wb.stage_snapshots,
        }


def build_prism_agent(
    *,
    flow,
    predictor=None,
    generations: int = 256,
    enable_early_stop: bool = False,
    enable_reallocation: bool = True,
    enable_mutation: bool = True,
    enable_pawley: bool = True,
    enable_gentle_anchor: bool = True,
    enable_rietveld: bool = True,
    no_pxrd_mode: bool = False,
    device: str | torch.device = "cuda",
) -> PRISMResolutionAgent:
    """Construct a fully configured PRISM Agent instance with calibrated linear ranker."""
    policy = PRISMAdaptivePolicy(
        enable_reallocation=enable_reallocation,
        enable_mutation=enable_mutation,
        enable_pawley=enable_pawley,
        enable_gentle_anchor=enable_gentle_anchor,
        enable_rietveld=enable_rietveld,
        enable_early_stop=enable_early_stop,
    )
    ranker = CalibratedDiffractionRanker(no_pxrd_mode=no_pxrd_mode)
    return PRISMResolutionAgent(
        flow=flow,
        predictor=predictor,
        policy=policy,
        budget=SearchBudget.from_total_generations(generations),
        confidence=ranker,
        device=device,
    )
