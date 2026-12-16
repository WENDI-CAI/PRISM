"""Core unit tests for PRISM modules, physics, closed-loop ranker, and statistics."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch


def test_imports_clean():
    import prism
    from prism.agent import (
        CalibratedDiffractionRanker,
        OneShotPolicy,
        PRISMAdaptivePolicy,
        PRISMHighBudgetPolicy,
        SOHNCKE,
    )
    from prism.evaluation import cluster_bootstrap_ci, exact_mcnemar_test
    from prism.simulation.contracts import GridSpec
    from prism.simulation.diffraction_metrics import prepare_obs_profile
    from prism.simulation.orbit_dit_adapter import PXRDStandardOrbitDiT
    from prism.simulation.pattern_encoder import PatternEncoder
    from prism.symmetry import (
        ChemistryOnlySymmetryConfig,
        ChemistryOnlySymmetryPredictor,
        SymmetryWyckoffConfig,
        SymmetryWyckoffPredictor,
    )

    assert len(SOHNCKE) == 65
    assert GridSpec().n_bins == 8192
    assert prism.load_symmetry_predictor is not None


def test_pattern_encoder_forward():
    from prism.simulation.pattern_encoder import PatternEncoder

    enc = PatternEncoder(d_pattern=128, d_cond=128, layers=1, heads=4, ffn=256)
    x = torch.zeros(2, 7, 8192)
    x[:, 1, :] = 1.0
    x[:, 3, :] = 1.0
    cond = torch.zeros(2, 128)
    out = enc(x, cond)
    assert out.shape == (2, 256, 128)
    assert torch.isfinite(out).all()


def test_obs_profile_and_ranker():
    from prism.agent.policy import CalibratedDiffractionRanker
    from prism.simulation.contracts import GridSpec
    from prism.simulation.diffraction_metrics import prepare_obs_profile

    grid = GridSpec()
    q = grid.centers(device="cpu", dtype=torch.float32)
    peak = torch.exp(-0.5 * ((q - 1.5) / 0.01) ** 2) + 0.05
    obs_asinh = torch.arcsinh(peak / 0.1)
    valid = torch.ones_like(obs_asinh)
    prof = prepare_obs_profile(obs_asinh, valid, grid=grid)
    assert prof["obs_lin_bg"].shape == (8192,)
    assert not prof["no_info"]

    from prism.agent.hypotheses import CrystalHypothesis
    hyp = CrystalHypothesis(sg=14, z=4, placements=(), prior=0.5, mode="molecular_0d")
    wb = SimpleNamespace(hypotheses=[hyp], obs_profile=prof, pred_volume_A3=500.0, log_vpa=None)
    good = SimpleNamespace(
        hypothesis_id=0,
        rwp_linear_generated=0.25,
        rwp_linear_refined=None,
        cosine_linear_generated=0.92,
        cosine_linear_refined=None,
        rwp_generated=0.22,
        rwp_refined=None,
        cosine_generated=0.93,
        cosine_refined=None,
        rwp_broad_sqrt_generated=0.18,
        rwp_broad_sqrt_refined=None,
        rwp_broad_lin_generated=0.20,
        rwp_broad_lin_refined=None,
        rwp_asinh_bg_generated=0.20,
        rwp_asinh_bg_refined=None,
        rwp_lin_bg_generated=0.25,
        rwp_lin_bg_refined=None,
        low_q_recall_generated=0.95,
        low_q_recall_refined=None,
        abn_bond_rate_generated=0.0,
        bond_strain_generated=0.01,
        bond_strain=0.01,
        clash_score_generated=0.0,
        clash_score=0.0,
        lattice=np.diag([8.0, 8.0, 8.0]),
        lattice_generated=np.diag([8.0, 8.0, 8.0]),
        extra={},
    )
    bad = SimpleNamespace(
        **{
            **good.__dict__,
            "rwp_asinh_bg_generated": 0.70,
            "rwp_lin_bg_generated": 0.75,
            "rwp_broad_sqrt_generated": 0.65,
            "cosine_linear_generated": 0.35,
            "low_q_recall_generated": 0.40,
        }
    )
    ranker = CalibratedDiffractionRanker()
    assert ranker.raw_loss(good, wb, use_generated_state=True) < ranker.raw_loss(bad, wb, use_generated_state=True)


def test_algebraic_rescue_mutations():
    from prism.agent.diagnostics import suggest_spacegroup_mutations

    muts = suggest_spacegroup_mutations(14, regime="extinction_conflict")
    assert isinstance(muts, list) and len(muts) > 0
    assert all(1 <= int(sg) <= 230 and int(sg) != 14 for sg, _ in muts)


def test_statistics_bootstrap_and_mcnemar():
    from prism.evaluation.statistics import cluster_bootstrap_ci, exact_mcnemar_test

    vals = [1, 1, 0, 1, 0, 1, 1, 0, 1, 1]
    clusters = ["d1", "d1", "d2", "d3", "d3", "d4", "d5", "d6", "d7", "d8"]
    ci = cluster_bootstrap_ci(vals, clusters, n_resamples=500, seed=0)
    assert abs(ci["estimate"] - 0.7) < 1e-12
    assert 0.0 <= ci["ci_low"] <= ci["estimate"] <= ci["ci_high"] <= 1.0

    mc = exact_mcnemar_test([True] * 8 + [False] * 2, [True] * 2 + [False] * 8)
    assert mc["wins_a"] == 6 and mc["wins_b"] == 0
    assert mc["p_value"] < 0.05
