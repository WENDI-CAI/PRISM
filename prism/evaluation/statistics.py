"""Nonparametric cluster bootstrap and exact paired McNemar statistical tests."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import binomtest


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[str | int] | None = None,
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    stat: str = "mean",
) -> dict[str, float]:
    """Compute percentile bootstrap confidence interval with optional cluster resampling.

 Parameters
 ----------
 values:
 Per-target metric values (e.g., binary solved indicators or packing RMSDs).
 clusters:
 Cluster labels (e.g., crystal family IDs or publication DOIs). When None,
 each observation forms its own singleton cluster.
 n_resamples:
 Number of bootstrap resamples (default 2,000 as in the manuscript).
 alpha:
 Significance level (0.05 yields a 95% confidence interval).
 seed:
 Random seed for deterministic resampling.
 stat:
 Aggregation function: ``"mean"`` or ``"median"``.
 """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    agg = np.mean if stat == "mean" else np.median
    est = float(agg(arr))

    if clusters is None:
        groups = [arr[i : i + 1] for i in range(arr.size)]
    else:
        by_c: dict[object, list[float]] = {}
        for v, c in zip(arr.tolist(), clusters):
            by_c.setdefault(c, []).append(v)
        groups = [np.asarray(vs, dtype=np.float64) for vs in by_c.values()]

    n_c = len(groups)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=np.float64)
    if stat == "mean":
        sums = np.array([g.sum() for g in groups], dtype=np.float64)
        lens = np.array([g.size for g in groups], dtype=np.float64)
        idx = rng.integers(0, n_c, size=(n_resamples, n_c))
        boot = sums[idx].sum(axis=1) / lens[idx].sum(axis=1)
    else:
        for b in range(n_resamples):
            idx = rng.integers(0, n_c, size=n_c)
            sample = np.concatenate([groups[i] for i in idx])
            boot[b] = float(np.median(sample))

    lo, hi = np.percentile(boot, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "estimate": est,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": int(arr.size),
        "n_clusters": int(n_c),
    }


def exact_mcnemar_test(a_solved: Sequence[bool], b_solved: Sequence[bool]) -> dict[str, float | int]:
    """Exact two-sided McNemar test comparing two paired binary solve-rate vectors."""
    a = np.asarray(a_solved, dtype=bool)
    b = np.asarray(b_solved, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("Paired boolean arrays must have identical length.")
    wins_a = int(np.sum(a & ~b))
    wins_b = int(np.sum(~a & b))
    discordant = wins_a + wins_b
    p_value = 1.0 if discordant == 0 else float(binomtest(wins_a, discordant, 0.5, alternative="two-sided").pvalue)
    return {
        "n": int(a.size),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "diff_pp": float(100.0 * (a.mean() - b.mean())),
        "p_value": p_value,
    }
