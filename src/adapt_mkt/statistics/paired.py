"""Paired confidence intervals, permutation tests, and Holm adjustment."""

from __future__ import annotations

import numpy as np


def paired_bootstrap(
    treatment: np.ndarray,
    baseline: np.ndarray,
    *,
    confidence: float = 0.95,
    repetitions: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    differences = np.asarray(treatment, dtype=float) - np.asarray(baseline, dtype=float)
    if differences.ndim != 1 or differences.size < 2:
        raise ValueError("paired inference requires at least two seed-level contrasts")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, differences.size, size=(repetitions, differences.size))
    boot = differences[indices].mean(axis=1)
    tail = (1 - confidence) / 2
    estimate = float(differences.mean())
    standardizer = np.std(differences, ddof=1)
    return {
        "estimate": estimate,
        "ci_lower": float(np.quantile(boot, tail)),
        "ci_upper": float(np.quantile(boot, 1 - tail)),
        "standardized_effect": float(estimate / standardizer if standardizer > 0 else np.inf),
    }


def paired_sign_flip_pvalue(differences: np.ndarray) -> float:
    """Exact two-sided randomization p-value for at most 20 pairs."""
    differences = np.asarray(differences, dtype=float)
    if differences.size > 20:
        raise ValueError("exact sign-flip enumeration is limited to 20 pairs")
    observed = abs(float(differences.mean()))
    statistics = []
    for bits in range(1 << differences.size):
        signs = np.array([1 if bits & (1 << index) else -1 for index in range(differences.size)])
        statistics.append(abs(float(np.mean(signs * differences))))
    return float(np.mean(np.asarray(statistics) >= observed - 1e-15))


def holm_adjust(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()
