"""Randomized uplift ranking, calibration, and policy-value metrics."""

from __future__ import annotations

import numpy as np


def cumulative_uplift_curve(
    score: np.ndarray, treatment: np.ndarray, outcome: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-np.asarray(score), kind="stable")
    treated = np.asarray(treatment)[order]
    observed = np.asarray(outcome)[order]
    cumulative_t = np.cumsum(treated)
    cumulative_c = np.cumsum(1 - treated)
    response_t = np.cumsum(observed * treated)
    response_c = np.cumsum(observed * (1 - treated))
    gain = response_t - response_c * cumulative_t / np.maximum(cumulative_c, 1)
    fraction = np.arange(1, score.size + 1) / score.size
    return fraction, gain


def qini_auuc(score: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> dict[str, float]:
    fraction, gain = cumulative_uplift_curve(score, treatment, outcome)
    normalized = gain / max(1, score.size)
    auuc = float(np.trapezoid(normalized, fraction))
    random_line = fraction * normalized[-1]
    qini = float(np.trapezoid(normalized - random_line, fraction))
    return {"qini": qini, "auuc": auuc}


def uplift_calibration(
    score: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    bins: int = 10,
) -> list[dict[str, float | int]]:
    quantile = np.minimum((np.argsort(np.argsort(score)) * bins) // score.size, bins - 1)
    rows: list[dict[str, float | int]] = []
    for index in range(bins):
        mask = quantile == index
        treated = mask & (treatment == 1)
        control = mask & (treatment == 0)
        observed = float(outcome[treated].mean() - outcome[control].mean())
        rows.append(
            {
                "bin": index,
                "count": int(mask.sum()),
                "predicted_uplift": float(np.mean(score[mask])),
                "observed_uplift": observed,
            }
        )
    return rows


def ipw_policy_value(
    selected: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    propensity: float,
) -> float:
    """Value of treating selected users and withholding treatment otherwise."""
    selected = np.asarray(selected, dtype=bool)
    weight = np.where(
        selected,
        treatment * outcome / propensity,
        (1 - treatment) * outcome / (1 - propensity),
    )
    return float(np.mean(weight))


def dr_policy_value(
    selected: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    propensity: float,
) -> float:
    selected = np.asarray(selected, dtype=bool)
    treated_value = mu1 + treatment * (outcome - mu1) / propensity
    control_value = mu0 + (1 - treatment) * (outcome - mu0) / (1 - propensity)
    return float(np.mean(np.where(selected, treated_value, control_value)))
