"""BSSA objective definitions with explicit lower-tail sign conventions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ObjectiveTerms:
    """Objective terms, all expressed in monetary-value units."""

    expected_value: float
    lower_tail_cvar: float
    downside_penalty: float
    churn_penalty: float
    objective: float


def lower_tail_cvar(values: FloatArray, alpha: float) -> float:
    """Mean of the worst ``alpha`` fraction for a value-maximization problem."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0 or not 0 < alpha <= 1:
        raise ValueError("values must be nonempty and alpha must lie in (0, 1]")
    if np.any(~np.isfinite(values)):
        raise ValueError("values contain NaN or Inf")
    count = max(1, math.ceil(alpha * values.size))
    return float(np.mean(np.partition(values, count - 1)[:count]))


def objective_decomposition(
    scenario_values: FloatArray,
    plan: FloatArray,
    previous_allocation: FloatArray,
    *,
    risk_alpha: float,
    risk_weight: float,
    churn_weight: float,
) -> ObjectiveTerms:
    """Compute ``E[V] - risk_weight*(E[V]-CVaR_low) - churn_weight*turnover``."""
    if risk_weight < 0 or churn_weight < 0:
        raise ValueError("penalty weights must be nonnegative")
    values = np.asarray(scenario_values, dtype=np.float64)
    plan = np.asarray(plan, dtype=np.float64)
    previous = np.asarray(previous_allocation, dtype=np.float64)
    expected = float(values.mean())
    cvar = lower_tail_cvar(values, risk_alpha)
    downside = risk_weight * (expected - cvar)
    first = np.expand_dims(previous, axis=0)
    churn = churn_weight * float(
        np.abs(np.diff(np.concatenate([first, plan], axis=0), axis=0)).sum()
    )
    return ObjectiveTerms(expected, cvar, downside, churn, expected - downside - churn)
