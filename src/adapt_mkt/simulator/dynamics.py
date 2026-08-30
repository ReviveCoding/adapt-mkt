"""Response dynamics shared by simulation and planning."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def spend_to_exposure(spend: FloatArray, cost: FloatArray) -> FloatArray:
    """Map money to exposure units, rejecting nonpositive costs."""
    spend = np.asarray(spend, dtype=np.float64)
    cost = np.asarray(cost, dtype=np.float64)
    if np.any(spend < 0) or np.any(cost <= 0):
        raise ValueError("spend must be nonnegative and costs strictly positive")
    return spend / cost


def adstock_transition(previous: FloatArray, exposure: FloatArray, decay: FloatArray) -> FloatArray:
    """Geometric carryover: ``next = decay * previous + exposure``."""
    previous = np.asarray(previous, dtype=np.float64)
    exposure = np.asarray(exposure, dtype=np.float64)
    decay = np.asarray(decay, dtype=np.float64)
    if np.any((decay < 0) | (decay >= 1)):
        raise ValueError("adstock decay must lie in [0, 1)")
    return decay * previous + exposure


def hill_saturation(adstock: FloatArray, half: FloatArray, slope: float = 1.0) -> FloatArray:
    """Bounded Hill response in [0, 1], with response 0.5 at ``adstock=half``."""
    adstock = np.asarray(adstock, dtype=np.float64)
    half = np.asarray(half, dtype=np.float64)
    if np.any(adstock < 0) or np.any(half <= 0) or slope <= 0:
        raise ValueError("adstock must be nonnegative; half and slope must be positive")
    powered = np.power(adstock, slope)
    return np.asarray(powered / (powered + np.power(half, slope)), dtype=np.float64)


def incremental_kpi(effectiveness: FloatArray, saturated_exposure: FloatArray) -> float:
    """Aggregate heterogeneous incremental response in KPI units."""
    effectiveness = np.asarray(effectiveness, dtype=np.float64)
    saturated_exposure = np.asarray(saturated_exposure, dtype=np.float64)
    if effectiveness.shape != saturated_exposure.shape:
        raise ValueError("effectiveness and response must have identical shapes")
    return float(np.sum(effectiveness * saturated_exposure))
