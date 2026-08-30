"""Typed simulator contracts exposed to policies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from adapt_mkt.simulator.constraints import ActionConstraints

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class SimulatorConfig:
    geographies: int = 30
    channels: int = 4
    periods: int = 52
    horizon_budget: float = 1_560_000.0
    period_cap: float = 30_000.0
    value_per_kpi: float = 100.0
    observation_noise: float = 3.0
    process_noise: float = 0.025
    structural_break_probability: float = 0.25
    outcome_delay: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        return (self.geographies, self.channels)


@dataclass(frozen=True)
class ObservableState:
    """Complete policy information set; deliberately excludes truth fields."""

    period: int
    seasonal_features: FloatArray
    remaining_budget: float
    previous_allocation: FloatArray
    adstock: FloatArray
    costs: FloatArray
    availability: BoolArray
    controls: FloatArray
    demand_forecast: FloatArray
    posterior_mean: FloatArray
    posterior_covariance: FloatArray
    delayed_outcome_count: int
    constraints: ActionConstraints


@dataclass(frozen=True)
class StepObservation:
    observed_total_kpi: float | None
    baseline_kpi: float
    incremental_kpi: float
    monetary_value: float
    spend: float
    missing: bool
