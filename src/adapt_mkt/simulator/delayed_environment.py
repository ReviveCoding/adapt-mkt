"""Development implementation for delayed feedback outside frozen protocol v2."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from adapt_mkt.belief.kalman import GaussianBelief
from adapt_mkt.simulator.constraints import ActionConstraints, validate_action
from adapt_mkt.simulator.dynamics import (
    adstock_transition,
    hill_saturation,
    incremental_kpi,
    spend_to_exposure,
)
from adapt_mkt.simulator.schema import ObservableState, SimulatorConfig, StepObservation
from adapt_mkt.simulator.world import WorldTape


@dataclass
class _PendingObservation:
    release_period: int
    design: np.ndarray
    state: ObservableState
    action: np.ndarray
    feedback: StepObservation | None


class GeoChannelEnvironment:
    """A single-policy replay over a fixed exogenous WorldTape."""

    def __init__(
        self,
        config: SimulatorConfig,
        tape: WorldTape,
        decay: np.ndarray,
        saturation_half: np.ndarray,
        prior_mean: np.ndarray | None = None,
        prior_variance: float = 0.25,
        online_update: bool = True,
        on_release: Callable[[ObservableState, np.ndarray, StepObservation], None] | None = None,
    ) -> None:
        if tape.latent_effectiveness.shape != (config.periods, *config.shape):
            raise ValueError("WorldTape shape does not match simulator configuration")
        self.config = config
        self._tape = tape
        self.decay = np.broadcast_to(np.asarray(decay, dtype=float), config.shape).copy()
        self.saturation_half = np.broadcast_to(
            np.asarray(saturation_half, dtype=float), config.shape
        ).copy()
        initial = (
            np.ones(config.shape, dtype=float)
            if prior_mean is None
            else np.asarray(prior_mean, dtype=float)
        )
        dimension = initial.size
        self.belief = GaussianBelief(
            mean=initial.reshape(-1).copy(),
            covariance=prior_variance * np.eye(dimension),
            process_variance=config.process_noise**2,
            observation_variance=config.observation_noise**2,
        )
        self.period = 0
        self.remaining_budget = config.horizon_budget
        self.adstock = np.zeros(config.shape, dtype=float)
        self.previous_allocation = np.zeros(config.shape, dtype=float)
        if config.outcome_delay < 0:
            raise ValueError("outcome_delay must be nonnegative")
        self.online_update = online_update
        self.on_release = on_release
        self.pending: list[_PendingObservation] = []
        self.total_spend = 0.0
        self.total_incremental_kpi = 0.0
        self.total_value = 0.0

    def _release_observations(self) -> None:
        matured = [item for item in self.pending if item.release_period <= self.period]
        self.pending = [item for item in self.pending if item.release_period > self.period]
        for item in matured:
            if self.online_update and item.feedback is not None:
                self.belief.update(item.design, item.feedback.incremental_kpi)
                if self.on_release is not None:
                    self.on_release(item.state, item.action, item.feedback)

    def observable_state(self, *, equality: bool = True) -> ObservableState:
        """Construct a copy-only truth-free state for the current period."""
        if self.period >= self.config.periods:
            raise RuntimeError("episode has finished")
        self._release_observations()
        costs = self._tape.costs[self.period].copy()
        availability = self._tape.availability[self.period].copy()
        target = min(self.config.period_cap, self.remaining_budget)
        upper = np.where(availability, target, 0.0)
        seasonal = np.array(
            [
                np.sin(2 * np.pi * self.period / 52.0),
                np.cos(2 * np.pi * self.period / 52.0),
                self.period / max(1, self.config.periods - 1),
            ]
        )
        controls = self._tape.controls[self.period].copy()
        forecast = 100.0 + 8.0 * seasonal[0] + 2.0 * controls[:, 0] - controls[:, 1]
        constraints = ActionConstraints(
            lower=np.zeros(self.config.shape, dtype=float),
            upper=upper,
            period_cap=self.config.period_cap,
            remaining_budget=self.remaining_budget,
            equality=equality,
        )
        return ObservableState(
            period=self.period,
            seasonal_features=seasonal,
            remaining_budget=self.remaining_budget,
            previous_allocation=self.previous_allocation.copy(),
            adstock=self.adstock.copy(),
            costs=costs,
            availability=availability,
            controls=controls,
            demand_forecast=forecast,
            posterior_mean=self.belief.mean.reshape(self.config.shape).copy(),
            posterior_covariance=self.belief.covariance.copy(),
            delayed_outcome_count=len(self.pending),
            constraints=constraints,
        )

    def step(self, action: np.ndarray, *, equality: bool = True) -> StepObservation:
        state = self.observable_state(equality=equality)
        validate_action(action, state.constraints)
        action = np.asarray(action, dtype=float)
        exposure = spend_to_exposure(action, state.costs)
        self.adstock = adstock_transition(self.adstock, exposure, self.decay)
        response = hill_saturation(self.adstock, self.saturation_half)
        truth = self._tape.latent_effectiveness[self.period]
        increment = incremental_kpi(truth, response)
        baseline = float(
            state.demand_forecast.sum()
            + self._tape.baseline_shocks[self.period]
            + self._tape.geo_shocks[self.period].sum()
        )
        observed = baseline + increment + float(self._tape.observation_noise[self.period])
        missing = bool(self._tape.missingness[self.period])
        observed_total = None if missing else observed
        spend = float(action.sum())
        # The evaluator keeps the true reward. Learners receive only the same
        # noisy increment used by the belief filter, at its release boundary.
        feedback = None
        if not missing:
            feedback = StepObservation(
                observed_total_kpi=observed,
                baseline_kpi=baseline,
                incremental_kpi=observed - baseline,
                monetary_value=(observed - baseline) * self.config.value_per_kpi,
                spend=spend,
                missing=False,
            )
        # Keep missing outcomes in the count until release as well.
        self.pending.append(
            _PendingObservation(
                release_period=self.period + self.config.outcome_delay + 1,
                design=response.reshape(-1).copy(),
                state=state,
                action=action.copy(),
                feedback=feedback,
            )
        )
        value = increment * self.config.value_per_kpi
        self.remaining_budget -= spend
        if self.remaining_budget < -1e-7:
            raise RuntimeError("negative remaining budget")
        self.remaining_budget = max(0.0, self.remaining_budget)
        self.previous_allocation = action.copy()
        self.total_spend += spend
        self.total_incremental_kpi += increment
        self.total_value += value
        self.period += 1
        return StepObservation(
            observed_total_kpi=observed_total,
            baseline_kpi=baseline,
            incremental_kpi=increment,
            monetary_value=value,
            spend=spend,
            missing=missing,
        )
