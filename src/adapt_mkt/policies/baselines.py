"""C0-C6 baseline allocation policies."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from adapt_mkt.optimization.planner import PlannerConfig, PlanResult, optimize_plan
from adapt_mkt.policies.base import FloatArray, Policy
from adapt_mkt.simulator.constraints import project_bounded_simplex
from adapt_mkt.simulator.schema import ObservableState, StepObservation


def _project(scores: FloatArray, state: ObservableState) -> FloatArray:
    upper = np.where(state.availability, state.constraints.upper, 0.0)
    return project_bounded_simplex(
        np.asarray(scores, dtype=np.float64),
        state.constraints.lower,
        upper,
        state.constraints.target,
        equality=state.constraints.equality,
    )


class EqualAllocation(Policy):
    name = "C0_equal"

    def _action(self, state: ObservableState, rng: np.random.Generator) -> FloatArray:
        del rng
        return _project(np.ones_like(state.costs), state)


class TrailingEfficiency(Policy):
    name = "C1_trailing_efficiency"

    def __init__(self, smoothing: float = 1.0) -> None:
        self.smoothing = smoothing
        self.numerator: FloatArray | None = None
        self.denominator: FloatArray | None = None

    def reset(self) -> None:
        self.numerator = None
        self.denominator = None

    def _action(self, state: ObservableState, rng: np.random.Generator) -> FloatArray:
        del rng
        if self.numerator is None or self.denominator is None:
            score = np.ones_like(state.costs)
        else:
            score = (self.numerator + self.smoothing) / (self.denominator + self.smoothing)
        return _project(score * state.constraints.target, state)

    def observe(
        self, state: ObservableState, action: FloatArray, observation: StepObservation
    ) -> None:
        if observation.missing:
            return
        if self.numerator is None or self.denominator is None:
            self.numerator = np.zeros_like(action)
            self.denominator = np.zeros_like(action)
        assert self.numerator is not None and self.denominator is not None
        weights = action / max(float(action.sum()), 1e-12)
        self.numerator += weights * observation.incremental_kpi
        self.denominator += action


class MyopicGreedy(Policy):
    name = "C2_myopic_greedy"

    def _action(self, state: ObservableState, rng: np.random.Generator) -> FloatArray:
        del rng
        score = np.maximum(state.posterior_mean, 0.0) / state.costs
        return _project(score * state.constraints.target, state)


class LinUCBAllocation(Policy):
    name = "C3_linucb"

    def __init__(self, alpha: float = 1.0, regularization: float = 1.0) -> None:
        self.alpha = alpha
        self.regularization = regularization
        self.gram: FloatArray | None = None
        self.response: FloatArray | None = None

    def reset(self) -> None:
        self.gram = None
        self.response = None

    @staticmethod
    def _features(state: ObservableState) -> FloatArray:
        mean = state.posterior_mean.reshape(-1)
        cost = state.costs.reshape(-1)
        adstock = state.adstock.reshape(-1)
        return np.column_stack((np.ones(mean.size), mean, 1.0 / cost, adstock))

    def _action(self, state: ObservableState, rng: np.random.Generator) -> FloatArray:
        del rng
        features = self._features(state)
        width = features.shape[1]
        if self.gram is None:
            self.gram = self.regularization * np.eye(width)
            self.response = np.zeros(width)
        assert self.response is not None
        inverse = np.linalg.inv(self.gram)
        theta = inverse @ self.response
        uncertainty = np.sqrt(np.einsum("ij,jk,ik->i", features, inverse, features))
        score = features @ theta + self.alpha * uncertainty
        return _project(
            np.maximum(score, 0).reshape(state.costs.shape) * state.constraints.target, state
        )

    def observe(
        self, state: ObservableState, action: FloatArray, observation: StepObservation
    ) -> None:
        if observation.missing or self.gram is None or self.response is None:
            return
        features = self._features(state)
        weights = action.reshape(-1) / max(float(action.sum()), 1e-12)
        design = weights @ features
        reward_per_dollar = observation.incremental_kpi / max(float(action.sum()), 1e-12)
        self.gram += np.outer(design, design)
        self.response += design * reward_per_dollar


class ThompsonAllocation(Policy):
    name = "C4_thompson"

    def _action(self, state: ObservableState, rng: np.random.Generator) -> FloatArray:
        sample = rng.multivariate_normal(
            state.posterior_mean.reshape(-1), state.posterior_covariance
        ).reshape(state.posterior_mean.shape)
        score = np.maximum(sample, 0.0) / state.costs
        return _project(score * state.constraints.target, state)


class _MPCPolicy(Policy):
    def __init__(
        self,
        planner_config: PlannerConfig,
        decay: FloatArray,
        saturation_half: FloatArray,
    ) -> None:
        self.planner_config = planner_config
        self.decay = decay
        self.saturation_half = saturation_half
        self.plan_history: list[PlanResult] = []

    def _action(self, state: ObservableState, rng: np.random.Generator) -> FloatArray:
        seed = int(rng.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32))
        result = optimize_plan(
            state.posterior_mean,
            state.posterior_covariance,
            state.adstock,
            state.previous_allocation,
            state.costs,
            state.availability,
            state.constraints,
            self.decay,
            self.saturation_half,
            self.planner_config,
            seed,
        )
        self.plan_history.append(result)
        return np.asarray(result.plan[0], dtype=np.float64)

    def reset(self) -> None:
        self.plan_history.clear()


class CertaintyEquivalentMPC(_MPCPolicy):
    name = "C5_certainty_equivalent_mpc"

    def __init__(
        self, planner_config: PlannerConfig, decay: FloatArray, saturation_half: FloatArray
    ) -> None:
        super().__init__(
            replace(planner_config, posterior_scenarios=False, risk_weight=0.0),
            decay,
            saturation_half,
        )


class RiskNeutralStochasticMPC(_MPCPolicy):
    name = "C6_risk_neutral_stochastic_mpc"

    def __init__(
        self, planner_config: PlannerConfig, decay: FloatArray, saturation_half: FloatArray
    ) -> None:
        super().__init__(replace(planner_config, risk_weight=0.0), decay, saturation_half)
