"""Differentiable posterior-scenario trajectory optimization using JAX."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from adapt_mkt.protocol_v2.covariance import (
    CovarianceConfig,
    sample_multivariate_normal,
)
from adapt_mkt.simulator.constraints import ActionConstraints, project_bounded_simplex

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PlannerConfig:
    horizon: int = 4
    steps: int = 80
    learning_rate: float = 0.08
    scenarios: int = 32
    risk_alpha: float = 0.2
    risk_weight: float = 0.15
    churn_weight: float = 0.01
    value_per_kpi: float = 100.0
    spend_penalty_per_dollar: float = 0.0
    dynamic_transition: bool = True
    posterior_scenarios: bool = True
    covariance_config: CovarianceConfig = field(default_factory=CovarianceConfig)


@dataclass(frozen=True)
class PlanResult:
    plan: FloatArray
    objective: float
    expected_value: float
    lower_tail_cvar: float
    churn: float
    iterations: int
    converged: bool
    projection_loss: float
    covariance_diagnostics: dict[str, object] | None
    optimization_seed: int


@cache
def _compiled_value_and_grad(
    horizon: int,
    shape: tuple[int, ...],
    scenarios: int,
    risk_alpha: float,
    risk_weight: float,
    churn_weight: float,
    value_per_kpi: float,
    spend_penalty_per_dollar: float,
    dynamic_transition: bool,
    equality: bool,
) -> Any:
    """Cache the compiled objective by static shape and scientific toggles."""
    import jax
    import jax.numpy as jnp

    cells = int(np.prod(shape))
    tail_count = max(1, int(np.ceil(risk_alpha * scenarios)))

    def loss(
        raw: jax.Array,
        draws: jax.Array,
        initial_adstock: jax.Array,
        previous: jax.Array,
        costs: jax.Array,
        mask: jax.Array,
        decay: jax.Array,
        half: jax.Array,
        period_targets: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
        masked = jnp.where(mask, raw, -1e9)
        flattened = masked.reshape(horizon, cells)
        if equality:
            weights = jax.nn.softmax(flattened, axis=1)
        else:
            with_outside = jnp.concatenate((flattened, jnp.zeros((horizon, 1))), axis=1)
            weights = jax.nn.softmax(with_outside, axis=1)[:, :-1]
        plan = (weights * period_targets[:, None]).reshape((horizon, *shape))

        def scenario_value(effect: jax.Array) -> jax.Array:
            def transition(
                adstock: jax.Array, inputs: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array]:
                spend, cost = inputs
                exposure = spend / cost
                next_adstock = jnp.where(dynamic_transition, decay * adstock + exposure, exposure)
                response = next_adstock / (next_adstock + half)
                return next_adstock, jnp.sum(effect * response)

            _, rewards = jax.lax.scan(transition, initial_adstock, (plan, costs))
            return value_per_kpi * jnp.sum(rewards)

        values = jax.vmap(scenario_value)(draws)
        expected = jnp.mean(values)
        cvar = jnp.mean(jnp.sort(values)[:tail_count])
        path = jnp.concatenate((previous[None, :, :], plan), axis=0)
        churn = jnp.sum(jnp.abs(jnp.diff(path, axis=0)))
        spend_penalty = spend_penalty_per_dollar * jnp.sum(plan)
        objective = (
            expected - risk_weight * (expected - cvar) - churn_weight * churn - spend_penalty
        )
        return -objective, (expected, cvar, churn)

    return jax.jit(jax.value_and_grad(loss, has_aux=True))


def optimize_plan(
    posterior_mean: FloatArray,
    posterior_covariance: FloatArray,
    current_adstock: FloatArray,
    previous_allocation: FloatArray,
    costs: FloatArray,
    availability: NDArray[np.bool_],
    constraints: ActionConstraints,
    decay: FloatArray,
    saturation_half: FloatArray,
    config: PlannerConfig,
    seed: int,
) -> PlanResult:
    """Optimize a receding-horizon plan using projected Adam and JAX gradients.

    Posterior scenario draws are fixed for the optimization call. Separate caller
    seeds must be used for out-of-sample scenario evaluation.
    """
    import jax
    import jax.numpy as jnp

    shape = posterior_mean.shape
    cells = posterior_mean.size
    horizon = config.horizon
    mean_flat = np.asarray(posterior_mean, dtype=np.float64).reshape(-1)
    covariance = np.asarray(posterior_covariance, dtype=np.float64)
    covariance_diagnostics: dict[str, object] | None = None
    if config.posterior_scenarios:
        draws, diagnostics = sample_multivariate_normal(
            mean_flat,
            covariance,
            size=config.scenarios,
            seed=seed,
            config=config.covariance_config,
        )
        covariance_diagnostics = diagnostics.to_dict()
    else:
        draws = np.repeat(mean_flat[None, :], config.scenarios, axis=0)
    draws = np.clip(draws, 0.001, None).reshape(config.scenarios, *shape)
    remaining = constraints.remaining_budget
    period_targets = np.zeros(horizon, dtype=np.float64)
    for period in range(horizon):
        period_targets[period] = min(constraints.period_cap, remaining)
        remaining -= period_targets[period]
    mask = np.asarray(availability, dtype=bool)
    logits = np.where(mask, np.log(np.maximum(mean_flat.reshape(shape), 1e-3)), -20.0)
    parameters = np.repeat(logits[None, :, :], horizon, axis=0)
    costs_h = np.broadcast_to(np.asarray(costs, dtype=np.float64), (horizon, *shape))
    mask_h = np.broadcast_to(mask, (horizon, *shape))

    jdraws = jnp.asarray(draws, dtype=jnp.float32)
    jadstock = jnp.asarray(current_adstock, dtype=jnp.float32)
    jprevious = jnp.asarray(previous_allocation, dtype=jnp.float32)
    jcosts = jnp.asarray(costs_h, dtype=jnp.float32)
    jmask = jnp.asarray(mask_h)
    jdecay = jnp.asarray(decay, dtype=jnp.float32)
    jhalf = jnp.asarray(saturation_half, dtype=jnp.float32)

    value_and_grad = _compiled_value_and_grad(
        horizon,
        shape,
        config.scenarios,
        config.risk_alpha,
        config.risk_weight,
        config.churn_weight,
        config.value_per_kpi,
        config.spend_penalty_per_dollar,
        config.dynamic_transition,
        constraints.equality,
    )
    raw = jnp.asarray(parameters, dtype=jnp.float32)
    first_moment = jnp.zeros_like(raw)
    second_moment = jnp.zeros_like(raw)
    best_raw = raw
    best_loss = float("inf")
    best_aux: tuple[float, float, float] = (0.0, 0.0, 0.0)
    for step in range(1, config.steps + 1):
        (current_loss, aux), gradient = value_and_grad(
            raw,
            jdraws,
            jadstock,
            jprevious,
            jcosts,
            jmask,
            jdecay,
            jhalf,
            jnp.asarray(period_targets, dtype=jnp.float32),
        )
        if not bool(jnp.isfinite(current_loss)) or not bool(jnp.all(jnp.isfinite(gradient))):
            raise FloatingPointError("planner encountered NaN or Inf")
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * jnp.square(gradient)
        corrected_m = first_moment / (1.0 - 0.9**step)
        corrected_v = second_moment / (1.0 - 0.999**step)
        raw = raw - config.learning_rate * corrected_m / (jnp.sqrt(corrected_v) + 1e-8)
        scalar_loss = float(current_loss.block_until_ready())
        if scalar_loss < best_loss:
            best_loss = scalar_loss
            best_raw = raw
            best_aux = (float(aux[0]), float(aux[1]), float(aux[2]))
    masked = jnp.where(jmask, best_raw, -1e9).reshape(horizon, cells)
    if constraints.equality:
        weights = jax.nn.softmax(masked, axis=1)
    else:
        with_outside = jnp.concatenate((masked, jnp.zeros((horizon, 1))), axis=1)
        weights = jax.nn.softmax(with_outside, axis=1)[:, :-1]
    raw_plan = np.asarray(
        (weights * jnp.asarray(period_targets)[:, None]).reshape((horizon, *shape))
    )
    projected = np.empty_like(raw_plan, dtype=np.float64)
    for period in range(horizon):
        projected[period] = project_bounded_simplex(
            raw_plan[period],
            constraints.lower,
            np.where(mask, constraints.upper, 0.0),
            float(period_targets[period]),
            equality=constraints.equality,
        )
    projection_loss = float(np.linalg.norm(projected - raw_plan))
    expected, cvar, churn = best_aux
    return PlanResult(
        plan=projected,
        objective=-best_loss,
        expected_value=expected,
        lower_tail_cvar=cvar,
        churn=churn,
        iterations=config.steps,
        converged=np.isfinite(best_loss),
        projection_loss=projection_loss,
        covariance_diagnostics=covariance_diagnostics,
        optimization_seed=seed,
    )
