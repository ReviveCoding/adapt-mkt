"""Compiled planner for new experiments using the frozen protocol-v2 objective."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from adapt_mkt.optimization.planner import (
    FloatArray,
    PlannerConfig,
    PlanResult,
    _compiled_value_and_grad,
)
from adapt_mkt.protocol_v2.covariance import sample_multivariate_normal
from adapt_mkt.simulator.constraints import ActionConstraints, project_bounded_simplex


@cache
def _compiled_adam(value_and_grad: Any, steps: int, learning_rate: float) -> Any:
    """Keep the Adam trajectory and the best *evaluated* iterate on the device."""
    import jax
    import jax.numpy as jnp

    def solve(raw: Any, *objective_args: Any) -> tuple[Any, ...]:
        zeros = jnp.zeros_like(raw)
        init = (
            raw,
            zeros,
            zeros,
            raw,
            jnp.asarray(jnp.inf, raw.dtype),
            jnp.zeros(3, raw.dtype),
            jnp.asarray(True),
        )

        def advance(i: Any, state: tuple[Any, ...]) -> tuple[Any, ...]:
            current, m, v, best, best_loss, best_aux, finite = state
            (loss, aux), gradient = value_and_grad(current, *objective_args)
            better = loss < best_loss
            best = jnp.where(better, current, best)
            best_loss = jnp.where(better, loss, best_loss)
            best_aux = jnp.where(better, jnp.stack(aux), best_aux)
            finite = finite & jnp.isfinite(loss) & jnp.all(jnp.isfinite(gradient))
            m = 0.9 * m + 0.1 * gradient
            v = 0.999 * v + 0.001 * jnp.square(gradient)
            corrected_m = m / (1.0 - 0.9 ** (i + 1))
            corrected_v = v / (1.0 - 0.999 ** (i + 1))
            updated = current - learning_rate * corrected_m / (jnp.sqrt(corrected_v) + 1e-8)
            return updated, m, v, best, best_loss, best_aux, finite

        _, _, _, best, best_loss, best_aux, finite = jax.lax.fori_loop(0, steps, advance, init)
        return best, best_loss, best_aux, finite

    return jax.jit(solve)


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

    Objective and diagnostics describe the selected pre-projection iterate.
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
    jtargets = jnp.asarray(period_targets, dtype=jnp.float32)
    optimize = _compiled_adam(value_and_grad, config.steps, config.learning_rate)
    best_raw, loss, aux, finite = optimize(
        raw, jdraws, jadstock, jprevious, jcosts, jmask, jdecay, jhalf, jtargets
    )
    if not bool(finite):
        raise FloatingPointError("planner encountered NaN or Inf")
    best_loss = float(loss)
    best_aux = tuple(float(value) for value in aux)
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
