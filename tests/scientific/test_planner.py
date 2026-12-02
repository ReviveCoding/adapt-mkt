import numpy as np

from adapt_mkt.optimization.planner import PlannerConfig, optimize_plan
from adapt_mkt.simulator.constraints import ActionConstraints, validate_action


def test_jax_planner_is_finite_and_feasible() -> None:
    shape = (2, 2)
    constraints = ActionConstraints(
        lower=np.zeros(shape),
        upper=np.full(shape, 100.0),
        period_cap=100.0,
        remaining_budget=300.0,
        equality=True,
    )
    result = optimize_plan(
        posterior_mean=np.array([[1.0, 1.4], [0.8, 1.2]]),
        posterior_covariance=np.eye(4) * 0.05,
        current_adstock=np.zeros(shape),
        previous_allocation=np.full(shape, 25.0),
        costs=np.ones(shape),
        availability=np.ones(shape, dtype=bool),
        constraints=constraints,
        decay=np.array([0.4, 0.7]),
        saturation_half=np.array([20.0, 30.0]),
        config=PlannerConfig(horizon=3, steps=8, scenarios=8, churn_weight=0.0005),
        seed=17,
    )
    assert result.converged
    assert np.isfinite(result.objective)
    for action in result.plan:
        validate_action(action, constraints)


def test_flexible_planner_has_explicit_outside_option() -> None:
    shape = (1, 2)
    constraints = ActionConstraints(
        lower=np.zeros(shape),
        upper=np.full(shape, 100.0),
        period_cap=100.0,
        remaining_budget=200.0,
        equality=False,
    )
    result = optimize_plan(
        posterior_mean=np.full(shape, 0.001),
        posterior_covariance=np.eye(2) * 1e-8,
        current_adstock=np.zeros(shape),
        previous_allocation=np.zeros(shape),
        costs=np.ones(shape),
        availability=np.ones(shape, dtype=bool),
        constraints=constraints,
        decay=np.array([0.5, 0.5]),
        saturation_half=np.array([50.0, 50.0]),
        config=PlannerConfig(
            horizon=2,
            steps=4,
            scenarios=4,
            churn_weight=0.001,
            value_per_kpi=1.0,
        ),
        seed=19,
    )
    assert result.plan[0].sum() < constraints.target


def test_selected_plan_and_expected_value_describe_the_same_iterate() -> None:
    from dataclasses import replace

    effect = np.array([[1.0, 3.0]])
    shape = effect.shape
    constraints = ActionConstraints(
        lower=np.zeros(shape),
        upper=np.ones(shape),
        period_cap=1,
        remaining_budget=1,
        equality=True,
    )
    config = PlannerConfig(
        horizon=1,
        scenarios=2,
        value_per_kpi=1.0,
        posterior_scenarios=False,
        churn_weight=0.0,
        risk_weight=0.0,
    )
    for steps in [1, 2, 9]:
        result = optimize_plan(
            effect,
            np.eye(2),
            np.zeros(shape),
            np.zeros(shape),
            np.ones(shape),
            np.ones(shape, dtype=bool),
            constraints,
            np.zeros(shape),
            np.ones(shape),
            replace(config, steps=steps),
            seed=17,
        )
        action = result.plan[0]
        expected = np.sum(effect * action / (action + 1.0))
        np.testing.assert_allclose(result.expected_value, expected, rtol=2e-6)
        np.testing.assert_allclose(result.objective, expected, rtol=2e-6)
        validate_action(action, constraints)
