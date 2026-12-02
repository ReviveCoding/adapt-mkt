import numpy as np

from adapt_mkt.optimization.compiled_planner import optimize_plan
from adapt_mkt.optimization.planner import PlannerConfig
from adapt_mkt.simulator.constraints import ActionConstraints, validate_action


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
