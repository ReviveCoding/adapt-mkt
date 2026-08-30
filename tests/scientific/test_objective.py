import numpy as np
import pytest

from adapt_mkt.optimization.objective import lower_tail_cvar, objective_decomposition


def test_lower_tail_cvar_selects_worst_values() -> None:
    assert lower_tail_cvar(np.array([100.0, 80.0, -20.0, 60.0]), 0.25) == -20.0


def test_cvar_sign_penalizes_worse_downside() -> None:
    plan = np.array([[[1.0, 1.0]]])
    previous = np.array([[1.0, 1.0]])
    safe = objective_decomposition(
        np.array([10.0, 10.0, 10.0, 10.0]),
        plan,
        previous,
        risk_alpha=0.25,
        risk_weight=0.5,
        churn_weight=0.0,
    )
    risky = objective_decomposition(
        np.array([-20.0, 20.0, 20.0, 20.0]),
        plan,
        previous,
        risk_alpha=0.25,
        risk_weight=0.5,
        churn_weight=0.0,
    )
    assert risky.expected_value == pytest.approx(safe.expected_value)
    assert risky.objective < safe.objective
    assert risky.downside_penalty > 0
