import numpy as np
import pytest

from adapt_mkt.simulator.constraints import (
    ActionConstraints,
    project_bounded_simplex,
    validate_action,
)


def test_equality_projection_box_and_budget() -> None:
    result = project_bounded_simplex(
        np.array([10.0, -2.0, 3.0]),
        np.zeros(3),
        np.array([4.0, 4.0, 4.0]),
        7.0,
    )
    assert result.sum() == pytest.approx(7.0, abs=1e-8)
    assert np.all((result >= 0) & (result <= 4))


def test_inequality_projection_retains_feasible_no_spend() -> None:
    proposal = np.array([1.0, 0.0])
    result = project_bounded_simplex(proposal, np.zeros(2), np.ones(2) * 10, 5.0, equality=False)
    np.testing.assert_array_equal(result, proposal)


def test_action_validation_rejects_under_spend_in_fixed_budget() -> None:
    constraints = ActionConstraints(np.zeros(2), np.ones(2) * 10, 5.0, 5.0, equality=True)
    with pytest.raises(ValueError, match="required"):
        validate_action(np.array([1.0, 1.0]), constraints)
