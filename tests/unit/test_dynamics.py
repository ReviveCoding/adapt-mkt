import numpy as np
import pytest

from adapt_mkt.simulator.dynamics import (
    adstock_transition,
    hill_saturation,
    spend_to_exposure,
)


def test_spend_to_exposure_units() -> None:
    np.testing.assert_allclose(
        spend_to_exposure(np.array([100.0, 60.0]), np.array([2.0, 3.0])),
        [50.0, 20.0],
    )


def test_adstock_limits_and_recurrence() -> None:
    previous = np.array([10.0, 10.0])
    np.testing.assert_allclose(adstock_transition(previous, np.zeros(2), np.zeros(2)), 0.0)
    np.testing.assert_allclose(
        adstock_transition(previous, np.ones(2), np.array([0.5, 0.9])),
        [6.0, 10.0],
    )
    with pytest.raises(ValueError):
        adstock_transition(previous, np.ones(2), np.ones(2))


def test_hill_saturation_limits_monotonicity_and_half() -> None:
    exposure = np.array([0.0, 1.0, 10.0, 100.0, 1e12])
    response = hill_saturation(exposure, np.full(5, 10.0))
    assert response[0] == 0.0
    assert response[2] == pytest.approx(0.5)
    assert response[-1] == pytest.approx(1.0, abs=1e-10)
    assert np.all(np.diff(response) > 0)
