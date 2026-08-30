import numpy as np

from adapt_mkt.belief.kalman import GaussianBelief, design_diagnostics


def test_filter_covariance_stays_symmetric_positive() -> None:
    belief = GaussianBelief(np.zeros(2), np.eye(2), 0.01, 0.1)
    belief.update(np.array([1.0, 0.5]), 2.0)
    np.testing.assert_allclose(belief.covariance, belief.covariance.T, atol=1e-12)
    assert np.linalg.eigvalsh(belief.covariance).min() > 0


def test_design_diagnostics_detect_collinearity() -> None:
    adequate = design_diagnostics(np.eye(2))
    weak = design_diagnostics(np.array([[1.0, 1.0], [2.0, 2.0]]))
    assert adequate["rank"] == 2
    assert weak["rank"] == 1
    assert weak["condition_number"] == float("inf")
