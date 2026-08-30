import numpy as np

from adapt_mkt.forecasting.metrics import forecast_metrics


def test_perfect_forecast_metrics() -> None:
    truth = np.array([1.0, 2.0, 3.0])
    result = forecast_metrics(truth, truth, truth - 1, truth + 1, truth, 0.5)
    assert result["mae"] == 0
    assert result["rmse"] == 0
    assert result["pinball_loss"] == 0
    assert result["interval_coverage"] == 1
