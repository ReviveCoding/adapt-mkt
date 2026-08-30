"""Point, quantile, and interval forecast metrics."""

from __future__ import annotations

import numpy as np


def forecast_metrics(
    truth: np.ndarray,
    point: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    quantile_prediction: np.ndarray,
    quantile: float,
) -> dict[str, float]:
    truth, point = np.asarray(truth), np.asarray(point)
    residual = truth - point
    quantile_residual = truth - np.asarray(quantile_prediction)
    pinball = np.maximum(quantile * quantile_residual, (quantile - 1) * quantile_residual)
    covered = (truth >= lower) & (truth <= upper)
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "pinball_loss": float(np.mean(pinball)),
        "interval_coverage": float(np.mean(covered)),
        "interval_width": float(np.mean(np.asarray(upper) - np.asarray(lower))),
        "calibration_error": float(abs(np.mean(covered) - 0.95)),
    }
