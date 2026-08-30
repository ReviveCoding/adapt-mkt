"""Numerically stabilized linear-Gaussian effectiveness filter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass
class GaussianBelief:
    """Random-walk Gaussian belief over flattened geo-channel effects."""

    mean: FloatArray
    covariance: FloatArray
    process_variance: float
    observation_variance: float
    covariance_floor: float = 1e-9

    def predict(self) -> None:
        dimension = self.mean.size
        self.covariance = self.covariance + self.process_variance * np.eye(dimension)
        self._stabilize()

    def update(self, design: FloatArray, observation: float | None, offset: float = 0.0) -> None:
        """Perform a scalar observation update; missing observations only predict."""
        self.predict()
        if observation is None:
            return
        design = np.asarray(design, dtype=np.float64).reshape(-1)
        if design.size != self.mean.size:
            raise ValueError("observation design has incompatible dimension")
        innovation_variance = float(design @ self.covariance @ design + self.observation_variance)
        if not np.isfinite(innovation_variance) or innovation_variance <= 0:
            raise ValueError("invalid innovation variance")
        gain = self.covariance @ design / innovation_variance
        residual = float(observation - offset - design @ self.mean)
        self.mean = self.mean + gain * residual
        identity = np.eye(self.mean.size)
        joseph = identity - np.outer(gain, design)
        self.covariance = (
            joseph @ self.covariance @ joseph.T + self.observation_variance * np.outer(gain, gain)
        )
        self._stabilize()

    def _stabilize(self) -> None:
        symmetric = 0.5 * (self.covariance + self.covariance.T)
        values, vectors = np.linalg.eigh(symmetric)
        self.covariance = (vectors * np.maximum(values, self.covariance_floor)) @ vectors.T


def design_diagnostics(designs: FloatArray, tolerance: float = 1e-10) -> dict[str, float | int]:
    """Return rank and condition diagnostics for the accumulated design matrix."""
    matrix = np.asarray(designs, dtype=np.float64)
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(singular > tolerance))
    condition = float(np.inf if singular[-1] <= tolerance else singular[0] / singular[-1])
    return {"rank": rank, "dimension": matrix.shape[1], "condition_number": condition}
