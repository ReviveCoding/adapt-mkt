"""Auditable positive-semidefinite covariance stabilization and sampling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class CovarianceQualificationError(ValueError):
    """Raised when a covariance cannot be corrected within frozen tolerances."""


@dataclass(frozen=True)
class CovarianceConfig:
    eigen_floor_relative: float = 1e-10
    eigen_floor_absolute: float = 1e-12
    initial_jitter_relative: float = 1e-12
    maximum_jitter_relative: float = 1e-8
    maximum_relative_correction: float = 1e-6
    maximum_condition_number: float = 1e12
    cholesky_attempts: int = 6

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> CovarianceConfig:
        """Validate numeric configuration at the YAML/JSON boundary."""
        required = {
            "eigen_floor_relative",
            "eigen_floor_absolute",
            "initial_jitter_relative",
            "maximum_jitter_relative",
            "maximum_relative_correction",
            "maximum_condition_number",
            "cholesky_attempts",
        }
        missing = required - values.keys()
        extra = values.keys() - required
        if missing or extra:
            raise ValueError(
                f"invalid covariance configuration keys: missing={missing}, extra={extra}"
            )
        try:
            result = cls(
                eigen_floor_relative=float(values["eigen_floor_relative"]),
                eigen_floor_absolute=float(values["eigen_floor_absolute"]),
                initial_jitter_relative=float(values["initial_jitter_relative"]),
                maximum_jitter_relative=float(values["maximum_jitter_relative"]),
                maximum_relative_correction=float(values["maximum_relative_correction"]),
                maximum_condition_number=float(values["maximum_condition_number"]),
                cholesky_attempts=int(values["cholesky_attempts"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("covariance configuration contains non-numeric values") from error
        numeric = asdict(result)
        if any(float(value) <= 0.0 for value in numeric.values()):
            raise ValueError("covariance configuration values must be positive")
        return result


DEFAULT_COVARIANCE_CONFIG = CovarianceConfig()


@dataclass(frozen=True)
class CovarianceDiagnostics:
    shape: tuple[int, int]
    input_dtype: str
    all_finite: bool
    symmetry_error_relative: float
    scale: float
    original_min_eigenvalue: float
    original_max_eigenvalue: float
    eigenvalue_floor: float
    corrected_min_eigenvalue: float
    corrected_max_eigenvalue: float
    condition_number: float
    relative_correction: float
    diagonal_jitter: float
    cholesky_attempts: int
    jitter_history: tuple[float, ...]
    factorization: str
    fallback_used: bool
    qualification_passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StabilizedCovariance:
    covariance: FloatArray
    factor: FloatArray
    diagnostics: CovarianceDiagnostics


def stabilize_covariance(
    covariance: FloatArray,
    *,
    expected_dimension: int | None = None,
    config: CovarianceConfig = DEFAULT_COVARIANCE_CONFIG,
) -> StabilizedCovariance:
    """Validate and stabilize a covariance within explicit frozen tolerances."""
    raw = np.asarray(covariance)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise CovarianceQualificationError(f"covariance must be square; received {raw.shape}")
    if expected_dimension is not None and raw.shape != (expected_dimension, expected_dimension):
        raise CovarianceQualificationError(
            f"covariance shape {raw.shape} does not match dimension {expected_dimension}"
        )
    if raw.dtype.kind != "f":
        raise CovarianceQualificationError(
            f"covariance dtype must be floating; received {raw.dtype}"
        )
    matrix = np.asarray(raw, dtype=np.float64)
    if not bool(np.all(np.isfinite(matrix))):
        bad = np.argwhere(~np.isfinite(matrix))
        preview = bad[:5].tolist()
        raise CovarianceQualificationError(
            f"covariance contains NaN or Inf at {len(bad)} entries; first_indices={preview}"
        )
    norm = float(np.linalg.norm(matrix, ord="fro"))
    symmetry_error = float(np.linalg.norm(matrix - matrix.T, ord="fro") / max(norm, 1e-300))
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    if not bool(np.all(np.isfinite(eigenvalues))):
        raise CovarianceQualificationError("symmetric eigensolver returned non-finite eigenvalues")
    scale = max(
        float(np.max(np.abs(eigenvalues))),
        float(np.trace(np.abs(symmetric))) / raw.shape[0],
        1e-300,
    )
    floor = max(config.eigen_floor_absolute, config.eigen_floor_relative * scale)
    floored = np.maximum(eigenvalues, floor)
    corrected = (eigenvectors * floored) @ eigenvectors.T
    corrected = 0.5 * (corrected + corrected.T)
    relative_correction = float(
        np.linalg.norm(corrected - symmetric, ord="fro") / max(norm, scale, 1e-300)
    )
    if relative_correction > config.maximum_relative_correction:
        raise CovarianceQualificationError(
            "required PSD correction exceeds frozen tolerance: "
            f"{relative_correction:.6e} > {config.maximum_relative_correction:.6e}"
        )
    condition = float(np.max(floored) / np.min(floored))
    if not np.isfinite(condition) or condition > config.maximum_condition_number:
        raise CovarianceQualificationError(
            f"corrected covariance condition number {condition:.6e} exceeds frozen limit "
            f"{config.maximum_condition_number:.6e}"
        )

    factor: FloatArray | None = None
    jitter = 0.0
    jitter_history: list[float] = []
    identity = np.eye(raw.shape[0], dtype=np.float64)
    for attempt in range(config.cholesky_attempts):
        jitter_history.append(jitter)
        try:
            factor = np.linalg.cholesky(corrected + jitter * identity)
            break
        except np.linalg.LinAlgError:
            proposed = config.initial_jitter_relative * scale * (10.0**attempt)
            jitter = min(proposed, config.maximum_jitter_relative * scale)
    fallback = factor is None
    factorization = "cholesky"
    if fallback:
        if (
            float(np.min(floored)) < floor
            or relative_correction > config.maximum_relative_correction
        ):
            raise CovarianceQualificationError("eigh fallback is not mathematically justified")
        factor = eigenvectors * np.sqrt(floored)
        factorization = "eigh"
        jitter = 0.0
    final_covariance = corrected + jitter * identity
    diagnostics = CovarianceDiagnostics(
        shape=(int(raw.shape[0]), int(raw.shape[1])),
        input_dtype=str(raw.dtype),
        all_finite=True,
        symmetry_error_relative=symmetry_error,
        scale=scale,
        original_min_eigenvalue=float(eigenvalues[0]),
        original_max_eigenvalue=float(eigenvalues[-1]),
        eigenvalue_floor=floor,
        corrected_min_eigenvalue=float(np.min(floored) + jitter),
        corrected_max_eigenvalue=float(np.max(floored) + jitter),
        condition_number=float((np.max(floored) + jitter) / (np.min(floored) + jitter)),
        relative_correction=relative_correction,
        diagonal_jitter=jitter,
        cholesky_attempts=len(jitter_history),
        jitter_history=tuple(jitter_history),
        factorization=factorization,
        fallback_used=fallback,
        qualification_passed=True,
    )
    assert factor is not None
    return StabilizedCovariance(final_covariance, factor, diagnostics)


def sample_multivariate_normal(
    mean: FloatArray,
    covariance: FloatArray,
    *,
    size: int,
    seed: int,
    config: CovarianceConfig = DEFAULT_COVARIANCE_CONFIG,
) -> tuple[FloatArray, CovarianceDiagnostics]:
    """Draw samples through the qualified factorization without a general SVD."""
    center = np.asarray(mean, dtype=np.float64).reshape(-1)
    if not bool(np.all(np.isfinite(center))):
        raise CovarianceQualificationError("mean contains NaN or Inf")
    if size <= 0:
        raise ValueError("sample size must be positive")
    stabilized = stabilize_covariance(covariance, expected_dimension=center.size, config=config)
    standard = np.random.default_rng(seed).standard_normal((size, center.size))
    if stabilized.diagnostics.factorization == "cholesky":
        draws = center + standard @ stabilized.factor.T
    else:
        draws = center + standard @ stabilized.factor.T
    return np.asarray(draws, dtype=np.float64), stabilized.diagnostics
