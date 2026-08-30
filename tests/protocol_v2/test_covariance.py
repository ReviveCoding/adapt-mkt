from __future__ import annotations

import numpy as np
import pytest

from adapt_mkt.protocol_v2.covariance import (
    CovarianceConfig,
    CovarianceQualificationError,
    sample_multivariate_normal,
    stabilize_covariance,
)


def test_unit_symmetrizes_and_floors_roundoff() -> None:
    matrix = np.array([[1.0, 0.2 + 1e-12], [0.2, 0.04 - 1e-13]], dtype=np.float64)
    result = stabilize_covariance(matrix)
    assert result.diagnostics.qualification_passed
    assert result.diagnostics.symmetry_error_relative > 0
    assert np.linalg.eigvalsh(result.covariance).min() > 0


def test_property_random_psd_matrices_sample_finitely() -> None:
    for index in range(20):
        rng = np.random.default_rng(index)
        factor = rng.normal(size=(12, 5))
        covariance = factor @ factor.T + np.eye(12) * 1e-10
        draws, diagnostics = sample_multivariate_normal(
            np.zeros(12), covariance, size=32, seed=index
        )
        assert draws.shape == (32, 12)
        assert np.isfinite(draws).all()
        assert diagnostics.condition_number <= 1e12


def test_regression_120_dimensional_ill_conditioning_avoids_svd() -> None:
    values = np.geomspace(1.0, 1e-11, 120)
    covariance = np.diag(values)
    covariance[0, 1] += 1e-13
    draws, diagnostics = sample_multivariate_normal(
        np.zeros(120), covariance, size=16, seed=20260830
    )
    assert draws.shape == (16, 120)
    assert diagnostics.factorization in {"cholesky", "eigh"}
    assert diagnostics.qualification_passed


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_adversarial_nonfinite_rejected_with_location(bad: float) -> None:
    covariance = np.eye(3)
    covariance[1, 2] = bad
    with pytest.raises(CovarianceQualificationError, match="first_indices"):
        stabilize_covariance(covariance)


def test_adversarial_large_correction_fails_qualification() -> None:
    covariance = np.diag([1.0, -0.01])
    with pytest.raises(CovarianceQualificationError, match="exceeds frozen tolerance"):
        stabilize_covariance(covariance)


def test_shape_and_dtype_validation() -> None:
    with pytest.raises(CovarianceQualificationError, match="square"):
        stabilize_covariance(np.ones((2, 3), dtype=np.float64))
    with pytest.raises(CovarianceQualificationError, match="floating"):
        stabilize_covariance(np.eye(3, dtype=np.int64))


def test_yaml_numeric_strings_are_converted_at_boundary() -> None:
    config = CovarianceConfig.from_mapping(
        {
            "eigen_floor_relative": "1.0e-10",
            "eigen_floor_absolute": "1.0e-12",
            "initial_jitter_relative": "1.0e-12",
            "maximum_jitter_relative": "1.0e-8",
            "maximum_relative_correction": "1.0e-6",
            "maximum_condition_number": "1.0e12",
            "cholesky_attempts": 6,
        }
    )
    assert config.maximum_condition_number == 1.0e12
    assert stabilize_covariance(np.eye(3), config=config).diagnostics.qualification_passed


def test_eigh_fallback_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        np.linalg,
        "cholesky",
        lambda _matrix: (_ for _ in ()).throw(np.linalg.LinAlgError("forced")),
    )
    result = stabilize_covariance(np.eye(4), config=CovarianceConfig(cholesky_attempts=2))
    assert result.diagnostics.fallback_used
    assert result.diagnostics.factorization == "eigh"
