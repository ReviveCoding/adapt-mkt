import numpy as np
import pytest

from adapt_mkt.statistics.paired import holm_adjust, paired_bootstrap, paired_sign_flip_pvalue


def test_paired_bootstrap_and_holm_are_deterministic() -> None:
    proposed = np.array([3.0, 5.0, 7.0, 9.0])
    baseline = np.array([2.0, 4.0, 5.0, 8.0])
    first = paired_bootstrap(proposed, baseline, repetitions=1000, seed=99)
    second = paired_bootstrap(proposed, baseline, repetitions=1000, seed=99)
    assert first == second
    assert first["estimate"] == 1.25
    adjusted = holm_adjust([0.01, 0.04, 0.2])
    assert adjusted[0] <= adjusted[1] <= adjusted[2]
    assert paired_sign_flip_pvalue(proposed - baseline) > 0


def test_zero_variance_standardized_effect_is_zero() -> None:
    result = paired_bootstrap(
        np.array([2.0, 2.0, 2.0]),
        np.array([1.0, 1.0, 1.0]),
        repetitions=100,
        seed=1,
    )
    assert np.isinf(result["standardized_effect"])


def test_paired_input_guards() -> None:
    with pytest.raises(ValueError, match="at least two"):
        paired_bootstrap(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="limited to 20"):
        paired_sign_flip_pvalue(np.ones(21))
