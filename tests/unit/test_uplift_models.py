import numpy as np
import pytest

from adapt_mkt.uplift.models import (
    DifferenceInMeans,
    DRLearner,
    HonestTransformedOutcomeForest,
    NonCausalResponseComparator,
    SLearner,
    TLearner,
    XLearner,
)


@pytest.fixture(scope="module")
def randomized_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7001)
    features = rng.normal(size=(800, 12))
    treatment = rng.binomial(1, 0.75, size=800).astype(np.int8)
    probability = 1 / (1 + np.exp(-(-1.2 + 0.3 * features[:, 0] + 0.4 * treatment)))
    outcome = rng.binomial(1, probability).astype(np.int8)
    return features, treatment, outcome


@pytest.mark.parametrize(
    "factory",
    [
        DifferenceInMeans,
        SLearner,
        TLearner,
        XLearner,
        DRLearner,
        HonestTransformedOutcomeForest,
        NonCausalResponseComparator,
    ],
)
def test_uplift_estimator_contract(
    factory: type[object], randomized_data: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> None:
    features, treatment, outcome = randomized_data
    estimator = factory()
    returned = estimator.fit(features, treatment, outcome)  # type: ignore[attr-defined]
    score = returned.predict_uplift(features[:17])  # type: ignore[attr-defined]
    assert score.shape == (17,)
    assert np.all(np.isfinite(score))
