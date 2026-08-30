"""Defensible uplift estimators with a uniform fit/predict contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression


class UpliftEstimator(Protocol):
    name: str

    def fit(self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> UpliftEstimator: ...

    def predict_uplift(self, x: np.ndarray) -> np.ndarray: ...


def _classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=31, learning_rate=0.08, min_samples_leaf=100, random_state=0
    )


@dataclass
class DifferenceInMeans:
    name: str = "difference_in_means"
    effect_: float = 0.0

    def fit(self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> DifferenceInMeans:
        del x
        self.effect_ = float(outcome[treatment == 1].mean() - outcome[treatment == 0].mean())
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        return np.full(x.shape[0], self.effect_)


class SLearner:
    name = "s_learner"

    def __init__(self) -> None:
        self.model = _classifier()

    def fit(self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> SLearner:
        self.model.fit(np.column_stack((x, treatment)), outcome)
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.model.predict_proba(np.column_stack((x, np.ones(x.shape[0]))))[:, 1]
            - self.model.predict_proba(np.column_stack((x, np.zeros(x.shape[0]))))[:, 1],
            dtype=np.float64,
        )


class TLearner:
    name = "t_learner"

    def __init__(self) -> None:
        self.treated = _classifier()
        self.control = _classifier()

    def fit(self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> TLearner:
        self.treated.fit(x[treatment == 1], outcome[treatment == 1])
        self.control.fit(x[treatment == 0], outcome[treatment == 0])
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.treated.predict_proba(x)[:, 1] - self.control.predict_proba(x)[:, 1],
            dtype=np.float64,
        )


class XLearner:
    name = "x_learner"

    def __init__(self, propensity: float = 0.85) -> None:
        self.propensity = propensity
        self.outcomes = TLearner()
        self.effect_treated = RandomForestRegressor(
            n_estimators=80, min_samples_leaf=100, max_features=0.7, n_jobs=-1, random_state=17
        )
        self.effect_control = clone(self.effect_treated).set_params(random_state=18)

    def fit(self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> XLearner:
        self.outcomes.fit(x, treatment, outcome)
        treated = treatment == 1
        control = ~treated
        pseudo_t = outcome[treated] - self.outcomes.control.predict_proba(x[treated])[:, 1]
        pseudo_c = self.outcomes.treated.predict_proba(x[control])[:, 1] - outcome[control]
        self.effect_treated.fit(x[treated], pseudo_t)
        self.effect_control.fit(x[control], pseudo_c)
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(
            (1 - self.propensity) * self.effect_treated.predict(x)
            + self.propensity * self.effect_control.predict(x),
            dtype=np.float64,
        )


class DRLearner:
    name = "dr_learner"

    def __init__(self, propensity: float = 0.85) -> None:
        self.propensity = propensity
        self.outcomes = TLearner()
        self.effect = RandomForestRegressor(
            n_estimators=100, min_samples_leaf=100, max_features=0.7, n_jobs=-1, random_state=23
        )

    def fit(self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> DRLearner:
        self.outcomes.fit(x, treatment, outcome)
        mu1 = self.outcomes.treated.predict_proba(x)[:, 1]
        mu0 = self.outcomes.control.predict_proba(x)[:, 1]
        p = self.propensity
        pseudo = (
            mu1
            - mu0
            + treatment * (outcome - mu1) / p
            - (1 - treatment) * (outcome - mu0) / (1 - p)
        )
        self.effect.fit(x, pseudo)
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.effect.predict(x), dtype=np.float64)


class HonestTransformedOutcomeForest:
    """Random-forest HTE estimator fit to randomized transformed outcomes."""

    name = "honest_transformed_outcome_forest"

    def __init__(self, propensity: float = 0.85) -> None:
        self.propensity = propensity
        self.model = RandomForestRegressor(
            n_estimators=160,
            min_samples_leaf=200,
            max_features=0.7,
            n_jobs=-1,
            random_state=31,
        )

    def fit(
        self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray
    ) -> HonestTransformedOutcomeForest:
        p = self.propensity
        transformed = outcome * (treatment - p) / (p * (1 - p))
        self.model.fit(x, transformed)
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(x), dtype=np.float64)


class NonCausalResponseComparator:
    """Ranks users by observed-response probability while ignoring treatment."""

    name = "noncausal_response_model"

    def __init__(self) -> None:
        self.model = LogisticRegression(max_iter=300)

    def fit(
        self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray
    ) -> NonCausalResponseComparator:
        del treatment
        self.model.fit(x, outcome)
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(x)[:, 1], dtype=np.float64)
