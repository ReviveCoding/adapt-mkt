"""Execute development-only Criteo uplift engineering without touching locked test rows."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from adapt_mkt.io import atomic_write_json
from adapt_mkt.uplift.data import load_split
from adapt_mkt.uplift.metrics import (
    dr_policy_value,
    ipw_policy_value,
    qini_auuc,
    uplift_calibration,
)
from adapt_mkt.uplift.models import (
    DifferenceInMeans,
    DRLearner,
    HonestTransformedOutcomeForest,
    NonCausalResponseComparator,
    SLearner,
    TLearner,
    XLearner,
)


def estimators() -> list[object]:
    return [
        DifferenceInMeans(),
        SLearner(),
        TLearner(),
        XLearner(),
        DRLearner(),
        HonestTransformedOutcomeForest(),
        NonCausalResponseComparator(),
    ]


def main() -> None:
    started = time.perf_counter()
    source = Path("data/raw/criteo-uplift-v2.1.csv.gz")
    split_seed = 3101
    train = load_split(source, "train", split_seed=split_seed, maximum_rows=100_000)
    validation = load_split(source, "validation", split_seed=split_seed, maximum_rows=50_000)
    propensity = float(train.treatment.mean())
    results: dict[str, object] = {}
    for outcome_name in ("visit", "conversion"):
        train_outcome = getattr(train, outcome_name)
        validation_outcome = getattr(validation, outcome_name)
        nuisance = TLearner().fit(train.features, train.treatment, train_outcome)
        mu1 = nuisance.treated.predict_proba(validation.features)[:, 1]
        mu0 = nuisance.control.predict_proba(validation.features)[:, 1]
        model_rows: list[dict[str, object]] = []
        for estimator in estimators():
            estimator.fit(train.features, train.treatment, train_outcome)
            score = estimator.predict_uplift(validation.features)
            row: dict[str, object] = {
                "estimator": estimator.name,
                **qini_auuc(score, validation.treatment, validation_outcome),
                "calibration": uplift_calibration(
                    score, validation.treatment, validation_outcome, bins=10
                ),
                "policy_values": [],
            }
            for fraction in (0.1, 0.3, 0.5):
                threshold = np.quantile(score, 1 - fraction)
                selected = score >= threshold
                row["policy_values"].append(
                    {
                        "target_fraction": fraction,
                        "realized_fraction": float(selected.mean()),
                        "ipw": ipw_policy_value(
                            selected,
                            validation.treatment,
                            validation_outcome,
                            propensity,
                        ),
                        "doubly_robust": dr_policy_value(
                            selected,
                            validation.treatment,
                            validation_outcome,
                            mu0,
                            mu1,
                            propensity,
                        ),
                    }
                )
            model_rows.append(row)
        results[outcome_name] = {
            "treatment_rate": float(validation_outcome[validation.treatment == 1].mean()),
            "control_rate": float(validation_outcome[validation.treatment == 0].mean()),
            "models": model_rows,
        }

    receipt = {
        "experiment": "E03",
        "protocol_status": "DEVELOPMENT_ONLY",
        "locked_test_accessed": False,
        "source_sha256": "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc",
        "split_seed": split_seed,
        "split_rule": "row-index SplitMix64 70/15/15",
        "training_rows": int(train.treatment.size),
        "validation_rows": int(validation.treatment.size),
        "propensity_training": propensity,
        "outcomes": results,
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_write_json(Path("artifacts/development/E03.json"), receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
