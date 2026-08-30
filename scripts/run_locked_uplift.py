"""Execute frozen Criteo Track A exactly once with atomic outcome checkpoints."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import yaml

from adapt_mkt.io import atomic_write_json, sha256_file, stable_hash
from adapt_mkt.protocol import verify_manifest
from adapt_mkt.uplift.data import UpliftBatch, load_split
from adapt_mkt.uplift.metrics import (
    cumulative_uplift_curve,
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


def require_locked_context(root: Path) -> tuple[dict[str, object], dict[str, object]]:
    manifest = json.loads(
        (root / "artifacts/freeze/freeze_manifest.json").read_text(encoding="utf-8")
    )
    verification = verify_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"protected protocol changed: {verification}")
    start = json.loads(
        (root / "artifacts/locked/locked_start_receipt.json").read_text(encoding="utf-8")
    )
    if start.get("protocol_identity") != verification.protocol_identity:
        raise RuntimeError("locked start receipt and freeze identity differ")
    return manifest, start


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


def mean_interval(values: np.ndarray) -> dict[str, float]:
    estimate = float(np.mean(values))
    standard_error = float(np.std(values, ddof=1) / np.sqrt(values.size))
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "ci_lower": estimate - 1.959963984540054 * standard_error,
        "ci_upper": estimate + 1.959963984540054 * standard_error,
    }


def ate_interval(treatment: np.ndarray, outcome: np.ndarray) -> dict[str, float]:
    treated = outcome[treatment == 1].astype(np.float64)
    control = outcome[treatment == 0].astype(np.float64)
    estimate = float(treated.mean() - control.mean())
    standard_error = float(
        np.sqrt(treated.var(ddof=1) / treated.size + control.var(ddof=1) / control.size)
    )
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "ci_lower": estimate - 1.959963984540054 * standard_error,
        "ci_upper": estimate + 1.959963984540054 * standard_error,
        "resampling_unit": "individual randomized row",
        "method": "independent-arm influence-function normal interval",
    }


def evaluate_outcome(
    name: str,
    train: UpliftBatch,
    test: UpliftBatch,
    propensity: float,
    fractions: list[float],
) -> dict[str, object]:
    train_outcome = np.asarray(getattr(train, name))
    test_outcome = np.asarray(getattr(test, name))
    nuisance = TLearner().fit(train.features, train.treatment, train_outcome)
    mu1 = nuisance.treated.predict_proba(test.features)[:, 1]
    mu0 = nuisance.control.predict_proba(test.features)[:, 1]
    model_rows: list[dict[str, object]] = []
    for estimator in estimators():
        estimator.fit(train.features, train.treatment, train_outcome)
        score = np.asarray(estimator.predict_uplift(test.features), dtype=np.float64)
        fraction, gain = cumulative_uplift_curve(score, test.treatment, test_outcome)
        indices = np.unique(np.linspace(0, score.size - 1, 101, dtype=int))
        policy_rows: list[dict[str, object]] = []
        for target_fraction in fractions:
            threshold = float(np.quantile(score, 1 - target_fraction))
            selected = score >= threshold
            ipw_observation = np.where(
                selected,
                test.treatment * test_outcome / propensity,
                (1 - test.treatment) * test_outcome / (1 - propensity),
            )
            treated_value = mu1 + test.treatment * (test_outcome - mu1) / propensity
            control_value = mu0 + (1 - test.treatment) * (test_outcome - mu0) / (1 - propensity)
            dr_observation = np.where(selected, treated_value, control_value)
            policy_rows.append(
                {
                    "target_fraction": target_fraction,
                    "realized_fraction": float(selected.mean()),
                    "threshold": threshold,
                    "ipw": ipw_policy_value(selected, test.treatment, test_outcome, propensity),
                    "ipw_interval": mean_interval(ipw_observation),
                    "doubly_robust": dr_policy_value(
                        selected,
                        test.treatment,
                        test_outcome,
                        mu0,
                        mu1,
                        propensity,
                    ),
                    "doubly_robust_interval": mean_interval(dr_observation),
                }
            )
        model_rows.append(
            {
                "estimator": estimator.name,
                **qini_auuc(score, test.treatment, test_outcome),
                "qini_curve": [
                    {
                        "fraction": float(fraction[index]),
                        "gain_per_row": float(gain[index] / score.size),
                    }
                    for index in indices
                ],
                "calibration": uplift_calibration(score, test.treatment, test_outcome, bins=10),
                "policy_values": policy_rows,
            }
        )
    return {
        "outcome": name,
        "test_rows": int(test.treatment.size),
        "treated_rows": int((test.treatment == 1).sum()),
        "control_rows": int((test.treatment == 0).sum()),
        "treated_rate": float(test_outcome[test.treatment == 1].mean()),
        "control_rate": float(test_outcome[test.treatment == 0].mean()),
        "average_treatment_effect": ate_interval(test.treatment, test_outcome),
        "models": model_rows,
    }


def main() -> None:
    root = Path.cwd()
    manifest, _ = require_locked_context(root)
    final_path = root / "artifacts/locked/E03.json"
    if final_path.exists():
        existing = json.loads(final_path.read_text(encoding="utf-8"))
        if existing.get("protocol_identity") != manifest["protocol_identity"]:
            raise RuntimeError("existing locked E03 identity mismatch")
        print(json.dumps(existing, indent=2))
        return
    config = yaml.safe_load((root / "configs/locked_protocol.yaml").read_text(encoding="utf-8"))
    uplift_config = config["uplift"]
    source = root / "data/raw/criteo-uplift-v2.1.csv.gz"
    if sha256_file(source) != uplift_config["source_sha256"]:
        raise RuntimeError("Criteo source identity differs from locked protocol")
    split_seed = int(uplift_config["split_seed"])
    started = time.perf_counter()
    train = load_split(
        source, "train", split_seed=split_seed, maximum_rows=int(uplift_config["training_rows"])
    )
    validation = load_split(
        source,
        "validation",
        split_seed=split_seed,
        maximum_rows=int(uplift_config["validation_rows"]),
    )
    test = load_split(
        source, "test", split_seed=split_seed, maximum_rows=int(uplift_config["test_rows"])
    )
    sets = [set(batch.row_indices.tolist()) for batch in (train, validation, test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError("locked Criteo split overlap detected")
    split_receipt = {
        "split_seed": split_seed,
        "split_rule": "row-index SplitMix64 70/15/15 then deterministic bottom-k",
        "training_rows": int(train.treatment.size),
        "validation_rows": int(validation.treatment.size),
        "test_rows": int(test.treatment.size),
        "training_index_hash": stable_hash(train.row_indices.tolist()),
        "validation_index_hash": stable_hash(validation.row_indices.tolist()),
        "test_index_hash": stable_hash(test.row_indices.tolist()),
        "pairwise_disjoint": True,
    }
    atomic_write_json(root / "artifacts/locked/E03_SPLITS.json", split_receipt)
    propensity = float(train.treatment.mean())
    outcome_paths: dict[str, str] = {}
    for outcome in ("visit", "conversion"):
        path = root / f"artifacts/locked/E03_{outcome.upper()}.json"
        if not path.exists():
            result = evaluate_outcome(
                outcome,
                train,
                test,
                propensity,
                [float(value) for value in uplift_config["targeting_fractions"]],
            )
            result.update(
                {
                    "experiment": "E03",
                    "protocol_status": "LOCKED",
                    "protocol_identity": manifest["protocol_identity"],
                }
            )
            atomic_write_json(path, result)
        outcome_paths[outcome] = sha256_file(path)
    receipt = {
        "experiment": "E03",
        "protocol_status": "LOCKED",
        "status": "PASS",
        "protocol_identity": manifest["protocol_identity"],
        "source_sha256": sha256_file(source),
        "propensity_training": propensity,
        "split_receipt_sha256": sha256_file(root / "artifacts/locked/E03_SPLITS.json"),
        "outcome_artifacts": outcome_paths,
        "primary_models": uplift_config["primary_models"],
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_write_json(final_path, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
