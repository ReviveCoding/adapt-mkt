"""Run actual observed-only GeoLift E12, then reveal and score sealed truth."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import yaml

from adapt_mkt.geolift.subprocess import run_rscript
from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol import verify_manifest


def main() -> None:
    root = Path.cwd()
    final_path = root / "artifacts/locked/E12.json"
    manifest = json.loads(
        (root / "artifacts/freeze/freeze_manifest.json").read_text(encoding="utf-8")
    )
    verification = verify_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"protected protocol changed: {verification}")
    if final_path.exists():
        existing = json.loads(final_path.read_text(encoding="utf-8"))
        if existing.get("protocol_identity") != verification.protocol_identity:
            raise RuntimeError("existing E12 protocol identity mismatch")
        print(json.dumps(existing, indent=2))
        return
    recommendation = json.loads(
        (root / "artifacts/locked/recommendation_receipt.json").read_text(encoding="utf-8")
    )
    config = yaml.safe_load((root / "configs/locked_protocol.yaml").read_text(encoding="utf-8"))
    seeds = [int(seed) for seed in config["seeds"]["geolift_replications"]]
    rscript = Path(
        os.environ.get(
            "ADAPT_MKT_RSCRIPT",
            "/home/bjw-0/.micromamba/envs/adapt-mkt-r/bin/Rscript",
        )
    )
    rows: list[dict[str, object]] = []
    inference_hashes: dict[str, str] = {}
    for seed in seeds:
        observed = root / f"artifacts/locked/e12_observed/{seed}.csv"
        hidden_truth = root / f"artifacts/locked/e12_truth/{seed}.json"
        inference = root / f"artifacts/locked/e12_inference/{seed}.json"
        rds = root / f"artifacts/locked/e12_inference/{seed}.rds"
        log = root / f"artifacts/locked/e12_inference/{seed}.log"
        if not observed.is_file() or not hidden_truth.is_file():
            raise RuntimeError(f"E12 preparation missing for replication {seed}")
        if not inference.exists():
            run_rscript(
                rscript,
                root / "r/run_e12_inference.R",
                [str(observed), str(inference), str(rds)],
                log,
                cwd=root,
            )
        inference_hash = sha256_file(inference)
        inference_hashes[str(seed)] = inference_hash
        inferred = json.loads(inference.read_text(encoding="utf-8"))
        if inferred.get("truth_input_received") is not False:
            raise RuntimeError("GeoLift inference truth-boundary receipt failed")
        # Truth is first read only after the corresponding inference JSON is sealed.
        truth = json.loads(hidden_truth.read_text(encoding="utf-8"))
        if truth["observed_sha256"] != sha256_file(observed):
            raise RuntimeError("E12 observed/truth lineage hash mismatch")
        cell_rows: list[dict[str, object]] = []
        for cell in ("cell_1", "cell_2"):
            actual = truth["cells"][cell]
            estimate = inferred["cells"][cell]
            true_incremental = float(actual["cumulative_incremental_y"])
            estimated_incremental = float(estimate["incremental_y"])
            lower = float(estimate["ci_lower_incremental_y"])
            upper = float(estimate["ci_upper_incremental_y"])
            true_lift = float(actual["percent_lift"])
            estimated_lift = float(estimate["percent_lift"])
            cell_rows.append(
                {
                    "cell": cell,
                    "true_incremental_y": true_incremental,
                    "estimated_incremental_y": estimated_incremental,
                    "point_error_incremental_y": estimated_incremental - true_incremental,
                    "true_percent_lift": true_lift,
                    "estimated_percent_lift": estimated_lift,
                    "point_lift_error": estimated_lift - true_lift,
                    "ci_lower_incremental_y": lower,
                    "ci_upper_incremental_y": upper,
                    "truth_in_interval": lower <= true_incremental <= upper,
                    "sign_recovery": bool(
                        np.sign(estimated_incremental) == np.sign(true_incremental)
                    ),
                }
            )
        true_order = sorted(
            cell_rows, key=lambda row: float(row["true_incremental_y"]), reverse=True
        )
        estimated_order = sorted(
            cell_rows, key=lambda row: float(row["estimated_incremental_y"]), reverse=True
        )
        rows.append(
            {
                "replication_seed": seed,
                "inference_sealed_sha256": inference_hash,
                "truth_sha256_revealed_after_inference": sha256_file(hidden_truth),
                "cells": cell_rows,
                "cell_order_recovery": [row["cell"] for row in true_order]
                == [row["cell"] for row in estimated_order],
            }
        )
    cells = [cell for row in rows for cell in row["cells"]]
    errors = np.array([float(cell["point_error_incremental_y"]) for cell in cells])
    receipt = {
        "experiment": "E12",
        "protocol_status": "LOCKED",
        "protocol_identity": verification.protocol_identity,
        "status": "PASS",
        "actual_meta_geolift": True,
        "selected_recommendation": recommendation["selected_policy"],
        "independent_replications": len(rows),
        "truth_boundary": "each inference JSON sealed before corresponding truth JSON read",
        "rows": rows,
        "aggregate_metrics": {
            "incremental_y_rmse": float(np.sqrt(np.mean(np.square(errors)))),
            "coverage_rate": float(np.mean([cell["truth_in_interval"] for cell in cells])),
            "sign_accuracy_rate": float(np.mean([cell["sign_recovery"] for cell in cells])),
            "cell_order_accuracy_rate": float(
                np.mean([row["cell_order_recovery"] for row in rows])
            ),
        },
        "inference_artifact_hashes": inference_hashes,
    }
    digest = atomic_write_json(final_path, receipt)
    print(json.dumps({"sha256": digest, **receipt}, indent=2))


if __name__ == "__main__":
    main()
