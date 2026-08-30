"""Run v2 structured GeoLift inference, then separately reveal and score truth."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import yaml

from adapt_mkt.geolift.subprocess import run_rscript
from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol_v2.freeze import verify_v2_manifest
from adapt_mkt.protocol_v2.geolift_schema import validate_geolift_artifact
from adapt_mkt.protocol_v2.seeds import derive_v2_seed


def main() -> None:
    root = Path.cwd()
    final = root / "artifacts/protocol_v2/locked/recovery_2/geolift_e12_summary.json"
    manifest = json.loads(
        (root / "artifacts/protocol_v2/freeze/freeze_manifest_v2_recovery_2.json").read_text()
    )
    verification = verify_v2_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"protocol-v2 protected source changed: {verification}")
    if final.exists():
        existing = json.loads(final.read_text(encoding="utf-8"))
        if existing.get("protocol_identity") != verification.protocol_identity:
            raise RuntimeError("existing locked GeoLift summary identity mismatch")
        print(json.dumps(existing, indent=2))
        return
    raw = yaml.safe_load(
        (root / "configs/protocol_v2/locked_protocol_v2.yaml").read_text(encoding="utf-8")
    )
    rscript = Path(
        os.environ.get("ADAPT_MKT_RSCRIPT", "/home/bjw-0/.micromamba/envs/adapt-mkt-r/bin/Rscript")
    )
    rows: list[dict[str, object]] = []
    for index in [int(value) for value in raw["seed_derivation"]["geolift_indices"]]:
        seed = derive_v2_seed(verification.protocol_identity, "locked:geolift:replication", index)
        directory = root / "artifacts/protocol_v2/locked/recovery_2/geolift" / str(seed)
        observed = directory / "observed.csv"
        spec = directory / "spec.json"
        truth_path = directory / "hidden_truth.json"
        inference = directory / "inference.json"
        rds = directory / "inference.rds"
        log = directory / "inference.log"
        if not all(path.is_file() for path in (observed, spec, truth_path)):
            raise RuntimeError(f"locked GeoLift preparation missing for {seed}")
        if not inference.exists():
            run_rscript(
                rscript,
                root / "r/protocol_v2/run_geolift_contract.R",
                [str(observed), str(spec), str(inference), str(rds)],
                log,
                cwd=root,
            )
        inference_hash = sha256_file(inference)
        contract = validate_geolift_artifact(inference)
        if contract.protocol_identity != verification.protocol_identity:
            raise RuntimeError("locked GeoLift inference identity mismatch")
        if contract.truth_input_received:
            raise RuntimeError("locked GeoLift inference received truth")
        # This is the first read of truth in the scoring process, after JSON validation and hashing.
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        if truth["observed_sha256"] != sha256_file(observed):
            raise RuntimeError("locked GeoLift observed/truth lineage mismatch")
        estimates = {cell.cell_id: cell for cell in contract.cells}
        cell_rows: list[dict[str, object]] = []
        for cell_id, actual in truth["cells"].items():
            estimate = estimates[cell_id]
            true_incremental = float(actual["cumulative_incremental_y"])
            cell_rows.append(
                {
                    "cell_id": cell_id,
                    "true_incremental_y": true_incremental,
                    "estimated_incremental_y": estimate.incremental_y,
                    "point_error_incremental_y": estimate.incremental_y - true_incremental,
                    "true_lift_percentage": float(actual["percent_lift"]),
                    "estimated_lift_percentage": estimate.lift_percentage,
                    "point_lift_error": estimate.lift_percentage - float(actual["percent_lift"]),
                    "confidence_interval_lower": estimate.confidence_interval_lower,
                    "confidence_interval_upper": estimate.confidence_interval_upper,
                    "truth_in_interval": estimate.confidence_interval_lower
                    <= true_incremental
                    <= estimate.confidence_interval_upper,
                    "sign_recovery": bool(
                        np.sign(estimate.incremental_y) == np.sign(true_incremental)
                    ),
                }
            )
        rows.append(
            {
                "replication_seed": seed,
                "inference_sealed_sha256": inference_hash,
                "truth_sha256_revealed_after_inference": sha256_file(truth_path),
                "cells": cell_rows,
            }
        )
    cells = [cell for row in rows for cell in row["cells"]]
    errors = np.asarray([float(cell["point_error_incremental_y"]) for cell in cells])
    payload = {
        "schema_version": 2,
        "protocol_status": "LOCKED",
        "protocol_identity": verification.protocol_identity,
        "actual_meta_geolift": True,
        "independent_replications": len(rows),
        "truth_boundary": "inference JSON validated and hashed before truth read",
        "rows": rows,
        "aggregate_metrics": {
            "incremental_y_rmse": float(np.sqrt(np.mean(np.square(errors)))),
            "coverage_rate": float(np.mean([cell["truth_in_interval"] for cell in cells])),
            "sign_accuracy_rate": float(np.mean([cell["sign_recovery"] for cell in cells])),
        },
    }
    atomic_write_json(final, payload)


if __name__ == "__main__":
    main()
