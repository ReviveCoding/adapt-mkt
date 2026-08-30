"""Validate and seal metadata for an observed-only GeoLift JSON round trip."""

from __future__ import annotations

import argparse
from pathlib import Path

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol_v2.geolift_schema import validate_geolift_artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference", type=Path, required=True)
    parser.add_argument("--rds", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    contract = validate_geolift_artifact(args.inference)
    input_path = Path(contract.inference_input_path)
    if sha256_file(input_path) != contract.inference_input_sha256:
        raise ValueError("GeoLift inference input hash does not match the contract")
    receipt = {
        "schema_version": 2,
        "status": "PASS",
        "protocol_status": contract.protocol_status,
        "protocol_identity": contract.protocol_identity,
        "observed_inference_sealed_before_truth": True,
        "truth_accessed": False,
        "python_schema": "adapt_mkt.protocol_v2.geolift_schema.GeoLiftInferenceContract",
        "inference_path": str(args.inference),
        "inference_sha256": sha256_file(args.inference),
        "structured_r_object_path": str(args.rds),
        "structured_r_object_sha256": sha256_file(args.rds),
        "input_path": str(input_path),
        "input_sha256": sha256_file(input_path),
        "cell_count": len(contract.cells),
        "fallback_status": contract.fallback_status,
        "warnings": contract.warnings,
    }
    atomic_write_json(args.receipt, receipt)


if __name__ == "__main__":
    main()
