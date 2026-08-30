"""Evaluate protocol-v2 development evidence before creating the locked protocol."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol_v2.geolift_schema import validate_geolift_artifact


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _git(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *arguments], check=False, capture_output=True, text=True)


def main() -> None:
    root = Path.cwd()
    development = root / "artifacts/protocol_v2/development"
    paths = {
        "quality": development / "quality_qualification.json",
        "bssa": development / "bssa_decomposition.json",
        "meridian": development / "meridian_posterior_receipt.json",
        "meridian_inference": development / "meridian_posterior_receipt.nc",
        "meridian_null_probe": development / "meridian_runtime_probe.json",
        "geolift": development / "geolift_inference.json",
        "geolift_roundtrip": development / "geolift_roundtrip_receipt.json",
        "geolift_high_seed": development / "geolift_high_seed_inference.json",
        "geolift_high_seed_roundtrip": development / "geolift_high_seed_receipt.json",
    }
    missing = [str(path.relative_to(root)) for path in paths.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"protocol-v2 qualification inputs missing: {missing}")
    quality = _load(paths["quality"])
    bssa = _load(paths["bssa"])
    meridian = _load(paths["meridian"])
    null_probe = _load(paths["meridian_null_probe"])
    geolift = validate_geolift_artifact(paths["geolift"])
    geolift_roundtrip = _load(paths["geolift_roundtrip"])
    geolift_high_seed = validate_geolift_artifact(paths["geolift_high_seed"])
    config = yaml.safe_load((root / "configs/protocol_v2/development.yaml").read_text())

    v1_tag = _git("rev-list", "-n", "1", "protocol-freeze-v1").stdout.strip()
    v1_diff = _git(
        "diff",
        "--quiet",
        "5e4f1531228449a2b686fe94c2359e9d9c28b756",
        "--",
        "artifacts/locked",
        "artifacts/freeze",
        "TERMINAL_FAILURE_REPORT.md",
    )
    recovery_locked_files = [
        path
        for path in (root / "artifacts/protocol_v2/locked/recovery_3").rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    ]
    meridian_decision = meridian["diagnostic_decision"]
    null_decision = null_probe["diagnostic_decision"]
    gates = {
        "Q1_v1_immutable": v1_tag == "9c6063ab8a321f3cea305303d1915a7bd896db96"
        and v1_diff.returncode == 0,
        "Q2_software_and_gpu": quality["status"] == "PASS" and quality["gpu"]["backend"] == "gpu",
        "Q3_covariance_pipeline": max(
            float(row["maximum_covariance_relative_correction"]) for row in bssa["primary_rows"]
        )
        <= float(config["covariance"]["maximum_relative_correction"]),
        "Q4_fresh_bssa_mechanism": bssa["v1_inputs_used"] is False
        and bssa["summary"]["presumptive_selection"] == "C5_certainty_equivalent_mpc",
        "Q5_meridian_orchestration": meridian["sampling"]["sample_posterior_completed"] is True
        and int(meridian_decision["chains"]) >= 2
        and int(meridian_decision["finite_r_hat_count"]) > 0
        and (
            bool(meridian_decision["promotable"])
            or "r_hat_threshold_failed" in meridian_decision["reasons"]
        )
        and null_decision["status"] == "diagnostic_not_available"
        and "diagnostic_not_available:r_hat" in null_decision["reasons"],
        "Q6_geolift_contract": geolift.truth_input_received is False
        and geolift.protocol_identity == config["development_identity"]
        and geolift_roundtrip["observed_inference_sealed_before_truth"] is True
        and geolift_roundtrip["truth_accessed"] is False
        and geolift_high_seed.fallback_status == "r_seed_uint32_to_int31"
        and isinstance(geolift_high_seed.warnings, list),
        "Q7_recovery_3_locked_namespace_empty": not recovery_locked_files,
    }
    payload = {
        "schema_version": 2,
        "status": "PASS" if all(gates.values()) else "FAIL",
        "gates": gates,
        "no_recovery_3_locked_outcome_generated_or_accessed": not recovery_locked_files,
        "recovery_3_locked_files": [str(path.relative_to(root)) for path in recovery_locked_files],
        "prior_terminal_failures_preserved": ["attempt_1", "recovery_2"],
        "v1_freeze_tag_commit": v1_tag,
        "v1_evidence_commit": "5e4f1531228449a2b686fe94c2359e9d9c28b756",
        "meridian_promotable": bool(meridian_decision["promotable"]),
        "meridian_nonpromotion_reasons": meridian_decision["reasons"],
        "strongest_baseline": "C5_certainty_equivalent_mpc",
        "input_hashes": {name: sha256_file(path) for name, path in paths.items()},
    }
    atomic_write_json(development / "qualification_gates.json", payload)
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
