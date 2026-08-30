"""Verify immutable v1 evidence and complete protocol-v2 locked evidence."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol_v2.freeze import verify_v2_manifest


def main() -> None:
    root = Path.cwd()
    manifest_path = root / "artifacts/protocol_v2/freeze/freeze_manifest_v2.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verification = verify_v2_manifest(root, manifest)
    sequential_path = root / "artifacts/protocol_v2/locked/sequential_summary.json"
    meridian_path = root / "artifacts/protocol_v2/locked/meridian_posterior_receipt.json"
    geolift_path = root / "artifacts/protocol_v2/locked/geolift_e12_summary.json"
    required = (sequential_path, meridian_path, geolift_path)
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"protocol-v2 locked evidence missing: {missing}")
    artifacts = [json.loads(path.read_text(encoding="utf-8")) for path in required]
    units = list((root / "artifacts/protocol_v2/locked/units/sequential").rglob("*.json"))
    v1_tag = subprocess.run(
        ["git", "rev-list", "-n", "1", "protocol-freeze-v1"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    v2_tag = subprocess.run(
        ["git", "rev-list", "-n", "1", "protocol-freeze-v2"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    v1_diff = subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            "5e4f1531228449a2b686fe94c2359e9d9c28b756",
            "--",
            "artifacts/locked",
            "artifacts/freeze",
            "TERMINAL_FAILURE_REPORT.md",
        ],
        check=False,
    )
    gates = {
        "protected_v2_source_valid": verification.valid,
        "v1_freeze_tag_preserved": v1_tag == "9c6063ab8a321f3cea305303d1915a7bd896db96",
        "v1_locked_evidence_unchanged": v1_diff.returncode == 0,
        "v2_freeze_tag_resolves": len(v2_tag) == 40,
        "locked_identity_consistent": all(
            artifact.get("protocol_identity") == verification.protocol_identity
            for artifact in artifacts
        ),
        "sequential_units_complete": len(units) == 96,
        "meridian_posterior_completed": artifacts[1]["sampling"]["sample_posterior_completed"]
        is True,
        "geolift_truth_boundary": artifacts[2]["truth_boundary"]
        == "inference JSON validated and hashed before truth read",
        "negative_findings_preserved": artifacts[0]["negative_and_null_findings_preserved"] is True,
    }
    payload = {
        "schema_version": 2,
        "status": "PASS" if all(gates.values()) else "FAIL",
        "protocol_identity": verification.protocol_identity,
        "v1_protocol_identity": (
            "5994d1b120292d338385184039d4c3e4477b96fdd2f7fc632d93785af7892efd"
        ),
        "v1_result": "TERMINAL_FAILURE",
        "v2_freeze_commit": v2_tag,
        "gates": gates,
        "artifact_hashes": {str(path.relative_to(root)): sha256_file(path) for path in required},
    }
    atomic_write_json(root / "artifacts/protocol_v2/reports/final_verification.json", payload)
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
