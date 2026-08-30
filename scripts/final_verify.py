"""Independently verify frozen identity, results, reports, and claim consistency."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol import verify_manifest


def load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    root = Path.cwd()
    freeze = load(root / "artifacts/freeze/freeze_manifest.json")
    verification = verify_manifest(root, freeze)
    result_manifest = load(root / "artifacts/locked/result_manifest.json")
    result_hashes_valid = all(
        (root / relative).is_file() and sha256_file(root / relative) == digest
        for relative, digest in result_manifest["files"].items()
    )
    e02 = load(root / "artifacts/locked/E02B.json")
    e06 = load(root / "artifacts/locked/E06.json")
    recommendation = load(root / "artifacts/locked/recommendation_receipt.json")
    strongest = str(e06["strongest_baseline"])
    rows = e02["rows"]
    seeds = [int(seed) for seed in e06["world_seeds"]]
    lookup = {
        (int(row["world_seed"]), str(row["policy"])): float(row["cumulative_incremental_value"])
        for row in rows
    }
    recomputed = float(
        np.mean([lookup[(seed, "BSSA")] - lookup[(seed, strongest)] for seed in seeds])
    )
    stored = float(e06["primary_contrast"]["estimate"])
    primary_consistent = abs(recomputed - stored) <= 1e-9
    expected_recommendation = (
        "BSSA" if stored > 0 and float(e06["primary_contrast"]["one_sided_p"]) < 0.05 else strongest
    )
    recommendation_consistent = recommendation["selected_policy"] == expected_recommendation
    e12 = load(root / "artifacts/locked/E12.json")
    e12_hashes_valid = all(
        sha256_file(root / f"artifacts/locked/e12_inference/{seed}.json") == digest
        for seed, digest in e12["inference_artifact_hashes"].items()
    )
    required_reports = [
        root / "FINAL_TECHNICAL_REPORT.md",
        root / "RESUME_EVIDENCE.md",
        root / "CODEX_FINAL_SUMMARY.md",
        root / "artifacts/reports/executive_summary.md",
        root / "artifacts/reports/statistical_analysis.md",
        root / "artifacts/reports/reproducibility.md",
        root / "artifacts/reports/claim_ledger.csv",
    ]
    reports_exist = all(path.is_file() for path in required_reports)
    with (root / "artifacts/reports/claim_ledger.csv").open(encoding="utf-8", newline="") as handle:
        claims = list(csv.DictReader(handle))
    ledger_valid = bool(claims) and all(
        row["artifact_path"]
        and row["protocol_status"]
        and row["allowed_resume_wording"]
        and row["prohibited_overstatement"]
        for row in claims
    )
    summary_text = (root / "CODEX_FINAL_SUMMARY.md").read_text(encoding="utf-8")
    summary_consistent = (
        verification.protocol_identity in summary_text and f"{stored:.3f}" in summary_text
    )
    checks = {
        "protected_hashes": verification.valid,
        "sealed_result_hashes": result_hashes_valid,
        "primary_recomputation": primary_consistent,
        "recommendation_rule": recommendation_consistent,
        "e12_inference_hashes": e12_hashes_valid,
        "required_reports": reports_exist,
        "claim_ledger": ledger_valid,
        "summary_consistency": summary_consistent,
        "quality_gate": load(root / "artifacts/development/QUALITY.json")["status"] == "PASS",
    }
    report_hashes = {
        path.relative_to(root).as_posix(): sha256_file(path) for path in required_reports
    }
    receipt = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "verified_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "protocol_identity": verification.protocol_identity,
        "checks": checks,
        "recomputed_primary_estimate": recomputed,
        "stored_primary_estimate": stored,
        "report_hashes": report_hashes,
    }
    atomic_write_json(root / "artifacts/reports/FINAL_VERIFICATION.json", receipt)
    atomic_write_json(
        root / "artifacts/reports/report_manifest.json",
        {
            "status": receipt["status"],
            "protocol_identity": verification.protocol_identity,
            "files": report_hashes,
        },
    )
    print(json.dumps(receipt, indent=2))
    if receipt["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
