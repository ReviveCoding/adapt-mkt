"""Apply the frozen promotion rule before any GeoLift E12 truth is generated."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol import verify_manifest


def main() -> None:
    root = Path.cwd()
    output = root / "artifacts/locked/recommendation_receipt.json"
    if output.exists():
        print(output.read_text(encoding="utf-8"))
        return
    manifest = json.loads(
        (root / "artifacts/freeze/freeze_manifest.json").read_text(encoding="utf-8")
    )
    verification = verify_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"protected protocol changed: {verification}")
    config = yaml.safe_load((root / "configs/locked_protocol.yaml").read_text(encoding="utf-8"))
    e06_path = root / "artifacts/locked/E06.json"
    e06 = json.loads(e06_path.read_text(encoding="utf-8"))
    primary = e06["primary_contrast"]
    bssa_promoted = (
        float(primary["estimate"]) > 0
        and float(primary["one_sided_p"]) < 0.05
        and all(
            row["constraint_violations"] == 0
            for row in json.loads(
                (root / "artifacts/locked/E02B.json").read_text(encoding="utf-8")
            )["rows"]
        )
    )
    selected = "BSSA" if bssa_promoted else config["statistics"]["strongest_baseline"]
    receipt = {
        "protocol_status": "LOCKED_RECOMMENDATION_FROZEN",
        "protocol_identity": verification.protocol_identity,
        "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "promotion_rule": config["statistics"]["promotion_rule"],
        "primary_estimate": primary["estimate"],
        "primary_one_sided_p": primary["one_sided_p"],
        "bssa_promoted": bssa_promoted,
        "selected_policy": selected,
        "e06_sha256": sha256_file(e06_path),
        "geolift_truth_generated_before_receipt": False,
    }
    digest = atomic_write_json(output, receipt)
    print(json.dumps({"sha256": digest, **receipt}, indent=2))


if __name__ == "__main__":
    main()
