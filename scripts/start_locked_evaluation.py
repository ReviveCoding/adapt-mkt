"""Write the one-way locked-start receipt after freeze verification."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol import verify_manifest


def main() -> None:
    root = Path.cwd()
    output = root / "artifacts/locked/locked_start_receipt.json"
    if output.exists():
        print(output.read_text(encoding="utf-8"))
        return
    manifest_path = root / "artifacts/freeze/freeze_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verification = verify_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"cannot start locked evaluation: {verification}")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    tag = subprocess.run(
        ["git", "rev-list", "-n", "1", "protocol-freeze-v1"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != tag:
        raise RuntimeError("HEAD is not the immutable protocol-freeze tag target")
    prior_locked = [
        str(path.relative_to(root))
        for path in (root / "artifacts/locked").rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    ]
    if prior_locked:
        raise RuntimeError(f"unexpected pre-start locked artifacts: {prior_locked}")
    receipt = {
        "event": "LOCKED_EVALUATION_STARTED",
        "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "protocol_identity": verification.protocol_identity,
        "freeze_commit": head,
        "freeze_tag": "protocol-freeze-v1",
        "freeze_manifest_sha256": sha256_file(manifest_path),
        "protected_hashes_verified": True,
        "prior_locked_artifacts": [],
    }
    digest = atomic_write_json(output, receipt)
    print(json.dumps({"sha256": digest, **receipt}, indent=2))


if __name__ == "__main__":
    main()
