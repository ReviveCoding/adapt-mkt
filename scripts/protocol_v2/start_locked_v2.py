"""Create the one-way protocol-v2 locked-start receipt."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol_v2.freeze import verify_v2_manifest


def main() -> None:
    root = Path.cwd()
    output = root / "artifacts/protocol_v2/locked/recovery_2/locked_start_receipt.json"
    if output.exists():
        print(output.read_text(encoding="utf-8"))
        return
    manifest_path = root / "artifacts/protocol_v2/freeze/freeze_manifest_v2_recovery_2.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verification = verify_v2_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"cannot start protocol-v2 locked evaluation: {verification}")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    tag = subprocess.run(
        ["git", "rev-list", "-n", "1", "protocol-freeze-v2-recovery-2"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != tag:
        raise RuntimeError("HEAD is not the protocol-freeze-v2-recovery-2 tag target")
    prior = [
        str(path.relative_to(root))
        for path in output.parent.rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    ]
    if prior:
        raise RuntimeError(f"unexpected pre-start protocol-v2 locked artifacts: {prior}")
    receipt = {
        "event": "PROTOCOL_V2_LOCKED_EVALUATION_STARTED",
        "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "protocol_identity": verification.protocol_identity,
        "freeze_commit": head,
        "freeze_tag": "protocol-freeze-v2-recovery-2",
        "freeze_manifest_sha256": sha256_file(manifest_path),
        "protected_hashes_verified": True,
        "prior_locked_artifacts": [],
    }
    atomic_write_json(output, receipt)


if __name__ == "__main__":
    main()
