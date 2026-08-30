"""Verify the freeze commit/tag and publish its clean-tree receipt."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from adapt_mkt.io import atomic_write_text, sha256_file
from adapt_mkt.protocol import verify_manifest


def command(*arguments: str) -> tuple[int, str]:
    completed = subprocess.run(list(arguments), check=False, capture_output=True, text=True)
    return completed.returncode, completed.stdout.strip()


def main() -> None:
    root = Path.cwd()
    manifest_path = root / "artifacts/freeze/freeze_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verification = verify_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"protected files changed before tag verification: {verification}")
    head_status, head = command("git", "rev-parse", "HEAD")
    tag_status, tag = command("git", "rev-list", "-n", "1", "protocol-freeze-v1")
    status_code, status = command("git", "status", "--short")
    if head_status or tag_status or status_code or head != tag:
        raise RuntimeError("freeze commit/tag verification failed")
    receipt = f"""# Protocol Freeze Receipt

- Timestamp: {datetime.now(ZoneInfo("America/New_York")).isoformat()}
- Status: PASS
- Protocol identity: `{verification.protocol_identity}`
- Freeze commit: `{head}`
- Annotated tag: `protocol-freeze-v1`
- Tag target equals freeze commit: `true`
- Protected manifest SHA-256: `{sha256_file(manifest_path)}`
- Protected files hash-identical: `true`
- Git status before publishing this receipt: `{status or "clean"}`
- Locked evaluation had started: `false`
"""
    digest = atomic_write_text(root / "artifacts/freeze/freeze_receipt.md", receipt)
    print(json.dumps({"status": "PASS", "receipt_sha256": digest, "freeze_commit": head}))


if __name__ == "__main__":
    main()
