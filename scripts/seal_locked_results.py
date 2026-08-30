"""Verify locked completeness and seal every result artifact hash."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol import verify_manifest


def main() -> None:
    root = Path.cwd()
    output = root / "artifacts/locked/result_manifest.json"
    if output.exists():
        print(output.read_text(encoding="utf-8"))
        return
    freeze = json.loads(
        (root / "artifacts/freeze/freeze_manifest.json").read_text(encoding="utf-8")
    )
    verification = verify_manifest(root, freeze)
    if not verification.valid:
        raise RuntimeError(f"protected protocol changed: {verification}")
    required = [
        "locked_start_receipt.json",
        "E03.json",
        "E02A.json",
        "E02B.json",
        "E04.json",
        "E05.json",
        "E06.json",
        "E07.json",
        "E08.json",
        "E09.json",
        "E10.json",
        "SEQUENTIAL_COMPLETE.json",
        "recommendation_receipt.json",
        "E12.json",
    ]
    missing = [name for name in required if not (root / "artifacts/locked" / name).is_file()]
    if missing:
        raise RuntimeError(f"locked result artifacts missing: {missing}")
    files = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted((root / "artifacts/locked").rglob("*"))
        if path.is_file() and path != output and path.name != ".gitkeep"
    }
    receipt = {
        "status": "PASS",
        "protocol_status": "LOCKED_SEALED",
        "protocol_identity": verification.protocol_identity,
        "sealed_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "required_artifacts": required,
        "artifact_count": len(files),
        "files": files,
        "protected_hashes_verified": True,
    }
    digest = atomic_write_json(output, receipt)
    print(json.dumps({"sha256": digest, **receipt}, indent=2))


if __name__ == "__main__":
    main()
