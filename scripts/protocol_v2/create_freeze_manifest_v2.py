"""Create the protocol-v2 protected source-tree manifest after qualification."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol_v2.freeze import create_v2_manifest


def _git(*arguments: str) -> str:
    result = subprocess.run(["git", *arguments], check=True, capture_output=True, text=True)
    return result.stdout.strip()


def main() -> None:
    root = Path.cwd()
    qualification_path = root / "artifacts/protocol_v2/development/qualification_gates.json"
    qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
    if (
        qualification["status"] != "PASS"
        or not qualification["no_recovery_2_locked_outcome_generated_or_accessed"]
    ):
        raise RuntimeError("v2 freeze requires passing development gates and no locked outcome")
    metadata = {
        "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "parent_protocol_identity": (
            "5994d1b120292d338385184039d4c3e4477b96fdd2f7fc632d93785af7892efd"
        ),
        "qualification_sha256": sha256_file(qualification_path),
        "dependency_lock_sha256": sha256_file(root / "uv.lock"),
        "git_branch": _git("branch", "--show-current"),
        "git_parent": _git("rev-parse", "HEAD"),
        "freeze_tag": "protocol-freeze-v2-recovery-2",
    }
    manifest = create_v2_manifest(root, metadata)
    path = root / "artifacts/protocol_v2/freeze/freeze_manifest_v2_recovery_2.json"
    digest = atomic_write_json(path, manifest)
    print(
        json.dumps(
            {
                "status": "FREEZE_MANIFEST_CREATED",
                "protocol_identity": manifest["protocol_identity"],
                "source_tree_hash": digest,
                "protected_files": len(manifest["files"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
