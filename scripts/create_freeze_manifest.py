"""Create the protected scientific manifest after a passing independent audit."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol import create_manifest


def git_output(*arguments: str) -> str:
    completed = subprocess.run(["git", *arguments], check=False, capture_output=True, text=True)
    return completed.stdout.strip() if completed.returncode == 0 else "UNAVAILABLE"


def main() -> None:
    root = Path.cwd()
    audit_path = root / "artifacts/development/QUALIFICATION_GATES.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["status"] != "PASS" or not audit["no_locked_outcome_generated_or_accessed"]:
        raise RuntimeError("freeze requires a passing no-locked-outcome audit")
    metadata = {
        "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "authoritative_prompt_sha256": (
            "9154d40798350f9d1b014586f50d54ae483bc937b47681e5c0ba87fed20ee6eb"
        ),
        "qualification_sha256": sha256_file(audit_path),
        "environment_sha256": sha256_file(root / "artifacts/runtime/E00_ENVIRONMENT.json"),
        "gpu_preflight_sha256": sha256_file(root / "artifacts/runtime/GPU_PREFLIGHT.json"),
        "dataset_manifest_sha256": sha256_file(root / "data/manifests/datasets.json"),
        "dependency_lock_sha256": sha256_file(root / "uv.lock"),
        "git_branch": git_output("branch", "--show-current"),
        "git_parent": git_output("rev-parse", "HEAD"),
        "git_user_name": git_output("config", "user.name"),
        "git_user_email": git_output("config", "user.email"),
        "freeze_tag": "protocol-freeze-v1",
    }
    manifest = create_manifest(root, metadata)
    digest = atomic_write_json(root / "artifacts/freeze/freeze_manifest.json", manifest)
    print(
        json.dumps(
            {
                "status": "FREEZE_MANIFEST_CREATED",
                "protocol_identity": manifest["protocol_identity"],
                "manifest_sha256": digest,
                "protected_files": len(manifest["files"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
