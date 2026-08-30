"""Generate the reproducible Phase E00 environment receipt."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from adapt_mkt.io import atomic_write_json


def command(args: list[str], *, encoding: str = "utf-8") -> dict[str, object]:
    completed = subprocess.run(args, capture_output=True, check=False)
    return {
        "command": args,
        "exit_code": completed.returncode,
        "stdout": completed.stdout.decode(encoding, errors="replace").strip(),
        "stderr": completed.stderr.decode(encoding, errors="replace").strip(),
    }


def main() -> None:
    workspace = Path.cwd()
    disk = shutil.disk_usage(workspace)
    receipt = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "logical_processors": os.cpu_count(),
        "workspace": str(workspace.resolve()),
        "disk_bytes": {"total": disk.total, "used": disk.used, "free": disk.free},
        "commands": {
            "nvidia_smi": command(["nvidia-smi"]),
            "git_version": command(["git", "--version"]),
            "git_status": command(["git", "status", "--short", "--branch"]),
            "git_identity_name": command(["git", "config", "--get", "user.name"]),
            "git_identity_email": command(["git", "config", "--get", "user.email"]),
            "wsl_status": command(["wsl", "--status"], encoding="utf-16-le"),
            "wsl_list": command(["wsl", "--list", "--verbose"], encoding="utf-16-le"),
            "docker_version": command(["docker", "version"]),
            "powershell_version": command(
                ["pwsh", "-NoProfile", "-Command", "$PSVersionTable.PSVersion.ToString()"]
            ),
        },
        "official_references_checked": [
            "https://learn.chatgpt.com/docs/developer-commands",
            "https://learn.chatgpt.com/docs/sandboxing/auto-review",
            "https://docs.jax.dev/en/latest/installation.html",
            "https://developers.google.com/meridian/docs/user-guide/installing",
            "https://developers.google.com/meridian/docs/advanced-modeling/using-jax",
            "https://ailab.criteo.com/criteo-uplift-prediction-dataset/",
            "https://github.com/criteo-research/large-scale-ITE-UM-benchmark",
            "https://facebookincubator.github.io/GeoLift/docs/GettingStarted/Walkthrough/",
            "https://facebookincubator.github.io/GeoLift/docs/GettingStarted/MultiCellWalkthrough/",
        ],
        "phase_0_conclusion": (
            "Environment inspection complete; qualification gates remain in progress."
        ),
    }
    digest = atomic_write_json(Path("artifacts/runtime/E00_ENVIRONMENT.json"), receipt)
    Path("artifacts/runtime/NVIDIA_SMI_START.txt").write_text(
        str(receipt["commands"]["nvidia_smi"]["stdout"]) + "\n", encoding="utf-8"
    )
    print(json.dumps({"receipt_sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
