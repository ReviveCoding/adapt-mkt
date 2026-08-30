"""Execute and receipt the complete pre-freeze software quality gate."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from adapt_mkt.io import atomic_write_json


def main() -> None:
    commands = [
        [sys.executable, "-m", "ruff", "format", "--check", "src", "tests", "scripts"],
        [sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"],
        [sys.executable, "-m", "mypy", "src"],
        [
            sys.executable,
            "-m",
            "pytest",
            "--cov=adapt_mkt",
            "--cov-branch",
            "--cov-report=term",
            "--cov-fail-under=80",
            "-q",
        ],
    ]
    started = time.perf_counter()
    rows: list[dict[str, object]] = []
    for command in commands:
        command_started = time.perf_counter()
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        rows.append(
            {
                "command": command,
                "exit_code": completed.returncode,
                "runtime_seconds": time.perf_counter() - command_started,
                "stdout_tail": completed.stdout[-4000:],
                "stderr_tail": completed.stderr[-4000:],
            }
        )
        if completed.returncode != 0:
            break
    receipt = {
        "status": "PASS"
        if len(rows) == len(commands) and all(row["exit_code"] == 0 for row in rows)
        else "FAIL",
        "coverage_threshold_percent": 80,
        "commands": rows,
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_write_json(Path("artifacts/development/QUALITY.json"), receipt)
    print(json.dumps(receipt, indent=2))
    if receipt["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
