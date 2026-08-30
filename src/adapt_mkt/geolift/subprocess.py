"""Auditable Python-to-R execution boundary for official GeoLift scripts."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from adapt_mkt.io import atomic_write_text


@dataclass(frozen=True)
class RExecution:
    command: tuple[str, ...]
    exit_code: int
    log_path: str
    log_sha256: str


def run_rscript(
    rscript: Path,
    script: Path,
    arguments: list[str],
    log_path: Path,
    *,
    cwd: Path,
) -> RExecution:
    """Run one R script, seal merged console output, and fail with exact evidence."""
    command = (str(rscript), str(script), *arguments)
    completed = subprocess.run(command, cwd=cwd, check=False, capture_output=True, text=True)
    log = f"STDOUT\n{completed.stdout}\nSTDERR\n{completed.stderr}"
    digest = atomic_write_text(log_path, log)
    execution = RExecution(command, completed.returncode, str(log_path), digest)
    if completed.returncode != 0:
        raise RuntimeError(
            f"R subprocess failed with exit {completed.returncode}; log={log_path}; "
            f"command={' '.join(command)}"
        )
    return execution
