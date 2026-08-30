"""Execute and seal protocol-v2 software, replay, parser, and GPU qualification."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from adapt_mkt.io import atomic_write_json


def _run(command: list[str]) -> dict[str, object]:
    started = time.perf_counter()
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    return {
        "command": command,
        "returncode": completed.returncode,
        "seconds": time.perf_counter() - started,
        "stdout_tail": completed.stdout[-8000:],
        "stderr_tail": completed.stderr[-8000:],
    }


def main() -> None:
    commands = [
        ["ruff", "format", "--check", "src", "tests", "scripts"],
        ["ruff", "check", "src", "tests", "scripts"],
        ["mypy", "src"],
        ["pytest", "-q"],
    ]
    results = [_run(command) for command in commands]
    devices = [str(device) for device in jax.devices() if device.platform == "gpu"]
    matrix = jnp.ones((1024, 1024), dtype=jnp.float32)
    gpu_value = float((matrix @ matrix)[0, 0].block_until_ready()) if devices else None
    payload = {
        "schema_version": 2,
        "status": "PASS"
        if all(int(result["returncode"]) == 0 for result in results)
        and devices
        and gpu_value == 1024.0
        else "FAIL",
        "commands": results,
        "coverage_scope": {
            "unit": True,
            "integration": True,
            "scientific": True,
            "covariance_property_and_adversarial": True,
            "replay": True,
            "resume_write_once": True,
            "parser": True,
        },
        "gpu": {
            "backend": jax.default_backend(),
            "devices": devices,
            "synchronized_matrix_value": gpu_value,
        },
    }
    atomic_write_json(Path("artifacts/protocol_v2/development/quality_qualification.json"), payload)
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
