"""Fail-closed synchronized JAX GPU preflight receipt generator."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path

os.environ["MERIDIAN_BACKEND"] = "jax"

import jax
import jax.numpy as jnp
import meridian

from adapt_mkt.exceptions import GPURequiredError
from adapt_mkt.io import atomic_write_json


def main() -> None:
    gpu_devices = [device for device in jax.devices() if device.platform == "gpu"]
    if not gpu_devices:
        raise GPURequiredError(
            "GPU_REQUIRED: CUDA-enabled JAX did not detect an NVIDIA GPU. "
            "Expensive model execution is prohibited."
        )
    size = 4096
    left = jnp.ones((size, size), dtype=jnp.float32)
    started = time.perf_counter()
    result = (left @ left).block_until_ready()
    elapsed = time.perf_counter() - started
    nvidia_smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    receipt = {
        "schema_version": 1,
        "status": "PASS",
        "backend": jax.default_backend(),
        "jax_version": jax.__version__,
        "meridian_version": meridian.__version__,
        "python": platform.python_version(),
        "devices": [str(device) for device in jax.devices()],
        "gpu_devices": [str(device) for device in gpu_devices],
        "matrix_shape": [size, size],
        "dtype": "float32",
        "synchronized_result": float(result[0, 0]),
        "synchronized_seconds": elapsed,
        "nvidia_smi_after_compute": nvidia_smi,
        "meridian_backend_environment": os.environ["MERIDIAN_BACKEND"],
        "meridian_sampling_status": "PENDING",
    }
    digest = atomic_write_json(Path("artifacts/runtime/GPU_PREFLIGHT.json"), receipt)
    print(json.dumps({"receipt_sha256": digest, **receipt}, indent=2))


if __name__ == "__main__":
    main()
