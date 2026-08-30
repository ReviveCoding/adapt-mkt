"""Run a minimal actual Meridian JAX sampling call and seal a receipt."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

os.environ["MERIDIAN_BACKEND"] = "jax"

import jax
import meridian
from meridian.model import model

from adapt_mkt.exceptions import GPURequiredError
from adapt_mkt.io import atomic_write_json
from adapt_mkt.meridian_baseline.integration import load_official_sample


def main() -> None:
    gpu_devices = [device for device in jax.devices() if device.platform == "gpu"]
    if not gpu_devices:
        raise GPURequiredError("GPU_REQUIRED: Meridian JAX smoke sampling cannot run")
    source = Path("data/raw/meridian_geo_all_channels.csv")
    input_data, schema = load_official_sample(source)
    mmm = model.Meridian(input_data=input_data)
    started = time.perf_counter()
    mmm.sample_prior(n_draws=2, seed=73001)
    elapsed = time.perf_counter() - started
    prior = mmm.inference_data.prior
    receipt = {
        "schema_version": 1,
        "status": "PASS",
        "meridian_version": meridian.__version__,
        "backend": jax.default_backend(),
        "gpu_devices": [str(device) for device in gpu_devices],
        "sample_call": "Meridian.sample_prior(n_draws=2, seed=73001)",
        "elapsed_seconds": elapsed,
        "prior_dimensions": {name: int(value) for name, value in prior.sizes.items()},
        "prior_variables": sorted(prior.data_vars),
        "input_geographies": int(input_data.kpi.sizes["geo"]),
        "input_periods": int(input_data.kpi.sizes["time"]),
        "detected_paid_channels": list(schema.channels),
        "nvidia_smi_after_sampling": subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
    }
    digest = atomic_write_json(Path("artifacts/runtime/MERIDIAN_JAX_SMOKE.json"), receipt)
    print(json.dumps({"receipt_sha256": digest, **receipt}, indent=2))


if __name__ == "__main__":
    main()
