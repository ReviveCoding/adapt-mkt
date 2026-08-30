"""CUDA JAX qualification guard."""

from __future__ import annotations

from adapt_mkt.exceptions import GPURequiredError


def require_jax_gpu():  # type: ignore[no-untyped-def]
    import jax

    devices = [device for device in jax.devices() if device.platform == "gpu"]
    if not devices:
        raise GPURequiredError(
            "GPU_REQUIRED: CUDA-enabled JAX did not detect an NVIDIA GPU. "
            "Expensive model execution is prohibited."
        )
    return devices
