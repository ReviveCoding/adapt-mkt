"""Fail CI if the required CPU environment contains CUDA packages or devices."""

from importlib.metadata import distributions

import jax

installed = {
    distribution.metadata["Name"].lower().replace("_", "-") for distribution in distributions()
}
forbidden = sorted(name for name in installed if name.startswith("nvidia-") or "cuda" in name)
if forbidden:
    raise SystemExit(f"CUDA distributions installed in CPU CI: {forbidden}")
if jax.default_backend() != "cpu":
    raise SystemExit(f"expected CPU JAX backend, got {jax.default_backend()}")
print(f"JAX {jax.__version__}; devices={jax.devices()}")
