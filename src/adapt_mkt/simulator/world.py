"""Versioned exogenous WorldTape generation and public-view separation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from adapt_mkt.io import stable_hash
from adapt_mkt.seeds import derive_seed
from adapt_mkt.simulator.schema import SimulatorConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class PublicWorldTape:
    """Exogenous quantities observable period-by-period by a controller."""

    seed: int
    costs: FloatArray
    availability: BoolArray
    controls: FloatArray
    missingness: BoolArray


@dataclass(frozen=True)
class WorldTape:
    """Full simulator tape. This object must never cross the policy interface."""

    version: str
    seed: int
    process_noise: FloatArray
    observation_noise: FloatArray
    baseline_shocks: FloatArray
    geo_shocks: FloatArray
    channel_shocks: FloatArray
    costs: FloatArray
    availability: BoolArray
    controls: FloatArray
    missingness: BoolArray
    latent_effectiveness: FloatArray
    structural_break_period: int | None

    def public(self) -> PublicWorldTape:
        """Return the non-truth exogenous view used to construct observations."""
        return PublicWorldTape(
            seed=self.seed,
            costs=self.costs.copy(),
            availability=self.availability.copy(),
            controls=self.controls.copy(),
            missingness=self.missingness.copy(),
        )

    def manifest(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": self.version,
            "seed": self.seed,
            "shape": list(self.latent_effectiveness.shape),
            "structural_break_period": self.structural_break_period,
            "array_hashes": {},
        }
        for name in (
            "process_noise",
            "observation_noise",
            "baseline_shocks",
            "geo_shocks",
            "channel_shocks",
            "costs",
            "availability",
            "controls",
            "missingness",
            "latent_effectiveness",
        ):
            array = np.ascontiguousarray(getattr(self, name))
            payload["array_hashes"][name] = stable_hash(
                {
                    "dtype": str(array.dtype),
                    "shape": list(array.shape),
                    "bytes": array.tobytes().hex(),
                }
            )
        payload["manifest_sha256"] = stable_hash(payload)
        return payload


def generate_world_tape(config: SimulatorConfig, seed: int) -> WorldTape:
    """Pregenerate all exogenous randomness and the truth-only latent path."""
    rng = np.random.default_rng(derive_seed(seed, "world-tape"))
    t, g, c = config.periods, config.geographies, config.channels
    process = rng.normal(0.0, config.process_noise, size=(t, g, c))
    observation = rng.normal(0.0, config.observation_noise, size=t)
    baseline = rng.normal(0.0, 5.0, size=t)
    geo_shocks = rng.normal(0.0, 1.0, size=(t, g))
    channel_shocks = rng.multivariate_normal(np.zeros(c), 0.01 * (0.35 + 0.65 * np.eye(c)), size=t)
    cost_level = rng.lognormal(mean=0.0, sigma=0.15, size=(g, c))
    cost_noise = rng.lognormal(mean=0.0, sigma=0.08, size=(t, g, c))
    costs = cost_level[None, :, :] * cost_noise
    availability = rng.random((t, g, c)) > 0.04
    controls = rng.normal(size=(t, g, 2))
    missingness = rng.random(t) < 0.02
    initial = rng.lognormal(mean=-0.1, sigma=0.25, size=(g, c))
    latent = np.empty((t, g, c), dtype=np.float64)
    break_period: int | None = None
    if rng.random() < config.structural_break_probability and t >= 8:
        break_period = int(rng.integers(t // 3, 2 * t // 3))
    current = initial
    for period in range(t):
        drift = process[period] + channel_shocks[period][None, :]
        current = np.clip(current * np.exp(drift), 0.05, 5.0)
        if break_period == period:
            current = current * rng.lognormal(mean=-0.05, sigma=0.25, size=(1, c))
        latent[period] = current
    return WorldTape(
        version="world-tape-v1",
        seed=seed,
        process_noise=process,
        observation_noise=observation,
        baseline_shocks=baseline,
        geo_shocks=geo_shocks,
        channel_shocks=channel_shocks,
        costs=costs,
        availability=availability,
        controls=controls,
        missingness=missingness,
        latent_effectiveness=latent,
        structural_break_period=break_period,
    )
