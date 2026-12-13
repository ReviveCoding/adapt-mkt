"""Closed-loop policy replay and atomic result summaries."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np

from adapt_mkt.policies.base import Policy
from adapt_mkt.seeds import derive_seed
from adapt_mkt.simulator.environment import GeoChannelEnvironment
from adapt_mkt.simulator.schema import SimulatorConfig
from adapt_mkt.simulator.world import WorldTape


@dataclass(frozen=True)
class EpisodeResult:
    policy: str
    world_seed: int
    cumulative_incremental_kpi: float
    cumulative_incremental_value: float
    total_spend: float
    budget_utilization: float
    churn: float
    missing_observations: int
    constraint_violations: int
    period_values: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def replay_policy(
    policy: Policy,
    config: SimulatorConfig,
    tape: WorldTape,
    decay: np.ndarray,
    saturation_half: np.ndarray,
    *,
    equality: bool = True,
    online_update: bool = True,
) -> EpisodeResult:
    """Replay one policy without exposing the truth tape through its interface."""
    policy.reset()
    environment = GeoChannelEnvironment(
        config, tape, decay, saturation_half, online_update=online_update, on_release=policy.observe
    )
    rng = np.random.default_rng(derive_seed(tape.seed, f"policy:{policy.name}"))
    values: list[float] = []
    missing = 0
    churn = 0.0
    previous = np.zeros(config.shape)
    for _ in range(config.periods):
        state = environment.observable_state(equality=equality)
        action = policy.action(state, rng)
        observation = environment.step(action, equality=equality)
        churn += float(np.abs(action - previous).sum())
        previous = action
        values.append(observation.monetary_value)
        missing += int(observation.missing)
    return EpisodeResult(
        policy=policy.name,
        world_seed=tape.seed,
        cumulative_incremental_kpi=environment.total_incremental_kpi,
        cumulative_incremental_value=environment.total_value,
        total_spend=environment.total_spend,
        budget_utilization=environment.total_spend / config.horizon_budget,
        churn=churn,
        missing_observations=missing,
        constraint_violations=0,
        period_values=tuple(values),
    )


def paired_replay(
    policies: Iterable[Policy],
    config: SimulatorConfig,
    tapes: Iterable[WorldTape],
    decay: np.ndarray,
    saturation_half: np.ndarray,
    *,
    equality: bool = True,
) -> list[EpisodeResult]:
    """Evaluate every policy on every identical exogenous tape."""
    cohort = tuple(policies)
    if not cohort:
        raise ValueError("paired replay requires at least one policy")
    results: list[EpisodeResult] = []
    for tape in tapes:
        batch = [
            replay_policy(policy, config, tape, decay, saturation_half, equality=equality)
            for policy in cohort
        ]
        if len(batch) != len(cohort) or any(row.world_seed != tape.seed for row in batch):
            raise RuntimeError("incomplete paired replay")
        results.extend(batch)
    return results
