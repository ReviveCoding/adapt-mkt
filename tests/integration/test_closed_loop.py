import numpy as np

from adapt_mkt.evaluation.replay import replay_policy
from adapt_mkt.policies.baselines import EqualAllocation
from adapt_mkt.simulator.schema import SimulatorConfig
from adapt_mkt.simulator.world import generate_world_tape


def test_closed_loop_exact_budget_and_determinism() -> None:
    config = SimulatorConfig(
        geographies=3,
        channels=2,
        periods=4,
        horizon_budget=400.0,
        period_cap=100.0,
        structural_break_probability=0.0,
    )
    tape = generate_world_tape(config, 11)
    decay = np.array([0.4, 0.7])
    half = np.array([20.0, 30.0])
    first = replay_policy(EqualAllocation(), config, tape, decay, half)
    second = replay_policy(EqualAllocation(), config, tape, decay, half)
    assert first == second
    assert first.total_spend == config.horizon_budget
    assert first.budget_utilization == 1.0
