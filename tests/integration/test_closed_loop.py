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


def test_released_feedback_matches_original_action_and_noisy_increment() -> None:
    from unittest.mock import Mock, patch

    from adapt_mkt.policies.baselines import TrailingEfficiency

    config = SimulatorConfig(
        geographies=2, channels=2, periods=5, horizon_budget=500, period_cap=100, outcome_delay=2
    )
    tape = generate_world_tape(config, 1)
    tape.missingness[:] = False
    tape.missingness[1] = True
    tape.observation_noise[0] = 2.5
    policy = TrailingEfficiency()
    events = Mock()
    events.attach_mock(Mock(wraps=policy.action), "choose")
    events.attach_mock(Mock(wraps=policy.observe), "update")

    with (
        patch.object(policy, "action", events.choose),
        patch.object(policy, "observe", events.update),
    ):
        result = replay_policy(policy, config, tape, np.array([0.4, 0.7]), np.array([20, 30]))
    assert [call[0] for call in events.mock_calls] == [
        "choose",
        "choose",
        "choose",
        "update",
        "choose",
        "choose",
    ]
    state, action, feedback = events.update.call_args.args
    assert state.period == 0
    np.testing.assert_allclose(action, events.choose.call_args_list[1].args[0].previous_allocation)
    expected = result.period_values[0] / config.value_per_kpi + 2.5
    assert np.isclose(feedback.incremental_kpi, expected)
    assert np.isclose(feedback.monetary_value, expected * config.value_per_kpi)
    assert policy.numerator is not None and np.isclose(policy.numerator.sum(), expected)
    assert result.missing_observations == 1


def test_paired_iterator_preserves_all_worlds_and_unreleased_rewards() -> None:
    from adapt_mkt.evaluation.replay import paired_replay
    from adapt_mkt.policies.baselines import LinUCBAllocation, TrailingEfficiency

    config = SimulatorConfig(
        geographies=2, channels=2, periods=4, horizon_budget=400, period_cap=100, outcome_delay=4
    )
    c1, c3 = TrailingEfficiency(), LinUCBAllocation()
    tapes = [generate_world_tape(config, seed) for seed in (1, 2)]
    rows = paired_replay(
        iter([c1, c3]), config, iter(tapes), np.array([0.4, 0.7]), np.array([20, 30])
    )
    assert [(r.world_seed, r.policy) for r in rows] == [
        (seed, name) for seed in (1, 2) for name in (c1.name, c3.name)
    ]
    assert c1.numerator is None
    assert c3.response is not None and not c3.response.any()
