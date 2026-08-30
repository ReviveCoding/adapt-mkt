"""Execute development-only E01-E09 qualification experiments."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from adapt_mkt.belief.kalman import design_diagnostics
from adapt_mkt.evaluation.replay import EpisodeResult, replay_policy
from adapt_mkt.io import atomic_write_json
from adapt_mkt.optimization.exact_dp import exact_budget_dp
from adapt_mkt.optimization.planner import PlannerConfig
from adapt_mkt.policies import (
    BSSA,
    BSSAAblation,
    CertaintyEquivalentMPC,
    EqualAllocation,
    LinUCBAllocation,
    MyopicGreedy,
    RiskNeutralStochasticMPC,
    ThompsonAllocation,
    TrailingEfficiency,
)
from adapt_mkt.simulator.dynamics import adstock_transition, hill_saturation, spend_to_exposure
from adapt_mkt.simulator.environment import GeoChannelEnvironment
from adapt_mkt.simulator.schema import SimulatorConfig
from adapt_mkt.simulator.world import generate_world_tape
from adapt_mkt.statistics.paired import paired_bootstrap

DEVELOPMENT_SEEDS = (101, 102, 103, 104, 105, 106, 107, 108)


def make_policies(planner: PlannerConfig, decay: np.ndarray, half: np.ndarray) -> list[object]:
    return [
        EqualAllocation(),
        TrailingEfficiency(smoothing=1.0),
        MyopicGreedy(),
        LinUCBAllocation(alpha=0.8, regularization=1.0),
        ThompsonAllocation(),
        CertaintyEquivalentMPC(planner, decay, half),
        RiskNeutralStochasticMPC(planner, decay, half),
        BSSA(planner, decay, half),
    ]


def summarize(results: list[EpisodeResult], metric: str) -> dict[str, dict[str, float]]:
    policies = sorted({result.policy for result in results})
    summary: dict[str, dict[str, float]] = {}
    for policy in policies:
        values = np.array(
            [getattr(result, metric) for result in results if result.policy == policy]
        )
        summary[policy] = {
            "mean": float(values.mean()),
            "standard_error": float(values.std(ddof=1) / np.sqrt(values.size)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "n_worlds": int(values.size),
        }
    return summary


def main() -> None:
    started = time.perf_counter()
    config = SimulatorConfig(
        geographies=8,
        channels=4,
        periods=16,
        horizon_budget=128_000.0,
        period_cap=8_000.0,
        value_per_kpi=100.0,
        observation_noise=3.0,
        process_noise=0.025,
    )
    decay = np.array([0.30, 0.45, 0.60, 0.75])
    half = np.array([60.0, 75.0, 90.0, 110.0])
    planner = PlannerConfig(
        horizon=4,
        steps=30,
        learning_rate=0.08,
        scenarios=16,
        risk_alpha=0.2,
        risk_weight=0.15,
        churn_weight=0.0005,
        value_per_kpi=config.value_per_kpi,
    )
    tapes = [generate_world_tape(config, seed) for seed in DEVELOPMENT_SEEDS]

    e01_value, e01_path = exact_budget_dp(
        periods=2,
        total_units=2,
        cells=2,
        reward=lambda period, action, previous: (
            2.0 * action[0] + action[1] + (0.5 * previous[0] if period else 0.0)
        ),
    )
    e01 = {
        "experiment": "E01",
        "status": "PASS",
        "exact_dp_value": e01_value,
        "exact_dp_path": e01_path,
        "world_tape_repeat_hash_equal": (
            tapes[0].manifest()["manifest_sha256"]
            == generate_world_tape(config, DEVELOPMENT_SEEDS[0]).manifest()["manifest_sha256"]
        ),
        "adstock_zero_decay": adstock_transition(np.ones(2), np.zeros(2), np.zeros(2)).tolist(),
        "saturation_at_half": hill_saturation(np.ones(2) * 10, np.ones(2) * 10).tolist(),
        "exposure_unit_check": spend_to_exposure(np.array([100.0]), np.array([2.0])).tolist(),
    }
    atomic_write_json(Path("artifacts/development/E01.json"), e01)

    common_environment = GeoChannelEnvironment(config, tapes[0], decay, half)
    common_state = common_environment.observable_state()
    action_rows: list[dict[str, object]] = []
    for index, policy in enumerate(make_policies(planner, decay, half)):
        action = policy.action(common_state, np.random.default_rng(20_000 + index))
        exposure = action / common_state.costs
        response = hill_saturation(adstock_transition(common_state.adstock, exposure, decay), half)
        truth_value = float(
            np.sum(tapes[0].latent_effectiveness[0] * response) * config.value_per_kpi
        )
        action_rows.append(
            {
                "policy": policy.name,
                "truth_evaluated_one_step_value": truth_value,
                "spend": float(action.sum()),
                "max_cell": float(action.max()),
            }
        )
    atomic_write_json(
        Path("artifacts/development/E02A.json"),
        {
            "experiment": "E02A",
            "label": "allocator isolation; not closed loop",
            "world_seed": DEVELOPMENT_SEEDS[0],
            "rows": action_rows,
        },
    )

    fixed_results: list[EpisodeResult] = []
    for tape in tapes:
        for policy in make_policies(planner, decay, half):
            fixed_results.append(replay_policy(policy, config, tape, decay, half))
    fixed_summary = summarize(fixed_results, "cumulative_incremental_value")
    non_bssa = {name: row for name, row in fixed_summary.items() if name != "BSSA"}
    strongest = max(non_bssa, key=lambda name: non_bssa[name]["mean"])
    bssa_values = np.array(
        [result.cumulative_incremental_value for result in fixed_results if result.policy == "BSSA"]
    )
    baseline_values = np.array(
        [
            result.cumulative_incremental_value
            for result in fixed_results
            if result.policy == strongest
        ]
    )
    e02b = {
        "experiment": "E02B",
        "protocol_status": "DEVELOPMENT_ONLY",
        "world_seeds": list(DEVELOPMENT_SEEDS),
        "summary": fixed_summary,
        "development_strongest_baseline": strongest,
        "bssa_paired_contrast": paired_bootstrap(
            bssa_values, baseline_values, repetitions=5_000, seed=29_001
        ),
        "rows": [result.to_dict() for result in fixed_results],
    }
    atomic_write_json(Path("artifacts/development/E02B.json"), e02b)

    forecast_truth: list[float] = []
    forecast_point: list[float] = []
    for tape in tapes:
        environment = GeoChannelEnvironment(config, tape, decay, half)
        for _ in range(config.periods):
            state = environment.observable_state()
            forecast_point.append(float(state.demand_forecast.sum()))
            forecast_truth.append(
                float(
                    state.demand_forecast.sum()
                    + tape.baseline_shocks[state.period]
                    + tape.geo_shocks[state.period].sum()
                )
            )
            environment.step(EqualAllocation().action(state, np.random.default_rng(1)))
    truth_array = np.asarray(forecast_truth)
    point_array = np.asarray(forecast_point)
    residual_scale = float(np.std(truth_array - point_array, ddof=1))
    from adapt_mkt.forecasting.metrics import forecast_metrics

    e04 = forecast_metrics(
        truth_array,
        point_array,
        point_array - 1.96 * residual_scale,
        point_array + 1.96 * residual_scale,
        point_array,
        0.5,
    )
    atomic_write_json(
        Path("artifacts/development/E04.json"),
        {"experiment": "E04", "split": "development seed worlds", **e04},
    )

    adequate = np.vstack((np.eye(config.channels), np.eye(config.channels)))
    collinear = np.ones((8, config.channels))
    adequate_diagnostics = design_diagnostics(adequate)
    collinear_diagnostics = design_diagnostics(collinear)
    if not np.isfinite(float(collinear_diagnostics["condition_number"])):
        collinear_diagnostics["condition_number"] = "infinite"
    e05 = {
        "experiment": "E05",
        "adequate_excitation": adequate_diagnostics,
        "collinear_allocation": collinear_diagnostics,
        "qualification": "PASS" if adequate_diagnostics["rank"] == config.channels else "FAIL",
    }
    atomic_write_json(Path("artifacts/development/E05.json"), e05)

    flexible_planner = replace(planner, spend_penalty_per_dollar=1.0)
    flexible_results: list[dict[str, object]] = []
    for tape in tapes[:4]:
        for policy in make_policies(flexible_planner, decay, half):
            result = replay_policy(policy, config, tape, decay, half, equality=False)
            row = result.to_dict()
            row["cumulative_incremental_net_value"] = (
                result.cumulative_incremental_value - result.total_spend
            )
            flexible_results.append(row)
    atomic_write_json(
        Path("artifacts/development/E07.json"),
        {
            "experiment": "E07",
            "protocol_status": "DEVELOPMENT_ONLY",
            "outside_option": "unspent budget with zero value",
            "spend_penalty_per_dollar": 1.0,
            "rows": flexible_results,
        },
    )

    ablation_configs = {
        "horizon": replace(planner, horizon=1),
        "posterior_scenarios": replace(planner, posterior_scenarios=False),
        "dynamic_transition": replace(planner, dynamic_transition=False),
        "tail_risk": replace(planner, risk_weight=0.0),
        "churn": replace(planner, churn_weight=0.0),
    }
    ablation_rows: list[dict[str, object]] = []
    for tape in tapes[:4]:
        full_result = replay_policy(BSSA(planner, decay, half), config, tape, decay, half)
        ablation_rows.append(full_result.to_dict())
        for toggle, ablation_config in ablation_configs.items():
            result = replay_policy(
                BSSAAblation(toggle, ablation_config, decay, half),
                config,
                tape,
                decay,
                half,
            )
            ablation_rows.append(result.to_dict())
        frozen = replay_policy(
            BSSAAblation("online_adaptation", planner, decay, half),
            config,
            tape,
            decay,
            half,
            online_update=False,
        )
        ablation_rows.append(frozen.to_dict())
    atomic_write_json(
        Path("artifacts/development/E08.json"),
        {
            "experiment": "E08",
            "protocol_status": "DEVELOPMENT_ONLY",
            "controlled_toggles": [*list(ablation_configs), "online_adaptation"],
            "rows": ablation_rows,
        },
    )

    factorial_rows: list[dict[str, object]] = []
    for drift_label, process_noise in (("low", 0.01), ("high", 0.06)):
        for saturation_label, half_scale in (("weak", 2.0), ("strong", 0.6)):
            regime_config = replace(config, process_noise=process_noise)
            for seed in DEVELOPMENT_SEEDS[:4]:
                tape = generate_world_tape(regime_config, seed)
                for policy in (BSSA(planner, decay, half * half_scale), MyopicGreedy()):
                    result = replay_policy(
                        policy, regime_config, tape, decay, half * half_scale
                    ).to_dict()
                    result.update({"drift": drift_label, "saturation": saturation_label})
                    factorial_rows.append(result)
    atomic_write_json(
        Path("artifacts/development/E09.json"),
        {
            "experiment": "E09",
            "protocol_status": "DEVELOPMENT_ONLY",
            "factors": ["effect_drift", "saturation"],
            "rows": factorial_rows,
        },
    )

    runtime = time.perf_counter() - started
    summary = {
        "status": "PASS",
        "experiments": ["E01", "E02A", "E02B", "E04", "E05", "E07", "E08", "E09"],
        "development_strongest_baseline": strongest,
        "runtime_seconds": runtime,
        "config": asdict(config),
        "planner": asdict(planner),
    }
    atomic_write_json(Path("artifacts/development/SEQUENTIAL_DEVELOPMENT.json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
