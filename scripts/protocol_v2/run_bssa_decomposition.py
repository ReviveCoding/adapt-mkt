"""Fresh-seed protocol-v2 mechanism study for BSSA versus C5."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from adapt_mkt.io import atomic_write_json
from adapt_mkt.optimization.planner import PlannerConfig, optimize_plan
from adapt_mkt.policies import BSSA, BSSAAblation, CertaintyEquivalentMPC
from adapt_mkt.policies.baselines import _MPCPolicy
from adapt_mkt.protocol_v2.seeds import derive_v2_seed
from adapt_mkt.seeds import derive_seed
from adapt_mkt.simulator.dynamics import adstock_transition, hill_saturation
from adapt_mkt.simulator.environment import GeoChannelEnvironment
from adapt_mkt.simulator.schema import ObservableState, SimulatorConfig
from adapt_mkt.simulator.world import WorldTape, generate_world_tape


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _trace_episode(
    policy: _MPCPolicy,
    config: SimulatorConfig,
    tape: WorldTape,
    decay: np.ndarray,
    half: np.ndarray,
) -> dict[str, Any]:
    policy.reset()
    environment = GeoChannelEnvironment(config, tape, decay, half)
    rng = np.random.default_rng(derive_seed(tape.seed, f"policy:{policy.name}"))
    values: list[float] = []
    forecast_errors: list[float] = []
    belief_errors: list[float] = []
    transition_errors: list[float] = []
    first_state: ObservableState | None = None
    for period in range(config.periods):
        state = environment.observable_state()
        if first_state is None:
            first_state = state
        action = policy.action(state, rng)
        next_adstock = adstock_transition(state.adstock, action / state.costs, decay)
        response = hill_saturation(next_adstock, half)
        belief_prediction = float(np.sum(state.posterior_mean * response) * config.value_per_kpi)
        truth_prediction = float(
            np.sum(tape.latent_effectiveness[period] * response) * config.value_per_kpi
        )
        observation = environment.step(action)
        policy.observe(state, action, observation)
        values.append(observation.monetary_value)
        forecast_errors.append(belief_prediction - observation.monetary_value)
        belief_errors.append(
            float(np.sqrt(np.mean((state.posterior_mean - tape.latent_effectiveness[period]) ** 2)))
        )
        transition_errors.append(truth_prediction - observation.monetary_value)
    assert first_state is not None
    plans = policy.plan_history
    return {
        "policy": policy.name,
        "seed": tape.seed,
        "break_period": tape.structural_break_period,
        "total_value": float(sum(values)),
        "period_values": values,
        "expected_value_term_mean": _mean([item.expected_value for item in plans]),
        "cvar_term_mean": _mean([item.lower_tail_cvar for item in plans]),
        "cvar_shortfall_mean": _mean(
            [item.expected_value - item.lower_tail_cvar for item in plans]
        ),
        "risk_penalty_mean": _mean(
            [
                policy.planner_config.risk_weight * (item.expected_value - item.lower_tail_cvar)
                for item in plans
            ]
        ),
        "churn_term_mean": _mean([item.churn for item in plans]),
        "churn_penalty_mean": _mean(
            [policy.planner_config.churn_weight * item.churn for item in plans]
        ),
        "projection_loss_mean": _mean([item.projection_loss for item in plans]),
        "forecast_bias": _mean(forecast_errors),
        "forecast_rmse": float(np.sqrt(np.mean(np.square(forecast_errors)))),
        "belief_rmse": _mean(belief_errors),
        "transition_model_rmse": float(np.sqrt(np.mean(np.square(transition_errors)))),
        "covariance_fallback_count": int(
            sum(
                bool(item.covariance_diagnostics and item.covariance_diagnostics["fallback_used"])
                for item in plans
            )
        ),
        "maximum_covariance_relative_correction": max(
            float(item.covariance_diagnostics["relative_correction"])
            for item in plans
            if item.covariance_diagnostics is not None
        )
        if any(item.covariance_diagnostics is not None for item in plans)
        else 0.0,
        "first_state": first_state,
    }


def _strip_internal(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key != "first_state"}


def main() -> None:
    raw = yaml.safe_load(Path("configs/protocol_v2/development.yaml").read_text(encoding="utf-8"))
    identity = str(raw["development_identity"])
    study = raw["bssa_decomposition"]
    config = SimulatorConfig(
        geographies=int(study["geographies"]),
        channels=int(study["channels"]),
        periods=int(study["periods"]),
        horizon_budget=float(study["periods"]) * 8_000.0,
        period_cap=8_000.0,
        structural_break_probability=0.25,
    )
    decay = np.array([0.30, 0.45, 0.60, 0.75], dtype=np.float64)
    half = np.array([60.0, 75.0, 90.0, 110.0], dtype=np.float64)
    planner = PlannerConfig(
        horizon=4,
        steps=24,
        scenarios=16,
        risk_alpha=0.2,
        risk_weight=0.15,
        churn_weight=0.0005,
        value_per_kpi=config.value_per_kpi,
    )
    seeds = [
        derive_v2_seed(identity, "development:bssa:world", index)
        for index in range(int(study["fresh_worlds"]))
    ]
    tapes = [generate_world_tape(config, seed) for seed in seeds]

    primary_rows: list[dict[str, Any]] = []
    bssa_internal: list[dict[str, Any]] = []
    for tape in tapes:
        bssa = _trace_episode(BSSA(planner, decay, half), config, tape, decay, half)
        c5 = _trace_episode(CertaintyEquivalentMPC(planner, decay, half), config, tape, decay, half)
        bssa_internal.append(bssa)
        primary_rows.extend((_strip_internal(bssa), _strip_internal(c5)))

    horizon_rows: list[dict[str, Any]] = []
    for horizon in study["horizons"]:
        for tape in tapes:
            policy = BSSAAblation(
                f"horizon_{horizon}", replace(planner, horizon=int(horizon)), decay, half
            )
            horizon_rows.append(_strip_internal(_trace_episode(policy, config, tape, decay, half)))

    risk_rows: list[dict[str, Any]] = []
    for risk_weight in study["risk_weights"]:
        for tape in tapes:
            policy = BSSAAblation(
                f"risk_{risk_weight}", replace(planner, risk_weight=float(risk_weight)), decay, half
            )
            risk_rows.append(_strip_internal(_trace_episode(policy, config, tape, decay, half)))

    transition_rows = [
        _strip_internal(
            _trace_episode(
                BSSAAblation(
                    "static_transition", replace(planner, dynamic_transition=False), decay, half
                ),
                config,
                tape,
                decay,
                half,
            )
        )
        for tape in tapes
    ]

    optimization_gaps: list[float] = []
    for row in bssa_internal:
        state = row["first_state"]
        tape_policy = BSSA(planner, decay, half)
        tape = next(item for item in tapes if item.seed == row["seed"])
        probe_rng = np.random.default_rng(derive_seed(tape.seed, f"policy:{tape_policy.name}"))
        seed = int(probe_rng.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32))
        refined = optimize_plan(
            state.posterior_mean,
            state.posterior_covariance,
            state.adstock,
            state.previous_allocation,
            state.costs,
            state.availability,
            state.constraints,
            decay,
            half,
            replace(planner, steps=planner.steps * 2),
            seed,
        )
        # The original first plan is deterministic under the same policy seed.
        base_probe = optimize_plan(
            state.posterior_mean,
            state.posterior_covariance,
            state.adstock,
            state.previous_allocation,
            state.costs,
            state.availability,
            state.constraints,
            decay,
            half,
            planner,
            seed,
        )
        optimization_gaps.append(max(0.0, refined.objective - base_probe.objective))

    break_rows: list[dict[str, Any]] = []
    for probability in study["structural_break_probabilities"]:
        break_config = replace(config, structural_break_probability=float(probability))
        for index in range(4):
            seed = derive_v2_seed(identity, f"development:bssa:break:{probability}", index)
            tape = generate_world_tape(break_config, seed)
            for policy in (
                BSSA(planner, decay, half),
                CertaintyEquivalentMPC(planner, decay, half),
            ):
                row = _strip_internal(_trace_episode(policy, break_config, tape, decay, half))
                row["break_probability"] = float(probability)
                break_rows.append(row)

    primary_lookup = {
        (int(row["seed"]), str(row["policy"])): float(row["total_value"]) for row in primary_rows
    }
    primary_difference = _mean(
        [
            primary_lookup[(seed, "BSSA")] - primary_lookup[(seed, "C5_certainty_equivalent_mpc")]
            for seed in seeds
        ]
    )
    horizon_summary = {
        str(horizon): _mean(
            [
                float(row["total_value"])
                for row in horizon_rows
                if row["policy"] == f"BSSA_ablation_horizon_{horizon}"
            ]
        )
        for horizon in study["horizons"]
    }
    risk_summary = {
        str(weight): {
            "mean_return": _mean(
                [
                    float(row["total_value"])
                    for row in risk_rows
                    if row["policy"] == f"BSSA_ablation_risk_{weight}"
                ]
            ),
            "lower_quartile_return": float(
                np.quantile(
                    [
                        float(row["total_value"])
                        for row in risk_rows
                        if row["policy"] == f"BSSA_ablation_risk_{weight}"
                    ],
                    0.25,
                )
            ),
        }
        for weight in study["risk_weights"]
    }
    break_summary: dict[str, dict[str, float | int]] = {}
    for probability in study["structural_break_probabilities"]:
        selected = [row for row in break_rows if row["break_probability"] == float(probability)]
        by_seed = {
            (int(row["seed"]), str(row["policy"])): float(row["total_value"]) for row in selected
        }
        selected_seeds = sorted({int(row["seed"]) for row in selected})
        break_summary[str(probability)] = {
            "bssa_minus_c5_mean": _mean(
                [
                    by_seed[(seed, "BSSA")] - by_seed[(seed, "C5_certainty_equivalent_mpc")]
                    for seed in selected_seeds
                ]
            ),
            "realized_break_count": int(
                sum(row["break_period"] is not None for row in selected if row["policy"] == "BSSA")
            ),
        }
    payload = {
        "schema_version": 2,
        "protocol_identity": identity,
        "seed_namespace": "development:bssa:*",
        "v1_inputs_used": False,
        "simulator": asdict(config),
        "planner": asdict(planner),
        "definitions": {
            "forecast_error": "posterior-mean one-step value prediction minus realized truth value",
            "belief_error": (
                "cellwise posterior-mean versus latent-effectiveness RMSE, analysis-only"
            ),
            "transition_model_error": (
                "one-step value using true effect and planner transition minus realized value"
            ),
            "optimization_gap": (
                "positive objective gain from doubling Adam steps under identical scenarios"
            ),
            "projection_loss": "L2 distance from softmax raw plan to feasible projected plan",
        },
        "primary_rows": primary_rows,
        "horizon_rows": horizon_rows,
        "risk_rows": risk_rows,
        "transition_rows": transition_rows,
        "structural_break_rows": break_rows,
        "summary": {
            "bssa_minus_c5_mean": primary_difference,
            "presumptive_selection": "C5_certainty_equivalent_mpc",
            "bssa_expected_value_term_mean": _mean(
                [
                    float(row["expected_value_term_mean"])
                    for row in primary_rows
                    if row["policy"] == "BSSA"
                ]
            ),
            "bssa_cvar_penalty_mean": _mean(
                [float(row["risk_penalty_mean"]) for row in primary_rows if row["policy"] == "BSSA"]
            ),
            "bssa_churn_penalty_mean": _mean(
                [
                    float(row["churn_penalty_mean"])
                    for row in primary_rows
                    if row["policy"] == "BSSA"
                ]
            ),
            "bssa_forecast_rmse": _mean(
                [float(row["forecast_rmse"]) for row in primary_rows if row["policy"] == "BSSA"]
            ),
            "bssa_belief_rmse": _mean(
                [float(row["belief_rmse"]) for row in primary_rows if row["policy"] == "BSSA"]
            ),
            "bssa_transition_model_rmse": _mean(
                [
                    float(row["transition_model_rmse"])
                    for row in primary_rows
                    if row["policy"] == "BSSA"
                ]
            ),
            "optimization_gap_mean": _mean(optimization_gaps),
            "projection_loss_mean": _mean(
                [
                    float(row["projection_loss_mean"])
                    for row in primary_rows
                    if row["policy"] == "BSSA"
                ]
            ),
            "horizon_mean_returns": horizon_summary,
            "risk_return": risk_summary,
            "structural_break_recovery": break_summary,
            "dynamic_minus_static_transition_mean": _mean(
                [
                    primary_lookup[(seed, "BSSA")]
                    - float(
                        next(row["total_value"] for row in transition_rows if row["seed"] == seed)
                    )
                    for seed in seeds
                ]
            ),
        },
    }
    atomic_write_json(Path("artifacts/protocol_v2/development/bssa_decomposition.json"), payload)


if __name__ == "__main__":
    main()
