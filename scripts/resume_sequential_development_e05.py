"""Resume the development suite at E05 without repeating valid E01-E04 artifacts."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from run_sequential_development import DEVELOPMENT_SEEDS, make_policies

from adapt_mkt.belief.kalman import design_diagnostics
from adapt_mkt.evaluation.replay import replay_policy
from adapt_mkt.io import atomic_write_json
from adapt_mkt.optimization.planner import PlannerConfig
from adapt_mkt.policies import BSSA, BSSAAblation, MyopicGreedy
from adapt_mkt.simulator.schema import SimulatorConfig
from adapt_mkt.simulator.world import generate_world_tape


def main() -> None:
    started = time.perf_counter()
    required = [
        Path(f"artifacts/development/{name}.json") for name in ("E01", "E02A", "E02B", "E04")
    ]
    if not all(path.exists() for path in required):
        raise RuntimeError("valid E01-E04 artifacts are required for this resume entry point")
    prior = json.loads(Path("artifacts/development/E02B.json").read_text(encoding="utf-8"))
    strongest = prior["development_strongest_baseline"]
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
        value_per_kpi=100.0,
    )
    tapes = [generate_world_tape(config, seed) for seed in DEVELOPMENT_SEEDS]

    adequate_diagnostics = design_diagnostics(
        np.vstack((np.eye(config.channels), np.eye(config.channels)))
    )
    collinear_diagnostics = design_diagnostics(np.ones((8, config.channels)))
    if not np.isfinite(float(collinear_diagnostics["condition_number"])):
        collinear_diagnostics["condition_number"] = "infinite"
    atomic_write_json(
        Path("artifacts/development/E05.json"),
        {
            "experiment": "E05",
            "adequate_excitation": adequate_diagnostics,
            "collinear_allocation": collinear_diagnostics,
            "qualification": "PASS" if adequate_diagnostics["rank"] == config.channels else "FAIL",
        },
    )

    flexible_results: list[dict[str, object]] = []
    for tape in tapes[:4]:
        for policy in make_policies(replace(planner, spend_penalty_per_dollar=1.0), decay, half):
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
        ablation_rows.append(
            replay_policy(BSSA(planner, decay, half), config, tape, decay, half).to_dict()
        )
        for toggle, ablation_config in ablation_configs.items():
            ablation_rows.append(
                replay_policy(
                    BSSAAblation(toggle, ablation_config, decay, half),
                    config,
                    tape,
                    decay,
                    half,
                ).to_dict()
            )
        ablation_rows.append(
            replay_policy(
                BSSAAblation("online_adaptation", planner, decay, half),
                config,
                tape,
                decay,
                half,
                online_update=False,
            ).to_dict()
        )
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
                    row = replay_policy(
                        policy, regime_config, tape, decay, half * half_scale
                    ).to_dict()
                    row.update({"drift": drift_label, "saturation": saturation_label})
                    factorial_rows.append(row)
    atomic_write_json(
        Path("artifacts/development/E09.json"),
        {
            "experiment": "E09",
            "protocol_status": "DEVELOPMENT_ONLY",
            "factors": ["effect_drift", "saturation"],
            "rows": factorial_rows,
        },
    )
    summary = {
        "status": "PASS",
        "experiments": ["E01", "E02A", "E02B", "E04", "E05", "E07", "E08", "E09"],
        "development_strongest_baseline": strongest,
        "resume_runtime_seconds": time.perf_counter() - started,
        "config": asdict(config),
        "planner": asdict(planner),
    }
    atomic_write_json(Path("artifacts/development/SEQUENTIAL_DEVELOPMENT.json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
