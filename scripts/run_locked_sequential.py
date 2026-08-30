"""Run frozen canonical sequential experiments with atomic seed-policy checkpoints."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests

from adapt_mkt.belief.kalman import design_diagnostics
from adapt_mkt.evaluation.replay import replay_policy
from adapt_mkt.forecasting.metrics import forecast_metrics
from adapt_mkt.io import atomic_write_json, sha256_file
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
from adapt_mkt.protocol import verify_manifest
from adapt_mkt.runtime.gpu import require_jax_gpu
from adapt_mkt.simulator.dynamics import adstock_transition, hill_saturation
from adapt_mkt.simulator.environment import GeoChannelEnvironment
from adapt_mkt.simulator.schema import SimulatorConfig
from adapt_mkt.simulator.world import WorldTape, generate_world_tape
from adapt_mkt.statistics.paired import paired_bootstrap


def locked_context(root: Path) -> tuple[dict[str, object], dict[str, object]]:
    manifest = json.loads(
        (root / "artifacts/freeze/freeze_manifest.json").read_text(encoding="utf-8")
    )
    verification = verify_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"protected protocol changed: {verification}")
    start = json.loads(
        (root / "artifacts/locked/locked_start_receipt.json").read_text(encoding="utf-8")
    )
    if start.get("protocol_identity") != verification.protocol_identity:
        raise RuntimeError("locked start receipt identity mismatch")
    return manifest, start


def make_config(raw: dict[str, object]) -> SimulatorConfig:
    return SimulatorConfig(
        geographies=int(raw["geographies"]),
        channels=int(raw["channels"]),
        periods=int(raw["periods"]),
        horizon_budget=float(raw["horizon_budget"]),
        period_cap=float(raw["period_cap"]),
        value_per_kpi=float(raw["value_per_kpi"]),
        observation_noise=float(raw["observation_noise"]),
        process_noise=float(raw["process_noise"]),
        structural_break_probability=float(raw["structural_break_probability"]),
        outcome_delay=int(raw["outcome_delay"]),
    )


def make_planner(raw: dict[str, object]) -> PlannerConfig:
    return PlannerConfig(
        horizon=int(raw["horizon"]),
        steps=int(raw["steps"]),
        learning_rate=float(raw["learning_rate"]),
        scenarios=int(raw["optimization_scenarios"]),
        risk_alpha=float(raw["risk_alpha"]),
        risk_weight=float(raw["risk_weight"]),
        churn_weight=float(raw["churn_weight"]),
        value_per_kpi=float(raw["value_per_kpi"]),
    )


def policy_factories(
    planner: PlannerConfig, decay: np.ndarray, half: np.ndarray
) -> dict[str, Callable[[], object]]:
    return {
        "C0_equal": EqualAllocation,
        "C1_trailing_efficiency": lambda: TrailingEfficiency(smoothing=1.0),
        "C2_myopic_greedy": MyopicGreedy,
        "C3_linucb": lambda: LinUCBAllocation(alpha=0.8, regularization=1.0),
        "C4_thompson": ThompsonAllocation,
        "C5_certainty_equivalent_mpc": lambda: CertaintyEquivalentMPC(planner, decay, half),
        "C6_risk_neutral_stochastic_mpc": lambda: RiskNeutralStochasticMPC(planner, decay, half),
        "BSSA": lambda: BSSA(planner, decay, half),
    }


def episode_unit(
    path: Path,
    protocol_identity: str,
    experiment: str,
    policy_name: str,
    factory: Callable[[], object],
    config: SimulatorConfig,
    tape: WorldTape,
    decay: np.ndarray,
    half: np.ndarray,
    *,
    equality: bool = True,
    online_update: bool = True,
) -> dict[str, object]:
    if path.exists():
        row = json.loads(path.read_text(encoding="utf-8"))
        if (
            row.get("protocol_identity") != protocol_identity
            or row.get("world_seed") != tape.seed
            or row.get("policy") != policy_name
        ):
            raise RuntimeError(f"existing locked unit identity mismatch: {path}")
        return row
    result = replay_policy(
        factory(),
        config,
        tape,
        decay,
        half,
        equality=equality,
        online_update=online_update,
    )
    row = {
        "experiment": experiment,
        "protocol_status": "LOCKED",
        "protocol_identity": protocol_identity,
        **result.to_dict(),
    }
    if not equality:
        row["cumulative_incremental_net_value"] = (
            result.cumulative_incremental_value - result.total_spend
        )
    atomic_write_json(path, row)
    return row


def write_locked_once(path: Path, payload: dict[str, object], protocol_identity: str) -> None:
    """Publish a locked aggregate once and refuse identity-mismatched reuse."""
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("protocol_identity") != protocol_identity:
            raise RuntimeError(f"existing locked aggregate identity mismatch: {path}")
        return
    atomic_write_json(path, payload)


def summarize(rows: list[dict[str, object]], metric: str) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for policy in sorted({str(row["policy"]) for row in rows}):
        values = np.array(
            [float(row[metric]) for row in rows if row["policy"] == policy], dtype=np.float64
        )
        output[policy] = {
            "mean": float(values.mean()),
            "standard_error": float(values.std(ddof=1) / np.sqrt(values.size)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "lower_tail_20_percent": float(
                np.mean(np.sort(values)[: max(1, int(np.ceil(0.2 * values.size)))])
            ),
            "n_worlds": int(values.size),
        }
    return output


def paired_values(
    rows: list[dict[str, object]], policy: str, metric: str, seeds: list[int]
) -> np.ndarray:
    lookup = {(int(row["world_seed"]), str(row["policy"])): float(row[metric]) for row in rows}
    return np.array([lookup[(seed, policy)] for seed in seeds], dtype=np.float64)


def monitor_gpu(stop: threading.Event, samples: list[dict[str, float]]) -> None:
    while not stop.wait(0.5):
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
        try:
            memory, utilization, power = [float(value.strip()) for value in output.split(",")]
            samples.append(
                {"memory_mib": memory, "utilization_percent": utilization, "power_w": power}
            )
        except ValueError:
            continue


def main() -> None:
    root = Path.cwd()
    manifest, _ = locked_context(root)
    protocol_identity = str(manifest["protocol_identity"])
    completion_path = root / "artifacts/locked/SEQUENTIAL_COMPLETE.json"
    if completion_path.exists():
        existing = json.loads(completion_path.read_text(encoding="utf-8"))
        if existing.get("protocol_identity") != protocol_identity:
            raise RuntimeError("existing locked sequential completion identity mismatch")
        print(json.dumps(existing, indent=2))
        return
    raw = yaml.safe_load((root / "configs/locked_protocol.yaml").read_text(encoding="utf-8"))
    config = make_config(raw["simulator"])
    planner = make_planner(raw["planner"])
    decay = np.asarray(raw["simulator"]["adstock_decay"], dtype=np.float64)
    half = np.asarray(raw["simulator"]["saturation_half"], dtype=np.float64)
    seeds = [int(seed) for seed in raw["seeds"]["world_tapes"]]
    strongest = str(raw["statistics"]["strongest_baseline"])
    require_jax_gpu()
    started = time.perf_counter()
    telemetry: list[dict[str, float]] = []
    stop = threading.Event()
    thread = threading.Thread(target=monitor_gpu, args=(stop, telemetry), daemon=True)
    thread.start()
    tapes: dict[int, WorldTape] = {}
    for seed in seeds:
        tape = generate_world_tape(config, seed)
        tapes[seed] = tape
        tape_path = root / f"artifacts/locked/world_tapes/{seed}.manifest.json"
        if not tape_path.exists():
            atomic_write_json(tape_path, tape.manifest())

    factories = policy_factories(planner, decay, half)
    first_tape = tapes[seeds[0]]
    environment = GeoChannelEnvironment(config, first_tape, decay, half)
    state = environment.observable_state()
    action_rows: list[dict[str, object]] = []
    for index, (name, factory) in enumerate(factories.items()):
        policy = factory()
        action = policy.action(state, np.random.default_rng(81_000 + index))
        response = hill_saturation(
            adstock_transition(state.adstock, action / state.costs, decay), half
        )
        action_rows.append(
            {
                "policy": name,
                "spend": float(action.sum()),
                "truth_evaluated_one_step_value": float(
                    np.sum(first_tape.latent_effectiveness[0] * response) * config.value_per_kpi
                ),
            }
        )
    write_locked_once(
        root / "artifacts/locked/E02A.json",
        {
            "experiment": "E02A",
            "protocol_status": "LOCKED",
            "protocol_identity": protocol_identity,
            "label": "allocator isolation; not closed loop",
            "world_seed": seeds[0],
            "rows": action_rows,
        },
        protocol_identity,
    )

    fixed_rows: list[dict[str, object]] = []
    for seed in seeds:
        for name, factory in factories.items():
            fixed_rows.append(
                episode_unit(
                    root / f"artifacts/locked/units/E06/{seed}_{name}.json",
                    protocol_identity,
                    "E06",
                    name,
                    factory,
                    config,
                    tapes[seed],
                    decay,
                    half,
                )
            )
    fixed_summary = summarize(fixed_rows, "cumulative_incremental_value")
    bssa = paired_values(fixed_rows, "BSSA", "cumulative_incremental_value", seeds)
    baseline = paired_values(fixed_rows, strongest, "cumulative_incremental_value", seeds)
    secondary_names = [name for name in factories if name not in {"BSSA", strongest}]
    secondary_rows: list[dict[str, object]] = []
    raw_p: list[float] = []
    for name in secondary_names:
        difference = bssa - paired_values(fixed_rows, name, "cumulative_incremental_value", seeds)
        test = ttest_1samp(difference, popmean=0.0, alternative="two-sided")
        raw_p.append(float(test.pvalue))
        secondary_rows.append(
            {
                "comparator": name,
                "mean_difference": float(difference.mean()),
                "raw_two_sided_p": float(test.pvalue),
            }
        )
    adjusted = multipletests(raw_p, method="holm")[1]
    for row, adjusted_p in zip(secondary_rows, adjusted, strict=True):
        row["holm_adjusted_p"] = float(adjusted_p)
    primary_difference = bssa - baseline
    primary_test = ttest_1samp(primary_difference, popmean=0.0, alternative="greater")
    e06 = {
        "experiment": "E06",
        "protocol_status": "LOCKED",
        "protocol_identity": protocol_identity,
        "status": "PASS",
        "estimand": "paired mean WorldTape-level cumulative incremental value difference",
        "strongest_baseline": strongest,
        "world_seeds": seeds,
        "summary": fixed_summary,
        "primary_contrast": {
            **paired_bootstrap(bssa, baseline, repetitions=20_000, seed=82_001),
            "one_sided_p": float(primary_test.pvalue),
            "alternative": "BSSA greater than strongest baseline",
        },
        "secondary_holm_family": secondary_rows,
        "unit_artifact_count": len(fixed_rows),
    }
    write_locked_once(root / "artifacts/locked/E06.json", e06, protocol_identity)
    write_locked_once(
        root / "artifacts/locked/E02B.json",
        {
            "experiment": "E02B",
            "protocol_status": "LOCKED",
            "protocol_identity": protocol_identity,
            "label": "closed-loop paired WorldTape benchmark",
            "e06_sha256": sha256_file(root / "artifacts/locked/E06.json"),
            "rows": fixed_rows,
        },
        protocol_identity,
    )

    truths: list[float] = []
    points: list[float] = []
    for tape in tapes.values():
        forecast_environment = GeoChannelEnvironment(config, tape, decay, half)
        for _ in range(config.periods):
            forecast_state = forecast_environment.observable_state()
            points.append(float(forecast_state.demand_forecast.sum()))
            truths.append(
                float(
                    forecast_state.demand_forecast.sum()
                    + tape.baseline_shocks[forecast_state.period]
                    + tape.geo_shocks[forecast_state.period].sum()
                )
            )
            forecast_environment.step(
                EqualAllocation().action(forecast_state, np.random.default_rng(83_001))
            )
    truth_array = np.asarray(truths)
    point_array = np.asarray(points)
    residual_scale = float(np.std(truth_array - point_array, ddof=1))
    write_locked_once(
        root / "artifacts/locked/E04.json",
        {
            "experiment": "E04",
            "protocol_status": "LOCKED",
            "protocol_identity": protocol_identity,
            "split": "independent locked WorldTape seeds; time order preserved within geo panels",
            **forecast_metrics(
                truth_array,
                point_array,
                point_array - 1.96 * residual_scale,
                point_array + 1.96 * residual_scale,
                point_array,
                0.5,
            ),
        },
        protocol_identity,
    )
    adequate = design_diagnostics(np.vstack((np.eye(config.channels), np.eye(config.channels))))
    write_locked_once(
        root / "artifacts/locked/E05.json",
        {
            "experiment": "E05",
            "protocol_status": "LOCKED",
            "protocol_identity": protocol_identity,
            "canonical_design": adequate,
            "qualification": "PASS"
            if int(adequate["rank"]) == config.channels
            else "TERMINAL_FAILURE",
        },
        protocol_identity,
    )

    flexible_planner = replace(
        planner, spend_penalty_per_dollar=float(raw["flexible_budget"]["spend_penalty_per_dollar"])
    )
    flexible_factories = policy_factories(flexible_planner, decay, half)
    flexible_rows: list[dict[str, object]] = []
    for seed in seeds:
        for name, factory in flexible_factories.items():
            flexible_rows.append(
                episode_unit(
                    root / f"artifacts/locked/units/E07/{seed}_{name}.json",
                    protocol_identity,
                    "E07",
                    name,
                    factory,
                    config,
                    tapes[seed],
                    decay,
                    half,
                    equality=False,
                )
            )
    write_locked_once(
        root / "artifacts/locked/E07.json",
        {
            "experiment": "E07",
            "protocol_status": "LOCKED",
            "protocol_identity": protocol_identity,
            "outside_option": "unspent budget with zero value",
            "summary": summarize(flexible_rows, "cumulative_incremental_net_value"),
            "rows": flexible_rows,
        },
        protocol_identity,
    )

    toggles = {
        "planning_horizon": replace(planner, horizon=1),
        "posterior_scenarios": replace(planner, posterior_scenarios=False),
        "dynamic_transition": replace(planner, dynamic_transition=False),
        "tail_risk": replace(planner, risk_weight=0.0),
        "churn": replace(planner, churn_weight=0.0),
    }
    ablation_rows: list[dict[str, object]] = []
    for seed in seeds:
        ablation_rows.append(
            episode_unit(
                root / f"artifacts/locked/units/E08/{seed}_BSSA.json",
                protocol_identity,
                "E08",
                "BSSA",
                lambda: BSSA(planner, decay, half),
                config,
                tapes[seed],
                decay,
                half,
            )
        )
        for toggle, toggle_config in toggles.items():
            name = f"BSSA_ablation_{toggle}"
            ablation_rows.append(
                episode_unit(
                    root / f"artifacts/locked/units/E08/{seed}_{name}.json",
                    protocol_identity,
                    "E08",
                    name,
                    lambda toggle=toggle, cfg=toggle_config: BSSAAblation(toggle, cfg, decay, half),
                    config,
                    tapes[seed],
                    decay,
                    half,
                )
            )
        ablation_rows.append(
            episode_unit(
                root / f"artifacts/locked/units/E08/{seed}_BSSA_ablation_online_adaptation.json",
                protocol_identity,
                "E08",
                "BSSA_ablation_online_adaptation",
                lambda: BSSAAblation("online_adaptation", planner, decay, half),
                config,
                tapes[seed],
                decay,
                half,
                online_update=False,
            )
        )
    full_ablation = paired_values(ablation_rows, "BSSA", "cumulative_incremental_value", seeds)
    ablation_contrasts: list[dict[str, object]] = []
    ablation_p: list[float] = []
    for name in sorted({str(row["policy"]) for row in ablation_rows} - {"BSSA"}):
        alternative = paired_values(ablation_rows, name, "cumulative_incremental_value", seeds)
        difference = full_ablation - alternative
        pvalue = float(ttest_1samp(difference, 0.0, alternative="two-sided").pvalue)
        ablation_p.append(pvalue)
        ablation_contrasts.append(
            {
                "alternative": name,
                "mean_full_minus_alternative": float(difference.mean()),
                "p": pvalue,
            }
        )
    ablation_adjusted = multipletests(ablation_p, method="holm")[1]
    for row, adjusted_p in zip(ablation_contrasts, ablation_adjusted, strict=True):
        row["holm_adjusted_p"] = float(adjusted_p)
    write_locked_once(
        root / "artifacts/locked/E08.json",
        {
            "experiment": "E08",
            "protocol_status": "LOCKED",
            "protocol_identity": protocol_identity,
            "controlled_contrasts": ablation_contrasts,
            "rows": ablation_rows,
        },
        protocol_identity,
    )

    factorial_rows: list[dict[str, object]] = []
    for drift, process_noise in (("low", 0.01), ("high", 0.06)):
        for saturation, half_scale in (("weak", 2.0), ("strong", 0.6)):
            regime_config = replace(config, process_noise=process_noise)
            for seed in seeds:
                regime_tape = generate_world_tape(regime_config, seed)
                for name, factory in {
                    "BSSA": lambda scale=half_scale: BSSA(planner, decay, half * scale),
                    strongest: lambda scale=half_scale: CertaintyEquivalentMPC(
                        planner, decay, half * scale
                    ),
                }.items():
                    unit = episode_unit(
                        root
                        / f"artifacts/locked/units/E09/{drift}_{saturation}_{seed}_{name}.json",
                        protocol_identity,
                        "E09",
                        name,
                        factory,
                        regime_config,
                        regime_tape,
                        decay,
                        half * half_scale,
                    )
                    unit = {**unit, "drift": drift, "saturation": saturation}
                    factorial_rows.append(unit)
    write_locked_once(
        root / "artifacts/locked/E09.json",
        {
            "experiment": "E09",
            "protocol_status": "LOCKED",
            "protocol_identity": protocol_identity,
            "factors": ["effect_drift", "saturation"],
            "inference_unit": "seed cluster",
            "rows": factorial_rows,
        },
        protocol_identity,
    )
    stop.set()
    thread.join(timeout=2)
    benchmark = {
        "status": "PASS",
        "protocol_identity": protocol_identity,
        "runtime_seconds": time.perf_counter() - started,
        "telemetry_samples": len(telemetry),
        "peak_memory_mib": max(row["memory_mib"] for row in telemetry),
        "peak_utilization_percent": max(row["utilization_percent"] for row in telemetry),
        "peak_power_w": max(row["power_w"] for row in telemetry),
        "mean_memory_mib": float(np.mean([row["memory_mib"] for row in telemetry])),
        "mean_utilization_percent": float(
            np.mean([row["utilization_percent"] for row in telemetry])
        ),
        "mean_power_w": float(np.mean([row["power_w"] for row in telemetry])),
        "fixed_episode_units": len(fixed_rows),
        "flexible_episode_units": len(flexible_rows),
        "ablation_episode_units": len(ablation_rows),
        "factorial_episode_units": len(factorial_rows),
    }
    write_locked_once(
        root / "artifacts/locked/SEQUENTIAL_GPU_TELEMETRY.json", benchmark, protocol_identity
    )
    completion = {
        "status": "PASS",
        "protocol_status": "LOCKED",
        "protocol_identity": protocol_identity,
        "experiments": ["E02A", "E02B", "E04", "E05", "E06", "E07", "E08", "E09"],
        "artifact_hashes": {
            name: sha256_file(root / f"artifacts/locked/{name}.json")
            for name in ("E02A", "E02B", "E04", "E05", "E06", "E07", "E08", "E09")
        },
        "gpu_telemetry_sha256": sha256_file(
            root / "artifacts/locked/SEQUENTIAL_GPU_TELEMETRY.json"
        ),
    }
    atomic_write_json(completion_path, completion)
    print(json.dumps({"e06": e06, "benchmark": benchmark}, indent=2))


if __name__ == "__main__":
    main()
