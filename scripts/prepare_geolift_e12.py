"""Prepare observed-only GeoLift E12 panels and separately sealed simulator truth."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.optimization.planner import PlannerConfig
from adapt_mkt.policies import BSSA, CertaintyEquivalentMPC
from adapt_mkt.protocol import verify_manifest
from adapt_mkt.seeds import derive_seed
from adapt_mkt.simulator.dynamics import adstock_transition, hill_saturation
from adapt_mkt.simulator.environment import GeoChannelEnvironment
from adapt_mkt.simulator.schema import SimulatorConfig
from adapt_mkt.simulator.world import generate_world_tape


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def main() -> None:
    root = Path.cwd()
    manifest = json.loads(
        (root / "artifacts/freeze/freeze_manifest.json").read_text(encoding="utf-8")
    )
    verification = verify_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"protected protocol changed: {verification}")
    recommendation = json.loads(
        (root / "artifacts/locked/recommendation_receipt.json").read_text(encoding="utf-8")
    )
    if recommendation.get("protocol_identity") != verification.protocol_identity:
        raise RuntimeError("recommendation and protocol identities differ")
    selected_policy = str(recommendation["selected_policy"])
    if selected_policy not in {"BSSA", "C5_certainty_equivalent_mpc"}:
        raise RuntimeError(f"unsupported frozen GeoLift recommendation: {selected_policy}")
    raw = yaml.safe_load((root / "configs/locked_protocol.yaml").read_text(encoding="utf-8"))
    geo = raw["geolift"]
    simulator = raw["simulator"]
    planner_raw = raw["planner"]
    periods = int(geo["treatment_periods"])
    config = SimulatorConfig(
        geographies=int(simulator["geographies"]),
        channels=int(simulator["channels"]),
        periods=periods,
        horizon_budget=float(simulator["period_cap"]) * periods,
        period_cap=float(simulator["period_cap"]),
        value_per_kpi=float(simulator["value_per_kpi"]),
        observation_noise=float(simulator["observation_noise"]),
        process_noise=float(simulator["process_noise"]),
        structural_break_probability=float(simulator["structural_break_probability"]),
    )
    planner = PlannerConfig(
        horizon=int(planner_raw["horizon"]),
        steps=int(planner_raw["steps"]),
        learning_rate=float(planner_raw["learning_rate"]),
        scenarios=int(planner_raw["optimization_scenarios"]),
        risk_alpha=float(planner_raw["risk_alpha"]),
        risk_weight=float(planner_raw["risk_weight"]),
        churn_weight=float(planner_raw["churn_weight"]),
        value_per_kpi=float(planner_raw["value_per_kpi"]),
    )
    decay = np.asarray(simulator["adstock_decay"], dtype=np.float64)
    half = np.asarray(simulator["saturation_half"], dtype=np.float64)
    cell_locations = {
        name: [str(location) for location in locations]
        for name, locations in geo["test_cells"].items()
    }
    geo_names = [f"geo_{index:02d}" for index in range(config.geographies)]
    name_to_index = {name: index for index, name in enumerate(geo_names)}
    allowed = np.zeros(config.shape, dtype=bool)
    for cell, locations in cell_locations.items():
        channels = [int(channel) for channel in geo["cell_channels"][cell]]
        for location in locations:
            allowed[name_to_index[location], channels] = True
    pretreatment = int(geo["pretreatment_periods"])
    total_periods = pretreatment + periods
    outcome_scale = 3.0
    for seed in [int(value) for value in raw["seeds"]["geolift_replications"]]:
        observed_path = root / f"artifacts/locked/e12_observed/{seed}.csv"
        truth_path = root / f"artifacts/locked/e12_truth/{seed}.json"
        if observed_path.exists() and truth_path.exists():
            continue
        if observed_path.exists() != truth_path.exists():
            raise RuntimeError(f"partial E12 preparation artifact for seed {seed}")
        tape = generate_world_tape(config, seed)
        tape = replace(tape, availability=tape.availability & allowed[None, :, :])
        environment = GeoChannelEnvironment(config, tape, decay, half)
        policy = (
            BSSA(planner, decay, half)
            if selected_policy == "BSSA"
            else CertaintyEquivalentMPC(planner, decay, half)
        )
        policy.reset()
        rng = np.random.default_rng(derive_seed(seed, f"e12:{selected_policy}"))
        increments = np.zeros((periods, config.geographies), dtype=np.float64)
        for period in range(periods):
            state = environment.observable_state()
            action = policy.action(state, rng)
            next_adstock = adstock_transition(state.adstock, action / state.costs, decay)
            response = hill_saturation(next_adstock, half)
            increments[period] = np.sum(tape.latent_effectiveness[period] * response, axis=1)
            observation = environment.step(action)
            policy.observe(state, action, observation)
        panel_rng = np.random.default_rng(derive_seed(seed, "e12-observed-panel"))
        common = 50.0 + 3.0 * np.sin(2 * np.pi * np.arange(total_periods) / 13.0)
        common += np.cumsum(panel_rng.normal(0, 0.12, size=total_periods))
        offsets = panel_rng.normal(0, 3.0, size=config.geographies)
        loadings = panel_rng.normal(1.0, 0.05, size=config.geographies)
        baseline = common[:, None] * loadings[None, :] + offsets[None, :]
        baseline += panel_rng.normal(0, 1.0, size=baseline.shape)
        baseline = np.maximum(baseline, 1.0)
        observed = baseline.copy()
        observed[pretreatment:] += outcome_scale * increments
        frame = pd.DataFrame(
            {
                "location": np.tile(geo_names, total_periods),
                "time": np.repeat(np.arange(1, total_periods + 1), config.geographies),
                "Y": observed.reshape(-1),
            }
        )
        atomic_csv(observed_path, frame)
        cells: dict[str, object] = {}
        for cell, locations in cell_locations.items():
            indices = [name_to_index[name] for name in locations]
            cumulative = float(outcome_scale * increments[:, indices].sum())
            counterfactual = float(baseline[pretreatment:, indices].sum())
            cells[cell] = {
                "locations": locations,
                "cumulative_incremental_y": cumulative,
                "average_att_per_period": cumulative / periods,
                "percent_lift": cumulative / counterfactual,
            }
        truth = {
            "protocol_status": "LOCKED_HIDDEN_UNTIL_INFERENCE_SEALED",
            "protocol_identity": verification.protocol_identity,
            "replication_seed": seed,
            "selected_policy": selected_policy,
            "outcome_scale": outcome_scale,
            "observed_path": str(observed_path.relative_to(root)),
            "observed_sha256": sha256_file(observed_path),
            "cells": cells,
        }
        atomic_write_json(truth_path, truth)
    print(
        json.dumps(
            {
                "status": "PREPARED",
                "replications": raw["seeds"]["geolift_replications"],
                "truth_access_rule": "R inference receives only observed CSV paths",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
