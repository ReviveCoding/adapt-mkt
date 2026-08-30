"""Prepare v2 observed GeoLift panels and separately sealed hidden truth."""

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
from adapt_mkt.protocol_v2.covariance import CovarianceConfig
from adapt_mkt.protocol_v2.freeze import verify_v2_manifest
from adapt_mkt.protocol_v2.seeds import derive_v2_seed
from adapt_mkt.seeds import derive_seed
from adapt_mkt.simulator.dynamics import adstock_transition, hill_saturation
from adapt_mkt.simulator.environment import GeoChannelEnvironment
from adapt_mkt.simulator.schema import SimulatorConfig
from adapt_mkt.simulator.world import generate_world_tape


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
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
        (root / "artifacts/protocol_v2/freeze/freeze_manifest_v2_recovery_2.json").read_text()
    )
    verification = verify_v2_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"protocol-v2 protected source changed: {verification}")
    sequential = json.loads(
        (root / "artifacts/protocol_v2/locked/recovery_2/sequential_summary.json").read_text()
    )
    if sequential["protocol_identity"] != verification.protocol_identity:
        raise RuntimeError("sequential recommendation identity mismatch")
    selected_policy = str(sequential["selected_policy"])
    raw = yaml.safe_load(
        (root / "configs/protocol_v2/locked_protocol_v2.yaml").read_text(encoding="utf-8")
    )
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
        covariance_config=CovarianceConfig.from_mapping(raw["covariance"]),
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
    for index in [int(value) for value in raw["seed_derivation"]["geolift_indices"]]:
        seed = derive_v2_seed(verification.protocol_identity, "locked:geolift:replication", index)
        directory = root / "artifacts/protocol_v2/locked/recovery_2/geolift" / str(seed)
        observed_path = directory / "observed.csv"
        spec_path = directory / "spec.json"
        truth_path = directory / "hidden_truth.json"
        if observed_path.exists() and spec_path.exists() and truth_path.exists():
            continue
        if any(path.exists() for path in (observed_path, spec_path, truth_path)):
            raise RuntimeError(f"partial locked GeoLift preparation for {seed}")
        tape = generate_world_tape(config, seed)
        tape = replace(tape, availability=tape.availability & allowed[None, :, :])
        environment = GeoChannelEnvironment(config, tape, decay, half)
        policy = (
            BSSA(planner, decay, half)
            if selected_policy == "BSSA"
            else CertaintyEquivalentMPC(planner, decay, half)
        )
        rng = np.random.default_rng(derive_seed(seed, f"v2-e12:{selected_policy}"))
        increments = np.zeros((periods, config.geographies), dtype=np.float64)
        for period in range(periods):
            state = environment.observable_state()
            action = policy.action(state, rng)
            next_adstock = adstock_transition(state.adstock, action / state.costs, decay)
            response = hill_saturation(next_adstock, half)
            increments[period] = np.sum(tape.latent_effectiveness[period] * response, axis=1)
            observation = environment.step(action)
            policy.observe(state, action, observation)
        panel_rng = np.random.default_rng(derive_seed(seed, "v2-e12-observed-panel"))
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
        _atomic_csv(observed_path, frame)
        spec = {
            "protocol_status": "LOCKED_OBSERVED_INFERENCE_SEALED",
            "protocol_identity": verification.protocol_identity,
            "seed": seed,
            "cells": cell_locations,
            "treatment_start": pretreatment + 1,
            "treatment_end": total_periods,
            "alpha": float(geo["alpha"]),
            "model": str(geo["model"]),
            "fixed_effects": bool(geo["fixed_effects"]),
            "confidence_intervals": bool(geo["confidence_intervals"]),
            "method": str(geo["interval_method"]),
            "statistical_test": str(geo["statistic"]),
            "simulations": int(geo["conformal_simulations"]),
        }
        atomic_write_json(spec_path, spec)
        cells: dict[str, object] = {}
        for cell, locations in cell_locations.items():
            indices = [name_to_index[name] for name in locations]
            cumulative = float(outcome_scale * increments[:, indices].sum())
            counterfactual = float(baseline[pretreatment:, indices].sum())
            cells[cell] = {
                "locations": locations,
                "cumulative_incremental_y": cumulative,
                "average_att_per_period": cumulative / periods,
                "percent_lift": 100.0 * cumulative / counterfactual,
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


if __name__ == "__main__":
    main()
