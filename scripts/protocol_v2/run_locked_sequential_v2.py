"""Execute write-once protocol-v2 locked C5/C6/BSSA paired experiments."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.stats import ttest_1samp

from adapt_mkt.evaluation.replay import replay_policy
from adapt_mkt.optimization.planner import PlannerConfig
from adapt_mkt.policies import BSSA, CertaintyEquivalentMPC, RiskNeutralStochasticMPC
from adapt_mkt.protocol_v2.covariance import CovarianceConfig
from adapt_mkt.protocol_v2.freeze import verify_v2_manifest
from adapt_mkt.protocol_v2.locked_artifacts import write_once_locked_json
from adapt_mkt.protocol_v2.seeds import derive_v2_seed
from adapt_mkt.runtime.gpu import require_jax_gpu
from adapt_mkt.simulator.schema import SimulatorConfig
from adapt_mkt.simulator.world import generate_world_tape
from adapt_mkt.statistics.paired import paired_bootstrap


def _context(root: Path) -> tuple[str, dict[str, Any]]:
    manifest = json.loads(
        (root / "artifacts/protocol_v2/freeze/freeze_manifest_v2_recovery_2.json").read_text()
    )
    verification = verify_v2_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"protocol-v2 protected source changed: {verification}")
    start = json.loads(
        (root / "artifacts/protocol_v2/locked/recovery_2/locked_start_receipt.json").read_text()
    )
    if start["protocol_identity"] != verification.protocol_identity:
        raise RuntimeError("protocol-v2 locked-start identity mismatch")
    raw = yaml.safe_load(
        (root / "configs/protocol_v2/locked_protocol_v2.yaml").read_text(encoding="utf-8")
    )
    return verification.protocol_identity, raw


def main() -> None:
    root = Path.cwd()
    require_jax_gpu()
    identity, raw = _context(root)
    output = root / "artifacts/protocol_v2/locked/recovery_2/sequential_summary.json"
    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))
        if existing.get("protocol_identity") != identity:
            raise RuntimeError("existing v2 sequential summary identity mismatch")
        print(json.dumps(existing, indent=2))
        return
    simulator = raw["simulator"]
    config = SimulatorConfig(
        geographies=int(simulator["geographies"]),
        channels=int(simulator["channels"]),
        periods=int(simulator["periods"]),
        horizon_budget=float(simulator["horizon_budget"]),
        period_cap=float(simulator["period_cap"]),
        value_per_kpi=float(simulator["value_per_kpi"]),
        observation_noise=float(simulator["observation_noise"]),
        process_noise=float(simulator["process_noise"]),
        structural_break_probability=float(simulator["structural_break_probability"]),
        outcome_delay=int(simulator["outcome_delay"]),
    )
    covariance = CovarianceConfig.from_mapping(raw["covariance"])
    planner_raw = raw["planner"]
    planner = PlannerConfig(
        horizon=int(planner_raw["horizon"]),
        steps=int(planner_raw["steps"]),
        learning_rate=float(planner_raw["learning_rate"]),
        scenarios=int(planner_raw["optimization_scenarios"]),
        risk_alpha=float(planner_raw["risk_alpha"]),
        risk_weight=float(planner_raw["risk_weight"]),
        churn_weight=float(planner_raw["churn_weight"]),
        value_per_kpi=float(planner_raw["value_per_kpi"]),
        covariance_config=covariance,
    )
    decay = np.asarray(simulator["adstock_decay"], dtype=np.float64)
    half = np.asarray(simulator["saturation_half"], dtype=np.float64)
    indices = [int(index) for index in raw["seed_derivation"]["world_indices"]]
    seeds = [derive_v2_seed(identity, "locked:sequential:world", index) for index in indices]
    rows: list[dict[str, Any]] = []
    units_root = root / "artifacts/protocol_v2/locked/recovery_2/units/sequential"
    for seed in seeds:
        tape = generate_world_tape(config, seed)
        for budget_mode, equality in (("fixed", True), ("flexible", False)):
            mode_planner = planner if equality else replace(planner, spend_penalty_per_dollar=1.0)
            policies = (
                CertaintyEquivalentMPC(mode_planner, decay, half),
                RiskNeutralStochasticMPC(mode_planner, decay, half),
                BSSA(mode_planner, decay, half),
            )
            for policy in policies:
                unit = units_root / budget_mode / f"{seed}_{policy.name}.json"
                if unit.exists():
                    row = json.loads(unit.read_text(encoding="utf-8"))
                    if row.get("protocol_identity") != identity:
                        raise RuntimeError(f"locked unit identity mismatch: {unit}")
                    rows.append(row)
                    continue
                result = replay_policy(policy, config, tape, decay, half, equality=equality)
                diagnostics = [
                    plan.covariance_diagnostics
                    for plan in policy.plan_history
                    if plan.covariance_diagnostics is not None
                ]
                row = {
                    "schema_version": 2,
                    "protocol_status": "LOCKED",
                    "protocol_identity": identity,
                    "budget_mode": budget_mode,
                    **result.to_dict(),
                    "cumulative_incremental_net_value": (
                        result.cumulative_incremental_value
                        if equality
                        else result.cumulative_incremental_value - result.total_spend
                    ),
                    "covariance": {
                        "calls": len(diagnostics),
                        "fallback_count": sum(bool(item["fallback_used"]) for item in diagnostics),
                        "maximum_relative_correction": max(
                            (float(item["relative_correction"]) for item in diagnostics),
                            default=0.0,
                        ),
                        "maximum_condition_number": max(
                            (float(item["condition_number"]) for item in diagnostics),
                            default=0.0,
                        ),
                    },
                }
                write_once_locked_json(unit, row, identity)
                rows.append(row)
    fixed = [row for row in rows if row["budget_mode"] == "fixed"]
    lookup = {
        (int(row["world_seed"]), str(row["policy"])): float(row["cumulative_incremental_value"])
        for row in fixed
    }
    bssa = np.array([lookup[(seed, "BSSA")] for seed in seeds])
    c5 = np.array([lookup[(seed, "C5_certainty_equivalent_mpc")] for seed in seeds])
    differences = bssa - c5
    bootstrap_seed = derive_v2_seed(identity, "locked:sequential:bootstrap", 0)
    inference = paired_bootstrap(
        bssa,
        c5,
        confidence=float(raw["statistics"]["confidence_level"]),
        repetitions=int(raw["statistics"]["bootstrap_repetitions"]),
        seed=bootstrap_seed,
    )
    inference["one_sided_p"] = float(ttest_1samp(differences, 0.0, alternative="greater").pvalue)
    inference["n_worlds"] = len(seeds)
    all_feasible = all(int(row["constraint_violations"]) == 0 for row in rows)
    promoted = (
        all_feasible
        and float(inference["estimate"]) > 0.0
        and float(inference["one_sided_p"]) < 0.05
    )
    summary = {
        "schema_version": 2,
        "protocol_status": "LOCKED",
        "protocol_identity": identity,
        "seed_namespace": "locked:sequential:world",
        "world_seeds": seeds,
        "unit_count": len(rows),
        "all_feasible": all_feasible,
        "primary_contrast": inference,
        "bssa_promoted": promoted,
        "selected_policy": "BSSA" if promoted else "C5_certainty_equivalent_mpc",
        "negative_and_null_findings_preserved": True,
        "covariance_fallback_count": sum(int(row["covariance"]["fallback_count"]) for row in rows),
        "maximum_covariance_relative_correction": max(
            float(row["covariance"]["maximum_relative_correction"]) for row in rows
        ),
    }
    write_once_locked_json(output, summary, identity)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
