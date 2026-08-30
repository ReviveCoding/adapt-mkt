"""Seal the development GPU sizing benchmark and selected compute configuration."""

from __future__ import annotations

import json
from pathlib import Path

from adapt_mkt.io import atomic_write_json, sha256_file


def main() -> None:
    root = Path.cwd()
    preflight_path = root / "artifacts/runtime/GPU_PREFLIGHT.json"
    meridian_path = root / "artifacts/development/E10_QUALIFICATION.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    meridian = json.loads(meridian_path.read_text(encoding="utf-8"))
    diagnostics = meridian["diagnostics"]
    qualified = (
        float(diagnostics["max_r_hat"]) <= 1.05
        and float(diagnostics["min_ess_bulk"]) >= 100
        and float(diagnostics["min_ess_tail"]) >= 100
    )
    receipt = {
        "status": "PASS" if qualified else "FAIL",
        "protocol_status": "DEVELOPMENT_ONLY",
        "jax_matrix_benchmark": {
            "shape": preflight["matrix_shape"],
            "dtype": preflight["dtype"],
            "synchronized_seconds": preflight["synchronized_seconds"],
            "backend": preflight["backend"],
        },
        "meridian_sizing_benchmark": {
            "input_periods": meridian["input_periods"],
            "chains": meridian["sampling"]["n_chains"],
            "adapt": meridian["sampling"]["n_adapt"],
            "burnin": meridian["sampling"]["n_burnin"],
            "keep": meridian["sampling"]["n_keep"],
            "posterior_seconds": meridian["sampling"]["posterior_seconds"],
            "runtime_seconds": meridian["runtime_seconds"],
            "peak_memory_mib": meridian["telemetry"]["peak_memory_mib"],
            "peak_utilization_percent": meridian["telemetry"]["peak_utilization_percent"],
            "peak_power_w": meridian["telemetry"]["peak_power_w"],
            "max_r_hat": diagnostics["max_r_hat"],
            "min_ess_bulk": diagnostics["min_ess_bulk"],
            "min_ess_tail": diagnostics["min_ess_tail"],
            "qualified": qualified,
        },
        "selected_locked_compute": {
            "precision": "float32",
            "jax_preallocation": False,
            "planner_optimization_scenarios": 16,
            "planner_evaluation_scenarios": 128,
            "meridian_chains": 4,
            "meridian_adapt": 250,
            "meridian_burnin": 250,
            "meridian_keep": 250,
            "meridian_max_tree_depth": 7,
        },
        "input_hashes": {
            "gpu_preflight": sha256_file(preflight_path),
            "meridian_qualification": sha256_file(meridian_path),
            "compute_config": sha256_file(root / "configs/compute.yaml"),
        },
    }
    digest = atomic_write_json(root / "artifacts/runtime/GPU_BENCHMARK.json", receipt)
    print(json.dumps({"sha256": digest, **receipt}, indent=2))
    if not qualified:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
