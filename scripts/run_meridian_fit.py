"""Run an actual GPU Meridian fit and optimizer with a structured receipt."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from pathlib import Path

os.environ["MERIDIAN_BACKEND"] = "jax"

import arviz as az
import jax
import numpy as np
import pandas as pd
from meridian.analysis import optimizer
from meridian.model import model

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.meridian_baseline.integration import load_official_sample
from adapt_mkt.runtime.gpu import require_jax_gpu


def json_safe(value: object) -> object:
    """Replace non-finite/external scalar values without weakening strict artifact JSON."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--adapt", type=int, default=100)
    parser.add_argument("--burnin", type=int, default=100)
    parser.add_argument("--keep", type=int, default=100)
    parser.add_argument("--max-tree-depth", type=int, default=6)
    parser.add_argument("--seed", type=int, default=74001)
    parser.add_argument("--time-periods", type=int)
    parser.add_argument(
        "--protocol-status", choices=("DEVELOPMENT_ONLY", "LOCKED"), default="DEVELOPMENT_ONLY"
    )
    parser.add_argument("--protocol-identity")
    return parser.parse_args()


def summarize_dataset(dataset: object) -> dict[str, object]:
    rows: dict[str, object] = {}
    for name, variable in dataset.data_vars.items():
        values = np.asarray(variable)
        finite = values[np.isfinite(values)] if np.issubdtype(values.dtype, np.number) else values
        row: dict[str, object] = {
            "dims": list(variable.dims),
            "shape": list(values.shape),
            "mean": float(np.mean(finite)) if finite.size else None,
            "minimum": float(np.min(finite)) if finite.size else None,
            "maximum": float(np.max(finite)) if finite.size else None,
        }
        if values.size <= 100:
            row["values"] = values.tolist()
        rows[name] = row
    return rows


def main() -> None:
    args = parse_args()
    require_jax_gpu()
    source = Path("data/raw/meridian_geo_all_channels.csv")
    fit_source = source
    if args.time_periods is not None:
        frame = pd.read_csv(source)
        times = sorted(frame["time"].unique())
        if args.time_periods < 20 or args.time_periods > len(times):
            raise ValueError("time-period prefix must lie between 20 and the full sample")
        selected = set(times[: args.time_periods])
        frame = frame[frame["time"].isin(selected)]
        fit_source = Path(f"data/interim/meridian_prefix_{args.time_periods}.csv")
        fit_source.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(fit_source, index=False)

    stop = threading.Event()
    telemetry: list[dict[str, float]] = []

    def monitor() -> None:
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
                telemetry.append(
                    {"memory_mib": memory, "utilization_percent": utilization, "power_w": power}
                )
            except ValueError:
                continue

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    started = time.perf_counter()
    input_data, schema = load_official_sample(fit_source)
    mmm = model.Meridian(input_data=input_data)
    prior_started = time.perf_counter()
    mmm.sample_prior(n_draws=50, seed=args.seed - 1)
    prior_seconds = time.perf_counter() - prior_started
    posterior_started = time.perf_counter()
    mmm.sample_posterior(
        n_chains=args.chains,
        n_adapt=args.adapt,
        n_burnin=args.burnin,
        n_keep=args.keep,
        max_tree_depth=args.max_tree_depth,
        seed=args.seed,
    )
    posterior_seconds = time.perf_counter() - posterior_started
    inference_path = args.output.with_suffix(".nc")
    inference_path.parent.mkdir(parents=True, exist_ok=True)
    mmm.inference_data.to_netcdf(inference_path)
    summary = az.summary(mmm.inference_data, var_names=["roi_m"], round_to=None)

    budget_optimizer = optimizer.BudgetOptimizer(meridian=mmm)
    fixed_started = time.perf_counter()
    fixed = budget_optimizer.optimize(fixed_budget=True, use_posterior=True, batch_size=100)
    fixed_seconds = time.perf_counter() - fixed_started
    flexible_started = time.perf_counter()
    flexible = budget_optimizer.optimize(
        fixed_budget=False,
        target_roi=1.0,
        use_posterior=True,
        batch_size=100,
    )
    flexible_seconds = time.perf_counter() - flexible_started
    stop.set()
    thread.join(timeout=2)
    receipt = {
        "experiment": "E10",
        "protocol_status": args.protocol_status,
        "protocol_identity": args.protocol_identity,
        "status": "PASS",
        "actual_google_meridian": True,
        "meridian_version": __import__("meridian").__version__,
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "gpu_devices": [str(device) for device in jax.devices() if device.platform == "gpu"],
        "input_path": str(fit_source),
        "input_sha256": sha256_file(fit_source),
        "input_geographies": int(input_data.kpi.sizes["geo"]),
        "input_periods": int(input_data.kpi.sizes["time"]),
        "detected_paid_channels": list(schema.channels),
        "sampling": {
            "n_chains": args.chains,
            "n_adapt": args.adapt,
            "n_burnin": args.burnin,
            "n_keep": args.keep,
            "max_tree_depth": args.max_tree_depth,
            "seed": args.seed,
            "prior_seconds": prior_seconds,
            "posterior_seconds": posterior_seconds,
        },
        "diagnostics": {
            "max_r_hat": float(summary["r_hat"].max()),
            "min_ess_bulk": float(summary["ess_bulk"].min()),
            "min_ess_tail": float(summary["ess_tail"].min()),
            "roi_summary": summary.reset_index(names="parameter").to_dict(orient="records"),
        },
        "fixed_budget_optimizer": {
            "seconds": fixed_seconds,
            "dataset": summarize_dataset(fixed.optimized_data),
        },
        "flexible_budget_optimizer": {
            "target_roi": 1.0,
            "seconds": flexible_seconds,
            "dataset": summarize_dataset(flexible.optimized_data),
        },
        "inference_path": str(inference_path),
        "inference_sha256": sha256_file(inference_path),
        "runtime_seconds": time.perf_counter() - started,
        "telemetry": {
            "samples": len(telemetry),
            "peak_memory_mib": max(row["memory_mib"] for row in telemetry),
            "peak_utilization_percent": max(row["utilization_percent"] for row in telemetry),
            "peak_power_w": max(row["power_w"] for row in telemetry),
            "mean_memory_mib": float(np.mean([row["memory_mib"] for row in telemetry])),
            "mean_utilization_percent": float(
                np.mean([row["utilization_percent"] for row in telemetry])
            ),
            "mean_power_w": float(np.mean([row["power_w"] for row in telemetry])),
        },
    }
    safe_receipt = json_safe(receipt)
    digest = atomic_write_json(args.output, safe_receipt)
    print(json.dumps({"receipt_sha256": digest, **safe_receipt}, indent=2))


if __name__ == "__main__":
    main()
