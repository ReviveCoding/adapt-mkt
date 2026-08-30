"""Run and qualify an actual Meridian 1.7.1 posterior in a v2 namespace."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ["MERIDIAN_BACKEND"] = "jax"

import arviz as az
import jax
import numpy as np
import pandas as pd
from meridian.analysis import analyzer
from meridian.model import model

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.meridian_baseline.integration import load_official_sample
from adapt_mkt.protocol_v2.meridian_diagnostics import evaluate_meridian_diagnostics
from adapt_mkt.runtime.gpu import require_jax_gpu


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-identity", required=True)
    parser.add_argument("--protocol-status", choices=("DEVELOPMENT_ONLY", "LOCKED"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--time-periods", type=int, default=52)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--adapt", type=int, default=250)
    parser.add_argument("--burnin", type=int, default=250)
    parser.add_argument("--keep", type=int, default=250)
    parser.add_argument("--max-tree-depth", type=int, default=7)
    parser.add_argument("--max-r-hat", type=float, default=1.05)
    parser.add_argument("--min-ess", type=float, default=100.0)
    return parser.parse_args()


def _flatten_rhat(values: Any) -> np.ndarray:
    flattened: list[np.ndarray] = []
    for value in values.values():
        flattened.append(np.asarray(value, dtype=np.float64).reshape(-1))
    return np.concatenate(flattened) if flattened else np.array([], dtype=np.float64)


def _summary_records(summary: pd.DataFrame) -> list[dict[str, str | float | None]]:
    records: list[dict[str, str | float | None]] = []
    for parameter, row in summary.iterrows():
        record: dict[str, str | float | None] = {"parameter": str(parameter)}
        for name, value in row.items():
            numeric = float(value)
            record[str(name)] = numeric if np.isfinite(numeric) else None
        records.append(record)
    return records


def main() -> None:
    args = _arguments()
    if args.output.exists():
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        if (
            args.protocol_status == "LOCKED"
            and existing.get("protocol_identity") != args.protocol_identity
        ):
            raise RuntimeError("existing locked Meridian receipt identity mismatch")
        print(json.dumps(existing, indent=2))
        return
    if args.chains < 2:
        raise ValueError("Meridian v2 posterior qualification requires at least two chains")
    require_jax_gpu()
    source = Path("data/raw/meridian_geo_all_channels.csv")
    frame = pd.read_csv(source)
    times = sorted(frame["time"].unique())
    selected = set(times[: args.time_periods])
    frame = frame[frame["time"].isin(selected)]
    fit_source = args.output.parent / f"meridian_input_prefix_{args.time_periods}.csv"
    fit_source.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(fit_source, index=False)

    started = time.perf_counter()
    input_data, schema = load_official_sample(fit_source)
    mmm = model.Meridian(input_data=input_data)
    mmm.sample_prior(n_draws=50, seed=args.seed - 1)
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
    temporary = inference_path.with_suffix(".nc.tmp")
    mmm.inference_data.to_netcdf(temporary)
    os.replace(temporary, inference_path)

    api_rhat = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data
    ).get_rhat()
    rhat_values = _flatten_rhat(api_rhat)
    roi_summary = az.summary(mmm.inference_data, var_names=["roi_m"], round_to=None)
    decision = evaluate_meridian_diagnostics(
        posterior_completed=True,
        chains=int(mmm.inference_data.posterior.sizes["chain"]),
        draws_per_chain=int(mmm.inference_data.posterior.sizes["draw"]),
        r_hat_values=rhat_values,
        ess_bulk_values=roi_summary["ess_bulk"].to_numpy(),
        ess_tail_values=roi_summary["ess_tail"].to_numpy(),
        max_r_hat_threshold=args.max_r_hat,
        min_ess_threshold=args.min_ess,
    )
    receipt = {
        "schema_version": 2,
        "protocol_status": args.protocol_status,
        "protocol_identity": args.protocol_identity,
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
            "sample_prior_completed": True,
            "sample_posterior_completed": True,
            "chains": args.chains,
            "adapt": args.adapt,
            "burnin": args.burnin,
            "keep": args.keep,
            "max_tree_depth": args.max_tree_depth,
            "seed": args.seed,
            "posterior_seconds": posterior_seconds,
        },
        "analyzer": {
            "api": "meridian.analysis.analyzer.Analyzer.get_rhat",
            "parameter_names": sorted(api_rhat),
            "serialized_schema": "flat_finite_counts_and_extrema_v2",
        },
        "diagnostic_decision": decision.to_dict(),
        "roi_summary": _summary_records(roi_summary),
        "inference_path": str(inference_path),
        "inference_sha256": sha256_file(inference_path),
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_write_json(args.output, receipt)
    if not decision.promotable:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
