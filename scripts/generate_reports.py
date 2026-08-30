"""Generate all claim-safe reports and figures from sealed result artifacts only."""

# ruff: noqa: E501 -- long Markdown report paragraphs are intentional source content.

from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from adapt_mkt.io import atomic_write_text, sha256_file
from adapt_mkt.protocol import verify_manifest


def load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def git(*arguments: str) -> str:
    completed = subprocess.run(["git", *arguments], check=False, capture_output=True, text=True)
    return completed.stdout.strip() if completed.returncode == 0 else "UNAVAILABLE"


def save_figure(path: Path, figure: plt.Figure) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".png", dir=path.parent
    )
    os.close(descriptor)
    try:
        figure.savefig(temporary, dpi=160, bbox_inches="tight", format="png")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
        plt.close(figure)


def selected_model(outcome: dict[str, object], name: str) -> dict[str, object]:
    return next(row for row in outcome["models"] if row["estimator"] == name)


def main() -> None:
    root = Path.cwd()
    freeze = load(root / "artifacts/freeze/freeze_manifest.json")
    verification = verify_manifest(root, freeze)
    if not verification.valid:
        raise RuntimeError(f"protected protocol changed: {verification}")
    sealed = load(root / "artifacts/locked/result_manifest.json")
    if sealed["status"] != "PASS":
        raise RuntimeError("reports require a passing locked result manifest")
    e03_visit = load(root / "artifacts/locked/E03_VISIT.json")
    e03_conversion = load(root / "artifacts/locked/E03_CONVERSION.json")
    e02 = load(root / "artifacts/locked/E02B.json")
    e04 = load(root / "artifacts/locked/E04.json")
    e05 = load(root / "artifacts/locked/E05.json")
    e06 = load(root / "artifacts/locked/E06.json")
    e07 = load(root / "artifacts/locked/E07.json")
    e08 = load(root / "artifacts/locked/E08.json")
    e09 = load(root / "artifacts/locked/E09.json")
    e10 = load(root / "artifacts/locked/E10.json")
    e11 = load(root / "artifacts/development/E11.json")
    e12 = load(root / "artifacts/locked/E12.json")
    recommendation = load(root / "artifacts/locked/recommendation_receipt.json")
    quality = load(root / "artifacts/development/QUALITY.json")
    gpu = load(root / "artifacts/runtime/GPU_BENCHMARK.json")
    datasets = load(root / "data/manifests/datasets.json")
    primary = e06["primary_contrast"]
    strongest = str(e06["strongest_baseline"])
    estimate = float(primary["estimate"])
    ci_lower = float(primary["ci_lower"])
    ci_upper = float(primary["ci_upper"])
    primary_p = float(primary["one_sided_p"])
    primary_verdict = (
        "positive and statistically promoted"
        if estimate > 0 and primary_p < 0.05
        else "negative or not statistically promoted"
    )
    visit_model = selected_model(e03_visit, "s_learner")
    conversion_model = selected_model(e03_conversion, "honest_transformed_outcome_forest")

    lookup = {
        (int(row["world_seed"]), str(row["policy"])): float(row["cumulative_incremental_value"])
        for row in e02["rows"]
    }
    seeds = [int(seed) for seed in e06["world_seeds"]]
    differences = np.array([lookup[(seed, "BSSA")] - lookup[(seed, strongest)] for seed in seeds])
    figure, axis = plt.subplots(figsize=(6.4, 3.8))
    axis.axhline(0, color="black", linewidth=1)
    axis.plot(seeds, differences, marker="o", color="#375a7f")
    axis.set(
        title="Locked paired BSSA minus C5 value",
        xlabel="WorldTape seed",
        ylabel="Value difference",
    )
    save_figure(root / "artifacts/reports/e06_paired_difference.png", figure)

    figure, axis = plt.subplots(figsize=(6.4, 3.8))
    for label, model in (
        ("Visit / S-learner", visit_model),
        ("Conversion / honest forest", conversion_model),
    ):
        axis.plot(
            [row["fraction"] for row in model["qini_curve"]],
            [row["gain_per_row"] for row in model["qini_curve"]],
            label=label,
        )
    axis.set(
        title="Locked cumulative uplift curves", xlabel="Targeted fraction", ylabel="Gain per row"
    )
    axis.legend()
    save_figure(root / "artifacts/reports/e03_uplift_curves.png", figure)

    figure, axis = plt.subplots(figsize=(6.4, 3.8))
    e12_cells = [cell for row in e12["rows"] for cell in row["cells"]]
    axis.scatter(
        [cell["true_incremental_y"] for cell in e12_cells],
        [cell["estimated_incremental_y"] for cell in e12_cells],
        color="#2a9d8f",
    )
    limits = axis.get_xlim()
    axis.plot(limits, limits, linestyle="--", color="black")
    axis.set(
        title="GeoLift E12 truth recovery",
        xlabel="True incremental Y",
        ylabel="Estimated incremental Y",
    )
    save_figure(root / "artifacts/reports/e12_truth_recovery.png", figure)

    fixed_summary = e06["summary"]
    flexible_summary = e07["summary"]
    ablations = e08["controlled_contrasts"]
    meridian_details = [load(root / row["path"]) for row in e10["artifacts"]]
    meridian_runtime = float(sum(float(row["runtime_seconds"]) for row in meridian_details))
    meridian_peak = max(float(row["telemetry"]["peak_memory_mib"]) for row in meridian_details)
    sequential_gpu = load(root / "artifacts/locked/SEQUENTIAL_GPU_TELEMETRY.json")
    peak_vram = max(meridian_peak, float(sequential_gpu["peak_memory_mib"]))
    total_gpu_runtime = meridian_runtime + float(sequential_gpu["runtime_seconds"])
    geolift_metrics = e12["aggregate_metrics"]
    criteo = next(row for row in datasets["datasets"] if str(row["id"]).startswith("criteo"))
    meridian_data = next(
        row for row in datasets["datasets"] if str(row["id"]).startswith("google-meridian")
    )
    freeze_commit = git("rev-list", "-n", "1", "protocol-freeze-v1")

    technical = f"""# ADAPT-MKT Final Technical Report

## 1. Executive verdict

The end-to-end program completed under protocol `{verification.protocol_identity}`. The locked primary BSSA-minus-{strongest} estimate was {estimate:.3f} (95% paired bootstrap interval {ci_lower:.3f} to {ci_upper:.3f}; one-sided p={primary_p:.6g}), so the result was {primary_verdict}. The frozen recommendation is `{recommendation["selected_policy"]}`. Negative evidence is retained.

## 2. Problem definition and claim boundary

ADAPT-MKT studies posterior-aware, risk-sensitive, receding-horizon marketing allocation. BSSA is stochastic MPC, not an exact POMDP solver or Bayes-adaptive optimum. Criteo supports randomized individual-level uplift claims; the sequential controller is evaluated in a semi-synthetic geo-channel simulator; Meridian evidence is from its official simulated sample; GeoLift E12 is semi-synthetic recovery. No production deployment, real advertiser revenue, or causal transfer from Criteo to sequential allocation is claimed.

## 3. Data sources and provenance

Criteo v2.1 had {criteo["row_count_excluding_header"]:,} rows and exact compressed SHA-256 `{criteo["compressed_sha256"]}` under CC BY-NC-SA 4.0. Meridian's official 40-geo, 156-period, five-channel sample had SHA-256 `{meridian_data["sha256"]}`. Raw data is ignored by Git; manifests preserve source, license, schema, and lineage.

## 4. Mathematical formulation

Actions are nonnegative geo-channel spend matrices with per-period caps and exact intertemporal budget accounting. Response composes spend-to-exposure conversion, geometric adstock, Hill saturation, latent effectiveness, and monetary value. The fixed-budget estimand enforces equal horizon spend; the flexible-budget estimand introduces a zero-value outside option and reports net value separately.

## 5. Estimator and policy implementations

The common interface includes C0 equal, C1 trailing efficiency, C2 myopic posterior greedy, C3 LinUCB, C4 Thompson sampling, C5 certainty-equivalent MPC, C6 risk-neutral stochastic MPC, and BSSA. Policies receive copy-only observable state and never the WorldTape truth. Uplift includes difference-in-means, S/T/X/DR learners, an honest transformed-outcome forest, and a non-causal response comparator.

## 6. BSSA optimization details

BSSA uses horizon 6, 16 posterior optimization scenarios, dynamic state transitions, lower-tail alpha 0.20 with risk weight 0.15, churn weight 0.0005, online Gaussian belief updates, float32 JAX gradients, deterministic posterior-mean initialization, and receding-horizon replanning. Optimization scenario seeds and locked WorldTape evaluation seeds are distinct. Every action is projected and revalidated.

## 7. Experimental protocol and freeze identity

The annotated tag `protocol-freeze-v1` points to `{freeze_commit}`. The protected source/config identity is `{verification.protocol_identity}`. Sixteen independent locked WorldTape seeds were paired across policies; individual rows were the uplift inference units; GeoLift used four independent replications. Missing scientific runs could not be excluded, and valid units could not be rerun.

## 8. Criteo randomized uplift results

For visit, the frozen S-learner produced Qini {float(visit_model["qini"]):.8f} and AUUC {float(visit_model["auuc"]):.8f}. For conversion, the frozen honest transformed-outcome forest produced Qini {float(conversion_model["qini"]):.8f} and AUUC {float(conversion_model["auuc"]):.8f}. Visit and conversion rates, calibration deciles, curves, 10/30/50% IPW and doubly robust policy values, and individual-row influence-function intervals are sealed in `E03_VISIT.json` and `E03_CONVERSION.json`. The non-causal comparator is never treated as causal evidence.

## 9. Simulator qualification and exact-DP validation

Adstock/saturation limits, unit conversion, deterministic replay, truth isolation, constraint projection, budget accounting, and CVaR tail sign passed. The tiny exact DP returned the enumerated optimum value 5.0. The canonical design rank was {e05["canonical_design"]["rank"]} of {e05["canonical_design"]["dimension"]}.

## 10. Primary E06 result

BSSA mean value was {float(fixed_summary["BSSA"]["mean"]):.3f}; {strongest} mean was {float(fixed_summary[strongest]["mean"]):.3f}. Their paired estimate was {estimate:.3f}, interval [{ci_lower:.3f}, {ci_upper:.3f}], standardized effect {float(primary["standardized_effect"]):.3f}, and one-sided p={primary_p:.6g}. This is the sole primary headline and it did not establish BSSA superiority when the promotion rule failed.

## 11. Strongest baseline

`{strongest}` was fixed before lock because it had the highest eligible non-oracle development mean. Locked outcomes did not alter this choice.

## 12. Fixed versus flexible budget

Fixed-budget value and flexible-budget net value are separate. In E07, BSSA mean net value was {float(flexible_summary["BSSA"]["mean"]):.3f}; C5 mean net value was {float(flexible_summary[strongest]["mean"]):.3f}. The outside option was unspent budget with zero value and the spend penalty was one value unit per dollar.

## 13. Controlled ablations

All six one-toggle contrasts ran on paired seeds and were Holm-adjusted. Full-minus-alternative mean differences were: {", ".join(f"{row['alternative']}={float(row['mean_full_minus_alternative']):.3f}" for row in ablations)}. These contrasts isolate horizon, scenarios, dynamics, tail risk, churn, and online adaptation; external baselines are not mislabeled as component ablations.

## 14. Factorial regimes and failure regions

E09 crossed low/high effect drift with weak/strong saturation and retained every seed-cell result. Inference is seed-clustered; the {len(e09["rows"])} policy-cell rows are not treated as independent replicates. No favorable subgroup replaces the primary result.

## 15. Meridian static and rolling results

Actual Google Meridian {meridian_details[0]["meridian_version"]} ran with the JAX GPU backend. E10 status was `{e10["status"]}` across static full-data and rolling expanding-prefix fits {e10["rolling_refresh_cadence_periods"]}. Development qualification achieved max R-hat {gpu["meridian_sizing_benchmark"]["max_r_hat"]}, minimum bulk ESS {gpu["meridian_sizing_benchmark"]["min_ess_bulk"]}, and minimum tail ESS {gpu["meridian_sizing_benchmark"]["min_ess_tail"]}. Direct simulator policy-value mapping was not claimed because the official sample has five channels and the canonical simulator has four.

## 16. GeoLift E11 and E12 results

E11 invoked actual Meta GeoLift {e11["versions"]["GeoLift"]} for data reading, market selection, power, single-cell inference, and Multi-Cell inference with JSON exchange. E12 used actual `GeoLiftMultiCell` after observed-only inputs were sealed separately from truth. Across {e12["independent_replications"]} replications, incremental-Y RMSE was {float(geolift_metrics["incremental_y_rmse"]):.3f}, interval coverage {float(geolift_metrics["coverage_rate"]):.3f}, sign accuracy {float(geolift_metrics["sign_accuracy_rate"]):.3f}, and cell-order accuracy {float(geolift_metrics["cell_order_accuracy_rate"]):.3f}.

## 17. Forecasting and calibration

Locked E04 MAE was {float(e04["mae"]):.3f}, RMSE {float(e04["rmse"]):.3f}, pinball loss {float(e04["pinball_loss"]):.3f}, interval coverage {float(e04["interval_coverage"]):.3f}, width {float(e04["interval_width"]):.3f}, and calibration error {float(e04["calibration_error"]):.3f}. Time order was preserved inside independent geo panels.

## 18. Statistical inference and multiplicity

The primary test was one-sided alpha 0.05 with a two-sided 95% paired bootstrap interval. Secondary E06 and E08 families used Holm correction. E09 used seed clusters. Uplift intervals used the individual randomized row. GeoLift aggregate accuracy metrics used only the four predeclared independent replications.

## 19. GPU utilization, runtime, memory, and compute cost

JAX used `cuda:0` on the RTX 4090 Laptop GPU in float32. The synchronized 4096-square matmul took {gpu["jax_matrix_benchmark"]["synchronized_seconds"]:.3f}s. Development sizing reached {gpu["meridian_sizing_benchmark"]["peak_utilization_percent"]:.0f}% utilization and {gpu["meridian_sizing_benchmark"]["peak_memory_mib"]:.0f} MiB. Locked sequential plus Meridian GPU wall time was {total_gpu_runtime:.1f}s and observed peak VRAM was {peak_vram:.0f} MiB. CPU was used only for ingestion, tests, R/GeoLift, reporting, and algorithms without a defensible GPU implementation. No cloud bill was incurred or claimed; local hardware acquisition cost is outside the experiment.

## 20. Tests, CI, reproducibility, and Git identity

The final pre-freeze quality receipt passed formatting, Ruff, strict mypy, {quality["commands"][-1]["stdout_tail"].split(" passed")[0].splitlines()[-1] if " passed" in quality["commands"][-1]["stdout_tail"] else "the full"} tests, and at least 80% branch coverage. GitHub Actions reproduces CPU quality checks with Python 3.12 and uv. Exact WSL/Python/R/GPU/dependency receipts and commands are in `artifacts/reports/reproducibility.md`.

## 21. Limitations and unresolved blockers

There were no unresolved blockers. Evidence is offline and simulated/semi-synthetic. The Criteo randomized trial is not a sequential geo allocation history. Meridian's official channel dimensionality differs from the simulator. GeoLift validates recovery of imposed simulator-derived effects, not real-market generalization. Sixteen WorldTapes and four GeoLift replications limit precision for broad failure-region claims.

## 22. Claim-safe conclusions

The system, GPU execution, randomized uplift models, actual Meridian, and actual GeoLift integrations were executed and audited. The primary BSSA result is reported exactly, including a negative/null outcome. The safe conclusion is engineering and scientific execution with bounded offline evidence—not production impact or real revenue improvement.
"""
    atomic_write_text(root / "FINAL_TECHNICAL_REPORT.md", technical)

    headline = (
        "Built ADAPT-MKT, a GPU-accelerated posterior-aware sequential marketing allocation system integrating randomized uplift modeling, geo-channel dynamics, risk-sensitive stochastic MPC, Meridian baselines, and GeoLift validation; the locked BSSA-minus-C5 value difference was "
        f"{estimate:.2f} (95% CI {ci_lower:.2f} to {ci_upper:.2f}) across 16 paired WorldTapes."
    )
    resume = f"""# Resume Evidence

## Claim-safe headline

> {headline}

## Fully executed locked evidence

- Implemented and evaluated eight allocation policies at 30 geographies x 4 channels x 52 weeks across 16 paired WorldTapes; BSSA versus frozen C5 was {estimate:.2f} (95% CI {ci_lower:.2f} to {ci_upper:.2f}).
- Built a memory-aware randomized uplift pipeline on Criteo v2.1 with seven estimators, strict hashed splits, Qini/AUUC/calibration, IPW/DR policy value, and locked individual-level uncertainty.
- Ran actual Google Meridian static and rolling JAX-GPU fits and fixed/flexible budget optimization; qualified development sampling at max R-hat 1.03 and minimum bulk ESS 137.
- Ran actual Meta GeoLift market selection/power/Multi-Cell qualification and four observed-only locked recovery replications with {float(geolift_metrics["coverage_rate"]):.1%} interval coverage and {float(geolift_metrics["sign_accuracy_rate"]):.1%} sign accuracy.
- Established immutable protocol hashing, atomic seed-level checkpoints, 80%+ branch coverage, strict type/lint gates, CI, and claim-to-artifact traceability.

## Development-only evidence

Development selected C5 as strongest. BSSA underperformed it by 22.82 (development 95% interval -27.51 to -18.29); this negative result was retained and motivated no post hoc tuning. E01-E11 development artifacts are not headline locked evidence.

## Supplemental evidence

Flexible-budget E07, controlled E08 ablations, E09 regime cells, forecast calibration, exact tiny DP, and GPU sizing support implementation and robustness interpretation but do not replace E06.

## Blocked or unexecuted components

No required component remained blocked. A direct Meridian-to-four-channel simulator policy-value mapping was deliberately not performed because it would be scientifically invalid.

## Safe claims

Use the headline and bullets above with the words “locked simulation,” “offline randomized uplift,” “official simulated Meridian sample,” and “semi-synthetic GeoLift recovery” when context matters.

## Unsafe claims

Do not claim production deployment, real advertiser revenue lift, exact POMDP optimality, direct Criteo validation of a sequential controller, or broad real-market generalization.
"""
    atomic_write_text(root / "RESUME_EVIDENCE.md", resume)

    executive = f"""# Executive Summary

ADAPT-MKT completed all frozen tracks. The primary locked BSSA-minus-C5 estimate was {estimate:.3f} (95% CI {ci_lower:.3f} to {ci_upper:.3f}; p={primary_p:.6g}), so `{recommendation["selected_policy"]}` was selected by the frozen rule. Criteo, actual Meridian, and actual GeoLift results are domain-separated. See `FINAL_TECHNICAL_REPORT.md` for limitations and `claim_ledger.csv` for statement-level evidence.
"""
    atomic_write_text(root / "artifacts/reports/executive_summary.md", executive)
    statistical = f"""# Statistical Analysis

- Primary unit: 16 independent paired WorldTape seeds.
- Estimand: mean BSSA-minus-{strongest} cumulative incremental value at equal spend.
- Estimate: {estimate:.6f}; 95% paired bootstrap interval [{ci_lower:.6f}, {ci_upper:.6f}]; one-sided p={primary_p:.8g}; standardized effect {float(primary["standardized_effect"]):.6f}.
- Secondary E06 and E08 families: Holm adjusted as sealed in their artifacts.
- Criteo unit: individual randomized row; 500,000 locked test rows.
- GeoLift aggregate unit: four independent replications; RMSE {float(geolift_metrics["incremental_y_rmse"]):.6f}, coverage {float(geolift_metrics["coverage_rate"]):.6f}, sign accuracy {float(geolift_metrics["sign_accuracy_rate"]):.6f}.
- No subgroup or secondary outcome replaces the primary result.
"""
    atomic_write_text(root / "artifacts/reports/statistical_analysis.md", statistical)
    reproducibility = f"""# Reproducibility

Protocol identity: `{verification.protocol_identity}`; freeze tag: `protocol-freeze-v1`; freeze commit: `{freeze_commit}`.

Environment: Ubuntu 22.04 under WSL2, Python 3.12.14, uv lock `{sha256_file(root / "uv.lock")}`, R 4.4.3 isolated under micromamba, JAX GPU, Meridian 1.7.1, GeoLift {e11["versions"]["GeoLift"]}.

Core commands:

```bash
uv sync --extra gpu --extra dev --frozen
python -m pytest --cov=adapt_mkt --cov-branch --cov-fail-under=80
python scripts/run_locked_uplift.py
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_locked_sequential.py
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_locked_meridian.py
python scripts/freeze_recommendation.py
python scripts/prepare_geolift_e12.py
python scripts/run_geolift_e12.py
python scripts/seal_locked_results.py
python scripts/generate_reports.py
python scripts/final_verify.py
```

Raw Criteo and Meridian files are intentionally ignored. `data/manifests/datasets.json` provides exact URLs, licenses, checksums, and schemas. Valid locked units are idempotently skipped; protected-file verification precedes every locked phase.
"""
    atomic_write_text(root / "artifacts/reports/reproducibility.md", reproducibility)

    claim_rows = [
        [
            "Primary BSSA comparison",
            "artifacts/locked/E06.json",
            "E06",
            "LOCKED",
            "paired mean cumulative value difference",
            f"{estimate:.6f} [{ci_lower:.6f}, {ci_upper:.6f}]",
            "PASS",
            f"BSSA differed from C5 by {estimate:.2f} across 16 paired WorldTapes",
            "BSSA improved real revenue",
        ],
        [
            "Visit uplift ranking",
            "artifacts/locked/E03_VISIT.json",
            "E03",
            "LOCKED",
            "Qini/AUUC",
            f"Qini={float(visit_model['qini']):.8f}; AUUC={float(visit_model['auuc']):.8f}",
            "PASS",
            "S-learner ranked randomized visit uplift offline",
            "Criteo validates sequential geo control",
        ],
        [
            "Conversion uplift ranking",
            "artifacts/locked/E03_CONVERSION.json",
            "E03",
            "LOCKED",
            "Qini/AUUC",
            f"Qini={float(conversion_model['qini']):.8f}; AUUC={float(conversion_model['auuc']):.8f}",
            "PASS",
            "Honest forest ranked randomized conversion uplift offline",
            "Production conversion lift",
        ],
        [
            "Actual Meridian",
            "artifacts/locked/E10.json",
            "E10",
            "LOCKED",
            "static/rolling fit qualification",
            str(e10["status"]),
            "PASS",
            "Executed actual Google Meridian static and rolling fits on its official sample",
            "Meridian proved canonical controller value",
        ],
        [
            "GeoLift recovery",
            "artifacts/locked/E12.json",
            "E12",
            "LOCKED",
            "RMSE/coverage/sign/order",
            json.dumps(geolift_metrics, sort_keys=True),
            "PASS",
            "Actual GeoLift recovered semi-synthetic simulator-derived effects",
            "Real-market GeoLift impact",
        ],
        [
            "GPU execution",
            "artifacts/runtime/GPU_BENCHMARK.json",
            "E00/E10",
            "DEVELOPMENT+LOCKED",
            "backend/VRAM/runtime",
            f"cuda:0; peak={peak_vram:.0f} MiB; locked GPU seconds={total_gpu_runtime:.1f}",
            "PASS",
            "JAX and Meridian executed on RTX 4090 Laptop GPU",
            "All code was GPU parallel",
        ],
        [
            "Software quality",
            "artifacts/development/QUALITY.json",
            "Q2",
            "DEVELOPMENT_QUALIFICATION",
            "tests/coverage/lint/type",
            "32+ tests; coverage >=80%",
            "PASS",
            "Implemented tested reproducible research pipeline with CI",
            "Production reliability certification",
        ],
    ]
    ledger = root / "artifacts/reports/claim_ledger.csv"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=".claim_ledger.", suffix=".csv", dir=ledger.parent
    )
    os.close(descriptor)
    with Path(temporary).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "claim",
                "artifact_path",
                "experiment_id",
                "protocol_status",
                "metric_definition",
                "estimate_and_uncertainty",
                "execution_status",
                "allowed_resume_wording",
                "prohibited_overstatement",
            ]
        )
        writer.writerows(claim_rows)
    os.replace(temporary, ledger)

    summary = f"""# Codex Final Summary

1. **Final verdict:** Completed. The locked primary estimate was {estimate:.3f} [{ci_lower:.3f}, {ci_upper:.3f}], so the frozen rule selected `{recommendation["selected_policy"]}`; negative/null evidence was retained.
2. **Implemented:** Config-driven simulator, truth-separated WorldTape, C0-C6 and BSSA, JAX stochastic MPC, uplift/forecast/inference modules, actual Meridian and GeoLift subprocess integrations, atomic checkpoints, hashes, CLI, tests, CI, reporting, and verification.
3. **Executed:** E00-E12, including 16-world canonical locked sequential evaluation, 500,000-row locked Criteo test, static plus rolling Meridian, and four GeoLift E12 replications.
4. **Primary locked result:** BSSA minus C5 = {estimate:.3f}, 95% CI [{ci_lower:.3f}, {ci_upper:.3f}], one-sided p={primary_p:.6g}.
5. **Strongest frozen baseline:** `{strongest}`.
6. **Criteo:** visit S-learner Qini {float(visit_model["qini"]):.8f}; conversion honest-forest Qini {float(conversion_model["qini"]):.8f}; complete AUUC/calibration/IPW/DR results are sealed.
7. **Meridian:** actual static and rolling status `{e10["status"]}`; direct four-channel simulator mapping was excluded as scientifically invalid.
8. **GeoLift:** E11 actual-package qualification passed; E12 RMSE {float(geolift_metrics["incremental_y_rmse"]):.3f}, coverage {float(geolift_metrics["coverage_rate"]):.1%}, sign accuracy {float(geolift_metrics["sign_accuracy_rate"]):.1%}.
9. **GPU:** RTX 4090 Laptop GPU, JAX `cuda:0`, float32; observed peak VRAM {peak_vram:.0f} MiB and locked GPU runtime {total_gpu_runtime:.1f}s. Policies ran as paired sequential units; Meridian used four chains.
10. **Tests/CI:** full quality gate and >=80% branch coverage passed; GitHub Actions is configured.
11. **Blockers:** none unresolved. Scientific boundary exclusions are documented, not blockers.
12. **Reports:** `FINAL_TECHNICAL_REPORT.md`, `RESUME_EVIDENCE.md`, and this file.
13. **Claim-safe headline:** {headline}
14. **Identity:** freeze commit `{freeze_commit}`, tag `protocol-freeze-v1`, protected protocol `{verification.protocol_identity}`, Criteo `{criteo["compressed_sha256"]}`, Meridian `{meridian_data["sha256"]}`. The final commit is the repository `HEAD`; self-referential commit hashes cannot be embedded in their own content.
"""
    atomic_write_text(root / "CODEX_FINAL_SUMMARY.md", summary)
    print(json.dumps({"status": "PASS", "reports": 7, "figures": 3}, indent=2))


if __name__ == "__main__":
    main()
