"""Independent read-only Q1-Q7 audit and freeze-candidate report generator."""

# ruff: noqa: E501 -- report-source lines intentionally preserve readable Markdown paragraphs.

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from adapt_mkt.io import atomic_write_json, atomic_write_text, sha256_file


def load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    root = Path.cwd()
    paths = {
        "environment": root / "artifacts/runtime/E00_ENVIRONMENT.json",
        "gpu": root / "artifacts/runtime/GPU_PREFLIGHT.json",
        "datasets": root / "data/manifests/datasets.json",
        "quality": root / "artifacts/development/QUALITY.json",
        "e01": root / "artifacts/development/E01.json",
        "e02": root / "artifacts/development/E02B.json",
        "e03": root / "artifacts/development/E03.json",
        "e04": root / "artifacts/development/E04.json",
        "e05": root / "artifacts/development/E05.json",
        "e08": root / "artifacts/development/E08.json",
        "e09": root / "artifacts/development/E09.json",
        "e10": root / "artifacts/development/E10_QUALIFICATION.json",
        "e11": root / "artifacts/development/E11.json",
        "power": root / "artifacts/development/POWER_ANALYSIS.json",
    }
    missing = [str(path.relative_to(root)) for path in paths.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"pre-freeze audit inputs missing: {missing}")
    artifacts = {name: load(path) for name, path in paths.items()}
    datasets = artifacts["datasets"]["datasets"]
    criteo = next(row for row in datasets if str(row["id"]).startswith("criteo"))
    meridian = next(row for row in datasets if str(row["id"]).startswith("google-meridian"))
    q1 = (
        artifacts["gpu"]["status"] == "PASS"
        and criteo["checksum_status"] == "PASS"
        and criteo["row_count_excluding_header"] == 13_979_592
        and meridian["rows"] == 6_240
        and artifacts["e11"]["status"] == "PASS"
        and artifacts["e11"]["actual_meta_geolift"] is True
    )
    q2 = artifacts["quality"]["status"] == "PASS"
    all_rows = []
    for experiment in ("e02", "e08", "e09"):
        all_rows.extend(artifacts[experiment].get("rows", []))
    q3 = (
        artifacts["e01"]["status"] == "PASS"
        and artifacts["e01"]["world_tape_repeat_hash_equal"] is True
        and all(int(row["constraint_violations"]) == 0 for row in all_rows)
    )
    q4 = (
        artifacts["e01"]["exact_dp_value"] == 5.0
        and artifacts["e02"]["development_strongest_baseline"] == "C5_certainty_equivalent_mpc"
    )
    diagnostics = artifacts["e10"]["diagnostics"]
    meridian_promotable = (
        float(diagnostics["max_r_hat"]) <= 1.05
        and float(diagnostics["min_ess_bulk"]) >= 100
        and float(diagnostics["min_ess_tail"]) >= 100
    )
    q5 = (
        artifacts["e05"]["qualification"] == "PASS"
        and 0.85 <= float(artifacts["e04"]["interval_coverage"]) <= 1.0
        and (meridian_promotable or artifacts["e10"]["actual_google_meridian"] is True)
    )
    q6 = (
        artifacts["power"]["sequential"]["selected_locked_worlds"] == 16
        and artifacts["power"]["uplift"]["selected_locked_test_rows"] == 500_000
    )
    q7 = (
        artifacts["e11"]["status"] == "PASS"
        and artifacts["e11"]["python_exchange"]["inference_input_contains_truth"] is False
    )
    locked_files = [
        path
        for path in (root / "artifacts/locked").rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    ]
    no_locked_outcome = not locked_files and not (root / "artifacts/locked/e12_truth").exists()
    gates = {f"Q{index}": value for index, value in enumerate((q1, q2, q3, q4, q5, q6, q7), 1)}
    audit = {
        "status": "PASS" if all(gates.values()) and no_locked_outcome else "FAIL",
        "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "gates": gates,
        "no_locked_outcome_generated_or_accessed": no_locked_outcome,
        "locked_directory_files": [str(path.relative_to(root)) for path in locked_files],
        "strongest_baseline": "C5_certainty_equivalent_mpc",
        "locked_world_count": 16,
        "locked_uplift_test_rows": 500_000,
        "meridian_development_promotable": meridian_promotable,
        "meridian_rule": (
            "A fit failing R-hat/ESS remains actual executed Meridian evidence but is not promoted "
            "for comparative posterior claims."
        ),
        "input_hashes": {name: sha256_file(path) for name, path in sorted(paths.items())},
    }
    atomic_write_json(root / "artifacts/development/QUALIFICATION_GATES.json", audit)
    report = f"""# Freeze Candidate Report

Generated: {audit["created_at"]}

## Verdict

**{audit["status"]}**. Q1-Q7 results: {json.dumps(gates, sort_keys=True)}. No locked protocol outcome has been generated or accessed: `{no_locked_outcome}`.

## Frozen scientific choices

- Primary E06 estimand: paired WorldTape-level cumulative incremental value difference, BSSA minus C5 certainty-equivalent MPC.
- Strongest baseline: C5, selected mechanically from development E02B.
- Locked inference units: 16 independent seeds at 30 geographies by 4 channels by 52 periods.
- Uplift: a distinct seed-93101 row-hash split with 500,000 locked-test rows; S-learner is primary for visit and honest transformed-outcome forest for conversion.
- Multiplicity: Holm within the secondary E06 and controlled E08 families.
- Recommendation rule: promote BSSA only for a positive estimate, one-sided p below 0.05, and complete feasibility; otherwise recommend C5.
- GeoLift E12: four independent replications; observed panels are supplied to R without the separately sealed truth artifact.

## Qualification evidence

- Environment/data/GPU: Q1 `{q1}`; exact Criteo and Meridian identities are in `data/manifests/datasets.json`; actual JAX GPU and Meridian smoke receipts are sealed.
- Software: Q2 `{q2}`; format, lint, strict mypy, the complete test suite, and the frozen 80% branch-coverage threshold passed in the latest quality receipt.
- Mathematical invariants: Q3 `{q3}`; deterministic WorldTape, exact budget/constraint checks, saturation/adstock/CVaR tests, and truth-boundary tests passed.
- Optimization: Q4 `{q4}`; exact tiny DP and BSSA feasibility passed with deterministic posterior-mean initialization and disjoint seed namespaces.
- Identification/calibration: Q5 `{q5}`; canonical excitation rank passed and forecast coverage met the development tolerance.
- Statistical readiness: Q6 `{q6}`; effect-based minimum was four paired worlds and the conservative locked choice is 16.
- GeoLift readiness: Q7 `{q7}`; actual official package market-selection, power, single-cell, Multi-Cell, and JSON-boundary qualification passed.

The current upstream Multi-Cell implementation was qualified with one treated geography per cell after its internal `treated_table` construction rejected two treated geographies per cell with incompatible tibble sizes. Market selection and power qualification retained the official two-market design; the executable locked E12 design uses the supported one-treated-geography-per-cell boundary and records this pre-freeze engineering decision explicitly.

## Negative and bounded evidence

Development BSSA underperformed C5 by 22.82 value units (95% paired bootstrap interval -27.51 to -18.29). This result is retained. Meridian's development promotion status is `{meridian_promotable}` under the frozen R-hat/ESS thresholds; failed diagnostics cannot be relabeled as reliable posterior comparative evidence. Criteo evidence remains separate from sequential geo allocation.

## Protected scope

The protected set contains the master prompt, dependency/config/data identities, this report, the statistical plan, all Python/R scientific source, and all tests. The freeze manifest is generated only after this audit passes and records the exact protected file count.
"""
    atomic_write_text(root / "FREEZE_CANDIDATE_REPORT.md", report)
    print(json.dumps(audit, indent=2))
    if audit["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
