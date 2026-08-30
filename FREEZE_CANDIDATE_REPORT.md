# Freeze Candidate Report

Generated: 2026-08-30T09:00:53.287302-04:00

## Verdict

**PASS**. Q1-Q7 results: {"Q1": true, "Q2": true, "Q3": true, "Q4": true, "Q5": true, "Q6": true, "Q7": true}. No locked protocol outcome has been generated or accessed: `True`.

## Frozen scientific choices

- Primary E06 estimand: paired WorldTape-level cumulative incremental value difference, BSSA minus C5 certainty-equivalent MPC.
- Strongest baseline: C5, selected mechanically from development E02B.
- Locked inference units: 16 independent seeds at 30 geographies by 4 channels by 52 periods.
- Uplift: a distinct seed-93101 row-hash split with 500,000 locked-test rows; S-learner is primary for visit and honest transformed-outcome forest for conversion.
- Multiplicity: Holm within the secondary E06 and controlled E08 families.
- Recommendation rule: promote BSSA only for a positive estimate, one-sided p below 0.05, and complete feasibility; otherwise recommend C5.
- GeoLift E12: four independent replications; observed panels are supplied to R without the separately sealed truth artifact.

## Qualification evidence

- Environment/data/GPU: Q1 `True`; exact Criteo and Meridian identities are in `data/manifests/datasets.json`; actual JAX GPU and Meridian smoke receipts are sealed.
- Software: Q2 `True`; format, lint, strict mypy, the complete test suite, and the frozen 80% branch-coverage threshold passed in the latest quality receipt.
- Mathematical invariants: Q3 `True`; deterministic WorldTape, exact budget/constraint checks, saturation/adstock/CVaR tests, and truth-boundary tests passed.
- Optimization: Q4 `True`; exact tiny DP and BSSA feasibility passed with deterministic posterior-mean initialization and disjoint seed namespaces.
- Identification/calibration: Q5 `True`; canonical excitation rank passed and forecast coverage met the development tolerance.
- Statistical readiness: Q6 `True`; effect-based minimum was four paired worlds and the conservative locked choice is 16.
- GeoLift readiness: Q7 `True`; actual official package market-selection, power, single-cell, Multi-Cell, and JSON-boundary qualification passed.

The current upstream Multi-Cell implementation was qualified with one treated geography per cell after its internal `treated_table` construction rejected two treated geographies per cell with incompatible tibble sizes. Market selection and power qualification retained the official two-market design; the executable locked E12 design uses the supported one-treated-geography-per-cell boundary and records this pre-freeze engineering decision explicitly.

## Negative and bounded evidence

Development BSSA underperformed C5 by 22.82 value units (95% paired bootstrap interval -27.51 to -18.29). This result is retained. Meridian's development promotion status is `True` under the frozen R-hat/ESS thresholds; failed diagnostics cannot be relabeled as reliable posterior comparative evidence. Criteo evidence remains separate from sequential geo allocation.

## Protected scope

The protected set contains the master prompt, dependency/config/data identities, this report, the statistical plan, all Python/R scientific source, and all tests. The freeze manifest is generated only after this audit passes and records the exact protected file count.
