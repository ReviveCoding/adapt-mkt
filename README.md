# ADAPT-MKT

Does accounting for uncertainty improve repeated advertising budget decisions? ADAPT-MKT uses posterior samples to plan and revise allocations with a risk-sensitive stochastic controller (BSSA). Across 16 paired simulations, BSSA showed no clear advantage over certainty-equivalent model predictive control, so the study retained the simpler policy. [Protocol v2 results](PROTOCOL_V2_FINAL_REPORT.md)

BSSA approximates the sequential decision problem with a receding horizon. It provides no guarantee of an exact POMDP solution or Bayes-optimal allocation.

The project separates four evidence domains:

- randomized individual-level uplift on Criteo v2.1;
- semi-synthetic dynamic geo-by-channel allocation;
- actual Google Meridian fitting and budget optimization on its official sample;
- actual Meta GeoLift inference on separately generated semi-synthetic panels.

These domains are not interchangeable. In particular, Criteo is not presented as direct validation of a sequential geo controller, and no offline result is described as production revenue impact.

## Final technical report

- [Read the complete technical report](FINAL_TECHNICAL_REPORT.md)
- [Download the publication-formatted PDF](ADAPT-MKT_FINAL_TECHNICAL_REPORT.pdf)

Protocol v2 completed with final verification `PASS`. In the locked primary comparison across 16 paired WorldTapes, BSSA did not outperform the strongest baseline: BSSA minus certainty-equivalent MPC was `-129.090`, with a 95% paired bootstrap interval of `[-252.796, 47.029]` and one-sided `p=0.932648`. The frozen rule therefore selected `C5_certainty_equivalent_mpc`.

The project nevertheless demonstrated selected-case strengths. In protocol-v1 comparisons, BSSA materially outperformed trailing efficiency, myopic greedy, LinUCB, and Thompson allocation, while certainty-equivalent MPC remained the strongest overall controller. The evidence package also includes actual Meridian GPU sampling, actual GeoLift Multi-Cell inference, randomized Criteo uplift analysis, immutable protocol identities, terminal-failure preservation, CPU CI, and a self-hosted RTX 4090 GPU smoke test.

## Reproducible environment

Python is locked by `uv.lock` for CPython 3.12. GPU work uses Meridian's JAX backend on WSL2 with `XLA_PYTHON_CLIENT_PREALLOCATE=false`. GeoLift runs through an isolated R 4.4 environment and a file-based Python/R subprocess boundary. Raw datasets are intentionally ignored; `data/manifests/datasets.json` records their exact identities and reproducible source URLs.

```bash
uv sync --extra gpu --extra dev --frozen
uv run adapt-mkt --help
uv run adapt-mkt quality
```

The Makefile exposes formatting, linting, typing, testing, development, uplift, Meridian, and final verification tasks. GitHub Actions runs the CPU quality gate. GPU and R experiments remain explicit local pipeline stages because hosted CI does not provide the qualified hardware/environment.

## Protocol lifecycle

Development artifacts live under `artifacts/development/`. Q1-Q7 must pass before `configs/locked_protocol.yaml` is hashed into `artifacts/freeze/freeze_manifest.json`, committed, and annotated with `protocol-freeze-v1`. A locked-start receipt is then written before held-out outcomes are accessed. Every heavy locked seed-policy unit is checkpointed atomically and valid units are never rerun.

Primary and secondary analyses, sample sizes, seed lists, multiplicity, promotion, retry, and GeoLift truth-boundary rules are declared in `docs/STATISTICAL_ANALYSIS_PLAN.md`. `RUN_STATE.json` and `WORKLOG.md` provide resumable operational state.

## Key commands

```bash
adapt-mkt development-sequential
adapt-mkt development-uplift
adapt-mkt development-meridian
adapt-mkt development-geolift
adapt-mkt prefreeze-audit
adapt-mkt create-freeze
adapt-mkt start-locked
adapt-mkt locked-uplift
adapt-mkt locked-sequential
adapt-mkt locked-meridian
adapt-mkt freeze-recommendation
adapt-mkt prepare-geolift-e12
adapt-mkt geolift-e12
adapt-mkt seal-results
adapt-mkt reports
adapt-mkt verify
```

Do not run locked commands without the verified freeze tag. Each command independently verifies the protected manifest and protocol identity.

## Outputs and claims

The [final technical report](FINAL_TECHNICAL_REPORT.md) draws on sealed JSON artifacts and retains negative and null results. The [protocol v2 report](PROTOCOL_V2_FINAL_REPORT.md) gives the locked BSSA comparison and the reason for retaining certainty-equivalent MPC.

The [original report generator](scripts/generate_reports.py) writes `artifacts/reports/claim_ledger.csv` from the required artifacts. The ledger specifies which claims the results support. This checkout does not include the generated CSV.


### Sampling Criteo rows for new experiments

From an installed checkout, run the command below with a new output filename. Each row's split, sampling key and final position match the frozen ingestion code. The bounded merge copies only the selected feature rows.

```bash
python -m adapt_mkt.uplift.sample data/raw/criteo-uplift-v2.1.csv.gz train_sample.npz --split train --split-seed 3101 --maximum-rows 100000
```

Python callers can import `load_split` from `adapt_mkt.uplift.sample`. Existing protocol entry points continue to use the implementation identified by the freeze manifest.
