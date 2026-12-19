# ADAPT-MKT

ADAPT-MKT is a reproducible research system for posterior-aware, risk-sensitive, receding-horizon marketing allocation. Its proposed BSSA policy is stochastic model-predictive control; it is not an exact POMDP solver or Bayes-adaptive optimum.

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

Protocol-v1 results involving trailing efficiency (C1) or LinUCB (C3) are historical. Their original replay exposed immediate, noise-free rewards. Re-estimate those comparisons under a new protocol before using them as evidence. Corrected replay supplies only released, noisy feedback associated with the original action. The locked protocol-v2 MPC comparison did not use either feedback learner. The evidence package also includes actual Meridian GPU sampling, actual GeoLift Multi-Cell inference, randomized Criteo uplift analysis, immutable protocol identities, terminal-failure preservation, CPU CI, and a self-hosted RTX 4090 GPU smoke test.

## Development replay

Use `adapt_mkt.evaluation.delayed_replay.replay_policy` or `paired_replay` for new delayed-feedback studies. Policies receive a noisy observation only when it is released. An observation still pending at the end of a run cannot influence an earlier decision. The iterator is shared across policies within each world.

Run `python -m pytest -q tests/integration/test_delayed_replay.py` to check the timing and paired-world behavior. The original replay and its tests remain part of the v2 freeze. The development path has no locked scores and requires a new protocol before evaluation.

## Reproducible environment

Python is locked by `uv.lock` for CPython 3.12. GPU work uses Meridian's JAX backend on WSL2 with `XLA_PYTHON_CLIENT_PREALLOCATE=false`. GeoLift runs through an isolated R 4.4 environment and a file-based Python/R subprocess boundary. Raw datasets are intentionally ignored; `data/manifests/datasets.json` records their exact identities and reproducible source URLs.

```bash
uv sync --extra gpu --extra dev --frozen
uv run adapt-mkt --help
uv run adapt-mkt quality
```

The Makefile exposes formatting, linting, typing, testing, development, uplift, Meridian, and final verification tasks. GitHub Actions runs the CPU quality gate. GPU and R experiments remain explicit local pipeline stages because hosted CI does not provide the qualified hardware/environment.

### GeoLift on a different host

Set `ADAPT_MKT_RSCRIPT` to the absolute path of the qualified R 4.4 executable before using the E11 development command or either E12 runner. If your environment is under `~/.micromamba`, check the version in the same shell.

```bash
export ADAPT_MKT_RSCRIPT="$HOME/.micromamba/envs/adapt-mkt-r/bin/Rscript"
"$ADAPT_MKT_RSCRIPT" --version
```

The version check does not run GeoLift. The [v2 freeze manifest](artifacts/protocol_v2/freeze/freeze_manifest_v2_recovery_3.json) covers the original host settings in `configs/protocol_v2/compute.yaml`, the CLI and both E12 scripts. Leave those files unchanged. The override selects the R interpreter and leaves the locked-run checks in force.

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

The final technical report is generated from sealed JSON artifacts. The authoritative claim boundaries and negative results are preserved in `FINAL_TECHNICAL_REPORT.md` and `artifacts/reports/claim_ledger.csv`. The claim ledger is authoritative for allowed wording and prohibited overstatement. Negative and null results are retained.


### Sampling Criteo rows for new experiments

From an installed checkout, run the command below with a new output filename. Each row's split, sampling key and final position match the frozen ingestion code. The bounded merge copies only the selected feature rows.

```bash
python -m adapt_mkt.uplift.sample data/raw/criteo-uplift-v2.1.csv.gz train_sample.npz --split train --split-seed 3101 --maximum-rows 100000
```

Python callers can import `load_split` from `adapt_mkt.uplift.sample`. Existing protocol entry points continue to use the implementation identified by the freeze manifest.
