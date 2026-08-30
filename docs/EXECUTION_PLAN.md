# ADAPT-MKT Execution Plan

Specification identity: `MASTER_PROMPT.md` SHA-256 `9154d40798350f9d1b014586f50d54ae483bc937b47681e5c0ba87fed20ee6eb`.

This plan operationalizes Phases 0-20 without changing their order or scientific requirements. `RUN_STATE.json` is the machine-readable authority for resume decisions.

1. Complete E00 inspection and provenance receipts for Windows, WSL2, GPU, Python, R, Docker, disk, Git, current official documentation, and dependency compatibility.
2. Establish isolated Windows and WSL environments, exact locks, package structure, CLI, configuration, deterministic seed registry, structured logging, checkpoints, and CI.
3. Acquire only permitted official Criteo v2.1, Meridian sample, and GeoLift resources; record URLs, terms, timestamps, checksums, schemas, sizes, and lineage.
4. Implement and test state/action contracts, WorldTape truth separation, dynamics, projection, filtering, objective decomposition, exact tiny DP, C0-C6, BSSA, and named bounds.
5. Implement randomized uplift, policy-value, forecast/calibration, statistics, actual Meridian, and actual GeoLift boundaries.
6. Pass Q1-Q7 using development-only seeds: correctness and scientific invariants, device-resident JAX and Meridian GPU qualification, E01-E10 development experiments, GeoLift E11, calibration, identification, power, and compute benchmarking.
7. Produce the freeze candidate report and a read-only audit. Freeze source/config/data identities, commit, create annotated tag `protocol-freeze-v1`, verify hashes, and write the locked-start receipt before locked outcomes.
8. Execute every locked unit exactly once with atomic checkpoints: Track A, E02A/E02B, E04-E10, primary E06, required ablations and robustness, recommendation freeze, and observed-only GeoLift E12 before truth reveal.
9. Verify protected hashes and result completeness, generate all reports/plots/tables from sealed artifacts, run the final verifier, and create the final Git commit without altering the freeze tag.

## Fail-closed decisions

- Expensive JAX and Meridian work runs only after device-resident CUDA qualification inside WSL2. CPU substitution cannot retain the same protocol identity.
- Actual Meridian and Meta GeoLift names are used only for real package executions with receipts.
- No freeze occurs unless Q1-Q7 pass. A required external blocker is documented precisely and prevents unsupported downstream claims.
- Locked samples, seeds, outcomes, exclusions, metrics, and protected scientific code remain untouched after `LOCKED_EVALUATION_STARTED`.
