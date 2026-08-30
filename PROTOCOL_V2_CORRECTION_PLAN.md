# Protocol V2 Correction Plan

## Isolation and identities

V2 starts from the preserved v1 evidence commit on branch `protocol-v2-development`. All experimental artifacts use `artifacts/protocol_v2/`. Development seeds derive from development identity `22f4ac4b...4516c`; locked seeds will derive only from the final v2 freeze-manifest identity. Existing v1 paths are read-only.

## Qualification gates

1. **V2-Q1 covariance safety:** shape/dtype/finite checks, symmetrization, symmetric eigensolver, scale-aware eigen flooring, bounded jitter, Cholesky, justified `eigh` fallback, and complete diagnostics pass unit, property, regression, and adversarial tests. Correction beyond `1e-6` relative Frobenius magnitude or condition above `1e12` fails qualification.
2. **V2-Q2 replay/resume:** fresh-seed replays are deterministic; atomic completed units are never overwritten; interrupted units resume from the first missing artifact.
3. **V2-Q3 Meridian:** actual Meridian 1.7.1 `sample_posterior` runs with four chains. Nullable diagnostics serialize safely. Promotion requires posterior completion, at least two chains, finite numeric R-hat, threshold satisfaction, and ESS threshold satisfaction; every failure reason is retained.
4. **V2-Q4 GeoLift:** an actual development-only `GeoLiftMultiCell` round trip writes the explicit R JSON contract from object fields, Python schema validation passes, inference is sealed before truth access, and package/commit/input identities match.
5. **V2-Q5 BSSA mechanism:** fresh-seed decomposition records expected value, CVaR, churn, horizon, forecast/belief/transition errors, optimization gap, projection loss, risk-return tradeoff, and structural-break recovery. Any modification must follow an observed mechanism; winning is not a gate.
6. **V2-Q6 software/GPU:** formatting, lint, strict typing, full tests, coverage, GPU preflight, and affected integration tests pass.
7. **V2-Q7 immutability:** v1 tag/commits/artifacts hash-identical; no v2 locked outcome exists before freeze.

Only after all gates pass will `locked_protocol_v2.yaml`, a v2 source-tree manifest, pre-freeze commit, and annotated `protocol-freeze-v2` tag be created. Locked work is atomic, non-overwriting, and exactly once. Negative and null findings remain reportable outcomes.

