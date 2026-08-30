# ADAPT-MKT Terminal Failure and Preserved Evidence Report

## Status

The locked program is **TERMINAL_FAILURE** for protocol identity `5994d1b120292d338385184039d4c3e4477b96fdd2f7fc632d93785af7892efd`. The immutable protocol remains valid: all 96 protected files matched the freeze manifest after the last experiment. The canonical result manifest, full technical report, resume-evidence report, and final PASS verifier were not generated because doing so would misrepresent an incomplete locked evaluation.

Freeze commit: `9c6063ab8a321f3cea305303d1915a7bd896db96`; annotated tag: `protocol-freeze-v1`.

## Valid completed evidence

- Q1-Q7 passed before locked evaluation. The final software receipt records Ruff formatting/lint, strict mypy over 38 source files, 55 passing tests, and 83.91% branch coverage.
- Locked Criteo E03 completed on the frozen 500,000-row test split for visit and conversion in 247.25 seconds. Receipt SHA-256: `a5042da0c1ed328c536003a2438761a7d2118207d75f828a8c1a3be7410fc967`.
- All 128 canonical E06 seed-policy units completed across 16 paired WorldTapes. BSSA minus C5 was -188.644 (95% paired bootstrap interval -275.649 to -67.863; one-sided p=0.997807). Receipt SHA-256: `0a458a6cbdfc352df54fecbc4e7ebb502010a5c46b6a5adcc68ba87f152f6832`.
- The predeclared rule selected `C5_certainty_equivalent_mpc`; BSSA was not promoted. The receipt was sealed before E12 truth generation and hashes to `9752504f8a0c4ae5acf98e606f971822193a072081d6643aae103531341c195b`.
- Actual Google Meridian 1.7.1 static-full GPU fitting completed and sealed NetCDF plus JSON evidence. Its diagnostics were non-promotable (maximum R-hat unavailable; minimum bulk/tail ESS 4), so no posterior comparative claim is allowed. JSON receipt SHA-256: `8ecee1ec469887d2707beefdd1e4743d575fe8f35d3457bb0296e180da8a524a`.
- Actual Meta GeoLift E11 qualification passed before freeze. E12 prepared four observed panels and separate truth artifacts only after recommendation freeze. The R process received observed data only and executed replication 95001 inference, but failed before emitting the required parsed JSON; the Python scorer did not open truth.

## Terminal sequence

The frozen sequential runner twice encountered transient `numpy.linalg.LinAlgError: SVD did not converge` errors. Both missing units completed under the predeclared maximum of two identical-input infrastructure retries. After retries were exhausted, the same exception occurred at `E07/10014_C6_risk_neutral_stochastic_mpc`; 110/128 E07 units were sealed, but the family became terminal with no exclusion or further retry permitted.

The independent Meridian static-full fit then completed, but the protected rolling orchestrator attempted `float(None)` for a non-promotable `max_r_hat`, preventing the rolling fits. E12 actual GeoLift MultiCell inference printed both cell estimates and intervals, but the protected R parser could not identify the two nested summaries and exited without a valid inference artifact. Neither deterministic post-lock defect can be corrected under this protocol identity.

The frozen completeness checker therefore reported these missing artifacts: `E07.json`, `E08.json`, `E09.json`, `E10.json`, `SEQUENTIAL_COMPLETE.json`, and `E12.json`.

## Claim boundary

Safe claim: implemented and froze an end-to-end GPU research system; passed pre-freeze qualification; executed locked Criteo uplift and the complete 16-world primary sequential comparison; retained a negative BSSA result and selected C5 mechanically; and documented terminal secondary/validation failures without post-lock tuning.

Prohibited claims include: complete E07-E09 evidence, promotable Meridian posterior comparisons, successful GeoLift E12 validation or truth coverage, a passing canonical result manifest, a passing final verifier, or completion of the entire frozen program.

## Recovery boundary

Recovery requires a new protocol identity: repair covariance sampling stability during development, make null Meridian diagnostics explicitly non-promotable without conversion, and parse the current GeoLift MultiCell nested result structure. The immutable `protocol-freeze-v1` tag must not be moved or reused.
