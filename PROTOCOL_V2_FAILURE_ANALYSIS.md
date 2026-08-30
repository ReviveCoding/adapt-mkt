# Protocol V2 Failure Analysis

## Immutable v1 boundary

This audit is read-only. `protocol-freeze-v1` still targets commit `9c6063ab8a321f3cea305303d1915a7bd896db96`; the preserved evidence commit is `5e4f1531228449a2b686fe94c2359e9d9c28b756`; and v1 protocol identity is `5994d1b120292d338385184039d4c3e4477b96fdd2f7fc632d93785af7892efd`. The v1 negative BSSA-minus-C5 result remains valid and unchanged.

## A. E07 covariance SVD failure

The terminal unit was E07 seed `10014`, policy `C6_risk_neutral_stochastic_mpc`, flexible-budget mode. The call stack was `run_locked_sequential.py:399 -> episode_unit:124 -> replay_policy:56 -> Policy.action -> RiskNeutralStochasticMPC._action -> optimize_plan:138 -> numpy.random.Generator.multivariate_normal -> numpy.linalg.svd`, ending in `LinAlgError: SVD did not converge`.

The matrix passed to NumPy was the Gaussian belief covariance: shape `(120, 120)` because the locked simulator had 30 geographies by 4 channels, and dtype `float64` after `np.asarray`. V1 performed no finite-value, symmetry, eigenvalue, condition-number, or correction diagnostics at the sampling boundary. The failing matrix itself and its period index were not serialized before the exception. Therefore its exact entries, eigenvalue range, condition number, finite-value status, and symmetry error are **not recoverable from sealed evidence without rerunning the prohibited v1 unit**. They are recorded as `diagnostic_not_available`, not estimated. The WorldTape manifest confirms seed 10014 and shape `(52,30,4)`; the immediately preceding C5 artifact is intact.

Retry history: E06/10013 BSSA failed once and completed on identical retry 1; E07/10004 C6 failed once and completed on identical retry 2; retry capacity was then exhausted; E07/10014 C6 failed with no valid artifact and became terminal. The mechanism is an unchecked general-SVD sampler applied to a long-updated covariance. V2 must diagnose and stabilize at the boundary and must persist diagnostics before drawing.

## B. Meridian null R-hat

The sealed v1 static fit is an actual posterior: Meridian 1.7.1, JAX GPU, four chains, 250 retained draws per chain, 25 posterior variables, populated sample statistics, and finite `roi_m` samples with shape `(4,250,5)`. `sample_posterior` completed. The receipt serialized `max_r_hat: null`, minimum bulk ESS 4, and minimum tail ESS 4. The frozen rolling orchestrator called `float(None)`, producing the terminal parser exception.

This is not convergence evidence. Official Meridian guidance requires posterior sampling, multiple-chain assessment, and R-hat values near one; the v1 fit is non-promotable because numeric R-hat was unavailable and ESS was inadequate. V2 must distinguish sampling completion from diagnostic availability and convergence.

## C. GeoLift E12 parser

The v1 R log proves actual `GeoLiftMultiCell` inference ran for replication 95001 and printed two cell estimates and confidence intervals. No inference JSON or RDS was sealed, and the Python scorer did not read truth. The object class is `GeoLiftMultiCell` with structured members `results`, `pairwise_comparisons`, and `Winner`.

V1 attempted `capture.output(summary(result, table = FALSE))` and searched the captured stdout for cell markers. GeoLift emitted summaries through the message/stderr channel; captured stdout contained only the comparison table, so the marker count was zero and the parser stopped. V2 eliminates console parsing and extracts fields directly from `result$results` into a schema-validated atomic JSON artifact.

## D. BSSA negative evidence

The v1 locked estimate is preserved: BSSA minus C5 `-188.644`, 95% paired bootstrap interval `[-275.649,-67.863]`, one-sided p `0.997807`. It is valid evidence that BSSA did not outperform C5 under v1. No v2 development uses v1 locked seeds, WorldTapes, or E06 outcomes. C5 remains the presumptive strongest baseline until a predeclared v2 development selection rule says otherwise.

