# Protocol-v2 Final Technical Report

## Status and identity

Protocol v2 completed under identity `06227e08be9d07991750bc524d19db74cd139366f36491ce2ce5f8d08d567113` and freeze commit
`7d0f5ccea83b6c1ce9376a87abfb764981aeb62c`. Final verification is `PASS`. Protocol v1
remains the separate, valid `TERMINAL_FAILURE` under identity
`5994d1b120292d338385184039d4c3e4477b96fdd2f7fc632d93785af7892efd`; none of its locked evidence was rerun or reinterpreted.
The first v2 freeze identity `238c71ab...` also remains a valid terminal configuration failure:
its numeric-boundary defect occurred before any BSSA outcome. Its tag and sole completed C5 unit
were retained unchanged; recovery used a new identity and entirely new locked seeds.
Recovery identity `d13a31e8...` completed sequential and Meridian work but terminated before its
first GeoLift inference because a uint32 seed exceeded R's signed integer range. No inference JSON
was published and no truth was accessed; that identity's complete evidence is also retained.

## Corrections and qualification

The covariance path now validates floating square inputs, rejects non-finite values, symmetrizes,
uses a symmetric eigensolver and scale-aware floor, applies bounded jitter, attempts Cholesky, and
uses a justified eigensampling fallback only within the frozen correction tolerance. All unit,
property, regression, adversarial, integration, scientific, replay, parser, strict-type, and GPU
gates passed.

Meridian 1.7.1 parsing is nullable-safe and posterior-aware. A fit cannot be promoted without an
actual completed posterior, at least two chains, finite R-hat, and the frozen convergence/ESS
thresholds. The locked decision was `non_promotable` with reasons
`['r_hat_threshold_failed', 'ess_bulk_threshold_failed']`, max R-hat `1.4422266483306885`, and
4 chains. Actual sampling is not relabeled as convergence.

GeoLift 2.7.5 exchanged structured JSON extracted directly from the `GeoLiftMultiCell` object.
Across 4 locked replications, incremental-Y RMSE was
3.432, interval coverage was
87.5%, and sign accuracy was
100.0%. Each observed-only inference was validated and
hashed before its separately sealed truth was read.

## BSSA mechanism and locked result

Fresh development seeds showed BSSA minus C5 =
-36.330. The mean planning-call CVaR penalty was
79.199, churn penalty was
3.461, transition-model RMSE was
0.000000, projection loss was
0.000125, and the measured optimization gap was
0.748. This supports the mechanism that
uncertainty and risk penalties added cost without enough decision value; it did not motivate
post-hoc tuning.

The locked paired BSSA-minus-C5 estimate was -129.090, with 95% bootstrap
interval [-252.796, 47.029] and one-sided
p=0.932648 across 16 WorldTapes. The frozen rule
selected `C5_certainty_equivalent_mpc`. BSSA superiority is not claimed unless that locked rule
selected BSSA.

## Scope

These are offline semi-synthetic sequential experiments, an official simulated Meridian sample,
and semi-synthetic GeoLift recovery. They are not evidence of production revenue impact. Negative,
null, non-converged, and fallback findings remain part of the evidence record.
