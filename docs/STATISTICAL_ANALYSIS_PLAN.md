# Statistical Analysis Plan

Status: pre-freeze candidate. This plan may be corrected using development evidence only; its frozen copy is identified by `protocol-freeze-v1`.

## Primary sequential analysis

The primary E06 hypothesis is that BSSA has greater cumulative incremental value than the strongest eligible non-oracle development baseline under identical total spend. The estimand is the mean paired WorldTape-level difference `BSSA - C5_certainty_equivalent_mpc`. C5 was selected mechanically as the eligible non-oracle policy with the highest mean in development E02B; no locked outcomes were used.

The inference unit is one independent WorldTape seed. Sixteen distinct locked seeds are paired across policies. Periods, geographies, channels, and factorial cells are not treated as independent replicates. The primary test is one-sided at alpha 0.05, accompanied by a two-sided 95% paired bootstrap confidence interval and a paired standardized effect. Failure to reject, a negative estimate, or a confidence interval containing zero is reported as a null or negative primary result without changing the comparator.

## Secondary sequential analyses

BSSA comparisons with C0-C4 and C6 form one secondary E06 family and use Holm correction. The six one-toggle E08 contrasts form a separate Holm-adjusted family. E07 flexible-budget net value is a separate estimand and cannot replace the fixed-budget headline. E09 uses seed-clustered paired contrasts and does not count regime cells as independent observations. Each regret statement must name its implemented bound; the tiny-DP optimum is not generalized into a canonical-scale oracle claim.

Missing scientific runs are not excluded. A deterministic scientific failure after lock is terminal for that protocol identity. An infrastructure retry is permitted at most twice only when the input hashes, code hashes, seed, and output target are identical and no valid output was produced. Valid completed locked units are never rerun.

## Randomized uplift analysis

The frozen row-hash split uses seed 93101 with 70/15/15 train/validation/test partitions. Deterministic bottom-k sampling selects 500,000 training, 200,000 validation, and 500,000 locked-test rows. The individual randomized row is the inference and resampling unit. Visit and conversion remain distinct outcomes.

All required estimators are evaluated. Based only on development validation Qini among causal estimators, the primary ranking model is the S-learner for visit and the honest transformed-outcome forest for conversion. The non-causal response model is comparator-only and is never eligible as causal evidence. Frozen targeting fractions are 10%, 30%, and 50%. Report Qini, AUUC, a decimated Qini curve, calibration deciles, treatment/control rates, IPW value, doubly robust value, and individual-level influence-function confidence intervals for primary policy values and average treatment effects.

## Meridian and GeoLift

Meridian posterior promotion requires actual JAX-GPU execution, maximum split-R-hat no greater than 1.05, and minimum bulk and tail effective sample sizes of at least 100 for the predeclared ROI variables. Static and rolling claims remain distinct; absence of a scientifically defensible rolling fit is reported, not relabeled.

GeoLift E12 uses four independently seeded simulator replications fixed before truth generation. Market selection and power inputs are fixed from E11. For every replication, observed inference inputs are written separately and hashed before the truth artifact is revealed. Report point error, truth-in-interval, sign recovery, and cell-order recovery per replication; RMSE, coverage, and accuracy rates are allowed only across the four predeclared independent replications.

## Claim and multiplicity rules

All intervals use 95% confidence unless stated otherwise. The primary hypothesis is not selected from the secondary family. No subgroup or regime may replace a failed primary result. Exploratory post-lock analyses must be labeled supplemental. Claims are limited to randomized individual-level offline uplift evidence, semi-synthetic sequential simulation evidence, actual Meridian fit/optimization evidence, and semi-synthetic GeoLift recovery evidence; none constitutes production deployment or real advertiser revenue impact.
