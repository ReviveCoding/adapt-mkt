# Protocol-v2 Statistical Analysis Plan

Protocol v2 is a new identity and does not reinterpret protocol-v1 evidence. All development and
locked seeds are derived from the applicable v2 identity. C5 remains the presumptive strongest
baseline. The primary locked estimand is the paired WorldTape-level difference in cumulative
incremental value, BSSA minus C5, over 16 independently derived locked seeds.

The promotion rule is fixed before locked execution: select BSSA only if every locked unit is
feasible, the paired mean difference is positive, and a one-sided paired t test has p < 0.05;
otherwise select C5. A two-sided 95% paired bootstrap interval is reported regardless of outcome.
Negative and null results are preserved.

Covariance correction must remain within the tolerances in the locked configuration. A unit that
requires more correction is a scientific qualification failure and cannot be silently retried with
altered numerics. Meridian requires a completed posterior, at least two chains, finite R-hat values,
and the frozen R-hat/ESS thresholds for promotion; actual execution alone is not convergence.

GeoLift E12 uses four identity-derived replications. Each R process receives an observed panel and
specification only. Its structured JSON and RDS are atomically sealed and schema-validated before
the Python scorer reads separately sealed simulator truth. Inference and truth-scoring artifacts
are distinct.
