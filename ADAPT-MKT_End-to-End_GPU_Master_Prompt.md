# ADAPT-MKT: End-to-End GPU-First Scientific Implementation and Locked Evaluation Master Prompt

## ROLE AND MISSION

You are the principal research engineer, causal inference scientist, sequential-decision scientist, MLOps engineer, and independent verifier for a new flagship project named **ADAPT-MKT**.

Your mission is to build, test, execute, audit, and document a complete reproducible system for uncertainty-aware sequential marketing allocation. The project must combine randomized uplift evidence, dynamic geo-by-channel simulation, probabilistic forecasting, constrained sequential optimization, contextual bandits, exact and approximate dynamic programming, Bayesian media-mix modeling, geo experiments, and locked one-shot evaluation.

This is an execution assignment, not a design-only assignment. Inspect the environment, create the repository implementation, download permitted public data, run tests, execute every feasible required experiment, create a protocol freeze, perform the locked evaluation exactly once, and generate final technical and resume-evidence reports.

Do not fabricate results. Do not describe an experiment as executed unless a valid artifact and execution receipt exist. Do not silently replace a required method with a toy imitation. If a genuine external blocker prevents a required component, record the exact blocker, preserve completed evidence, and continue every independent feasible component.

The intended repository is:

```text
C:\Users\bjw-0\Downloads\adapt-mkt
```

The expected WSL2 path is normally:

```text
/mnt/c/Users/bjw-0/Downloads/adapt-mkt
```

Use the actual resolved paths discovered at runtime.

---

## NON-NEGOTIABLE SCIENTIFIC CLAIM BOUNDARY

ADAPT-MKT's proposed core method is **BSSA: Belief-State Sequential Allocation**.

BSSA must be described claim-safely as:

> A posterior-aware, risk-sensitive receding-horizon allocation system with online belief updates, dynamic response states, intertemporal budget constraints, posterior scenario optimization, and explicit downside-risk and allocation-churn control.

Unless future action-dependent observations and future posterior-update branching are explicitly represented inside the planning horizon, do not describe BSSA as:

- an exact POMDP solution;
- Bayes-adaptive optimal control;
- dual control;
- explicit value-of-information optimization;
- a globally optimal belief-space planner.

If those mechanisms are not actually implemented and verified, use the phrase **posterior-aware receding-horizon stochastic MPC**.

---

## HIGH-LEVEL RESEARCH QUESTIONS

The project must answer the following questions with executed evidence:

1. Can heterogeneous incremental-response models learned from randomized advertising data support better treatment policies than non-causal response models?
2. Can BSSA improve cumulative incremental value under drifting media effectiveness, adstock, saturation, seasonal demand, geo heterogeneity, cost variation, and finite remaining budgets?
3. Under what conditions does BSSA outperform equal allocation, trailing-efficiency allocation, greedy allocation, contextual bandits, certainty-equivalent MPC, risk-neutral stochastic MPC, and Meridian-based allocation?
4. Which BSSA components create measurable value: horizon, posterior scenarios, dynamic state transition, online adaptation, CVaR/downside control, or churn control?
5. Does improved simulator policy value translate into recoverable lift in a separately frozen GeoLift validation?
6. Are observed advantages stable across seeds, regimes, budget levels, cost shocks, effect drift, model misspecification, and risk preferences?
7. What can be claimed safely in a resume or technical interview based only on actually executed evidence?

---

## REQUIRED EVIDENCE TRACKS

### Track A: Randomized individual-level uplift evidence

Use the current unbiased **Criteo Uplift Prediction Dataset v2.1** from an official or project-authorized public source. Verify its checksum, license or usage terms, schema, row count, treatment indicator, features, visit label, and conversion label.

The randomized track establishes evidence for:

- treatment-effect estimation;
- uplift ranking;
- policy targeting value;
- heterogeneous treatment response;
- calibration and stability of uplift estimates.

It does not contain natural geo-by-channel sequential allocation histories. Do not manufacture a claim that Criteo directly validates a multi-period geo-budget controller.

Required Criteo estimators, subject to dependency feasibility:

- transformed-outcome or difference-in-means baseline;
- S-learner;
- T-learner;
- X-learner or DR-learner;
- causal forest or another defensible heterogeneous-treatment estimator;
- at least one simple non-causal response-model comparator.

Required Criteo evaluation:

- conversion and visit outcomes kept distinct;
- Qini coefficient and Qini curve;
- AUUC or cumulative uplift gain;
- uplift calibration by quantile;
- treatment and control outcome rates;
- policy value for frozen targeting fractions;
- IPW and, where appropriate, doubly robust policy-value estimation;
- bootstrap or influence-function uncertainty with the resampling unit declared;
- leakage checks and strict train, validation, and locked test separation;
- deterministic memory-aware ingestion of the approximately 14-million-row unbiased dataset;
- a development subset may be used for engineering, but headline evidence must use the predeclared full or power-justified locked sample.

### Track B: Dynamic geo-by-channel sequential evidence

Build a config-driven, semi-synthetic geo-by-channel environment with a default canonical scale of:

```text
30 geographies × 4 paid-media channels × 52 weekly decision periods
```

The implementation must support other dimensions without changing scientific logic. The canonical locked configuration must be fixed before evaluation.

Use the official Meridian sample data when available to qualify real Meridian ingestion, infer plausible scales, and fit actual Meridian comparators. Auto-detect the available paid-media channels, geographies, time range, impressions or exposure, spend, controls, population, and KPI fields. Do not hardcode an obsolete channel count.

The semi-synthetic environment must preserve ground truth while modeling:

- geo-specific baselines;
- channel-specific and geo-channel response heterogeneity;
- time-varying latent effectiveness;
- adstock carryover;
- nonlinear saturation;
- seasonality and trend;
- observed controls and unobserved disturbances;
- heteroskedastic outcome noise;
- correlated channel or geo shocks;
- cost per media unit;
- media inventory or flighting availability;
- budget caps and a finite horizon budget;
- optional structural breaks and regime shifts;
- missingness and delayed outcomes in designated stress regimes;
- known counterfactual outcomes retained only by the simulator truth layer.

### Track C: Geo-experimental validation

Use the official Meta GeoLift R package or its current official equivalent, not a home-built imitation labeled as GeoLift.

Required uses:

- pre-freeze installation and smoke qualification;
- market-selection and power-analysis qualification;
- a frozen final validation using observed treatment and control outcomes only;
- simulator truth stored separately from the GeoLift inference inputs;
- a Multi-Cell design when feasible and justified;
- explicit reporting of how many geographies and cells were used.

A single final geo experiment may report:

- point estimation error;
- whether the interval contains truth;
- sign recovery;
- cell-order recovery.

Do not report empirical RMSE, coverage rate, or sign-accuracy rate from one experiment. Such rates require a predeclared set of independent geo-validation replications whose replication seed is the inference unit.

---

## STATE, ACTION, TRANSITION, OBSERVATION, AND REWARD CONTRACT

### State

At weekly decision time `t`, the observable controller state must include at least:

- time and seasonal features;
- remaining total budget;
- current period spending cap;
- previous allocations;
- adstock state by geo and channel;
- currently observed costs and inventory constraints;
- observed controls and demand forecast;
- posterior mean of latent effectiveness;
- posterior covariance or other calibrated uncertainty representation;
- delayed-outcome bookkeeping where enabled.

The simulator truth state may include unobserved latent effectiveness and future exogenous shocks. Policies must never receive truth-only fields.

### Action

The action is nonnegative spend by geo and paid-media channel:

```text
a[g, c, t] >= 0
```

The allocator must support:

- geo-channel lower and upper bounds;
- period caps;
- total remaining-budget constraints;
- optional minimum commitments;
- media availability masks;
- a no-spend or outside option for flexible-budget evaluation;
- equality bounded-simplex projection;
- capped or inequality-constrained projection.

### Spend-to-exposure mapping

Response functions consume exposure, not money. Use the shared exogenous cost tape:

```text
exposure[g,c,t] = spend[g,c,t] / cost_per_media_unit[g,c,t]
```

All policies must face the same cost and availability realization under common-random-number replay. A policy may not access future costs beyond its allowed information set.

### Dynamic response

Implement a documented response sequence such as:

```text
spend -> exposure -> adstock -> saturation -> heterogeneous incremental effect
      -> incremental KPI -> monetary value
```

The exact functional form, units, clipping, and parameter ranges must be tested and recorded.

### Belief update

Implement a defensible online estimator for time-varying latent effectiveness, such as a linear-Gaussian state-space update, dynamic regression, approximate Bayesian filter, or another tested method. Document:

- transition model;
- observation model;
- process and observation noise;
- prior initialization;
- delayed-observation handling;
- covariance stabilization;
- identifiability assumptions.

Before claiming state recovery, test observation-design rank, condition number, channel excitation, posterior covariance behavior, and truth-recovery performance.

### Fixed-budget estimand

For fixed-budget comparisons:

- every comparable policy must receive the same total horizon spend;
- the primary outcome is cumulative incremental value or KPI;
- subtracting identical spend from every policy is not a separate advantage;
- unused spend is not allowed unless the benchmark explicitly defines an outside option with equivalent treatment across policies.

### Flexible-budget estimand

For flexible-budget comparisons:

- total spending is bounded above rather than forced to equality;
- a no-spend or outside option is explicit;
- cumulative incremental net value may be primary;
- target ROI, marginal ROI, or an equivalent stopping rule must be defined;
- fixed-budget and flexible-budget results must never be mixed in one headline claim.

### Intertemporal budget

If claiming finite-remaining-budget planning, enforce:

```text
sum_g,c a[g,c,t] <= period_cap[t]
sum_t,g,c a[g,c,t] <= horizon_budget
remaining_budget[t+1] = remaining_budget[t] - sum_g,c a[g,c,t]
```

---

## WORLD TAPE AND FAIR POLICY REPLAY

Implement a versioned **WorldTape** that pregenerates every exogenous random quantity for a given world seed, including:

- process noise;
- observation noise;
- baseline demand shocks;
- cost per media unit;
- media availability;
- inventory shocks;
- structural-break timing;
- missingness masks;
- any pre-policy latent parameter path allowed by the data-generating process.

Every policy compared for the same world seed must receive the identical exogenous WorldTape.

Endogenous variables must diverge normally after policies choose different actions:

- exposure;
- outcome;
- observation history;
- posterior belief;
- adstock;
- remaining budget;
- later actions.

Never force identical post-action observation histories or posterior states in a closed-loop comparison.

Hash and save every locked WorldTape manifest. The truth tape must never be accessible through the policy interface.

---

## REQUIRED POLICIES AND BASELINES

Implement a common policy interface with identical state, constraint, seed, logging, and action-validation contracts.

### C0: Equal allocation

Allocate equally across feasible geo-channel cells, respecting constraints.

### C1: Trailing-efficiency allocation

Allocate proportionally to a frozen trailing-window efficiency estimate with explicit smoothing and cold-start behavior.

### C2: Myopic posterior-mean greedy

Maximize estimated one-step incremental value using posterior means, with no exploration and no multi-period planning.

### C3: LinUCB contextual bandit

Implement a contextual upper-confidence-bound allocator with documented feature construction, regularization, confidence parameter, batched feedback, and budget projection.

### C4: Thompson sampling

Sample effectiveness from the current posterior and optimize the one-step action under the shared constraints.

### C5: Certainty-equivalent MPC

Use a multi-period response model and posterior means, but no posterior scenarios or downside-risk term.

### C6: Risk-neutral stochastic MPC

Use posterior scenarios and dynamic transitions with expected-value optimization, but set the downside-risk weight to zero. Use the same churn penalty as full BSSA when interpreting their difference as tail-risk control.

### BSSA: Full proposed method

BSSA must combine:

- a finite planning horizon;
- posterior scenario sampling;
- dynamic adstock and response transitions;
- remaining-budget dynamics;
- expected cumulative value;
- a lower-tail risk measure such as loss-CVaR;
- allocation-churn penalty;
- online belief updates;
- receding-horizon replanning.

Define the sign and units of every objective term unambiguously. If maximizing value, implement downside risk so that worse lower-tail outcomes reduce the objective. Include analytic unit tests or tiny enumerated examples that would fail if the CVaR sign were reversed.

### Actual Meridian comparators

Implement, qualify, and execute actual Google Meridian when dependency and data requirements permit:

- Static Meridian allocation fitted once and held fixed;
- Rolling Meridian refitted or refreshed on a predeclared cadence using only data available at that time;
- fixed-budget and flexible-budget Meridian optimization kept consistent with the matching estimand.

Do not label a custom regression as Meridian. If actual Meridian cannot execute, record it as BLOCKED with the precise dependency or platform evidence.

### Oracles and bounds

Implement clearly named bounds where feasible:

- exact optimum for a tiny discretized dynamic program;
- best fixed feasible allocation in hindsight;
- non-clairvoyant dynamic oracle, if implemented;
- clairvoyant oracle with true future states, if implemented.

Every regret label must identify its oracle. Never compare to one oracle and report the result as generic regret.

---

## BSSA OPTIMIZATION REQUIREMENTS

Use separate scenario sets for optimization and out-of-sample scenario evaluation.

Implement at least:

- deterministic feasibility projection;
- explicit objective decomposition;
- bound and budget checks after every action;
- gradient-based JAX optimization where appropriate;
- multiple development restarts or a justified deterministic initialization;
- tiny-problem comparison against exhaustive enumeration or exact DP;
- detection of NaN, Inf, failed convergence, and infeasible actions;
- stable logging of objective terms and constraint residuals.

The optimization scenario batch and evaluation scenario batch must have separate seed namespaces. Do not evaluate an optimized plan only on the scenarios used to optimize it.

---

## REQUIRED CONTROLLED ABLATIONS

A component contribution may be claimed only when one controlled toggle changes.

Required contrasts:

| Component | Full condition | Controlled alternative |
|---|---|---|
| Planning horizon | frozen full horizon | identical planner with `H=1` |
| Posterior scenarios | posterior draws | posterior mean only |
| Dynamic transition | dynamic adstock/effects | frozen/static transition |
| Tail risk | frozen positive risk weight | risk weight exactly zero |
| Churn | frozen positive churn weight | churn weight exactly zero |
| Online adaptation | online belief update | frozen belief |

Greedy, Thompson, LinUCB, Meridian, and rolling Meridian are external policy comparisons, not one-component causal decompositions.

---

## REQUIRED EXPERIMENT PROGRAM

Use distinct development and locked seed namespaces. Development evidence may tune implementation and frozen configuration. Locked outcomes may never inform code, hyperparameters, exclusions, or sample sizes.

### E00: Environment, dependency, data, and provenance audit

Verify:

- Windows, PowerShell, WSL2, GPU, driver, Python, R, Docker if already available;
- dependency compatibility;
- exact package versions and lock files;
- official data URLs, checksums, licenses, schemas, sizes;
- repository and Git identity;
- expected runtime, disk, model-fit count, and VRAM.

### E01: Mathematical and simulator qualification

Test:

- adstock and saturation limits;
- spend-to-exposure units;
- transition and observation equations;
- budget projection feasibility;
- reward decomposition;
- WorldTape determinism;
- truth-data separation;
- exact tiny-DP solution;
- BSSA tiny-problem gap relative to enumeration or exact DP.

### E02A: Common-state action benchmark

Give every policy identical frozen observable states, beliefs, constraints, costs, and adstock states. Compare one-step or open-loop action quality. Label this as allocator isolation, not closed-loop evaluation.

### E02B: Closed-loop policy benchmark

Use identical exogenous WorldTapes and estimator implementations, while allowing actions, outcomes, observations, beliefs, adstock, and remaining budgets to diverge endogenously.

### E03: Criteo randomized uplift benchmark

Run the required uplift estimators and locked policy-value evaluation. Keep this claim domain separate from sequential geo allocation.

### E04: Forecasting and uncertainty benchmark

Evaluate point, quantile, and interval forecasts for demand, efficiency, or response states as actually consumed by the decision system.

Required metrics:

- MAE and RMSE where appropriate;
- pinball loss;
- empirical interval coverage;
- interval width;
- calibration error;
- time-aware and geo-aware split integrity.

### E05: State identifiability and recovery

Evaluate latent-effect recovery under adequate and weak excitation, collinear allocation, missingness, delayed outcomes, and drift. Fail qualification if channel effects are not identifiable under the chosen canonical design.

### E06: Primary fixed-budget locked policy comparison

This is the primary sequential headline experiment unless pre-freeze evidence requires a documented protocol change.

Compare BSSA with C0-C6 and qualified Meridian comparators using paired WorldTape seeds. Primary metric: cumulative incremental value or KPI at identical horizon spend.

### E07: Flexible-budget comparison

Compare policies under a total-spend cap and explicit no-spend option. Primary metric: cumulative incremental net value. Keep claims separate from E06.

### E08: Controlled BSSA ablations

Run every required one-toggle contrast using paired seeds.

### E09: Frozen factorial regime study

Include a pre-freeze selected, power-aware subset of factors such as:

- low versus high effect drift;
- low versus high posterior uncertainty;
- weak versus strong saturation;
- smooth versus shocked cost;
- low versus high process noise;
- adequate versus weak channel excitation;
- low versus high budget pressure;
- well-specified versus misspecified response dynamics.

If the same master seeds appear across cells, use paired seed-level contrasts or seed-clustered inference. Do not treat all cell-world rows as independent observations.

### E10: Meridian static and rolling comparison

Run actual Meridian on its qualified dataset and, where scientifically defensible, use Meridian-derived estimates in the sequential simulator comparison. Define the information set and refresh cadence. Keep direct fit-quality evidence distinct from policy-value evidence.

### E11: Pre-freeze GeoLift qualification

Before scientific freeze:

- install and invoke actual GeoLift;
- verify R/Python exchange artifacts;
- validate market selection;
- run power analysis;
- qualify one development Multi-Cell example;
- confirm that inference receives observed data without counterfactual truth.

### E12: Frozen final GeoLift validation

After recommendation freeze, run the untouched frozen GeoLift validation. Report only the metrics justified by the number of independent replications.

---

## PRIMARY AND SECONDARY METRICS

### Primary sequential metric

For E06, use the paired-seed difference in cumulative incremental value or KPI between BSSA and the predeclared strongest non-oracle baseline at identical total spend.

The strongest baseline must be selected using development data only and named in the frozen protocol.

### Secondary sequential metrics

- incremental conversions or KPI;
- iROAS;
- regret relative to each explicitly named oracle;
- budget utilization;
- lower-tail value and CVaR;
- downside probability;
- allocation churn and turnover;
- constraint violations;
- recovery after structural breaks;
- runtime and peak memory;
- policy stability across seeds.

### Uplift metrics

- Qini;
- AUUC;
- uplift calibration;
- policy value by targeting fraction;
- conversion and visit incremental effects;
- uncertainty intervals.

### Forecast metrics

- MAE/RMSE;
- pinball loss;
- interval coverage;
- interval width;
- calibration.

### GeoLift metrics

- point lift error;
- truth-in-interval indicator;
- sign recovery;
- cell-order recovery;
- RMSE, coverage rate, or sign-accuracy rate only across predeclared independent replications.

---

## STATISTICAL INFERENCE CONTRACT

Before freeze, create a statistical analysis plan that declares:

- primary hypothesis;
- primary estimand;
- strongest-baseline selection rule using development evidence only;
- inference unit;
- paired or clustered structure;
- confidence level;
- one-sided or two-sided tests;
- multiplicity family and correction;
- effect-size reporting;
- missing-run handling;
- terminal-failure handling;
- sample-size and power rationale.

Default to paired seed-level contrasts for shared WorldTapes. Use bootstrap, permutation, randomization, mixed-effect, or cluster-robust procedures only when their assumptions match the design.

Report confidence intervals and effect sizes, not only p-values. Apply a predeclared Holm or other defensible family-wise correction to secondary confirmatory comparisons. Clearly label exploratory analyses.

Do not reduce a frozen sample size after seeing locked outcomes. A locked failed run may be retried only under a predeclared infrastructure-retry rule that cannot depend on its outcome.

---

## GPU-FIRST EXECUTION

Expensive numerical modeling must use the available NVIDIA RTX GPU whenever supported.

Run CUDA-enabled JAX and Meridian inside WSL2 because native Windows CUDA JAX is not supported by official JAX wheels.

Required GPU work includes:

- Meridian prior and posterior sampling;
- NUTS/MCMC;
- posterior scenario generation;
- BSSA trajectory simulation and optimization;
- batched Monte Carlo evaluation;
- large differentiable model fits;
- vectorizable sensitivity and policy evaluation.

CPU execution is allowed for data ingestion, lightweight tests, R/GeoLift, reporting, Git, and algorithms without a defensible GPU implementation.

Before importing Meridian, set:

```python
import os
os.environ["MERIDIAN_BACKEND"] = "jax"
```

Use JAX-compatible probability distributions when required and explicit random seeds for every stochastic JAX Meridian call.

Add a fail-closed runtime guard equivalent to:

```python
import jax

gpu_devices = [d for d in jax.devices() if d.platform == "gpu"]
if not gpu_devices:
    raise RuntimeError(
        "GPU_REQUIRED: CUDA-enabled JAX did not detect an NVIDIA GPU. "
        "Expensive model execution is prohibited."
    )
```

Do not trust `nvidia-smi` alone. Qualification requires a device-resident JAX computation, `block_until_ready()`, a minimal Meridian JAX sampling call, and actual GPU process or utilization evidence.

### Single-GPU scheduling

If exactly one GPU is present:

- normally run one memory-intensive fit at a time;
- use integer-valued Meridian `n_chains` for parallel chains when VRAM permits;
- do not use list-valued `n_chains` when claiming parallel chain execution because lists create sequential sampling calls;
- vectorize scenarios, seeds, geographies, channels, and trajectories with `jax.vmap`, `jax.jit`, and `jax.lax.scan` where scientifically equivalent;
- avoid repeated host-device transfers and shape-driven recompilation;
- do not launch concurrent Meridian fits unless a measured development benchmark proves higher throughput without OOM or instability.

### Multiple GPUs

If multiple GPUs exist, distribute independent experiment units with explicit `CUDA_VISIBLE_DEVICES` assignments and one unique output directory per worker. Prefer independent fit-level distribution unless a single computation materially benefits from JAX sharding.

### Memory-aware qualification

During development only, benchmark:

- precision;
- integer chain count;
- optimization batch size;
- evaluation batch size;
- compile time;
- steady-state time;
- peak VRAM;
- throughput;
- safe VRAM headroom.

Default to 32-bit JAX for performance. Enable JAX 64-bit only if development diagnostics demonstrate a numerical-stability need. Freeze the precision choice before locked evaluation.

Separate JIT compilation from steady-state timing and synchronize asynchronous work before measuring.

Create:

```text
artifacts/runtime/GPU_PREFLIGHT.json
artifacts/runtime/GPU_PREFLIGHT.md
artifacts/runtime/GPU_BENCHMARK.json
artifacts/runtime/NVIDIA_SMI_START.txt
configs/compute.yaml
```

If GPU access disappears after freeze, mark the locked compute path BLOCKED. Do not silently substitute CPU execution under the same protocol identity.

---

## SOFTWARE ENGINEERING REQUIREMENTS

Use a production-quality Python package with typed, documented, testable modules.

Recommended structure, adaptable only with documented justification:

```text
adapt-mkt/
  README.md
  LICENSE
  CITATION.cff
  pyproject.toml
  uv.lock or equivalent exact lock
  .gitignore
  .pre-commit-config.yaml
  Makefile or task runner
  configs/
    development.yaml
    compute.yaml
    locked_protocol.yaml
  src/adapt_mkt/
    data/
    uplift/
    simulator/
    forecasting/
    belief/
    policies/
    optimization/
    meridian_baseline/
    geolift/
    evaluation/
    statistics/
    reporting/
    runtime/
    cli.py
  scripts/
  r/
  tests/
    unit/
    integration/
    scientific/
    regression/
  data/
    raw/
    interim/
    processed/
    manifests/
  artifacts/
    development/
    freeze/
    locked/
    runtime/
    reports/
  docs/
  .github/workflows/
  RUN_STATE.json
  WORKLOG.md
```

Required engineering properties:

- CLI entry points for every pipeline phase;
- config-driven execution;
- deterministic seed registry;
- structured logs;
- atomic checkpoints;
- idempotent phase reruns;
- content hashes and manifests;
- schema validation;
- clear exception categories;
- no shared mutable output files across workers;
- no hidden notebook-only logic;
- unit, integration, scientific-invariant, and regression tests;
- linting, formatting, type checking, and CI where compatible;
- dependency and environment receipts;
- actual wall-clock and resource telemetry.

Notebooks may illustrate results, but source modules and command-line pipelines are authoritative.

---

## DATA DOWNLOAD AND PROVENANCE

Download only public data whose terms permit the planned use. Prefer official sources. For every dataset, record:

- canonical source URL;
- retrieval timestamp;
- license or terms reference;
- compressed and extracted checksums;
- size;
- schema;
- row count;
- preprocessing code version;
- raw-to-processed lineage.

Do not commit large raw datasets or secrets to Git. Use manifests and documented reproducible download commands. Respect robots, authentication, and license requirements. Do not bypass access controls.

If the official source is temporarily unavailable, do not substitute an unverified mirror silently. Record the source distinction and checksum.

---

## QUALIFICATION GATES

The following gates must pass before protocol freeze:

### Q1: Environment and data

- required source and dependency identities recorded;
- GPU qualification passed for expensive models;
- Criteo and Meridian data schemas validated;
- GeoLift installation and invocation validated.

### Q2: Software correctness

- all required unit and integration tests pass;
- lint, formatting, and type checks pass or documented tool-specific exceptions are justified;
- deterministic replay and atomic resume tests pass.

### Q3: Mathematical invariants

- constraint residuals within declared tolerances;
- no negative forbidden allocations;
- exact budget accounting;
- monotonicity and limit tests for adstock/saturation;
- correct CVaR sign and tail selection;
- truth layer inaccessible to policies.

### Q4: Optimization

- tiny exact-DP or exhaustive-enumeration benchmark passed;
- BSSA feasibility passed;
- no unresolved NaN, Inf, or systematic convergence failure;
- optimization and evaluation scenario sets are separate.

### Q5: Identification and calibration

- state identifiability and channel excitation accepted for canonical design;
- posterior and forecast calibration diagnostics meet frozen, development-defined tolerances;
- MCMC diagnostics meet predeclared standards or the affected model is not promoted.

### Q6: Statistical readiness

- sample size and power justified using development evidence only;
- seed lists generated and sealed;
- primary and secondary estimands fixed;
- strongest baseline fixed;
- multiplicity and missing-run rules fixed.

### Q7: GeoLift readiness

- E11 completed;
- market selection and power code qualified;
- truth and inference artifacts separated;
- E12 inputs and metrics completely specified.

If a gate fails, correct development code or configuration and rerun only the affected development qualification. Do not freeze until all required gates pass or a genuine external blocker makes the required locked study impossible.

---

## AUTOMATED FREEZE AND LOCKED-PROTOCOL RULES

The user authorizes automatic continuation through freeze and locked evaluation after all pre-freeze gates pass. Do not ask for an additional confirmation.

Before freezing, create `FREEZE_CANDIDATE_REPORT.md` and perform an independent read-only audit that verifies:

- no locked outcome has been generated or accessed;
- every required qualification gate passed;
- all scientific source and configuration files are complete;
- primary comparison and strongest baseline are fixed;
- sample sizes, seed lists, regimes, metrics, tests, intervals, and multiplicity rules are fixed;
- BSSA and baseline configurations are fixed;
- GPU compute configuration and precision are fixed;
- E12 GeoLift protocol is fixed;
- protected-file scope is complete.

If the audit passes:

1. create `configs/locked_protocol.yaml`;
2. create a freeze manifest containing SHA-256 hashes of protected files;
3. record dataset, dependency, environment, GPU, and Git identities;
4. commit the complete pre-freeze source;
5. create an annotated Git tag `protocol-freeze-v1`;
6. verify the protected tree is hash-identical and clean;
7. record a `LOCKED_EVALUATION_STARTED` receipt before accessing locked outcomes;
8. execute locked experiments exactly once;
9. checkpoint every completed unit atomically;
10. never rerun a valid completed locked unit;
11. verify all protected hashes after execution.

After `LOCKED_EVALUATION_STARTED`:

- do not modify protected scientific source or locked configuration;
- do not change samples, seeds, metrics, exclusions, baselines, or hypotheses;
- do not inspect outcomes and then relabel analyses;
- a protected-file change invalidates the protocol identity;
- a scientific failure becomes `TERMINAL_FAILURE` for that protocol identity;
- an infrastructure-only retry is allowed only under the frozen retry rule and must reuse identical inputs and seeds;
- reporting code may read results but may not alter scientific results.

Exploratory post-lock analyses must be clearly labeled and cannot replace the primary locked result.

---

## RECOMMENDATION FREEZE AND GEOLIFT E12

After the primary locked sequential evaluation is complete but before GeoLift E12:

1. freeze the recommended policy or strategy using the locked decision rule;
2. create a recommendation receipt and hash;
3. generate observed treatment/control outcomes from the predeclared final geo-validation WorldTape;
4. place counterfactual truth in an inaccessible truth-only artifact;
5. run actual GeoLift on observed outcomes only;
6. reveal truth only after GeoLift inference outputs are sealed;
7. compute only the predeclared validation metrics;
8. verify hashes again.

---

## COMPUTE BUDGET, CHECKPOINTING, AND RESUMPTION

Before expensive work, create a compute manifest containing:

- number of model fits;
- MCMC chain and draw counts;
- number of simulation worlds;
- number of policy-world evaluations;
- optimization and evaluation scenario counts;
- expected GPU hours;
- expected CPU hours;
- disk requirements;
- checkpoint granularity;
- REQUIRED, SUPPLEMENTAL, and OPTIONAL experiment labels.

Prioritize in this order:

1. correctness and qualification;
2. primary locked E06;
3. strongest baseline and required ablations;
4. E12 GeoLift validation;
5. required robustness cells;
6. supplemental and optional breadth.

Do not shrink a locked sample after outcomes are visible. If hardware cannot complete supplemental work, mark it BLOCKED while preserving valid required evidence.

Maintain:

```text
RUN_STATE.json
WORKLOG.md
```

`RUN_STATE.json` must contain phase status, protocol identity, completed artifact hashes, next valid step, failures, and retry eligibility. Resume from the first incomplete valid step without repeating completed locked artifacts.

---

## EXECUTION PHASES

Proceed automatically through all phases. Do not stop merely because files were created or tests passed.

### Phase 0: Inspect and plan

Inspect machine, GPU, WSL2, repository, Git, Python, R, Docker if present, disk, network, and official current documentation. Create an explicit execution plan and initialize state tracking.

### Phase 1: Establish repository and environment

Create package structure, exact environments, dependency locks, Git hygiene, data directories, and task entry points. Use Python 3.12 when compatible with the resolved Meridian release; otherwise select a currently supported version and document why.

### Phase 2: Acquire and qualify data

Download, hash, validate, and manifest Criteo v2.1, official Meridian sample data, and GeoLift resources.

### Phase 3: Implement mathematical core

Implement simulator, WorldTape, dynamics, projection, beliefs, objectives, state/action schemas, reward decomposition, and tiny exact DP.

### Phase 4: Implement policies

Implement C0-C6, BSSA, oracles, and a common evaluation interface.

### Phase 5: Implement causal and forecast tracks

Implement uplift estimators, policy-value estimation, forecasting, calibration, and uncertainty interfaces.

### Phase 6: Implement actual Meridian and GeoLift integrations

Build real, version-qualified integrations with subprocess boundaries and reproducible artifacts.

### Phase 7: Test and scientifically verify

Run unit, integration, invariant, DP, leakage, determinism, GPU, and R/Python boundary tests. Fix all development failures.

### Phase 8: GPU and runtime qualification

Benchmark safe chain counts and batch sizes, generate compute manifest, and select the compute configuration using development workloads.

### Phase 9: Development experiments

Run E01-E10 development-scale experiments using development-only seeds. Diagnose and fix implementation or design failures.

### Phase 10: GeoLift E11 and power analysis

Complete actual pre-freeze GeoLift qualification, statistical power analysis, and locked sample-size determination.

### Phase 11: Complete pre-freeze scientific audit

Create `FREEZE_CANDIDATE_REPORT.md`, run the independent audit, and correct any development deficiency.

### Phase 12: Freeze

Create locked protocol, manifests, hashes, commit, tag, and clean-tree receipt.

### Phase 13: Locked Track A

Run the frozen Criteo uplift evaluation and seal results.

### Phase 14: Locked sequential evaluation

Run E02A, E02B, E04-E10 as specified by the frozen protocol, with E06 primary. Seal every result atomically.

### Phase 15: Recommendation freeze

Apply the predeclared promotion rule and seal the selected recommendation without seeing GeoLift truth.

### Phase 16: GeoLift E12

Run frozen observed-only GeoLift inference, seal it, then reveal simulator truth and compute predeclared validation metrics.

### Phase 17: Post-lock verification

Verify protected hashes, result completeness, statistical analysis, reproducibility smoke tests, and claim boundaries.

### Phase 18: Reports

Generate all required reports, plots, tables, receipts, and resume evidence.

### Phase 19: Final verifier

Run a final independent verifier that checks source identity, protocol identity, executed-versus-blocked claims, report consistency, and reproducibility commands.

### Phase 20: Final commit

Commit final source and reports if Git identity and repository state permit. Never rewrite or remove the protocol-freeze tag.

---

## REQUIRED REPORTS AND ARTIFACTS

Create at minimum:

```text
README.md
RUN_STATE.json
WORKLOG.md
FREEZE_CANDIDATE_REPORT.md
FINAL_TECHNICAL_REPORT.md
RESUME_EVIDENCE.md
CODEX_FINAL_SUMMARY.md
configs/locked_protocol.yaml
configs/compute.yaml
artifacts/freeze/freeze_manifest.json
artifacts/freeze/freeze_receipt.md
artifacts/locked/locked_start_receipt.json
artifacts/locked/result_manifest.json
artifacts/runtime/GPU_PREFLIGHT.md
artifacts/runtime/GPU_PREFLIGHT.json
artifacts/runtime/GPU_BENCHMARK.json
artifacts/reports/executive_summary.md
artifacts/reports/statistical_analysis.md
artifacts/reports/reproducibility.md
artifacts/reports/claim_ledger.csv
```

The claim ledger must map every major statement to:

- artifact path;
- experiment ID;
- protocol status;
- metric definition;
- estimate and uncertainty;
- execution status;
- allowed resume wording;
- prohibited overstatement.

Every figure and table must be generated from sealed result artifacts, not copied manually.

---

## FINAL TECHNICAL REPORT CONTENT

`FINAL_TECHNICAL_REPORT.md` must contain:

1. executive verdict;
2. problem definition and claim boundary;
3. data sources and provenance;
4. mathematical formulation;
5. estimator and policy implementations;
6. BSSA optimization details;
7. experimental protocol and freeze identity;
8. Criteo randomized uplift results;
9. simulator qualification and exact-DP validation;
10. primary E06 result;
11. strongest baseline;
12. fixed versus flexible budget results;
13. controlled ablations;
14. factorial regimes and failure regions;
15. Meridian static and rolling results;
16. GeoLift E11 and E12 results;
17. forecasting and calibration;
18. statistical inference and multiplicity;
19. GPU utilization, runtime, memory, and compute cost;
20. tests, CI, reproducibility, and Git identity;
21. limitations and unresolved blockers;
22. claim-safe conclusions.

Include negative and null results. Do not select only favorable regimes.

---

## RESUME EVIDENCE RULES

`RESUME_EVIDENCE.md` must separate:

- fully executed locked evidence;
- development-only evidence;
- supplemental evidence;
- blocked or unexecuted components;
- safe claims;
- unsafe claims.

Generate one concise headline and three to five resume bullets, but only from executed evidence.

A safe headline should follow this pattern and replace placeholders only with sealed evidence:

> Built ADAPT-MKT, a GPU-accelerated posterior-aware sequential marketing allocation system integrating randomized uplift modeling, geo-channel dynamics, risk-sensitive stochastic MPC, Meridian baselines, and GeoLift validation; improved [locked primary metric] by [estimate with comparison context] versus [frozen strongest baseline] across [locked inference unit count].

Do not claim production deployment, real advertiser revenue, or business impact when evidence is simulated, semi-synthetic, or offline.

---

## AUTONOMY AND SAFETY RULES

- Continue automatically through every phase, including automated freeze and locked evaluation, when gates pass.
- Do not ask whether to continue to the next phase.
- Do not stop after scaffolding, coding, or testing if required experiments remain feasible.
- Use public documentation and safe dependency installation as needed.
- Do not search for unrelated credentials or private data.
- Do not weaken system security.
- Do not reboot the machine.
- Do not make broad machine-wide changes without necessity and authorization.
- Do not delete unrelated directories or files.
- Do not bypass dataset licenses, authentication, or access controls.
- Preserve unrelated user changes in an existing repository.
- Never use destructive Git commands to erase work.
- Never fabricate execution, GPU usage, baselines, statistical significance, or validation.
- A genuine blocker must include the exact failing command, exit status, relevant log path, attempted safe remedies, and affected downstream claims.

---

## CURRENT OFFICIAL REFERENCES TO VERIFY AT EXECUTION TIME

Recheck current official documentation rather than assuming these interfaces remain unchanged:

- OpenAI Codex CLI and Auto-review:
  - https://developers.openai.com/codex/developer-commands
  - https://developers.openai.com/codex/sandboxing/auto-review
- JAX installation and Windows/WSL2 GPU support:
  - https://docs.jax.dev/en/latest/installation.html
- Google Meridian:
  - https://github.com/google/meridian
  - https://developers.google.com/meridian/docs/user-guide/installing
  - https://developers.google.com/meridian/docs/advanced-modeling/using-jax
  - https://developers.google.com/meridian/docs/user-guide/run-model
  - https://developers.google.com/meridian/docs/user-guide/optimization-overview
- Criteo Uplift Prediction Dataset:
  - https://ailab.criteo.com/criteo-uplift-prediction-dataset/
  - https://github.com/criteo-research/large-scale-ITE-UM-benchmark
- Meta GeoLift:
  - https://facebookincubator.github.io/GeoLift/docs/GettingStarted/Walkthrough/
  - https://facebookincubator.github.io/GeoLift/docs/GettingStarted/MultiCellWalkthrough/

If current official documentation conflicts with this prompt on an API, dependency, or installation detail, use the current official interface while preserving the scientific intent, and document the change before freeze.

---

## FINAL RESPONSE

When everything feasible is complete, return a concise final response containing:

1. final verdict;
2. what was actually implemented;
3. what experiments were actually executed;
4. primary locked result;
5. strongest frozen baseline;
6. Criteo randomized uplift result;
7. Meridian static and rolling results;
8. GeoLift E11 qualification and E12 validation result;
9. GPU device, backend, parallelization, peak VRAM, and runtime evidence;
10. tests and CI state;
11. exact blockers and downstream impact;
12. paths to `FINAL_TECHNICAL_REPORT.md`, `RESUME_EVIDENCE.md`, and `CODEX_FINAL_SUMMARY.md`;
13. claim-safe resume headline;
14. Git commit, protocol-freeze tag, source-tree hash, dataset identity, and protocol identity.

Write the same final response to `CODEX_FINAL_SUMMARY.md`.

Start now. Inspect the environment first, create the execution plan, and execute the complete program autonomously.
