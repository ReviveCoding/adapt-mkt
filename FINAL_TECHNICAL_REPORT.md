# ADAPT-MKT Final Technical Report

**GPU-Accelerated, Reproducible Research for Causal Marketing Measurement and Sequential Media Allocation**

**Author:** Jinwoo Bae, Ph.D.  
**Report date:** August 31, 2026  
**Repository:** `ReviveCoding/adapt-mkt`  
**Report basis:** default branch `protocol-v2-development`, HEAD `2309522d91e3fea5b5c7f486ede62427c5620640`  
**Successful locked protocol identity:** `06227e08be9d07991750bc524d19db74cd139366f36491ce2ce5f8d08d567113`  
**Successful freeze commit:** `7d0f5ccea83b6c1ce9376a87abfb764981aeb62c`  
**Successful freeze tag:** `protocol-freeze-v2-recovery-3`

---

## Executive Summary

ADAPT-MKT is a GPU-accelerated, reproducible research system for causal marketing measurement and sequential geo-by-channel media allocation. It unifies four distinct evidence domains:

1. randomized individual-level uplift modeling on the Criteo Uplift v2.1 benchmark;
2. closed-loop, semi-synthetic geo-channel allocation with posterior updates, adstock, saturation, costs, availability, and finite budgets;
3. actual Google Meridian Bayesian media-mix modeling and budget-optimizer execution on Google's official simulated sample; and
4. actual Meta GeoLift Multi-Cell inference with an enforced observed-data-versus-truth boundary.

The project proposed BSSA, a posterior-aware, risk-sensitive, receding-horizon stochastic model-predictive-control policy. BSSA was evaluated against heuristic, bandit, and MPC baselines under frozen protocols and write-once locked artifacts.

The primary protocol-v2 result did **not** support BSSA superiority over the strongest baseline. Across 16 paired locked WorldTapes, BSSA minus certainty-equivalent MPC was `-129.090`, with a 95% paired bootstrap interval of `[-252.796, 47.029]` and a one-sided p-value of `0.932648`. The frozen decision rule therefore selected `C5_certainty_equivalent_mpc`.

This negative primary result is not a project failure. It is one of the project's strongest scientific outcomes. The system showed that posterior-scenario optimization and CVaR complexity did not add sufficient decision value in the tested regime, while increasing allocation churn. It selected the simpler policy mechanically and preserved every unfavorable result without post-lock tuning.

The project also demonstrated meaningful strengths in specific comparisons and in research engineering:

- In the valid protocol-v1 locked comparison, BSSA substantially outperformed trailing-efficiency, myopic-greedy, LinUCB, and Thompson-allocation baselines. This supports the value of the multi-period constrained MPC architecture relative to policies that ignore media-state dynamics or long-horizon constraints.
- Actual Meridian 1.7.1 posterior sampling ran on JAX GPU with four chains. The system correctly classified the fit as non-promotable because maximum R-hat was `1.4422` and minimum bulk ESS was `49`.
- Actual GeoLift 2.7.5 inference completed across four locked replications. Incremental-Y RMSE was `3.432`, 7 of 8 cell-level intervals covered truth, all 8 signs were recovered, and the cell ranking was recovered in all four replications.
- Python, R, JAX, Meridian, GeoLift, CI, GPU smoke, protocol identities, tags, and artifact hashes were integrated into one auditable workflow.
- Protocol v1 and two unsuccessful protocol-v2 identities remain preserved as immutable terminal evidence rather than being overwritten or retrospectively repaired.

The final verdict is therefore:

> ADAPT-MKT is a strong research-engineering and decision-science project with an honest negative primary algorithmic result. Its principal contribution is a reproducible framework that can determine when a complex Bayesian risk-sensitive controller is not worth adopting, while retaining credible evidence from uplift modeling, Bayesian MMM, geo-experiment recovery, GPU execution, and failure-aware protocol governance.

---

## 1. Research Objective and Claim Boundary

### 1.1 Primary research question

The primary question was whether posterior-aware, risk-sensitive receding-horizon allocation improves cumulative incremental value relative to the strongest eligible non-oracle baseline under identical total spend.

The primary estimand was the mean paired WorldTape-level difference:

\[
\Delta = \mathbb{E}_{w}[V_{\text{BSSA},w} - V_{\text{C5},w}],
\]

where each independent WorldTape supplies the same exogenous randomness to every policy, while each policy's actions, observations, posterior belief, adstock state, and remaining budget evolve endogenously.

### 1.2 What BSSA is

BSSA is implemented as posterior-aware stochastic MPC with:

- a six-period planning horizon in the locked protocol;
- posterior effect scenarios;
- dynamic adstock carryover;
- nonlinear Hill saturation;
- lower-tail CVaR downside control;
- allocation-churn penalization;
- fixed- and flexible-budget constraints; and
- online Gaussian belief updates.

### 1.3 What BSSA is not

BSSA is not an exact POMDP solver. It does not branch over future action-dependent observations and future posterior updates inside the planning horizon. It also does not optimize an explicit value of information. The defensible description is:

> posterior-aware, risk-sensitive, receding-horizon stochastic MPC with online belief updates.

Claims of dual control, Bayes-adaptive optimality, exact belief-space planning, or production revenue lift are prohibited.

---

## 2. Principal Strengths

### 2.1 Strong baselines rather than convenient baselines

ADAPT-MKT did not use equal allocation or a weak heuristic as the primary comparator. Development evidence selected certainty-equivalent MPC as the presumptive strongest non-oracle baseline. The locked primary analysis retained that comparator even though it made BSSA harder to promote.

This is an important strength. It distinguishes a genuine model-selection exercise from a demonstration designed to make a proposed method win.

### 2.2 Evidence that MPC structure helps in some comparisons

The valid protocol-v1 locked E06 comparison produced the following BSSA-minus-baseline mean differences:

| Comparator | Mean difference | Interpretation |
|---|---:|---|
| C0 equal allocation | -138.504 | No meaningful advantage |
| C1 trailing efficiency | +3,943.152 | BSSA materially better |
| C2 myopic greedy | +439,808.704 | BSSA substantially better |
| C3 LinUCB | +306,953.339 | BSSA substantially better |
| C4 Thompson allocation | +450,000.889 | BSSA substantially better |
| C5 certainty-equivalent MPC | -188.644 | BSSA worse |
| C6 risk-neutral stochastic MPC | -73.405 | BSSA worse |

These results do not prove that BSSA itself is generally superior. They show that the broader multi-period constrained MPC design is much better suited to this dense geo-channel allocation problem than several myopic or bandit policies. The advantage disappears when the comparator already contains the important deterministic MPC structure.

### 2.3 Mechanism isolation

The project separated multiple sources of complexity:

- horizon length;
- posterior scenario sampling;
- dynamic versus static media-state transition;
- positive versus zero risk weight;
- churn penalization; and
- online versus frozen belief updating.

This made it possible to diagnose why BSSA did not win. In protocol v2, C6 stochastic MPC was already `126.831` below C5, while BSSA was only another `2.259` below C6. Most of the realized gap therefore appeared when posterior-scenario optimization was introduced, not when CVaR was added.

### 2.4 Honest negative-result handling

The project retained:

- a negative protocol-v1 BSSA result;
- a null/negative protocol-v2 BSSA result;
- non-converged Meridian posteriors;
- failed flexible-budget economic behavior;
- an SVD terminal failure under protocol v1;
- a numeric YAML-boundary failure under the first v2 identity;
- an R signed-integer seed failure under the second v2 identity; and
- the final successful recovery identity.

No failed locked identity was silently repaired. Each recovery used a new freeze tag, new identity, and new locked seeds.

### 2.5 Actual external scientific systems

The project used actual Google Meridian and Meta GeoLift software rather than local approximations. It also preserved the input, output, package-version, device, and hash identities needed to distinguish software execution from scientifically promotable results.

### 2.6 Reproducible GPU research engineering

ADAPT-MKT combines:

- Python 3.12 and a frozen `uv.lock`;
- JAX CUDA execution;
- Meridian's JAX backend;
- an isolated R environment for GeoLift;
- a file-based Python/R contract;
- atomic artifact writes;
- completed-unit non-overwrite rules;
- read-only evidence verification;
- CPU CI and self-hosted GPU smoke; and
- immutable action versions pinned by commit SHA.

---

## 3. System Architecture

### 3.1 Evidence domains

| Domain | Data | Unit of analysis | Primary purpose |
|---|---|---|---|
| Uplift | Criteo Uplift v2.1 | Randomized individual row | Treatment-effect ranking and policy value |
| Sequential allocation | Semi-synthetic WorldTape | Independent WorldTape seed | Closed-loop allocation policy comparison |
| Meridian | Official Google simulated geo sample | Bayesian model fit | MMM integration, diagnostics, optimizer execution |
| GeoLift | Semi-synthetic geo panels | Independent replication seed | Observed-only lift recovery against hidden truth |

These domains are complementary but not interchangeable. Criteo validates randomized individual-level targeting, not the sequential geo controller. Meridian proves actual MMM integration but did not yield a promotable posterior. GeoLift validates a semi-synthetic inference boundary, not production incrementality.

### 3.2 Sequential environment

The locked simulator used:

- 30 geographies;
- 4 channels;
- 52 periods;
- a total horizon budget of 1,560,000;
- a 30,000 period cap;
- channel-specific adstock decay `[0.30, 0.45, 0.60, 0.75]`;
- channel-specific saturation half-points `[60, 75, 90, 110]`;
- process noise, observation noise, missingness, costs, and availability; and
- a 25% probability of a structural break.

Spend was converted to exposure using the WorldTape cost surface. Exposure updated adstock, Hill saturation transformed media state into response, and latent geo-channel effectiveness produced incremental KPI.

### 3.3 Information boundary

The full WorldTape contains latent effectiveness and all exogenous randomness. Policies receive only an observable state containing current costs, availability, controls, demand forecast, adstock, remaining budget, previous allocation, posterior mean, posterior covariance, and constraints.

Policies share the same exogenous tape but do not share post-action observations or belief states. This is the correct structure for closed-loop policy comparison.

### 3.4 Belief update

The estimator uses a Gaussian random-walk belief with Joseph-form covariance updates and eigenvalue flooring. It is updated from a scalar aggregate incremental observation with the saturated media-response vector as the design.

This estimator is deliberately simpler than a full Bayesian dynamic marketing model. The simulator's multiplicative latent dynamics and occasional structural breaks create a modest degree of model misspecification.

---

## 4. Data, Lineage, and Licensing

### 4.1 Criteo Uplift v2.1

The repository manifest records:

- 13,979,592 rows;
- 12 anonymized features;
- treatment, exposure, visit, and conversion fields;
- compressed SHA-256 `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`; and
- CC BY-NC-SA 4.0 terms.

Raw row-level data are ignored by Git. The dataset is a randomized advertising benchmark, but Criteo's privacy-preserving non-uniform subsampling means absolute effects must not be generalized to the original advertising population.

### 4.2 Meridian sample

The Meridian manifest records:

- 40 geographies;
- 156 weekly periods in the complete sample;
- five paid-media channels;
- controls and population; and
- SHA-256 `d9ee016f7cd21f5c90b50da10a794af91a372b69f881d3caa266edd41fdafbf6`.

The successful protocol-v2 locked posterior used a frozen 52-period prefix. The data are simulated and cannot support a real-market revenue claim.

### 4.3 GeoLift panels

GeoLift received semi-synthetic observed panels generated under the locked identity. Observed data, inference outputs, and hidden truth were stored separately. The R process was given observed data and specification only.

---

## 5. Experimental Governance

### 5.1 Freeze lifecycle

The successful recovery used the following sequence:

1. development-only qualification;
2. source, configuration, and dependency hashing;
3. creation of a 123-file freeze manifest;
4. annotated freeze tag;
5. locked-start receipt;
6. write-once sequential units;
7. actual Meridian sampling;
8. observed-only GeoLift inference;
9. hidden-truth scoring;
10. final read-only verification; and
11. post-lock reporting.

### 5.2 Locked primary rule

BSSA could be selected only if:

- every locked unit was feasible;
- the paired mean BSSA-minus-C5 value was positive; and
- the one-sided paired t-test had `p < 0.05`.

Otherwise C5 was selected. A two-sided 95% paired bootstrap interval was reported regardless of the decision.

### 5.3 Identity preservation

| Identity | Status | Preserved outcome |
|---|---|---|
| Protocol v1 `5994d1b1...` | `TERMINAL_FAILURE` | Valid primary E06 and uplift evidence retained |
| V2 attempt 1 `238c71ab...` | `TERMINAL_FAILURE` | YAML numeric-boundary defect, one C5 unit retained |
| V2 recovery 2 `d13a31e8...` | `TERMINAL_FAILURE` | Sequential and Meridian evidence retained; GeoLift stopped before inference publication |
| V2 recovery 3 `06227e08...` | `PASS` | Complete sequential, Meridian, GeoLift, and verification evidence |

The successful recovery does not rewrite, rescore, or supersede the earlier identities.

---

## 6. Qualification and Software Verification

### 6.1 Development qualification

Protocol-v2 qualification recorded all seven gates as passed:

- v1 immutability;
- software and GPU;
- covariance pipeline;
- fresh-seed BSSA mechanism study;
- Meridian orchestration;
- GeoLift structured contract; and
- empty recovery-3 locked namespace before start.

### 6.2 Test evidence

The local protocol-v2 qualification recorded:

- 75 passing tests;
- Ruff format success;
- Ruff lint success;
- strict mypy success over 45 source files;
- unit, integration, scientific, parser, replay, resume, property, and adversarial coverage categories; and
- an actual synchronized GPU calculation.

The current GitHub CPU workflow passed at HEAD `2309522d...`. It checks formatting, lint, strict typing, CPU-only execution, CPU-safe tests, evidence identities, freeze tags, hashes, and clean worktrees.

### 6.3 Evidence verification

The final verifier confirmed:

- all protected protocol-v2 source hashes;
- all 96 locked sequential units;
- v1 evidence immutability;
- preservation of both failed v2 identities;
- successful tag resolution;
- locked identity consistency;
- Meridian posterior completion;
- GeoLift truth-boundary enforcement; and
- preservation of negative findings.

The verifier's `PASS` means that the declared evidence is complete and internally consistent. It does not mean that BSSA won or that Meridian converged.

---

## 7. Randomized Uplift Results

The locked Criteo evaluation used a frozen 500,000-row test split. Visit and conversion remained separate outcomes, and model selection was based only on development validation.

### 7.1 Visit

| Metric | Result |
|---|---:|
| Treated rate | 0.048550 |
| Control rate | 0.039354 |
| Average treatment effect | 0.009196 |
| 95% ATE interval | [0.007658, 0.010734] |
| Primary model | S-learner |
| Primary Qini | 0.002937 |
| Primary AUUC | 0.006849 |

The primary S-learner produced doubly robust policy-value estimates of `0.046384`, `0.047432`, and `0.047656` at target fractions of 10%, 30%, and 50%, respectively.

### 7.2 Conversion

| Metric | Result |
|---|---:|
| Treated rate | 0.003171 |
| Control rate | 0.001797 |
| Average treatment effect | 0.001374 |
| 95% ATE interval | [0.001027, 0.001722] |
| Primary model | Honest transformed-outcome forest |
| Primary Qini | 0.000321 |
| Primary AUUC | 0.000906 |

The primary conversion model produced doubly robust policy-value estimates of `0.002854`, `0.002934`, and `0.002967` at target fractions of 10%, 30%, and 50%.

### 7.3 Interpretation

Some alternative estimators achieved slightly higher Qini on the locked test set. They did not replace the frozen primary models. This is evidence of disciplined holdout handling rather than a reason to rescore model selection.

The uplift results support offline randomized targeting evidence on the benchmark sample. They do not validate the sequential geo allocator or imply production lift.

---

## 8. Forecast and Identifiability Checks

Locked E04 reported:

- RMSE `7.625`;
- MAE `6.041`;
- interval coverage `95.31%`;
- interval width `29.904`; and
- calibration error `0.003125`.

Locked E05 reported a canonical design of rank 4, dimension 4, and condition number 1.0. Development tests also demonstrated that a deliberately collinear allocation collapsed to rank 1 with infinite condition number.

These checks establish that the synthetic qualification design can be identifiable and that the system detects an intentionally non-identifiable design. They do not prove identifiability for every adaptive allocation trajectory.

---

## 9. Locked Sequential Results

### 9.1 Primary fixed-budget comparison

Protocol v2 produced 96 locked units:

\[
16\ \text{WorldTapes} \times 2\ \text{budget modes} \times 3\ \text{policies} = 96.
\]

All units were feasible. No covariance fallback was required, and the maximum relative covariance correction was `2.24e-15`.

| Policy | Mean incremental value | Mean spend | Budget utilization | Mean churn |
|---|---:|---:|---:|---:|
| C5 certainty-equivalent MPC | 555,009.003 | 1,560,000 | 100% | 314,124.899 |
| C6 risk-neutral stochastic MPC | 554,882.172 | 1,560,000 | 100% | 483,882.750 |
| BSSA | 554,879.913 | 1,560,000 | 100% | 491,403.762 |

Primary BSSA-minus-C5 inference:

- estimate: `-129.090`;
- relative difference: `-0.0233%` of C5 mean value;
- 95% bootstrap interval: `[-252.796, 47.029]`;
- one-sided p-value: `0.932648`;
- standardized effect: `-0.395`; and
- selected policy: `C5_certainty_equivalent_mpc`.

BSSA was extremely close to C5 in realized value, but closeness is not superiority. The additional algorithmic complexity created no measurable benefit under the frozen rule.

### 9.2 C5 versus C6 versus BSSA mechanism

The locked mean contrasts were:

- C6 minus C5: `-126.831`;
- BSSA minus C6: `-2.259`; and
- BSSA minus C5: `-129.090`.

C6 increased mean churn by `54.0%` relative to C5. BSSA increased it by `56.4%`. The scenario-based policies therefore produced substantially more allocation movement while returning almost the same incremental value.

This is a useful operational result. When realized decision quality is indistinguishable, the lower-volatility and simpler certainty-equivalent controller is preferable.

### 9.3 Development mechanism study

Across fresh development seeds:

- BSSA minus C5 was `-36.330`;
- mean planning-call CVaR penalty was `79.199`;
- mean churn penalty was `3.461`;
- mean belief RMSE was `0.314`;
- mean forecast RMSE was `385.124`;
- mean projection loss was `0.000125`; and
- the recorded optimization-gap diagnostic was `0.748`.

Horizon means were close:

| Horizon | Mean realized return |
|---|---:|
| 2 | 49,320.872 |
| 4 | 49,361.014 |
| 6 | 49,335.813 |

Risk-weight means and lower-quartile returns were also nearly unchanged. The frozen risk weight of 0.15 did not improve the observed lower quartile relative to the development alternatives.

The structural-break study was underpowered. At a configured 0.25 break probability, zero of four probe worlds realized a break. It therefore cannot support a meaningful recovery claim for that regime.

---

## 10. Flexible-Budget Negative Result

The flexible-budget experiment used an inequality-constrained allocation with an outside option and a spend penalty of one monetary unit per spend unit.

| Policy | Mean incremental value | Mean spend | Mean utilization | Mean net value |
|---|---:|---:|---:|---:|
| C5 | 547,278.956 | 1,388,943.924 | 89.03% | -841,664.969 |
| C6 | 547,616.805 | 1,396,360.398 | 89.51% | -848,743.592 |
| BSSA | 547,769.680 | 1,396,842.367 | 89.54% | -849,072.687 |

Every policy had negative net value in all 16 locked WorldTapes. BSSA was `7,407.719` below C5 in mean net value.

This is not evidence that flexible-budget optimization succeeded. It shows that the implemented controller continued to spend heavily despite unfavorable realized economics. Likely contributors include posterior value overprediction, the high-dimensional softmax outside-option parameterization, and insufficient optimization for a near-zero-spend solution.

The result is preserved as a negative supplemental finding. A corrected flexible-budget claim would require a new protocol identity, explicit no-spend benchmarks, and stronger optimality checks.

---

## 11. Meridian Integration and Result

### 11.1 Actual GPU execution

The successful locked receipt records:

- actual Google Meridian 1.7.1;
- JAX 0.11.1;
- backend `gpu`;
- device `cuda:0`;
- 40 geographies;
- 52 periods;
- five detected paid channels;
- four chains;
- 250 adapt, 250 burn-in, and 250 retained draws per chain;
- posterior runtime `190.760` seconds; and
- total runtime `282.806` seconds.

### 11.2 Diagnostic decision

| Diagnostic | Result | Frozen requirement |
|---|---:|---:|
| Posterior completed | Yes | Required |
| Chains | 4 | At least 2 |
| Maximum R-hat | 1.4422 | At most 1.05 |
| Minimum bulk ESS | 49 | At least 100 |
| Minimum tail ESS | 314 | At least 100 |
| Decision | `non_promotable` | All gates required |

The fit failed both the R-hat and bulk-ESS gates. Actual sampling was correctly separated from convergence.

Protocol v1 also executed Meridian's fixed- and flexible-budget optimizers on the full 156-period sample. Because that posterior had unavailable R-hat and ESS values of 4, those allocation outputs are software-integration evidence only and must not be treated as reliable channel recommendations.

### 11.3 Defensible Meridian claim

> ADAPT-MKT executed actual Meridian posterior sampling and optimization on JAX GPU, serialized the posterior state, extracted channel-level diagnostics, and blocked promotion when convergence criteria failed.

---

## 12. GeoLift Validation

### 12.1 Locked design

The successful protocol used:

- Meta GeoLift 2.7.5;
- four independent identity-derived replications;
- 80 pre-treatment periods;
- 12 treatment periods;
- two cells;
- fixed effects;
- conformal intervals with 1,000 simulations; and
- a positive-lift test statistic.

### 12.2 Truth-boundary control

For every replication:

1. Python wrote the observed panel and specification;
2. R received no hidden truth;
3. GeoLift produced structured JSON and RDS artifacts;
4. Python validated and hashed the inference artifact; and
5. only then did the scoring process read separately sealed truth.

### 12.3 Results

| Metric | Result |
|---|---:|
| Independent replications | 4 |
| Cell-level estimates | 8 |
| Incremental-Y RMSE | 3.432 |
| Truth-in-interval | 7/8, 87.5% |
| Sign recovery | 8/8, 100% |
| Cell-order recovery | 4/4, 100% |

Cell-order recovery was derived read-only from the sealed cell rows. In all four replications, both truth and inference ranked `cell_2 > cell_1`.

### 12.4 Limitations

The aggregate rates are descriptive. Four replications are too few to establish general interval calibration. The two cells inside each replication are dependent, all true effects are positive, and the intervals are wide. Sign recovery therefore does not test negative or null effects.

The result supports actual structured GeoLift execution and semi-synthetic truth recovery, not production experiment validity.

---

## 13. GPU and Runtime Evidence

### 13.1 Hardware and environment

- NVIDIA GeForce RTX 4090 Laptop GPU;
- approximately 16 GB VRAM;
- Python 3.12.14;
- JAX 0.11.1;
- Meridian 1.7.1;
- CUDA 12-family Python packages; and
- disabled JAX memory preallocation.

### 13.2 Qualification benchmark

The recorded development benchmark included:

- synchronized 4,096 × 4,096 float32 matrix computation;
- Meridian peak GPU utilization of 96%;
- Meridian peak GPU memory of 5,143 MiB;
- four-chain posterior execution; and
- qualification status `PASS`.

### 13.3 GitHub GPU smoke

The self-hosted WSL2 workflow completed successfully at HEAD `2309522d...`. It installed the frozen GPU environment, imported Meridian and JAX, detected `CudaDevice(id=0)`, completed a synchronized JAX computation, and verified a clean worktree.

### 13.4 Claim boundary

The evidence proves GPU-backed execution. It does not establish a CPU-versus-GPU speedup because no matched CPU runtime comparator was frozen. Independent WorldTape-policy loops also execute serially at the Python orchestration level, although JAX batches scenario computations on GPU.

---

## 14. Failure and Recovery Analysis

### 14.1 Protocol-v1 covariance failure

Protocol v1 used a general multivariate-normal sampling path that eventually failed with `numpy.linalg.LinAlgError: SVD did not converge`. The exact failing covariance was not serialized and could not be recovered without a prohibited rerun.

Protocol v2 added:

- square-shape and floating-dtype checks;
- finite-value checks;
- symmetrization;
- a symmetric eigensolver;
- scale-aware eigenvalue flooring;
- bounded jitter;
- Cholesky attempts;
- a mathematically qualified eigen fallback; and
- persisted correction diagnostics.

The successful locked run required no covariance fallback.

### 14.2 First protocol-v2 terminal identity

PyYAML parsed scientific-notation covariance values as strings. The locked runner did not convert them at the boundary, causing a type comparison failure before any BSSA result. The identity was terminated and preserved.

### 14.3 Second protocol-v2 terminal identity

The SHA-256-derived seed exceeded R's signed 32-bit range. `set.seed(as.integer(seed))` produced an invalid integer before the first GeoLift inference artifact was published. Truth was not read. The identity was terminated and preserved.

### 14.4 Successful recovery

Recovery 3 added qualified numeric parsing and an R-compatible seed boundary before freezing. It used new identity-derived locked seeds and completed all required evidence.

These failures demonstrate an important system property: recovery is explicit, auditable, and identity-preserving rather than silent.

---

## 15. Post-Lock Code Audit Findings

These findings do not change the locked artifacts. They constrain interpretation and define future work.

### 15.1 Planner best-iterate bookkeeping

The planner evaluates loss and auxiliary terms at the current parameters, applies an Adam update, and then stores the updated parameters as `best_raw` when the pre-update loss is best. Consequently, the returned plan can be one optimization step ahead of its recorded objective, expected value, CVaR, and churn terms.

The primary locked performance remains the realized replay value of the plan that was actually returned. However, internal `PlanResult` objective components should not be treated as exact decompositions of that returned plan.

### 15.2 Optimizer `converged` flag

The current flag checks only whether the best loss is finite. It proves numerical completion, not mathematical convergence. This report therefore avoids an optimizer-convergence claim.

### 15.3 Missing-observation covariance prediction

The environment creates no pending belief update for a missing observation. Process-covariance prediction is therefore skipped for that period. With 2% missingness, this is a limited but real state-estimation approximation.

### 15.4 Transition-model RMSE

The reported zero transition-model RMSE is generated by applying the simulator's own adstock transition to the true current effect. It is an arithmetic-consistency check, not evidence that a learned latent-effect transition was recovered. It must not be presented as a state-recovery achievement.

### 15.5 Meaning of dynamic transition

The planner's dynamic-transition toggle concerns adstock carryover. Future latent effectiveness, future costs, future availability, and posterior branching are not modeled inside the horizon. This limits BSSA to posterior-aware receding-horizon MPC.

### 15.6 Flexible-budget outside option

The outside option did not prevent large negative realized net value. A future protocol should include a zero-spend baseline, calibration diagnostics, KKT or stationarity checks, improved outside-option parameterization, and genuinely out-of-sample scenario evaluation.

### 15.7 Thompson sampler

The general Thompson baseline retains NumPy's generic multivariate-normal sampler rather than the protocol-v2 stabilized covariance sampler. It was not part of the successful v2 primary comparison, but it should be corrected before future use under pathological covariance states.

---

## 16. Reproducibility and CI Assessment

### 16.1 Strengths

- exact Python lockfile;
- frozen protocol configuration;
- identity-derived seeds;
- file hashes for datasets and core artifacts;
- annotated freeze tags;
- write-once units;
- immutable evidence verification;
- source-tree cleanliness checks;
- immutable GitHub Action revisions;
- read-only workflow permissions; and
- successful CPU and GPU workflows.

### 16.2 Remaining gaps

- The current CI does not execute `pytest --cov`, so protocol-v2 numerical coverage is not established by CI.
- Two data-heavy integration test files are excluded from hosted CPU CI, although they passed local qualification.
- GPU smoke is manual rather than required on every push.
- GeoLift is not exercised in hosted CI.
- The R environment lacks a committed full dependency lock equivalent to `uv.lock`.
- Branch-protection status was not verifiable through the available repository integration.
- The Meridian source URL follows the upstream main branch, although a content hash and frozen input artifact preserve the executed identity.

### 16.3 Self-hosted runner security

The GPU runner is repository-scoped and the repository is private. The workflow has read-only contents permission and is manually dispatched. Because self-hosted runners retain machine state, the runner should remain offline except for intentional GPU jobs and should not be exposed to untrusted pull-request code.

---

## 17. Scientific Limitations

1. The sequential environment is semi-synthetic and simplified.
2. Sixteen WorldTapes provide limited power for small policy differences.
3. BSSA scenarios hold effects fixed inside the planning horizon.
4. Future observations and posterior updates are not branched inside the optimizer.
5. Flexible-budget behavior was economically unsuccessful.
6. Structural-break mechanism analysis was small and unevenly realized.
7. Meridian did not satisfy convergence and ESS gates.
8. GeoLift used only four replications and positive effects.
9. Criteo is anonymized and non-uniformly subsampled.
10. No experiment represents a production advertiser deployment or real revenue impact.

---

## 18. Defensible Claims

### 18.1 Strong technical claim

> Built a GPU-accelerated causal marketing decision framework integrating randomized uplift modeling, Bayesian media-mix modeling, constrained stochastic MPC, and GeoLift validation, with frozen protocols, write-once evidence, and CPU/GPU CI.

### 18.2 Strong scientific claim

> Across 16 locked paired semi-synthetic market simulations, risk-sensitive BSSA did not outperform certainty-equivalent MPC; the frozen promotion rule selected the simpler baseline, while mechanism analysis linked scenario-based planning to higher allocation churn without measurable realized-value improvement.

### 18.3 Selected-case strength claim

> The multi-period constrained MPC architecture materially outperformed trailing-efficiency, myopic-greedy, LinUCB, and Thompson-allocation baselines in the valid protocol-v1 locked comparison, although it did not outperform equal allocation or the strongest MPC baseline.

### 18.4 External-tool integration claim

> Executed actual Google Meridian posterior sampling and optimization on JAX GPU and actual Meta GeoLift Multi-Cell inference through a structured Python/R contract, enforcing convergence gates and a sealed observed-data-versus-truth boundary.

### 18.5 Resume-safe headline

> Developed and audited a reproducible GPU causal-marketing research platform spanning uplift modeling, Bayesian MMM, risk-sensitive MPC, and geo-experiment validation; locked evidence favored simpler certainty-equivalent MPC over the proposed BSSA controller.

---

## 19. Prohibited or Unsupported Claims

Do not claim that:

- BSSA beat the strongest baseline;
- BSSA produced statistically significant value improvement;
- BSSA reduced tail risk in realized locked outcomes;
- flexible-budget optimization was economically successful;
- Meridian converged;
- Meridian channel allocations are scientifically reliable recommendations;
- GeoLift established general 95% coverage;
- the project solved a POMDP or implemented dual control;
- GPU produced a quantified speedup over CPU;
- the framework generated production revenue; or
- protocol v2 repaired or replaced protocol-v1 evidence.

---

## 20. Recommended Protocol-v3 Work

A future scientific protocol should be created only if additional method claims are desired. Recommended changes are:

1. correct best-iterate bookkeeping and verify objective-plan consistency;
2. add gradient-norm, objective-change, and stationarity convergence diagnostics;
3. predict process covariance through missing periods;
4. replace the flexible-budget softmax outside option or validate it against exact small problems;
5. include a zero-spend baseline and calibrate value-per-KPI;
6. use separate optimization and out-of-sample scenario sets explicitly;
7. model future latent-effect transitions or narrow the dynamic-state claim;
8. reuse stabilized covariance sampling for Thompson allocation;
9. increase independent WorldTape count based on prospective power analysis;
10. require realized structural breaks by stratified design rather than probability alone;
11. run larger Meridian sampling only under a newly frozen protocol;
12. expand GeoLift to null, negative, heterogeneous, and more numerous replications;
13. add a complete R dependency lock; and
14. add coverage, R-contract, and optional scheduled GPU gates to CI.

No protocol-v2 scientific source or locked artifact should be modified to implement these recommendations.

---

## 21. Artifact Ledger

| Evidence | Path or identity |
|---|---|
| Successful v2 protocol | `configs/protocol_v2/locked_protocol_v2.yaml` |
| Successful v2 freeze manifest | `artifacts/protocol_v2/freeze/freeze_manifest_v2_recovery_3.json` |
| Successful locked-start receipt | `artifacts/protocol_v2/locked/recovery_3/locked_start_receipt.json` |
| Sequential summary | `artifacts/protocol_v2/locked/recovery_3/sequential_summary.json` |
| Meridian receipt | `artifacts/protocol_v2/locked/recovery_3/meridian_posterior_receipt.json` |
| Meridian posterior | `artifacts/protocol_v2/locked/recovery_3/meridian_posterior_receipt.nc` |
| GeoLift summary | `artifacts/protocol_v2/locked/recovery_3/geolift_e12_summary.json` |
| BSSA development decomposition | `artifacts/protocol_v2/development/bssa_decomposition.json` |
| Final verification | `artifacts/protocol_v2/reports/final_verification.json` |
| Protocol comparison | `artifacts/protocol_v2/reports/V1_V2_COMPARISON.md` |
| V1 terminal report | `artifacts/reports/TERMINAL_FAILURE_REPORT.md` |
| V2 attempt-1 failure | `artifacts/protocol_v2/locked/ATTEMPT_1_TERMINAL_FAILURE.json` |
| V2 recovery-2 failure | `artifacts/protocol_v2/locked/recovery_2/TERMINAL_FAILURE.json` |
| GPU benchmark | `artifacts/runtime/GPU_BENCHMARK.json` |
| CPU CI run | GitHub Actions run `33354406385` |
| GPU smoke run | GitHub Actions run `33354995617` |

---

## 22. References

1. Criteo AI Lab. *Criteo Uplift Prediction Dataset*. https://ailab.criteo.com/criteo-uplift-prediction-dataset/
2. Diemert, E., Betlei, A., Renaudin, C., and Amini, M.-R. *A Large Scale Benchmark for Uplift Modeling*. AdKDD and TargetAd Workshop, KDD 2018.
3. Google. *Meridian Model Diagnostics*. https://developers.google.com/meridian/docs/user-guide/model-diagnostics
4. Google. *Introduction to Meridian Demo, JAX Backend*. https://developers.google.com/meridian/notebook/meridian-getting-started-jax
5. Meta Open Source. *GeoLift Multi-Cell Walkthrough*. https://facebookincubator.github.io/GeoLift/docs/GettingStarted/MultiCellWalkthrough/
6. GitHub. *Self-hosted runners*. https://docs.github.com/actions/hosting-your-own-runners
7. GitHub. *Secure use reference*. https://docs.github.com/actions/reference/security/secure-use

---

## Final Verdict

ADAPT-MKT completed a credible, failure-aware research program under protocol v2. Its proposed BSSA controller did not earn promotion over certainty-equivalent MPC, but the project successfully answered the adoption question it posed. The strongest baseline was selected because it achieved virtually identical or slightly higher value with substantially lower churn and lower complexity.

The project's durable strengths are the breadth of causal and decision-science methods, the use of actual Meridian and GeoLift implementations, GPU-backed execution, strong baseline design, mechanism-oriented evaluation, immutable protocol governance, and honest preservation of negative and terminal findings. These strengths remain valuable precisely because the system was allowed to reject its own proposed method.
