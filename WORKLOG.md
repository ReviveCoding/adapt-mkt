# ADAPT-MKT Worklog

All timestamps use America/New_York unless explicitly marked otherwise. An experiment is recorded as executed only when its receipt and hashed artifact exist.

## 2026-08-30

- 07:05-07:07: Read `MASTER_PROMPT.md` completely in bounded chunks after the first terminal rendering truncated the middle. Recorded SHA-256 `9154d40798350f9d1b014586f50d54ae483bc937b47681e5c0ba87fed20ee6eb`.
- 07:06: Repository inspection found no commits and only three pre-existing, untracked prompt files. No `AGENTS.md` exists in the repository. User files were preserved.
- 07:06: Windows inspection found PowerShell 7.6.5, 32 logical processors, approximately 16 GiB system RAM exposed to WSL, and approximately 272 GiB free on `C:`.
- 07:06: NVIDIA inspection found one RTX 4090 Laptop GPU, driver 610.62, CUDA UMD 13.3, and 16,376 MiB reported VRAM. This is visibility evidence only, not GPU qualification.
- 07:06: Native tool inspection found CPython 3.11.9 plus Windows Store Python 3.12/3.13 registrations, Git 2.54.0, Docker CLI 29.6.1, no `uv`, and no native `Rscript`. Docker Desktop's engine returned permission denied.
- 07:07: Initial sandboxed WSL enumeration returned `Wsl/EnumerateDistros/Service/E_ACCESSDENIED`. The required read-only retry was approved and found Ubuntu-22.04 on WSL2 plus docker-desktop.
- 07:07: WSL inspection found Linux 6.6.114.1, Python 3.10.12, GPU passthrough with driver 610.43.02, approximately 952 GiB free on the WSL virtual disk, and the repository at `/mnt/c/Users/bjw-0/Downloads/adapt-mkt`.
- 07:07: Opened current official Codex developer-command and auto-review documentation using the OpenAI Docs workflow. Began current official JAX, Meridian, Criteo, and Meta GeoLift source verification.
- 07:07: Initialized phase tracking and the explicit execution plan. No locked outcome exists or has been accessed.
- 07:08-07:21: Created a Python 3.12.14 WSL environment at `/home/bjw-0/.venvs/adapt-mkt`, resolved and locked Meridian 1.7.1 plus JAX 0.11.1 CUDA 13 dependencies in `uv.lock`, and created an isolated R 4.4.3 environment.
- 07:15-07:31: Downloaded and verified the official Criteo v2.1 archive (311,422,618 bytes; SHA-256 `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`; 13,979,592 data rows) and official Meridian sample data (SHA-256 `d9ee016f7cd21f5c90b50da10a794af91a372b69f881d3caa266edd41fdafbf6`).
- 07:22-07:35: Qualified JAX on the RTX 4090 Laptop GPU with a synchronized 4096-by-4096 float32 matrix multiplication and invoked Meridian 1.7.1 `sample_prior` on its JAX backend. Receipts are under `artifacts/runtime/`.
- 07:30-08:04: Implemented simulator dynamics, truth-separated WorldTapes, constraint projection, belief updates, JAX stochastic planning, C0-C6/BSSA policies, exact DP, uplift estimators, policy-value metrics, forecasting metrics, and paired inference. Fixed a late-horizon budget-allocation defect found by focused scientific tests.
- 07:51-08:09: Ran development E01-E02 and E04-E09. All completed receipts are development-only. The strongest development baseline was C5 certainty-equivalent MPC; BSSA's paired value difference was -22.82 (95% bootstrap interval -27.51 to -18.29), a negative result that will not be tuned away.
- 08:04-08:13: Implemented deterministic full-stream, bottom-k Criteo sampling after detecting that a prefix sample contained no controls. The development E03 estimators ran on 100,000 training and 50,000 validation rows for distinct visit and conversion outcomes.
- 08:13: Removed an unnecessary all-row outcome-rate aggregate from the development E03 runner before protocol freeze. The already observed aggregate was a data-qualification summary made before any locked protocol or locked split was defined; it is excluded from the regenerated development receipt. A distinct locked split identity will be sealed before any locked evaluation.
- 08:14: Interrupted an overly broad GeoLift dependency installation, removed its exact transient `00LOCK-ggrepel` directory from the isolated R environment, and restarted pinned official GeoLift installation with required dependencies only.
- 08:19-08:28: Completed a four-chain Google Meridian development fit on the RTX 4090 Laptop GPU. The promoted fit used 250 adaptation, 250 burn-in, and 250 retained draws per chain; maximum R-hat was 1.03, minimum bulk ESS 137, and minimum tail ESS 341. Runtime telemetry recorded 5,143 MiB peak VRAM and 96% peak utilization.
- 08:29: Completed actual Meta GeoLift 2.7.5 qualification from commit `db34ea4299ff0e28515ebac502b78c076c93c905`, with pinned augsynth and MarketMatching commits. Market selection, power, single-cell inference, Multi-Cell inference, and the truth-excluding Python/R exchange all executed. Current upstream Multi-Cell rejected two treated geographies per cell inside `treated_table`; the pre-freeze executable design therefore uses one treated geography per cell while retaining two-location market-selection/power qualification.
- 08:30: Closed the development power analysis conservatively at 16 paired sequential worlds and 500,000 locked Criteo test rows. The latest complete quality receipt passed formatting, lint, strict typing, all tests, and the 80% branch-coverage floor.
- 08:31: Streamed the entire uncompressed Criteo payload without materializing it; recorded 3,248,115,221 bytes and SHA-256 `e4d7c710ca1f38e523309d0f8a0745d1b53e7392d51f20d1088b6cfeaef222ef` in the dataset manifest.
- 09:00: The final software gate passed Ruff formatting/lint, strict mypy across 38 source files, 55 tests, and 83.91% branch coverage. Independent Q1-Q7 audit passed every gate and confirmed that no locked artifact or E12 truth existed.

## Blocker ledger

- None currently. WSL's initial sandbox access denial was resolved via approved read-only inspection.
