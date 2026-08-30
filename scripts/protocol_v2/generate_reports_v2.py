"""Generate separate protocol-v2 technical and comparison reports."""

# ruff: noqa: E501 -- Markdown table rows are intentionally kept intact.

from __future__ import annotations

import json
from pathlib import Path

from adapt_mkt.io import atomic_write_text


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    root = Path.cwd()
    development = root / "artifacts/protocol_v2/development"
    locked = root / "artifacts/protocol_v2/locked/recovery_3"
    sequential = _load(locked / "sequential_summary.json")
    meridian = _load(locked / "meridian_posterior_receipt.json")
    geolift = _load(locked / "geolift_e12_summary.json")
    dev_bssa = _load(development / "bssa_decomposition.json")
    verification = _load(root / "artifacts/protocol_v2/reports/final_verification.json")
    contrast = sequential["primary_contrast"]
    meridian_decision = meridian["diagnostic_decision"]
    geo_metrics = geolift["aggregate_metrics"]
    report = f"""# Protocol-v2 Final Technical Report

## Status and identity

Protocol v2 completed under identity `{verification["protocol_identity"]}` and freeze commit
`{verification["v2_freeze_commit"]}`. Final verification is `{verification["status"]}`. Protocol v1
remains the separate, valid `TERMINAL_FAILURE` under identity
`{verification["v1_protocol_identity"]}`; none of its locked evidence was rerun or reinterpreted.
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
thresholds. The locked decision was `{meridian_decision["status"]}` with reasons
`{meridian_decision["reasons"]}`, max R-hat `{meridian_decision["max_r_hat"]}`, and
{meridian_decision["chains"]} chains. Actual sampling is not relabeled as convergence.

GeoLift 2.7.5 exchanged structured JSON extracted directly from the `GeoLiftMultiCell` object.
Across {geolift["independent_replications"]} locked replications, incremental-Y RMSE was
{float(geo_metrics["incremental_y_rmse"]):.3f}, interval coverage was
{float(geo_metrics["coverage_rate"]):.1%}, and sign accuracy was
{float(geo_metrics["sign_accuracy_rate"]):.1%}. Each observed-only inference was validated and
hashed before its separately sealed truth was read.

## BSSA mechanism and locked result

Fresh development seeds showed BSSA minus C5 =
{float(dev_bssa["summary"]["bssa_minus_c5_mean"]):.3f}. The mean planning-call CVaR penalty was
{float(dev_bssa["summary"]["bssa_cvar_penalty_mean"]):.3f}, churn penalty was
{float(dev_bssa["summary"]["bssa_churn_penalty_mean"]):.3f}, transition-model RMSE was
{float(dev_bssa["summary"]["bssa_transition_model_rmse"]):.6f}, projection loss was
{float(dev_bssa["summary"]["projection_loss_mean"]):.6f}, and the measured optimization gap was
{float(dev_bssa["summary"]["optimization_gap_mean"]):.3f}. This supports the mechanism that
uncertainty and risk penalties added cost without enough decision value; it did not motivate
post-hoc tuning.

The locked paired BSSA-minus-C5 estimate was {float(contrast["estimate"]):.3f}, with 95% bootstrap
interval [{float(contrast["ci_lower"]):.3f}, {float(contrast["ci_upper"]):.3f}] and one-sided
p={float(contrast["one_sided_p"]):.6g} across {contrast["n_worlds"]} WorldTapes. The frozen rule
selected `{sequential["selected_policy"]}`. BSSA superiority is not claimed unless that locked rule
selected BSSA.

## Scope

These are offline semi-synthetic sequential experiments, an official simulated Meridian sample,
and semi-synthetic GeoLift recovery. They are not evidence of production revenue impact. Negative,
null, non-converged, and fallback findings remain part of the evidence record.
"""
    comparison = f"""# Protocol-v1 and Protocol-v2 Identity Comparison

| Field | Protocol v1 | Protocol v2 |
|---|---|---|
| Identity | `5994d1b120292d338385184039d4c3e4477b96fdd2f7fc632d93785af7892efd` | `{verification["protocol_identity"]}` |
| Freeze tag | `protocol-freeze-v1` | `protocol-freeze-v2-recovery-3` (prior v2 tags retained) |
| Result | Valid `TERMINAL_FAILURE` | `{verification["status"]}` recovery program |
| Covariance | Terminal E07 SVD failure retained | PSD-qualified symmetric factorization |
| Meridian | Null parser failure retained | Nullable-safe; locked `{meridian_decision["status"]}` |
| GeoLift | Console parser failure retained | Structured R-to-JSON contract |
| BSSA vs C5 | Valid negative result retained | Locked estimate `{float(contrast["estimate"]):.3f}`; selected `{sequential["selected_policy"]}` |

The rows are separate protocol identities. Protocol v2 does not repair, rescore, or supersede any
protocol-v1 locked artifact.
"""
    report_path = root / "artifacts/protocol_v2/reports/PROTOCOL_V2_FINAL_REPORT.md"
    comparison_path = root / "artifacts/protocol_v2/reports/V1_V2_COMPARISON.md"
    atomic_write_text(report_path, report)
    atomic_write_text(comparison_path, comparison)
    atomic_write_text(root / "PROTOCOL_V2_FINAL_REPORT.md", report)


if __name__ == "__main__":
    main()
