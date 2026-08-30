"""Nullable-safe Meridian posterior diagnostic qualification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MeridianDiagnosticDecision:
    status: str
    promotable: bool
    posterior_completed: bool
    chains: int
    draws_per_chain: int
    max_r_hat: float | None
    min_ess_bulk: float | None
    min_ess_tail: float | None
    finite_r_hat_count: int
    unavailable_r_hat_count: int
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "promotable": self.promotable,
            "posterior_completed": self.posterior_completed,
            "chains": self.chains,
            "draws_per_chain": self.draws_per_chain,
            "max_r_hat": self.max_r_hat,
            "min_ess_bulk": self.min_ess_bulk,
            "min_ess_tail": self.min_ess_tail,
            "finite_r_hat_count": self.finite_r_hat_count,
            "unavailable_r_hat_count": self.unavailable_r_hat_count,
            "reasons": list(self.reasons),
        }


def _finite(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return np.asarray(array[np.isfinite(array)], dtype=np.float64)


def evaluate_meridian_diagnostics(
    *,
    posterior_completed: bool,
    chains: int,
    draws_per_chain: int,
    r_hat_values: Any,
    ess_bulk_values: Any,
    ess_tail_values: Any,
    max_r_hat_threshold: float,
    min_ess_threshold: float,
) -> MeridianDiagnosticDecision:
    """Apply the complete frozen promotion predicate and retain every failure reason."""
    raw_rhat = np.asarray(r_hat_values, dtype=np.float64).reshape(-1)
    rhat = _finite(raw_rhat)
    bulk = _finite(ess_bulk_values)
    tail = _finite(ess_tail_values)
    max_rhat = float(np.max(rhat)) if rhat.size else None
    min_bulk = float(np.min(bulk)) if bulk.size else None
    min_tail = float(np.min(tail)) if tail.size else None
    reasons: list[str] = []
    if not posterior_completed:
        reasons.append("sample_posterior_not_completed")
    if chains < 2:
        reasons.append("fewer_than_two_posterior_chains")
    if max_rhat is None:
        reasons.append("diagnostic_not_available:r_hat")
    elif max_rhat > max_r_hat_threshold:
        reasons.append("r_hat_threshold_failed")
    if min_bulk is None:
        reasons.append("diagnostic_not_available:ess_bulk")
    elif min_bulk < min_ess_threshold:
        reasons.append("ess_bulk_threshold_failed")
    if min_tail is None:
        reasons.append("diagnostic_not_available:ess_tail")
    elif min_tail < min_ess_threshold:
        reasons.append("ess_tail_threshold_failed")
    promotable = not reasons
    status = (
        "promotable"
        if promotable
        else (
            "diagnostic_not_available"
            if any("diagnostic_not_available" in reason for reason in reasons)
            else "non_promotable"
        )
    )
    return MeridianDiagnosticDecision(
        status=status,
        promotable=promotable,
        posterior_completed=posterior_completed,
        chains=chains,
        draws_per_chain=draws_per_chain,
        max_r_hat=max_rhat,
        min_ess_bulk=min_bulk,
        min_ess_tail=min_tail,
        finite_r_hat_count=int(rhat.size),
        unavailable_r_hat_count=int(raw_rhat.size - rhat.size),
        reasons=tuple(reasons),
    )
