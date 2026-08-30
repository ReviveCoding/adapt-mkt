"""Deterministic bounded-simplex projection and action validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ActionConstraints:
    """Per-cell and aggregate spend constraints for one decision period."""

    lower: FloatArray
    upper: FloatArray
    period_cap: float
    remaining_budget: float
    equality: bool = True

    @property
    def target(self) -> float:
        return float(min(self.period_cap, self.remaining_budget))


def project_bounded_simplex(
    proposal: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    target: float,
    *,
    equality: bool = True,
    tolerance: float = 1e-9,
) -> FloatArray:
    """Euclidean projection onto box bounds and an equality/inequality simplex.

    The equality solution is ``clip(proposal - lambda, lower, upper)`` with a
    deterministic bisection for ``lambda``. For inequality projection, a feasible
    clipped proposal is returned unchanged when its sum does not exceed ``target``.
    """
    proposal = np.asarray(proposal, dtype=np.float64)
    lower = np.broadcast_to(np.asarray(lower, dtype=np.float64), proposal.shape).copy()
    upper = np.broadcast_to(np.asarray(upper, dtype=np.float64), proposal.shape).copy()
    if np.any(~np.isfinite(proposal)) or np.any(lower < 0) or np.any(upper < lower):
        raise ValueError("invalid proposal or bounds")
    minimum, maximum = float(lower.sum()), float(upper.sum())
    if target < minimum - tolerance or (equality and target > maximum + tolerance):
        raise ValueError("target is infeasible under bounds")
    target = min(float(target), maximum)
    clipped = np.clip(proposal, lower, upper)
    if not equality and float(clipped.sum()) <= target + tolerance:
        return clipped
    lo = float(np.min(proposal - upper))
    hi = float(np.max(proposal - lower))
    for _ in range(100):
        midpoint = (lo + hi) / 2.0
        allocated = np.clip(proposal - midpoint, lower, upper)
        if float(allocated.sum()) > target:
            lo = midpoint
        else:
            hi = midpoint
    result = np.clip(proposal - (lo + hi) / 2.0, lower, upper)
    residual = target - float(result.sum())
    if abs(residual) > tolerance:
        free = np.flatnonzero((result > lower + tolerance) & (result < upper - tolerance))
        if free.size:
            result.flat[int(free[0])] += residual
    return result


def validate_action(
    action: FloatArray, constraints: ActionConstraints, tolerance: float = 1e-7
) -> None:
    """Raise when an action violates box or aggregate constraints."""
    action = np.asarray(action, dtype=np.float64)
    if action.shape != constraints.lower.shape:
        raise ValueError("action shape does not match constraints")
    if np.any(~np.isfinite(action)):
        raise ValueError("action contains NaN or Inf")
    if np.any(action < constraints.lower - tolerance) or np.any(
        action > constraints.upper + tolerance
    ):
        raise ValueError("action violates cell bounds")
    total = float(action.sum())
    if total > constraints.target + tolerance:
        raise ValueError("action exceeds period or remaining-budget cap")
    if constraints.equality and abs(total - constraints.target) > tolerance:
        raise ValueError("fixed-budget action does not spend the required amount")
