"""Exact dynamic programming for tiny discretized qualification problems."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache


def exact_budget_dp(
    periods: int,
    total_units: int,
    cells: int,
    reward: Callable[[int, tuple[int, ...], tuple[int, ...]], float],
) -> tuple[float, list[tuple[int, ...]]]:
    """Solve a tiny integer-budget allocation problem exactly.

    ``reward(period, action, previous_action)`` may encode dynamic/churn state.
    The state includes remaining budget and previous action; this routine is a
    qualification oracle and is intentionally limited to small integers.
    """

    @cache
    def compositions(amount: int, width: int) -> tuple[tuple[int, ...], ...]:
        if width == 1:
            return ((amount,),)
        return tuple(
            (first, *rest)
            for first in range(amount + 1)
            for rest in compositions(amount - first, width - 1)
        )

    zero = tuple(0 for _ in range(cells))

    @cache
    def solve(
        period: int, remaining: int, previous: tuple[int, ...]
    ) -> tuple[float, tuple[tuple[int, ...], ...]]:
        if period == periods:
            return (0.0, ()) if remaining == 0 else (float("-inf"), ())
        best_value = float("-inf")
        best_path: tuple[tuple[int, ...], ...] = ()
        maximum = remaining
        minimum = 0 if period < periods - 1 else remaining
        for amount in range(minimum, maximum + 1):
            for action in compositions(amount, cells):
                future, path = solve(period + 1, remaining - amount, action)
                value = reward(period, action, previous) + future
                if value > best_value:
                    best_value, best_path = value, (action, *path)
        return best_value, best_path

    value, path = solve(0, total_units, zero)
    return value, list(path)
