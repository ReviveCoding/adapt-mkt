from adapt_mkt.optimization.exact_dp import exact_budget_dp


def test_exact_dp_finds_dynamic_optimum() -> None:
    def reward(period: int, action: tuple[int, ...], previous: tuple[int, ...]) -> float:
        carry = 0.5 * previous[0] if period > 0 else 0.0
        return 2.0 * action[0] + action[1] + carry

    value, path = exact_budget_dp(periods=2, total_units=2, cells=2, reward=reward)
    assert value == 5.0
    assert path == [(2, 0), (0, 0)]
