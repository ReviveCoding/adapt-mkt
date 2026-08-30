import numpy as np

from adapt_mkt.uplift.metrics import ipw_policy_value, qini_auuc


def test_ipw_policy_value_known_randomized_example() -> None:
    treatment = np.array([1, 0, 1, 0])
    outcome = np.array([1, 1, 0, 0])
    selected = np.array([True, False, True, False])
    assert ipw_policy_value(selected, treatment, outcome, 0.5) == 1.0


def test_qini_is_better_for_correct_ranking() -> None:
    treatment = np.tile([1, 0], 50)
    outcome = np.concatenate((np.tile([1, 0], 25), np.tile([0, 0], 25)))
    good_score = np.concatenate((np.ones(50), np.zeros(50)))
    bad_score = -good_score
    assert (
        qini_auuc(good_score, treatment, outcome)["qini"]
        > qini_auuc(bad_score, treatment, outcome)["qini"]
    )
