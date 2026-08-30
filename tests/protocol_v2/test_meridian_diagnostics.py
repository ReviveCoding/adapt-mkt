from __future__ import annotations

import numpy as np

from adapt_mkt.protocol_v2.meridian_diagnostics import evaluate_meridian_diagnostics


def evaluate(**overrides: object):  # type: ignore[no-untyped-def]
    values = {
        "posterior_completed": True,
        "chains": 4,
        "draws_per_chain": 250,
        "r_hat_values": [1.01, 1.02],
        "ess_bulk_values": [180.0, 150.0],
        "ess_tail_values": [160.0, 140.0],
        "max_r_hat_threshold": 1.05,
        "min_ess_threshold": 100.0,
    }
    values.update(overrides)
    return evaluate_meridian_diagnostics(**values)  # type: ignore[arg-type]


def test_promotable_requires_complete_finite_multichain_posterior() -> None:
    decision = evaluate()
    assert decision.promotable
    assert decision.status == "promotable"


def test_null_rhat_is_diagnostic_not_available_without_crash() -> None:
    decision = evaluate(r_hat_values=[np.nan, np.nan])
    assert not decision.promotable
    assert decision.status == "diagnostic_not_available"
    assert "diagnostic_not_available:r_hat" in decision.reasons
    assert decision.max_r_hat is None


def test_prior_success_cannot_substitute_for_posterior() -> None:
    decision = evaluate(posterior_completed=False, chains=0, draws_per_chain=0)
    assert not decision.promotable
    assert "sample_posterior_not_completed" in decision.reasons


def test_all_nonpromotion_reasons_are_preserved() -> None:
    decision = evaluate(
        chains=1,
        r_hat_values=[1.2],
        ess_bulk_values=[20.0],
        ess_tail_values=[],
    )
    assert set(decision.reasons) == {
        "fewer_than_two_posterior_chains",
        "r_hat_threshold_failed",
        "ess_bulk_threshold_failed",
        "diagnostic_not_available:ess_tail",
    }
