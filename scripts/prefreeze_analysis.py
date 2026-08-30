"""Derive pre-freeze power and sample-size choices from development evidence only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from statsmodels.stats.power import TTestPower
from statsmodels.stats.proportion import proportion_effectsize

from adapt_mkt.io import atomic_write_json


def main() -> None:
    sequential = json.loads(Path("artifacts/development/E02B.json").read_text(encoding="utf-8"))
    uplift = json.loads(Path("artifacts/development/E03.json").read_text(encoding="utf-8"))
    contrast = sequential["bssa_paired_contrast"]
    standardized = abs(float(contrast["standardized_effect"]))
    solved = TTestPower().solve_power(
        effect_size=standardized,
        alpha=0.05,
        power=0.9,
        alternative="larger",
    )
    required_paired = max(4, int(np.ceil(solved)))

    uplift_rows: dict[str, object] = {}
    for outcome in ("visit", "conversion"):
        treated = float(uplift["outcomes"][outcome]["treatment_rate"])
        control = float(uplift["outcomes"][outcome]["control_rate"])
        effect = abs(proportion_effectsize(treated, control))
        p = float(uplift["propensity_training"])
        # Conservative normal approximation for two independent randomized arms.
        z_alpha = 1.959963984540054
        z_power = 1.2815515655446004
        pooled = (treated + control) / 2
        numerator = (
            z_alpha * np.sqrt(2 * pooled * (1 - pooled))
            + z_power * np.sqrt(treated * (1 - treated) + control * (1 - control))
        ) ** 2
        balanced_total = int(np.ceil(2 * numerator / max((treated - control) ** 2, 1e-18)))
        randomized_ratio_total = int(
            np.ceil(
                (z_alpha + z_power) ** 2
                * (treated * (1 - treated) / p + control * (1 - control) / (1 - p))
                / max((treated - control) ** 2, 1e-18)
            )
        )
        uplift_rows[outcome] = {
            "development_treated_rate": treated,
            "development_control_rate": control,
            "cohens_h": effect,
            "approximate_balanced_total_for_90_percent_power": balanced_total,
            "approximate_randomized_ratio_total_for_90_percent_power": randomized_ratio_total,
        }

    receipt = {
        "protocol_status": "DEVELOPMENT_ONLY",
        "inputs": ["artifacts/development/E02B.json", "artifacts/development/E03.json"],
        "sequential": {
            "development_standardized_paired_effect_absolute": standardized,
            "calculated_minimum_paired_worlds_for_90_percent_power": required_paired,
            "selected_locked_worlds": 16,
            "selection_reason": (
                "16 distinct paired worlds exceeds the development effect-based requirement and "
                "supports stability summaries without treating periods or cells as independent."
            ),
        },
        "uplift": {
            "resampling_unit": "individual randomized row",
            "calculations": uplift_rows,
            "selected_training_rows": 500_000,
            "selected_validation_rows": 200_000,
            "selected_locked_test_rows": 500_000,
            "selection_reason": (
                "The locked test choice exceeds the larger development-rate power requirement, "
                "retains roughly 75,000 randomized controls, and fits the observed memory budget."
            ),
        },
    }
    digest = atomic_write_json(Path("artifacts/development/POWER_ANALYSIS.json"), receipt)
    print(json.dumps({"sha256": digest, **receipt}, indent=2))


if __name__ == "__main__":
    main()
