from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from adapt_mkt.protocol_v2.geolift_schema import GeoLiftInferenceContract


def valid_payload() -> dict[str, object]:
    return {
        "schema_version": "2.0.0",
        "protocol_status": "DEVELOPMENT_ONLY_OBSERVED_INFERENCE_SEALED",
        "protocol_identity": "2" * 64,
        "actual_meta_geolift": True,
        "package_name": "GeoLift",
        "package_version": "2.7.5",
        "package_commit": "d" * 40,
        "inference_input_path": "artifacts/protocol_v2/development/panel.csv",
        "inference_input_sha256": "a" * 64,
        "truth_input_received": False,
        "cells": [
            {
                "cell_id": "cell_1",
                "treated_locations": ["chicago"],
                "treatment_start": 91,
                "treatment_end": 105,
                "lift_percentage": 10.5,
                "incremental_y": 4680.65,
                "att": 312.0,
                "p_value": 0.06,
                "confidence_level": 0.95,
                "confidence_interval_lower": -1003.68,
                "confidence_interval_upper": 34795.55,
                "statistical_test_type": "Positive",
                "significance_status": "not_significant",
                "prognostic_function": "none",
                "warnings": [],
                "fallback_status": "none",
            }
        ],
        "warnings": [],
        "fallback_status": "none",
    }


def test_representative_structured_geolift_contract() -> None:
    result = GeoLiftInferenceContract.model_validate(valid_payload())
    assert result.cells[0].att == 312.0
    assert not result.truth_input_received


def test_truth_boundary_and_extra_fields_are_rejected() -> None:
    payload = valid_payload()
    payload["truth_input_received"] = True
    with pytest.raises(ValidationError, match="received truth"):
        GeoLiftInferenceContract.model_validate(payload)
    extra = deepcopy(valid_payload())
    extra["truth"] = {"effect": 1.0}
    with pytest.raises(ValidationError, match="Extra inputs"):
        GeoLiftInferenceContract.model_validate(extra)


def test_reversed_confidence_interval_is_rejected() -> None:
    payload = valid_payload()
    cells = payload["cells"]
    assert isinstance(cells, list) and isinstance(cells[0], dict)
    cells[0]["confidence_interval_lower"] = 10.0
    cells[0]["confidence_interval_upper"] = -10.0
    with pytest.raises(ValidationError, match="reversed"):
        GeoLiftInferenceContract.model_validate(payload)
