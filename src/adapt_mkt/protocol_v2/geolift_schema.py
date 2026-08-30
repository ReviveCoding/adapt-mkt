"""Explicit Python validation contract for observed-only GeoLift inference."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class GeoLiftCellResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cell_id: str
    treated_locations: list[str] = Field(min_length=1)
    treatment_start: int
    treatment_end: int
    lift_percentage: float
    incremental_y: float
    att: float
    p_value: float = Field(ge=0.0, le=1.0)
    confidence_level: float = Field(gt=0.0, lt=1.0)
    confidence_interval_lower: float
    confidence_interval_upper: float
    statistical_test_type: str
    significance_status: str
    prognostic_function: str
    warnings: list[str]
    fallback_status: str

    @model_validator(mode="after")
    def validate_ranges(self) -> GeoLiftCellResult:
        if self.treatment_end < self.treatment_start:
            raise ValueError("treatment_end precedes treatment_start")
        if self.confidence_interval_upper < self.confidence_interval_lower:
            raise ValueError("confidence interval bounds are reversed")
        return self


class GeoLiftInferenceContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str
    protocol_status: str
    protocol_identity: str
    actual_meta_geolift: bool
    package_name: str
    package_version: str
    package_commit: str
    inference_input_path: str
    inference_input_sha256: str
    truth_input_received: bool
    cells: list[GeoLiftCellResult] = Field(min_length=1)
    warnings: list[str]
    fallback_status: str

    @field_validator("inference_input_sha256", "protocol_identity")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("expected lowercase SHA-256 hex digest")
        return value

    @field_validator("package_commit")
    @classmethod
    def validate_commit(cls, value: str) -> str:
        if len(value) not in {40, 64} or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("expected lowercase commit hex digest")
        return value

    @model_validator(mode="after")
    def validate_boundary(self) -> GeoLiftInferenceContract:
        if self.schema_version != "2.0.0":
            raise ValueError("unsupported GeoLift inference schema")
        if not self.actual_meta_geolift or self.package_name != "GeoLift":
            raise ValueError("artifact is not actual Meta GeoLift evidence")
        if self.truth_input_received:
            raise ValueError("observed-only inference artifact received truth")
        identifiers = [cell.cell_id for cell in self.cells]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("cell identifiers must be unique")
        return self


def validate_geolift_artifact(path: Path) -> GeoLiftInferenceContract:
    """Load and validate a sealed GeoLift JSON artifact."""
    return GeoLiftInferenceContract.model_validate_json(path.read_text(encoding="utf-8"))
