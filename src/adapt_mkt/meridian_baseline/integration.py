"""Version-qualified loading of official Meridian geo sample data."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

os.environ.setdefault("MERIDIAN_BACKEND", "jax")


@dataclass(frozen=True)
class MeridianSchema:
    channels: tuple[str, ...]
    media_columns: tuple[str, ...]
    spend_columns: tuple[str, ...]
    controls: tuple[str, ...]
    organic_media: tuple[str, ...]
    non_media_treatments: tuple[str, ...]


def detect_schema(path: Path) -> MeridianSchema:
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    media_by_channel: dict[str, str] = {}
    spend_by_channel: dict[str, str] = {}
    for column in columns:
        media_match = re.fullmatch(r"(.+)_impression", column)
        spend_match = re.fullmatch(r"(.+)_spend", column)
        if media_match and not column.lower().startswith("organic_"):
            media_by_channel[media_match.group(1)] = column
        if spend_match:
            spend_by_channel[spend_match.group(1)] = column
    channels = tuple(sorted(set(media_by_channel).intersection(spend_by_channel)))
    if not channels:
        raise ValueError("no paired paid-media exposure/spend channels detected")
    controls = tuple(column for column in columns if column.endswith("_control"))
    organic = tuple(column for column in columns if column.lower().startswith("organic_"))
    non_media = tuple(
        column for column in columns if column.lower() in {"promo", "price", "discount"}
    )
    return MeridianSchema(
        channels=channels,
        media_columns=tuple(media_by_channel[channel] for channel in channels),
        spend_columns=tuple(spend_by_channel[channel] for channel in channels),
        controls=controls,
        organic_media=organic,
        non_media_treatments=non_media,
    )


def load_official_sample(path: Path):  # type: ignore[no-untyped-def]
    """Load official data through the real Meridian `CsvDataLoader`."""
    from meridian.data import load

    schema = detect_schema(path)
    coordinates = load.CoordToColumns(
        time="time",
        geo="geo",
        kpi="conversions",
        controls=schema.controls,
        revenue_per_kpi="revenue_per_conversion",
        population="population",
        media=schema.media_columns,
        media_spend=schema.spend_columns,
        organic_media=schema.organic_media,
        non_media_treatments=schema.non_media_treatments,
    )
    channel_map = dict(zip(schema.media_columns, schema.channels, strict=True))
    spend_map = dict(zip(schema.spend_columns, schema.channels, strict=True))
    loader = load.CsvDataLoader(
        csv_path=str(path),
        coord_to_columns=coordinates,
        kpi_type="non_revenue",
        media_to_channel=channel_map,
        media_spend_to_channel=spend_map,
    )
    return loader.load(), schema
