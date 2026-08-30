from pathlib import Path

from adapt_mkt.meridian_baseline.integration import detect_schema, load_official_sample


def test_official_meridian_schema_auto_detection() -> None:
    path = Path("data/raw/meridian_geo_all_channels.csv")
    schema = detect_schema(path)
    assert schema.channels == tuple(f"Channel{i}" for i in range(5))
    input_data, _ = load_official_sample(path)
    assert input_data.kpi.sizes == {"geo": 40, "time": 156}
