from pathlib import Path

from adapt_mkt.io import sha256_file
from adapt_mkt.uplift.data import FEATURES, load_split


def test_criteo_official_identity_and_streaming_schema() -> None:
    path = Path("data/raw/criteo-uplift-v2.1.csv.gz")
    assert sha256_file(path) == "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
    batch = load_split(path, "train", split_seed=3101, maximum_rows=100)
    assert batch.features.shape == (100, len(FEATURES))
    assert set(batch.treatment).issubset({0, 1})
    assert set(batch.treatment) == {0, 1}
    assert set(batch.visit).issubset({0, 1})
    assert set(batch.conversion).issubset({0, 1})
