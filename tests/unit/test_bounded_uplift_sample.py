from pathlib import Path

import numpy as np
import pytest

from adapt_mkt.uplift import data, sample


def test_multiple_batches_preserve_protocol_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv = tmp_path / "criteo.csv"
    csv.write_text(
        ",".join(data.REQUIRED_COLUMNS)
        + "\n"
        + "\n".join(",".join(str(i * 12 + j) for j in range(12)) + ",1,0,1,1" for i in range(150))
    )
    stream = data.stream_criteo

    def small_batches(path: Path, split: data.Split, *, split_seed: int):
        return stream(path, split, split_seed=split_seed, block_size=1024)

    monkeypatch.setattr(data, "stream_criteo", small_batches)
    monkeypatch.setattr(sample, "stream_criteo", small_batches)
    for limit in (0, 1, 7, 39, 1000, None):
        expected = data.load_split(csv, "all", split_seed=3101, maximum_rows=limit)
        actual = sample.load_split(csv, "all", split_seed=3101, maximum_rows=limit)
        for key in ("features", "treatment", "conversion", "visit", "row_indices"):
            np.testing.assert_array_equal(getattr(expected, key), getattr(actual, key), strict=True)
