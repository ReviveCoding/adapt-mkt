"""Deterministic memory-aware Criteo v2.1 ingestion."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.csv as pacsv

FEATURES = tuple(f"f{i}" for i in range(12))
REQUIRED_COLUMNS = (*FEATURES, "treatment", "conversion", "visit", "exposure")
Split = Literal["train", "validation", "test", "all"]


@dataclass(frozen=True)
class UpliftBatch:
    features: np.ndarray
    treatment: np.ndarray
    conversion: np.ndarray
    visit: np.ndarray
    row_indices: np.ndarray


def _splitmix64(indices: np.ndarray, seed: int) -> np.ndarray:
    """Fast deterministic SplitMix64 keys independent of batch size and file chunks."""
    values = indices.astype(np.uint64) ^ np.uint64(seed)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def _split_code(indices: np.ndarray, seed: int) -> np.ndarray:
    return (_splitmix64(indices, seed) % np.uint64(100)).astype(np.uint8)


def stream_criteo(
    path: Path,
    split: Split,
    *,
    split_seed: int,
    block_size: int = 64 * 1024 * 1024,
) -> Iterator[UpliftBatch]:
    """Stream strict 70/15/15 row-hash splits from the gzip CSV."""
    reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=block_size))
    offset = 0
    for record in reader:
        names = tuple(record.schema.names)
        missing = set(REQUIRED_COLUMNS).difference(names)
        if missing:
            raise ValueError(f"Criteo schema missing columns: {sorted(missing)}")
        length = record.num_rows
        indices = np.arange(offset, offset + length, dtype=np.uint64)
        codes = _split_code(indices, split_seed)
        if split == "all":
            mask = np.ones(length, dtype=bool)
        elif split == "train":
            mask = codes < 70
        elif split == "validation":
            mask = (codes >= 70) & (codes < 85)
        else:
            mask = codes >= 85
        offset += length
        if not np.any(mask):
            continue
        features = np.column_stack(
            [record.column(name).to_numpy(zero_copy_only=False) for name in FEATURES]
        ).astype(np.float32, copy=False)
        yield UpliftBatch(
            features=features[mask],
            treatment=record.column("treatment")
            .to_numpy(zero_copy_only=False)[mask]
            .astype(np.int8),
            conversion=record.column("conversion")
            .to_numpy(zero_copy_only=False)[mask]
            .astype(np.int8),
            visit=record.column("visit").to_numpy(zero_copy_only=False)[mask].astype(np.int8),
            row_indices=indices[mask],
        )


def load_split(
    path: Path,
    split: Split,
    *,
    split_seed: int,
    maximum_rows: int | None = None,
) -> UpliftBatch:
    """Collect an order-independent deterministic bottom-k sample of a split."""
    batches: list[tuple[np.ndarray, UpliftBatch]] = []
    sample_seed = split_seed ^ 0xA5A5A5A5
    for batch in stream_criteo(path, split, split_seed=split_seed):
        if maximum_rows is not None:
            keys = _splitmix64(batch.row_indices, sample_seed)
            take = min(batch.features.shape[0], maximum_rows)
            selected = np.argpartition(keys, take - 1)[:take]
            batch = UpliftBatch(
                batch.features[selected],
                batch.treatment[selected],
                batch.conversion[selected],
                batch.visit[selected],
                batch.row_indices[selected],
            )
            keys = keys[selected]
        else:
            keys = batch.row_indices.astype(np.uint64)
        batches.append((keys, batch))
        if maximum_rows is not None and len(batches) > 1:
            all_keys = np.concatenate([item[0] for item in batches])
            take = min(maximum_rows, all_keys.size)
            selected = np.argpartition(all_keys, take - 1)[:take]
            left, right = batches[0][1], batches[1][1]
            boundary = left.features.shape[0]
            from_left = selected < boundary
            left_rows = selected[from_left]
            right_rows = selected[~from_left] - boundary

            def gather(left_array: np.ndarray, right_array: np.ndarray) -> np.ndarray:
                result = np.empty((len(selected), *left_array.shape[1:]), dtype=left_array.dtype)
                result[from_left] = left_array[left_rows]
                result[~from_left] = right_array[right_rows]
                return result

            merged = UpliftBatch(
                gather(left.features, right.features),
                gather(left.treatment, right.treatment),
                gather(left.conversion, right.conversion),
                gather(left.visit, right.visit),
                gather(left.row_indices, right.row_indices),
            )
            batches = [(all_keys[selected], merged)]
    if not batches:
        raise ValueError(f"no rows loaded for split {split}")
    keys = np.concatenate([item[0] for item in batches])
    order = np.argsort(keys, kind="stable")
    return UpliftBatch(
        features=np.concatenate([item[1].features for item in batches])[order],
        treatment=np.concatenate([item[1].treatment for item in batches])[order],
        conversion=np.concatenate([item[1].conversion for item in batches])[order],
        visit=np.concatenate([item[1].visit for item in batches])[order],
        row_indices=np.concatenate([item[1].row_indices for item in batches])[order],
    )
