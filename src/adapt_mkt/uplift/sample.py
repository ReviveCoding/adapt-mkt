"""Materialize deterministic Criteo samples for work outside the frozen protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from adapt_mkt.uplift.data import Split, UpliftBatch, _splitmix64, stream_criteo
from adapt_mkt.uplift.data import load_split as protocol_load_split


def _take(batch: UpliftBatch, indices: np.ndarray) -> UpliftBatch:
    return UpliftBatch(
        batch.features[indices],
        batch.treatment[indices],
        batch.conversion[indices],
        batch.visit[indices],
        batch.row_indices[indices],
    )


def _merge(left: UpliftBatch, right: UpliftBatch, selected: np.ndarray) -> UpliftBatch:
    boundary = len(left.row_indices)
    from_left = selected < boundary
    left_rows = selected[from_left]
    right_rows = selected[~from_left] - boundary

    def gather(left_array: np.ndarray, right_array: np.ndarray) -> np.ndarray:
        result = np.empty((len(selected), *left_array.shape[1:]), dtype=left_array.dtype)
        result[from_left] = left_array[left_rows]
        result[~from_left] = right_array[right_rows]
        return result

    return UpliftBatch(
        gather(left.features, right.features),
        gather(left.treatment, right.treatment),
        gather(left.conversion, right.conversion),
        gather(left.visit, right.visit),
        gather(left.row_indices, right.row_indices),
    )


def load_split(
    path: Path, split: Split, *, split_seed: int, maximum_rows: int | None = None
) -> UpliftBatch:
    """Return the protocol sample in key order, copying only retained rows on merge."""
    if maximum_rows is None:
        return protocol_load_split(path, split, split_seed=split_seed)
    if maximum_rows < 0:
        raise ValueError("maximum_rows must be nonnegative")

    kept: UpliftBatch | None = None
    kept_keys = np.empty(0, dtype=np.uint64)
    for batch in stream_criteo(path, split, split_seed=split_seed):
        keys = _splitmix64(batch.row_indices, split_seed ^ 0xA5A5A5A5)
        local = np.argpartition(keys, min(len(keys), maximum_rows) - 1)[:maximum_rows]
        keys = keys[local]
        if kept is None:
            kept, kept_keys = _take(batch, local), keys
            continue
        pool = np.concatenate((kept_keys, keys))
        selected = np.argpartition(pool, min(len(pool), maximum_rows) - 1)[:maximum_rows]
        # Right-hand positions refer to the batch-local selection. Map these to
        # source rows before gathering so discarded feature vectors are never copied.
        right = selected >= len(kept_keys)
        source = selected.copy()
        source[right] = len(kept_keys) + local[selected[right] - len(kept_keys)]
        kept, kept_keys = _merge(kept, batch, source), pool[selected]
    if kept is None:
        raise ValueError(f"no rows loaded for split {split}")
    return _take(kept, np.argsort(kept_keys, kind="stable"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path, help="New NPZ file")
    parser.add_argument("--split", choices=("train", "validation", "test", "all"), required=True)
    parser.add_argument("--split-seed", type=int, required=True)
    parser.add_argument("--maximum-rows", type=int)
    args = parser.parse_args()
    batch = load_split(
        args.csv, args.split, split_seed=args.split_seed, maximum_rows=args.maximum_rows
    )
    with args.output.open("xb") as f:
        np.savez(
            f,
            features=batch.features,
            treatment=batch.treatment,
            conversion=batch.conversion,
            visit=batch.visit,
            row_indices=batch.row_indices,
        )


if __name__ == "__main__":
    main()
