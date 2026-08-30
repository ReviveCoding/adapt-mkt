import sys
from pathlib import Path

import pytest

from adapt_mkt.geolift.subprocess import run_rscript
from adapt_mkt.io import atomic_write_text, sha256_file


def test_atomic_write_text_replaces_content(tmp_path: Path) -> None:
    path = tmp_path / "receipt.txt"
    first = atomic_write_text(path, "first\n")
    second = atomic_write_text(path, "second\n")
    assert first != second
    assert second == sha256_file(path)
    assert path.read_text(encoding="utf-8") == "second\n"


def test_r_boundary_receipts_failure(tmp_path: Path) -> None:
    log = tmp_path / "r.log"
    with pytest.raises(RuntimeError, match="exit"):
        run_rscript(
            Path(sys.executable),
            Path("script.R"),
            [],
            log,
            cwd=tmp_path,
        )
