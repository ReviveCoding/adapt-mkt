from __future__ import annotations

from pathlib import Path

import pytest

from adapt_mkt.io import stable_hash
from adapt_mkt.protocol_v2.freeze import verify_v2_manifest
from adapt_mkt.protocol_v2.locked_artifacts import write_once_locked_json


def test_locked_resume_never_overwrites_completed_unit(tmp_path: Path) -> None:
    identity = "a" * 64
    path = tmp_path / "unit.json"
    first = {"protocol_identity": identity, "value": 1}
    assert write_once_locked_json(path, first, identity) == first
    before = path.read_bytes()
    resumed = write_once_locked_json(path, {"protocol_identity": identity, "value": 999}, identity)
    assert resumed["value"] == 1
    assert path.read_bytes() == before


def test_locked_resume_rejects_identity_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "unit.json"
    write_once_locked_json(path, {"protocol_identity": "a" * 64}, "a" * 64)
    with pytest.raises(RuntimeError, match="identity mismatch"):
        write_once_locked_json(path, {"protocol_identity": "b" * 64}, "b" * 64)


def test_v2_manifest_detects_source_change(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    source.write_text("x = 1\n", encoding="utf-8")
    files = {"source.py": "unused"}
    metadata = {"freeze_tag": "protocol-freeze-v2"}
    payload = {"schema_version": "2.0.0", "files": files, "metadata": metadata}
    manifest = {**payload, "protocol_identity": stable_hash(payload)}
    result = verify_v2_manifest(tmp_path, manifest)
    assert not result.valid
    assert result.changed == ("source.py",)
