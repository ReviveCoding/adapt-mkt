"""Write-once artifact primitive supporting safe protocol-v2 resume."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from adapt_mkt.io import atomic_write_json


def write_once_locked_json(
    path: Path, payload: dict[str, Any], protocol_identity: str
) -> dict[str, Any]:
    """Write a new artifact or return an existing same-identity artifact unchanged."""
    if path.exists():
        existing = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
        if existing.get("protocol_identity") != protocol_identity:
            raise RuntimeError(f"locked artifact identity mismatch: {path}")
        return existing
    if payload.get("protocol_identity") != protocol_identity:
        raise RuntimeError("new locked artifact payload identity mismatch")
    atomic_write_json(path, payload)
    return payload
