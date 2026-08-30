"""Deterministic, namespaced seed derivation."""

from __future__ import annotations

import hashlib


def derive_seed(master_seed: int, namespace: str, index: int = 0) -> int:
    """Derive a stable unsigned 32-bit seed from a master seed and namespace."""
    material = f"adapt-mkt-v1:{master_seed}:{namespace}:{index}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big", signed=False)
