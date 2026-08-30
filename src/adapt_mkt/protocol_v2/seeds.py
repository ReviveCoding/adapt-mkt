"""Identity-derived seed namespaces for protocol v2."""

from __future__ import annotations

import hashlib


def derive_v2_seed(identity: str, namespace: str, index: int = 0) -> int:
    """Derive an unsigned 32-bit seed from a v2 identity and namespace."""
    if len(identity) != 64 or any(character not in "0123456789abcdef" for character in identity):
        raise ValueError("protocol-v2 identity must be a lowercase SHA-256 hex digest")
    if not namespace:
        raise ValueError("seed namespace must be non-empty")
    material = f"adapt-mkt-v2:{identity}:{namespace}:{index}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big", signed=False)
