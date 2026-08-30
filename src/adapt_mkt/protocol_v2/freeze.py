"""Protocol-v2 protected-tree manifest creation and verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adapt_mkt.io import sha256_file, stable_hash

ROOT_FILES = (
    "MASTER_PROMPT.md",
    "PROTOCOL_V2_FAILURE_ANALYSIS.md",
    "PROTOCOL_V2_CORRECTION_PLAN.md",
    "pyproject.toml",
    "uv.lock",
    "configs/protocol_v2/development.yaml",
    "configs/protocol_v2/compute.yaml",
    "configs/protocol_v2/locked_protocol_v2.yaml",
    "data/manifests/datasets.json",
    "docs/PROTOCOL_V2_STATISTICAL_ANALYSIS_PLAN.md",
)
TREES = ("src", "scripts", "r", "tests")
SUFFIXES = {".py", ".R", ".yaml", ".json"}


@dataclass(frozen=True)
class V2Verification:
    valid: bool
    missing: tuple[str, ...]
    changed: tuple[str, ...]
    protocol_identity: str


def protected_v2_paths(root: Path) -> list[Path]:
    paths = [root / relative for relative in ROOT_FILES]
    for tree in TREES:
        paths.extend(
            path for path in (root / tree).rglob("*") if path.is_file() and path.suffix in SUFFIXES
        )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "protocol-v2 protected files missing: "
            + ", ".join(path.relative_to(root).as_posix() for path in missing)
        )
    return sorted(set(paths), key=lambda path: path.relative_to(root).as_posix())


def create_v2_manifest(root: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    files = {
        path.relative_to(root).as_posix(): sha256_file(path) for path in protected_v2_paths(root)
    }
    identity_payload = {"schema_version": "2.0.0", "files": files, "metadata": metadata}
    return {**identity_payload, "protocol_identity": stable_hash(identity_payload)}


def verify_v2_manifest(root: Path, manifest: dict[str, Any]) -> V2Verification:
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("protocol-v2 freeze manifest files must be a mapping")
    missing: list[str] = []
    changed: list[str] = []
    for relative, expected in sorted(files.items()):
        path = root / str(relative)
        if not path.is_file():
            missing.append(str(relative))
        elif sha256_file(path) != expected:
            changed.append(str(relative))
    identity_payload = {
        "schema_version": manifest.get("schema_version"),
        "files": files,
        "metadata": manifest.get("metadata"),
    }
    identity = stable_hash(identity_payload)
    if identity != manifest.get("protocol_identity"):
        changed.append("<manifest-identity>")
    return V2Verification(not missing and not changed, tuple(missing), tuple(changed), identity)
