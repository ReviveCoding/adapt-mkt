"""Scientific protocol manifests and protected-tree verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adapt_mkt.io import sha256_file, stable_hash

PROTECTED_ROOT_FILES = (
    "MASTER_PROMPT.md",
    "pyproject.toml",
    "uv.lock",
    "Makefile",
    "FREEZE_CANDIDATE_REPORT.md",
    "configs/development.yaml",
    "configs/compute.yaml",
    "configs/locked_protocol.yaml",
    "data/manifests/datasets.json",
    "docs/DATA_LICENSES.md",
    "docs/STATISTICAL_ANALYSIS_PLAN.md",
)
PROTECTED_TREES = ("src", "scripts", "r", "tests")
PROTECTED_SUFFIXES = {".py", ".R", ".yaml", ".json"}


@dataclass(frozen=True)
class Verification:
    """Result of comparing the working tree with a frozen manifest."""

    valid: bool
    missing: tuple[str, ...]
    changed: tuple[str, ...]
    protocol_identity: str


def protected_paths(root: Path) -> list[Path]:
    """Return the complete deterministic protected scientific-file set."""
    paths = [root / relative for relative in PROTECTED_ROOT_FILES]
    for tree in PROTECTED_TREES:
        paths.extend(
            path
            for path in (root / tree).rglob("*")
            if path.is_file() and path.suffix in PROTECTED_SUFFIXES
        )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        rendered = ", ".join(str(path.relative_to(root)) for path in missing)
        raise FileNotFoundError(f"protected scientific files missing: {rendered}")
    return sorted(set(paths), key=lambda path: path.relative_to(root).as_posix())


def create_manifest(root: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Create an in-memory freeze manifest for the protected scientific tree."""
    files = {path.relative_to(root).as_posix(): sha256_file(path) for path in protected_paths(root)}
    identity_payload = {"schema_version": "1.0.0", "files": files, "metadata": metadata}
    return {**identity_payload, "protocol_identity": stable_hash(identity_payload)}


def verify_manifest(root: Path, manifest: dict[str, Any]) -> Verification:
    """Verify every frozen file without accepting added or substituted paths."""
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("freeze manifest files must be a mapping")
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
    expected_identity = str(manifest.get("protocol_identity", ""))
    if identity != expected_identity:
        changed.append("<manifest-identity>")
    return Verification(
        valid=not missing and not changed,
        missing=tuple(missing),
        changed=tuple(changed),
        protocol_identity=identity,
    )
