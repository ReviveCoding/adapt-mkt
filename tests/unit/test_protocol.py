from pathlib import Path

from adapt_mkt.protocol import create_manifest, verify_manifest


def _scientific_tree(root: Path) -> None:
    for relative in (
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
        "src/example.py",
        "scripts/example.py",
        "r/example.R",
        "tests/example.py",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")


def test_freeze_manifest_detects_protected_change(tmp_path: Path) -> None:
    _scientific_tree(tmp_path)
    manifest = create_manifest(tmp_path, {"git": "abc"})
    assert verify_manifest(tmp_path, manifest).valid
    (tmp_path / "src/example.py").write_text("changed", encoding="utf-8")
    verification = verify_manifest(tmp_path, manifest)
    assert not verification.valid
    assert verification.changed == ("src/example.py",)
