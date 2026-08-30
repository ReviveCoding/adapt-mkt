from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from adapt_mkt import cli

runner = CliRunner()


@pytest.mark.parametrize(
    ("command", "script"),
    [
        ("quality", "run_quality_gate.py"),
        ("development-sequential", "run_sequential_development.py"),
        ("development-uplift", "run_uplift_development.py"),
        ("power", "prefreeze_analysis.py"),
        ("prefreeze-audit", "prefreeze_audit.py"),
        ("create-freeze", "create_freeze_manifest.py"),
        ("start-locked", "start_locked_evaluation.py"),
        ("locked-uplift", "run_locked_uplift.py"),
        ("locked-sequential", "run_locked_sequential.py"),
        ("locked-meridian", "run_locked_meridian.py"),
        ("freeze-recommendation", "freeze_recommendation.py"),
        ("prepare-geolift-e12", "prepare_geolift_e12.py"),
        ("gpu-preflight", "gpu_preflight.py"),
        ("geolift-e12", "run_geolift_e12.py"),
        ("seal-results", "seal_locked_results.py"),
        ("reports", "generate_reports.py"),
        ("verify", "final_verify.py"),
    ],
)
def test_script_commands(monkeypatch: pytest.MonkeyPatch, command: str, script: str) -> None:
    called: list[tuple[str, list[str] | None]] = []
    monkeypatch.setattr(
        cli, "_run_script", lambda name, arguments=None: called.append((name, arguments))
    )
    result = runner.invoke(cli.app, [command])
    assert result.exit_code == 0
    assert called == [(script, None)]


def test_version_and_status(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    Path("RUN_STATE.json").write_text(json.dumps({"phase": "development"}), encoding="utf-8")
    assert runner.invoke(cli.app, ["version"]).exit_code == 0
    status = runner.invoke(cli.app, ["status"])
    assert status.exit_code == 0
    assert "development" in status.stdout


def test_run_script_propagates_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=7)
    )
    with pytest.raises(cli.typer.Exit) as caught:
        cli._run_script("failure.py")
    assert caught.value.exit_code == 7


def test_development_meridian_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[tuple[str, list[str] | None]] = []
    monkeypatch.setattr(
        cli, "_run_script", lambda name, arguments=None: called.append((name, arguments))
    )
    result = runner.invoke(cli.app, ["development-meridian"])
    assert result.exit_code == 0
    assert called[0][0] == "run_meridian_fit.py"
    assert called[0][1] is not None and "--chains" in called[0][1]


def test_development_geolift_success_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0)
    )
    assert runner.invoke(cli.app, ["development-geolift"]).exit_code == 0
    monkeypatch.setattr(
        cli.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=3)
    )
    assert runner.invoke(cli.app, ["development-geolift"]).exit_code == 3
