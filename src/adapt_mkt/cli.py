"""Command-line entry points for the phased research pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True, help="ADAPT-MKT reproducible research pipeline")


@app.command()
def version() -> None:
    """Print the package version."""
    from adapt_mkt import __version__

    typer.echo(__version__)


def _run_script(name: str, arguments: list[str] | None = None) -> None:
    command = [sys.executable, str(Path("scripts") / name), *(arguments or [])]
    completed = subprocess.run(command, check=False)
    if completed.returncode:
        raise typer.Exit(completed.returncode)


@app.command("status")
def status() -> None:
    """Print the resumable phase state."""
    typer.echo(json.dumps(json.loads(Path("RUN_STATE.json").read_text(encoding="utf-8")), indent=2))


@app.command("quality")
def quality() -> None:
    """Run the complete pre-freeze software quality gate."""
    _run_script("run_quality_gate.py")


@app.command("development-sequential")
def development_sequential() -> None:
    """Run development E01-E02 and E04-E09."""
    _run_script("run_sequential_development.py")


@app.command("development-uplift")
def development_uplift() -> None:
    """Run development-only randomized uplift engineering."""
    _run_script("run_uplift_development.py")


@app.command("power")
def power() -> None:
    """Derive pre-freeze sample sizes from development evidence."""
    _run_script("prefreeze_analysis.py")


@app.command("prefreeze-audit")
def prefreeze_audit() -> None:
    """Run independent Q1-Q7 freeze-candidate audit."""
    _run_script("prefreeze_audit.py")


@app.command("create-freeze")
def create_freeze() -> None:
    """Create the protected protocol manifest after audit."""
    _run_script("create_freeze_manifest.py")


@app.command("start-locked")
def start_locked() -> None:
    """Verify the immutable tag and write the locked-start receipt."""
    _run_script("start_locked_evaluation.py")


@app.command("locked-uplift")
def locked_uplift() -> None:
    """Run frozen Criteo Track A."""
    _run_script("run_locked_uplift.py")


@app.command("locked-sequential")
def locked_sequential() -> None:
    """Run frozen canonical E02/E04-E09."""
    _run_script("run_locked_sequential.py")


@app.command("locked-meridian")
def locked_meridian() -> None:
    """Run frozen actual static and rolling Meridian E10."""
    _run_script("run_locked_meridian.py")


@app.command("freeze-recommendation")
def recommendation() -> None:
    """Apply the frozen promotion rule before GeoLift truth generation."""
    _run_script("freeze_recommendation.py")


@app.command("prepare-geolift-e12")
def prepare_geolift_e12() -> None:
    """Prepare observed E12 panels and separately sealed truth."""
    _run_script("prepare_geolift_e12.py")


@app.command("gpu-preflight")
def gpu_preflight() -> None:
    """Run the synchronized JAX GPU qualification."""
    _run_script("gpu_preflight.py")


@app.command("development-meridian")
def development_meridian() -> None:
    """Run the qualified development Meridian fit."""
    _run_script(
        "run_meridian_fit.py",
        [
            "--output",
            "artifacts/development/E10_QUALIFICATION.json",
            "--chains",
            "4",
            "--adapt",
            "250",
            "--burnin",
            "250",
            "--keep",
            "250",
            "--max-tree-depth",
            "7",
            "--time-periods",
            "52",
        ],
    )


@app.command("development-geolift")
def development_geolift() -> None:
    """Run actual GeoLift E11 qualification in the isolated R environment."""
    rscript = os.environ.get(
        "ADAPT_MKT_RSCRIPT", "/home/bjw-0/.micromamba/envs/adapt-mkt-r/bin/Rscript"
    )
    completed = subprocess.run(
        [rscript, "r/run_e11.R", "artifacts/development/E11.json"], check=False
    )
    if completed.returncode:
        raise typer.Exit(completed.returncode)


@app.command("geolift-e12")
def geolift_e12() -> None:
    """Run observed-only actual GeoLift inference and truth scoring."""
    _run_script("run_geolift_e12.py")


@app.command("seal-results")
def seal_results() -> None:
    """Hash and seal all locked result artifacts."""
    _run_script("seal_locked_results.py")


@app.command("reports")
def reports() -> None:
    """Generate all final reports and figures from sealed artifacts."""
    _run_script("generate_reports.py")


@app.command("verify")
def verify() -> None:
    """Run the final independent result/report verifier."""
    _run_script("final_verify.py")


if __name__ == "__main__":
    app()
