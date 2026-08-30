"""Execute frozen static and rolling actual-Meridian fits with immutable prefixes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from adapt_mkt.io import atomic_write_json, sha256_file
from adapt_mkt.protocol import verify_manifest


def main() -> None:
    root = Path.cwd()
    manifest_path = root / "artifacts/freeze/freeze_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verification = verify_manifest(root, manifest)
    if not verification.valid:
        raise RuntimeError(f"protected protocol changed: {verification}")
    start = json.loads(
        (root / "artifacts/locked/locked_start_receipt.json").read_text(encoding="utf-8")
    )
    if start.get("protocol_identity") != verification.protocol_identity:
        raise RuntimeError("locked start receipt identity mismatch")
    config = yaml.safe_load((root / "configs/locked_protocol.yaml").read_text(encoding="utf-8"))
    fit = config["meridian"]
    runs = [("static_full", None)] + [
        (f"rolling_prefix_{periods}", int(periods)) for periods in fit["rolling_prefix_periods"]
    ]
    started = time.perf_counter()
    artifacts: list[dict[str, object]] = []
    environment = os.environ.copy()
    environment["MERIDIAN_BACKEND"] = "jax"
    environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    for index, (label, periods) in enumerate(runs):
        output = root / f"artifacts/locked/E10_{label}.json"
        if not output.exists():
            command = [
                sys.executable,
                "scripts/run_meridian_fit.py",
                "--output",
                str(output.relative_to(root)),
                "--chains",
                str(fit["chains"]),
                "--adapt",
                str(fit["adapt"]),
                "--burnin",
                str(fit["burnin"]),
                "--keep",
                str(fit["keep"]),
                "--max-tree-depth",
                str(fit["max_tree_depth"]),
                "--seed",
                str(int(fit["seed"]) + index),
                "--protocol-status",
                "LOCKED",
                "--protocol-identity",
                verification.protocol_identity,
            ]
            if periods is not None:
                command.extend(("--time-periods", str(periods)))
            completed = subprocess.run(command, cwd=root, env=environment, check=False)
            if completed.returncode != 0:
                raise RuntimeError(
                    "Meridian locked infrastructure/scientific run failed "
                    f"({completed.returncode}): "
                    f"{' '.join(command)}"
                )
        result = json.loads(output.read_text(encoding="utf-8"))
        diagnostics = result["diagnostics"]
        qualified = (
            float(diagnostics["max_r_hat"]) <= float(fit["max_r_hat"])
            and float(diagnostics["min_ess_bulk"]) >= float(fit["min_ess"])
            and float(diagnostics["min_ess_tail"]) >= float(fit["min_ess"])
        )
        artifacts.append(
            {
                "label": label,
                "time_periods": result["input_periods"],
                "qualified_for_comparative_claim": qualified,
                "sha256": sha256_file(output),
                "path": str(output.relative_to(root)),
            }
        )
    receipt = {
        "experiment": "E10",
        "protocol_status": "LOCKED",
        "protocol_identity": verification.protocol_identity,
        "status": "PASS"
        if all(row["qualified_for_comparative_claim"] for row in artifacts)
        else "PASS_UNPROMOTED",
        "actual_google_meridian": True,
        "static_information_set": "all 156 official sample periods fitted once",
        "rolling_information_set": "expanding prefixes; each refit sees only its declared prefix",
        "rolling_refresh_cadence_periods": fit["rolling_prefix_periods"],
        "policy_value_mapping": (
            "not performed because the official five-channel sample is not the canonical "
            "four-channel simulator"
        ),
        "artifacts": artifacts,
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_write_json(root / "artifacts/locked/E10.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
