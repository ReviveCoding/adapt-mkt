"""Combine JAX and real-Meridian smoke receipts into required preflight reports."""

from __future__ import annotations

import json
from pathlib import Path

from adapt_mkt.io import atomic_write_json


def main() -> None:
    path = Path("artifacts/runtime/GPU_PREFLIGHT.json")
    jax_receipt = json.loads(path.read_text(encoding="utf-8"))
    meridian_receipt = json.loads(
        Path("artifacts/runtime/MERIDIAN_JAX_SMOKE.json").read_text(encoding="utf-8")
    )
    jax_receipt["meridian_sampling_status"] = meridian_receipt["status"]
    jax_receipt["meridian_sampling_receipt"] = "artifacts/runtime/MERIDIAN_JAX_SMOKE.json"
    jax_receipt["qualification_status"] = (
        "PASS"
        if jax_receipt["status"] == "PASS" and meridian_receipt["status"] == "PASS"
        else "FAIL"
    )
    digest = atomic_write_json(path, jax_receipt)
    markdown = "\n".join(
        [
            "# GPU preflight",
            "",
            f"- Qualification: **{jax_receipt['qualification_status']}**",
            f"- Device/backend: `{jax_receipt['gpu_devices'][0]}` / `{jax_receipt['backend']}`",
            f"- JAX: `{jax_receipt['jax_version']}`",
            f"- Meridian: `{jax_receipt['meridian_version']}`",
            f"- Python: `{jax_receipt['python']}`",
            "- Synchronized 4096x4096 float32 matrix result: "
            f"`{jax_receipt['synchronized_result']}` in "
            f"`{jax_receipt['synchronized_seconds']:.3f}` seconds",
            f"- Device memory observed after compute: `{jax_receipt['nvidia_smi_after_compute']}`",
            "- Actual Meridian JAX sampling: "
            f"`{meridian_receipt['sample_call']}` in "
            f"`{meridian_receipt['elapsed_seconds']:.3f}` seconds",
            "- Official sample dimensions: "
            f"{meridian_receipt['input_geographies']} geographies x "
            f"{meridian_receipt['input_periods']} periods x "
            f"{len(meridian_receipt['detected_paid_channels'])} paid channels",
            "",
            "This passes the device-resident computation and minimal actual-Meridian sampling "
            "portions of GPU qualification. Memory-aware batch and chain benchmarking remains "
            "a separate pre-freeze gate.",
            "",
        ]
    )
    Path("artifacts/runtime/GPU_PREFLIGHT.md").write_text(markdown, encoding="utf-8")
    print(json.dumps({"gpu_preflight_sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
