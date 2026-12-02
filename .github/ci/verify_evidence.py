"""Read-only CI verification for frozen protocol identities and evidence."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

EXPECTED_TAGS = {
    "protocol-freeze-v1": "9c6063ab8a321f3cea305303d1915a7bd896db96",
    "protocol-freeze-v2": "0b4588b41ee9a1997d539596ff085c24aca2b98f",
    "protocol-freeze-v2-recovery-2": "23550b32bd5349bc971fec8a729507c21ac7d745",
    "protocol-freeze-v2-recovery-3": "7d0f5ccea83b6c1ce9376a87abfb764981aeb62c",
}
V1_EVIDENCE_COMMIT = "5e4f1531228449a2b686fe94c2359e9d9c28b756"
V1_IDENTITY = "5994d1b120292d338385184039d4c3e4477b96fdd2f7fc632d93785af7892efd"
V2_IDENTITY = "06227e08be9d07991750bc524d19db74cd139366f36491ce2ce5f8d08d567113"

MANIFESTS = {
    "artifacts/freeze/freeze_manifest.json": "protocol-freeze-v1",
    "artifacts/protocol_v2/freeze/freeze_manifest_v2.json": "protocol-freeze-v2",
    "artifacts/protocol_v2/freeze/freeze_manifest_v2_recovery_2.json": (
        "protocol-freeze-v2-recovery-2"
    ),
    "artifacts/protocol_v2/freeze/freeze_manifest_v2_recovery_3.json": (
        "protocol-freeze-v2-recovery-3"
    ),
}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"PASS: {message}")


def load_json(relative: str | Path) -> dict[str, Any]:
    path = ROOT / relative
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {relative}")
    return value


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(relative: str | Path) -> str:
    digest = hashlib.sha256()
    with (ROOT / relative).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256_bytes(encoded.encode("utf-8"))


def git(*arguments: str, check_result: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        check=check_result,
        capture_output=True,
        text=True,
    )


def verify_git_blobs(commit: str, files: dict[str, str], tag: str) -> None:
    # A single Git process serves the versioned byte streams in manifest order.
    with subprocess.Popen(
        ["git", "cat-file", "--batch", "-z"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        with process.stdin as requests, process.stdout as objects:
            for path, expected in files.items():
                requests.write(f"{commit}:{path}\0".encode())
                requests.flush()
                header = objects.readline().split()
                if len(header) != 3 or header[1] != b"blob":
                    raise AssertionError(f"{tag} expected a Git blob: {path}")
                content = objects.read(int(header[2]))
                if objects.read(1) != b"\n" or sha256_bytes(content) != expected:
                    raise AssertionError(f"{tag} blob hash mismatch: {path}")
        if process.wait():
            raise RuntimeError(f"{tag} Git blob reader failed")


def verify_manifest(relative: str, tag: str) -> dict[str, Any]:
    manifest = load_json(relative)
    raw_files = manifest.get("files")
    if not isinstance(raw_files, dict):
        raise TypeError(f"{relative} has no file-hash mapping")
    files: dict[str, str] = {}
    for raw_path, raw_digest in raw_files.items():
        if not isinstance(raw_path, str) or not isinstance(raw_digest, str):
            raise TypeError(f"{relative} contains a non-string file-hash entry")
        files[raw_path] = raw_digest
    check(True, f"{relative} has a file-hash mapping")
    payload = {
        "schema_version": manifest.get("schema_version"),
        "files": files,
        "metadata": manifest.get("metadata"),
    }
    check(stable_hash(payload) == manifest.get("protocol_identity"), f"{relative} identity")
    commit = EXPECTED_TAGS[tag]
    verify_git_blobs(commit, files, tag)
    check(True, f"{tag} has {len(files)} valid frozen blob hashes")
    metadata = manifest.get("metadata")
    if isinstance(metadata, dict) and "dependency_lock_sha256" in metadata:
        check(
            metadata["dependency_lock_sha256"] == files.get("uv.lock"),
            f"{relative} dependency lock identity",
        )
    return manifest


def verify_current_v2_source(manifest: dict[str, Any]) -> None:
    files = manifest["files"]
    for path, expected in files.items():
        if sha256_file(str(path)) != expected:
            raise AssertionError(f"current v2 protected hash mismatch: {path}")
    check(True, f"current protocol-v2 tree has {len(files)} valid protected hashes")


def verify_v1_immutability() -> None:
    result = git(
        "diff",
        "--quiet",
        V1_EVIDENCE_COMMIT,
        "--",
        "artifacts/locked",
        "artifacts/freeze",
        "artifacts/reports/TERMINAL_FAILURE_REPORT.md",
        check_result=False,
    )
    check(result.returncode == 0, "protocol-v1 locked evidence matches final evidence commit")
    report = (ROOT / "artifacts/reports/TERMINAL_FAILURE_REPORT.md").read_text(encoding="utf-8")
    check(V1_IDENTITY in report, "protocol-v1 terminal report retains its identity")


def verify_prior_v2_failures() -> None:
    attempt = load_json("artifacts/protocol_v2/locked/ATTEMPT_1_TERMINAL_FAILURE.json")
    attempt_unit = Path(str(attempt["completed_units"][0]))
    check(attempt["status"] == "TERMINAL_FAILURE", "v2 attempt-1 remains terminal")
    check(
        sha256_file(attempt_unit) == attempt["completed_unit_sha256"],
        "v2 attempt-1 completed unit hash",
    )
    check(
        sha256_file("artifacts/protocol_v2/locked/locked_start_receipt.json")
        == attempt["locked_start_sha256"],
        "v2 attempt-1 start receipt hash",
    )
    check(
        sha256_file("artifacts/protocol_v2/freeze/freeze_manifest_v2.json")
        == attempt["freeze_manifest_sha256"],
        "v2 attempt-1 freeze manifest hash",
    )

    recovery = load_json("artifacts/protocol_v2/locked/recovery_2/TERMINAL_FAILURE.json")
    prefix = Path("artifacts/protocol_v2/locked/recovery_2")
    check(recovery["status"] == "TERMINAL_FAILURE", "v2 recovery-2 remains terminal")
    expected = {
        "sequential_summary.json": recovery["sequential_summary_sha256"],
        "meridian_posterior_receipt.json": recovery["meridian_receipt_sha256"],
        "locked_start_receipt.json": recovery["locked_start_sha256"],
    }
    for name, digest in expected.items():
        check(sha256_file(prefix / name) == digest, f"v2 recovery-2 hash: {name}")
    failed_seed = str(recovery["failing_replication_seed"])
    check(
        not (ROOT / prefix / "geolift" / failed_seed / "inference.json").exists(),
        "v2 recovery-2 published no failed GeoLift inference",
    )


def verify_final_v2_evidence() -> None:
    receipt = load_json("artifacts/protocol_v2/reports/final_verification.json")
    check(receipt["status"] == "PASS", "protocol-v2 final verification status")
    check(receipt["protocol_identity"] == V2_IDENTITY, "protocol-v2 final identity")
    check(all(receipt["gates"].values()), "all recorded protocol-v2 gates passed")
    for path, digest in receipt["artifact_hashes"].items():
        check(sha256_file(path) == digest, f"protocol-v2 final artifact hash: {path}")

    locked = Path("artifacts/protocol_v2/locked/recovery_3")
    units = sorted((ROOT / locked / "units/sequential").rglob("*.json"))
    check(len(units) == 96, "protocol-v2 has exactly 96 locked sequential units")
    for path in units:
        unit = json.loads(path.read_text(encoding="utf-8"))
        if unit["protocol_identity"] != V2_IDENTITY:
            raise AssertionError(f"locked unit identity mismatch: {path}")
    check(True, "all 96 locked sequential unit identities")

    meridian = load_json(locked / "meridian_posterior_receipt.json")
    check(meridian["protocol_identity"] == V2_IDENTITY, "Meridian receipt identity")
    check(meridian["sampling"]["sample_posterior_completed"] is True, "posterior completed")
    check(meridian["diagnostic_decision"]["promotable"] is False, "non-promotion retained")
    check(
        sha256_file(meridian["input_path"]) == meridian["input_sha256"],
        "Meridian input hash",
    )
    check(
        sha256_file(meridian["inference_path"]) == meridian["inference_sha256"],
        "Meridian posterior-state hash",
    )

    geolift = load_json(locked / "geolift_e12_summary.json")
    check(geolift["protocol_identity"] == V2_IDENTITY, "GeoLift summary identity")
    check(
        geolift["truth_boundary"] == "inference JSON validated and hashed before truth read",
        "GeoLift observed/truth boundary",
    )
    for row in geolift["rows"]:
        directory = locked / "geolift" / str(row["replication_seed"])
        check(
            sha256_file(directory / "inference.json") == row["inference_sealed_sha256"],
            f"GeoLift inference hash: {row['replication_seed']}",
        )
        check(
            sha256_file(directory / "hidden_truth.json")
            == row["truth_sha256_revealed_after_inference"],
            f"GeoLift truth hash: {row['replication_seed']}",
        )
        inference = load_json(directory / "inference.json")
        check(inference["truth_input_received"] is False, "GeoLift inference excludes truth")


def main() -> None:
    resolved = {tag: git("rev-list", "-n", "1", tag).stdout.strip() for tag in EXPECTED_TAGS}
    check(resolved == EXPECTED_TAGS, "all annotated freeze tags resolve to expected commits")

    manifests = {path: verify_manifest(path, tag) for path, tag in MANIFESTS.items()}
    check(
        manifests["artifacts/freeze/freeze_manifest.json"]["protocol_identity"] == V1_IDENTITY,
        "protocol-v1 manifest identity",
    )
    current_v2 = manifests["artifacts/protocol_v2/freeze/freeze_manifest_v2_recovery_3.json"]
    check(current_v2["protocol_identity"] == V2_IDENTITY, "protocol-v2 manifest identity")
    verify_current_v2_source(current_v2)
    verify_v1_immutability()
    verify_prior_v2_failures()
    verify_final_v2_evidence()
    print("PASS: all protocol identities and immutable evidence verified read-only")


if __name__ == "__main__":
    main()
