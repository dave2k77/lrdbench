from __future__ import annotations

import csv
import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "benchmark_experiment/neural_nonstationarity/analysis/check_inventory.py"


def _checker() -> Any:
    assert SCRIPT.is_file(), "The experiment's read-only inventory checker is missing"
    return runpy.run_path(str(SCRIPT))["check_index"]


def _write_index(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def indexed_run(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    root = tmp_path / "repo"
    run_id = "11111111-1111-4111-8111-111111111111"
    relative = f"reports/neural_nonstationary_lrd_pilot/{run_id}"
    run = root / relative
    (run / "manifest").mkdir(parents=True)
    environment = {
        "run_id": run_id,
        "manifest_id": "fixture_nonstationary_v1",
        "created_at": "2026-06-16T12:00:00+00:00",
        "package_versions": {"lrdbench": "1.0.2"},
    }
    summary = {
        "run_id": run_id,
        "manifest_id": "fixture_nonstationary_v1",
        "name": "fixture_nonstationary",
        "mode": "ground_truth",
    }
    (run / "manifest/environment.json").write_text(json.dumps(environment))
    (run / "run_summary.json").write_text(json.dumps(summary))
    (run / "manifest/benchmark_manifest.yaml").write_text("manifest_id: fixture_nonstationary_v1\n")
    row = {
        "run_id": run_id,
        "arm": "classical",
        "stage": "pilot",
        "manifest_id": environment["manifest_id"],
        "suite_name": summary["name"],
        "mode": summary["mode"],
        "created_at": environment["created_at"],
        "lrdbench_version": "1.0.2",
        "evidence_status": "historical_pre_repair",
        "storage_status": "active_historical",
        "original_path": relative,
        "available_path": relative,
        "environment_sha256": hashlib.sha256((run / "manifest/environment.json").read_bytes()).hexdigest(),
        "summary_sha256": hashlib.sha256((run / "run_summary.json").read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256((run / "manifest/benchmark_manifest.yaml").read_bytes()).hexdigest(),
    }
    index = root / "runs.csv"
    _write_index(index, [row])
    return root, index, row


def test_index_checks_existing_metadata_without_writing(indexed_run: tuple[Path, Path, dict[str, str]]) -> None:
    root, index, _ = indexed_run
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = _checker()(index, root, require_locations=True)
    assert result["rows"] == 1
    assert result["verified_locations"] == 1
    assert result["missing_locations"] == []
    assert result["by_arm"] == {"classical": 1}
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("relative", ["manifest/environment.json", "run_summary.json", "manifest/benchmark_manifest.yaml"])
def test_index_rejects_changed_metadata_bytes(indexed_run: tuple[Path, Path, dict[str, str]], relative: str) -> None:
    root, index, row = indexed_run
    path = root / row["available_path"] / relative
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        _checker()(index, root)


def test_missing_recovery_is_reported_and_can_be_required(indexed_run: tuple[Path, Path, dict[str, str]]) -> None:
    root, index, row = indexed_run
    (root / row["available_path"]).rename(root / "unavailable-fixture")
    result = _checker()(index, root)
    assert result["verified_locations"] == 0
    assert result["missing_locations"] == [row["run_id"]]
    with pytest.raises(ValueError, match="unavailable"):
        _checker()(index, root, require_locations=True)


def test_duplicate_run_ids_are_not_counted_twice(indexed_run: tuple[Path, Path, dict[str, str]]) -> None:
    root, index, row = indexed_run
    _write_index(index, [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        _checker()(index, root)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("manifest_id", "different_manifest"),
        ("suite_name", "different_suite"),
        ("mode", "stress_test"),
        ("created_at", "2026-06-17T12:00:00+00:00"),
        ("lrdbench_version", "2.0.0"),
        ("evidence_status", "qualified"),
        ("arm", "unknown"),
        ("stage", "unknown"),
        ("storage_status", "recovery_only"),
        ("available_path", "../unrelated"),
        ("original_path", "../unrelated"),
    ],
)
def test_index_claims_must_match_metadata_and_historical_role(
    indexed_run: tuple[Path, Path, dict[str, str]], field: str, value: str
) -> None:
    root, index, row = indexed_run
    row[field] = value
    _write_index(index, [row])
    with pytest.raises(ValueError):
        _checker()(index, root)


def test_empty_index_is_not_a_success(indexed_run: tuple[Path, Path, dict[str, str]]) -> None:
    root, index, _ = indexed_run
    index.write_text("run_id\n")
    with pytest.raises(ValueError):
        _checker()(index, root)


def test_invalid_uuid_is_rejected_before_location_lookup(indexed_run: tuple[Path, Path, dict[str, str]]) -> None:
    root, index, row = indexed_run
    row["run_id"] = "not-a-uuid"
    row["available_path"] = "reports/missing/not-a-uuid"
    _write_index(index, [row])
    with pytest.raises(ValueError, match="UUID"):
        _checker()(index, root)


@pytest.mark.parametrize(("recovery", "duplicate"), [(False, False), (True, False), (False, True)])
def test_cli_checks_active_and_recovery_runs_from_another_directory(
    indexed_run: tuple[Path, Path, dict[str, str]], recovery: bool, duplicate: bool
) -> None:
    root, index, row = indexed_run
    if recovery:
        row["storage_status"] = "recovery_only"
        row["available_path"] = "../lrdbench-pre-sync-20261110/" + row["original_path"]
        destination = root / row["available_path"]
        destination.parent.mkdir(parents=True)
        (root / row["original_path"]).rename(destination)
    _write_index(index, [row, row] if duplicate else [row])
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--index", str(index), "--repo-root", str(root), "--require-locations"],
        cwd=root.parent, capture_output=True, text=True, check=False,
    )
    if duplicate:
        assert result.returncode == 1
        assert "duplicate" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip(), "CLI must report its verification result"
        report = json.loads(result.stdout)
        assert report["verified_locations"] == 1
        assert report["verification_scope"] == "index_metadata_only"
