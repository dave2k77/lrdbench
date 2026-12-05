"""Check historical run-index metadata without fitting, restoring or writing data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath
from uuid import UUID

INDEX_FIELDS = (
    "run_id", "arm", "stage", "manifest_id", "suite_name", "mode", "created_at",
    "lrdbench_version", "evidence_status", "storage_status", "original_path",
    "available_path", "environment_sha256", "summary_sha256", "manifest_sha256",
)


def check_index(index: Path, repo_root: Path, *, require_locations: bool = False) -> dict[str, object]:
    with index.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != set(INDEX_FIELDS) or len(reader.fieldnames or ()) != len(INDEX_FIELDS):
            raise ValueError("unexpected index columns")
        rows = list(reader)
    if not rows:
        raise ValueError("empty run index")
    verified = 0
    missing = []
    seen = set()
    for row in rows:
        if any(not isinstance(row.get(field), str) or not row[field] for field in INDEX_FIELDS):
            raise ValueError("missing index value")
        try:
            canonical_uuid = str(UUID(row["run_id"]))
        except ValueError as exc:
            raise ValueError("invalid run UUID") from exc
        if canonical_uuid != row["run_id"]:
            raise ValueError("noncanonical run UUID")
        if row["run_id"] in seen:
            raise ValueError("duplicate run UUID")
        seen.add(row["run_id"])
        if row["arm"] not in {"classical", "corrections", "ml_comparison", "ml_ood"}:
            raise ValueError("unknown experiment arm")
        if row["stage"] not in {"smoke", "pilot", "medium"}:
            raise ValueError("unknown experiment stage")
        if row["evidence_status"] != "historical_pre_repair":
            raise ValueError("this historical index cannot certify a new qualified result")
        if row["storage_status"] not in {"active_historical", "recovery_only"}:
            raise ValueError("unknown storage status")
        if datetime.fromisoformat(row["created_at"]).tzinfo is None:
            raise ValueError("run timestamp needs a timezone")
        for column in ("environment_sha256", "summary_sha256", "manifest_sha256"):
            if re.fullmatch(r"[0-9a-f]{64}", row[column]) is None:
                raise ValueError("invalid checksum format")
        original = PurePosixPath(row["original_path"])
        if original.is_absolute() or ".." in original.parts or original.parts[0] != "reports" or original.name != row["run_id"]:
            raise ValueError("invalid original report path")
        prefix = "" if row["storage_status"] == "active_historical" else "../lrdbench-pre-sync-20261110/"
        if row["available_path"] != prefix + row["original_path"]:
            raise ValueError("available path disagrees with storage status")
        run = repo_root / row["available_path"]
        allowed = repo_root / "reports" if not prefix else repo_root.parent / "lrdbench-pre-sync-20261110/reports"
        if not run.resolve().is_relative_to(allowed.resolve()):
            raise ValueError("run path escapes its report store")
        if not run.is_dir():
            missing.append(row["run_id"])
            if require_locations:
                raise ValueError(f"run location unavailable: {run}")
            continue
        for relative, column in (
            ("manifest/environment.json", "environment_sha256"),
            ("run_summary.json", "summary_sha256"),
            ("manifest/benchmark_manifest.yaml", "manifest_sha256"),
        ):
            if not (run / relative).is_file():
                raise ValueError(f"incomplete run metadata: {run / relative}")
            if hashlib.sha256((run / relative).read_bytes()).hexdigest() != row[column]:
                raise ValueError(f"checksum mismatch: {run / relative}")
        environment = json.loads((run / "manifest/environment.json").read_text())
        summary = json.loads((run / "run_summary.json").read_text())
        if environment["run_id"] != row["run_id"] or summary["run_id"] != row["run_id"]:
            raise ValueError("run identity differs from index")
        comparisons = (
            (environment.get("manifest_id"), row["manifest_id"]),
            (summary.get("manifest_id"), row["manifest_id"]),
            (summary.get("name"), row["suite_name"]),
            (summary.get("mode"), row["mode"]),
            (environment.get("created_at"), row["created_at"]),
            (environment.get("package_versions", {}).get("lrdbench"), row["lrdbench_version"]),
        )
        if any(actual != expected for actual, expected in comparisons):
            raise ValueError("recorded metadata differs from index")
        verified += 1
    return {
        "verification_scope": "index_metadata_only",
        "rows": len(rows),
        "verified_locations": verified,
        "missing_locations": missing,
        "by_arm": dict(Counter(row["arm"] for row in rows)),
        "by_stage": dict(Counter(row["stage"] for row in rows)),
        "by_storage_status": dict(Counter(row["storage_status"] for row in rows)),
    }


def main() -> int:
    script = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=script.parents[1] / "runs.csv")
    parser.add_argument("--repo-root", type=Path, default=script.parents[3])
    parser.add_argument("--require-locations", action="store_true", help="Fail if any indexed local run is unavailable.")
    args = parser.parse_args()
    try:
        result = check_index(args.index, args.repo_root.resolve(), require_locations=args.require_locations)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Inventory check failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
