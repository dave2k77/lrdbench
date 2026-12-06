"""Disk persistence backend writing run metadata, ``.npy`` arrays, and CSV tables."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from lrdbench.interfaces import BaseResultStore
from lrdbench.output_contract import PUBLIC_OUTPUT_CONTRACT
from lrdbench.schema import (
    BenchmarkManifest,
    EstimateResult,
    MetricBundle,
    PluginProvenanceRecord,
    SeriesRecord,
)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_record_stem(record_id: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", record_id).strip(".")
    if not cleaned or cleaned in {".", ".."} or cleaned != record_id:
        digest = hashlib.sha1(record_id.encode("utf-8")).hexdigest()[:10]
        base = cleaned or "record"
        return f"{base}_{digest}"
    return cleaned


def _safe_child_npy_path(parent: Path, record_id: str) -> Path:
    stem = _safe_record_stem(record_id)
    candidate = parent / f"{stem}.npy"
    parent_resolved = parent.resolve()
    if not candidate.resolve().is_relative_to(parent_resolved):
        raise ValueError(f"record_id {record_id!r} escapes output directory {parent}")
    return candidate


def _write_csv_table(
    path: Path, rows: Sequence[Mapping[str, Any]], minimum_columns: Sequence[str]
) -> None:
    columns = list(minimum_columns)
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in columns})


def _observational_record_columns(rec: SeriesRecord) -> dict[str, Any]:
    qc = rec.annotations.get("qc")
    if not isinstance(qc, dict):
        qc = {}
    row: dict[str, Any] = {
        "source_sha256": rec.annotations.get("source_sha256"),
        "sampling_rate": rec.sampling_rate,
    }
    for key, value in qc.items():
        row[f"qc_{key}"] = value
    return row


class CsvResultStore(BaseResultStore):
    """Persist benchmark run metadata, raw ``.npy`` arrays, and contract CSV tables.

    Writes ``run_summary.json``, ``manifest/benchmark_manifest.yaml``, raw series
    values under ``raw/values/<record_id>.npy``, optional explicit time axes
    under ``raw/time_axes/<record_id>.npy`` (referenced via ``time_axis_path``),
    sanitising non-alphanumeric record IDs to prevent path traversal, and writes
    contract-compliant CSV files under ``raw/`` (emitting required headers even
    for empty tables).
    """

    def __init__(self, root: Path) -> None:
        """Initialise output directories under ``root``.

        Args:
            root: Run output directory path (created if missing).
        """
        self.root = Path(root)
        self.raw = self.root / "raw"
        self.manifest_dir = self.root / "manifest"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self._records_rows: list[dict[str, Any]] = []
        self._truths_rows: list[dict[str, Any]] = []
        self._estimates_rows: list[dict[str, Any]] = []
        self._metrics_rows: list[dict[str, Any]] = []
        self._leader_rows: list[dict[str, Any]] = []
        self._artefact_rows: list[dict[str, Any]] = []
        self._plugin_rows: list[dict[str, Any]] = []

    def write_run_metadata(self, manifest: BenchmarkManifest, run_id: str) -> None:
        """Persist ``run_summary.json`` and raw manifest YAML copy.

        Args:
            manifest: Benchmark manifest executed for this run.
            run_id: Unique run identifier written into ``run_summary.json``.
        """
        meta = {
            "run_id": run_id,
            "manifest_id": manifest.manifest_id,
            "name": manifest.name,
            "mode": manifest.mode.value,
        }
        (self.root / "run_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if manifest.raw_yaml is not None:
            (self.manifest_dir / "benchmark_manifest.yaml").write_text(
                yaml.safe_dump(manifest.raw_yaml, sort_keys=False),
                encoding="utf-8",
            )

    def write_records(self, records: Sequence[SeriesRecord]) -> None:
        """Persist series arrays, optional time axes, primary metadata, and truths.

        Args:
            records: Sequence of materialised :class:`SeriesRecord` instances.
        """
        values_dir = self.raw / "values"
        values_dir.mkdir(parents=True, exist_ok=True)
        time_axes_dir: Path | None = None
        for rec in records:
            path = _safe_child_npy_path(values_dir, rec.record_id)
            np.save(path, rec.values)
            time_axis_path: str | None = None
            if rec.time_axis is not None:
                if time_axes_dir is None:
                    time_axes_dir = self.raw / "time_axes"
                    time_axes_dir.mkdir(parents=True, exist_ok=True)
                ta_path = _safe_child_npy_path(time_axes_dir, rec.record_id)
                np.save(ta_path, rec.time_axis)
                time_axis_path = str(ta_path.as_posix())
            row = {
                "record_id": rec.record_id,
                "source_type": rec.source_type.value,
                "source_name": rec.source_name,
                "n": int(rec.values.size),
                "values_path": str(path.as_posix()),
                "time_axis_path": time_axis_path,
                "truth_family": rec.truth.process_family if rec.truth else None,
                "target_estimand": rec.truth.target_estimand if rec.truth else None,
                "target_value": rec.truth.target_value if rec.truth else None,
                **_observational_record_columns(rec),
                "annotations_json": json.dumps(dict(rec.annotations), sort_keys=True),
            }
            self._records_rows.append(row)
            # Long-format ledger of every declared truth (primary + companions)
            # so estimand-specific scoring (Hurst, spectral exponent, timescale)
            # is reproducible from disk. records.csv keeps only the primary truth.
            truths = list(rec.additional_truths)
            if rec.truth is not None:
                truths.insert(0, rec.truth)
            for role, t in enumerate(truths):
                self._truths_rows.append(
                    {
                        "record_id": rec.record_id,
                        "target_estimand": t.target_estimand,
                        "target_value": t.target_value,
                        "process_family": t.process_family,
                        "is_primary": role == 0 and rec.truth is not None,
                        "notes": t.notes,
                    }
                )

    def write_estimates(self, estimates: Sequence[EstimateResult]) -> None:
        """Buffer fitted :class:`EstimateResult` rows for ``raw/estimates.csv``.

        Args:
            estimates: Sequence of estimator fit results.
        """
        for e in estimates:
            cis = [{"nominal": a, "ci_low": lo, "ci_high": hi} for a, lo, hi in e.bootstrap_cis]
            self._estimates_rows.append(
                {
                    "record_id": e.record_id,
                    "estimator_name": e.estimator_name,
                    "point": e.point,
                    "ci_low": e.ci_low,
                    "ci_high": e.ci_high,
                    "stderr": e.stderr,
                    "valid": e.valid,
                    "runtime_seconds": e.runtime_seconds,
                    "failure_reason": e.failure_reason,
                    "warnings": "|".join(e.warnings),
                    "bootstrap_cis_json": json.dumps(cis),
                }
            )

    def write_metrics(self, metrics: MetricBundle) -> None:
        """Buffer per-series, aggregate, and uncertainty metric rows for ``raw/metrics.csv``.

        Args:
            metrics: Evaluated :class:`MetricBundle`.
        """
        for m in metrics.per_series:
            self._metrics_rows.append(
                {
                    "scope": "per_series",
                    "record_id": m.record_id,
                    "estimator_name": m.estimator_name,
                    "metric_name": m.metric_name,
                    "value": m.value,
                    "stratum_json": json.dumps(dict(m.stratum), sort_keys=True),
                    "metadata_json": json.dumps(dict(m.metadata), sort_keys=True),
                }
            )
        for m in metrics.aggregate:
            self._metrics_rows.append(
                {
                    "scope": "aggregate",
                    "record_id": m.record_id,
                    "estimator_name": m.estimator_name,
                    "metric_name": m.metric_name,
                    "value": m.value,
                    "stratum_json": json.dumps(dict(m.stratum), sort_keys=True),
                    "metadata_json": json.dumps(dict(m.metadata), sort_keys=True),
                }
            )
        for m in metrics.uncertainty:
            self._metrics_rows.append(
                {
                    "scope": "uncertainty",
                    "record_id": m.record_id,
                    "estimator_name": m.estimator_name,
                    "metric_name": m.metric_name,
                    "value": m.value,
                    "stratum_json": json.dumps(dict(m.stratum), sort_keys=True),
                    "metadata_json": json.dumps(dict(m.metadata), sort_keys=True),
                }
            )

    def write_leaderboards(self, rows: Sequence[Any]) -> None:
        """Buffer ranked leaderboard rows for ``raw/leaderboards.csv``.

        Args:
            rows: Sequence of leaderboard row objects.
        """
        for r in rows:
            self._leader_rows.append(
                {
                    "estimator_name": r.estimator_name,
                    "rank": r.rank,
                    "score": r.score,
                    "components_json": json.dumps(dict(r.component_values), sort_keys=True),
                }
            )

    def write_artefacts(self, rows: Sequence[Any]) -> None:
        """Buffer generated artefact ledger entries for ``raw/artefacts.csv``.

        Args:
            rows: Sequence of :class:`ArtefactRecord` entries.
        """
        for a in rows:
            self._artefact_rows.append(
                {
                    "artefact_id": a.artefact_id,
                    "run_id": a.run_id,
                    "artefact_type": a.artefact_type,
                    "format": a.format,
                    "path": a.path,
                    "hash": a.hash,
                    "created_at": a.created_at,
                    "depends_on_json": json.dumps(tuple(a.depends_on)),
                }
            )

    def write_plugin_provenance(self, rows: Sequence[PluginProvenanceRecord]) -> None:
        """Buffer plugin discovery metadata for ``raw/plugin_provenance.csv``.

        Args:
            rows: Sequence of :class:`PluginProvenanceRecord` entries.
        """
        for p in rows:
            self._plugin_rows.append(
                {
                    "plugin_name": p.plugin_name,
                    "module_name_or_path": p.module_name_or_path,
                    "entry_point_name": p.entry_point_name,
                    "version": p.version,
                    "status": p.status,
                    "failure_reason": p.failure_reason,
                    "source_hash": p.source_hash,
                }
            )

    def finalise(self) -> str:
        """Flush all contract CSV tables to ``raw/`` and return the resolved root path.

        Returns:
            Resolved filesystem path string for ``self.root``.
        """
        req_cols: dict[str, list[str]] = PUBLIC_OUTPUT_CONTRACT["required_columns"]
        _write_csv_table(self.raw / "records.csv", self._records_rows, req_cols["raw/records.csv"])
        _write_csv_table(
            self.raw / "estimates.csv", self._estimates_rows, req_cols["raw/estimates.csv"]
        )
        _write_csv_table(self.raw / "metrics.csv", self._metrics_rows, req_cols["raw/metrics.csv"])
        _write_csv_table(
            self.raw / "artefacts.csv", self._artefact_rows, req_cols["raw/artefacts.csv"]
        )
        if self._truths_rows:
            _write_csv_table(self.raw / "truths.csv", self._truths_rows, req_cols["raw/truths.csv"])
        if self._leader_rows:
            _write_csv_table(
                self.raw / "leaderboards.csv", self._leader_rows, req_cols["raw/leaderboards.csv"]
            )
        if self._plugin_rows:
            _write_csv_table(
                self.raw / "plugin_provenance.csv",
                self._plugin_rows,
                tuple(self._plugin_rows[0].keys()),
            )
        return str(self.root.resolve())
