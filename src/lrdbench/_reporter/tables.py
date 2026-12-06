"""Table formatting, CSV/LaTeX writers, failure summaries, and environment snapshots."""

from __future__ import annotations

import hashlib
import html
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from lrdbench._evaluator.constants import (
    CORRECTION_PAIR_METRICS,
    DISAGREEMENT_METRICS,
    SENSITIVITY_METRICS,
    is_correction_metric,
)
from lrdbench.paired_metrics import STRESS_PAIR_METRICS
from lrdbench.schema import BenchmarkManifest, EstimateResult, MetricBundle, SeriesRecord
from lrdbench.seeding import SEED_DERIVATION_VERSION
from lrdbench.strata import stratum_from_record

_STRESS_METRIC_NAMES = STRESS_PAIR_METRICS
_DISAGREEMENT_METRIC_NAMES = DISAGREEMENT_METRICS
_SENSITIVITY_METRIC_NAMES = SENSITIVITY_METRICS
_CORRECTION_METRIC_NAMES = CORRECTION_PAIR_METRICS

_LEADERBOARD_COLUMNS = ("estimator_name", "rank", "score")
_FAILURE_MAP_COLUMNS = ("estimator_name", "stratum_json")
_DISAGREEMENT_COLUMNS = (
    "scope",
    "record_id",
    "estimator_name",
    "metric_name",
    "value",
    "stratum_json",
    "metadata_json",
)
_SENSITIVITY_COLUMNS = _DISAGREEMENT_COLUMNS
_CORRECTION_COLUMNS = (
    "record_id",
    "estimator_name",
    "metric_name",
    "value",
    "stratum_json",
    "preprocessing_operator",
    "preprocessing_kind",
    "correction_target",
    "raw_record_id",
    "oracle_record_id",
    "oracle_operator",
)
_BENCHMARK_UNCERTAINTY_COLUMNS = (
    "estimator_name",
    "metric_name",
    "value",
    "uncertainty_type",
    "aggregation",
    "nominal",
    "ci_low",
    "ci_high",
    "stratum_json",
    "metadata_json",
)
_UNCERTAINTY_CALIBRATION_COLUMNS = (
    "estimator_name",
    "metric_name",
    "value",
    "nominal",
    "stratum_json",
)
_FAILURES_COLUMNS = (
    "estimator_name",
    "stratum_json",
    "n_metric_rows",
    "n_missing_values",
    "n_missing_uncertainty",
    "n_validity_observations",
    "n_invalid_estimates",
    "invalid_rate",
    "missing_value_rate",
)


def _created_at() -> str:
    return datetime.now(UTC).isoformat()


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _fmt_cell(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], *, empty: str) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    if rows:
        body = "".join(
            "<tr>" + "".join(f"<td>{html.escape(_fmt_cell(cell))}</td>" for cell in row) + "</tr>"
            for row in rows
        )
    else:
        body = f"<tr><td colspan={len(headers)}>{html.escape(empty)}</td></tr>"
    return (
        '<table border="1" cellpadding="4">'
        f"<thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def _tex_escape(s: Any) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("_", r"\_")
    )


def _write_latex_table(
    path: Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> None:
    colspec = " ".join("l" for _ in headers)
    lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\hline"]
    lines.append(" & ".join(_tex_escape(h) for h in headers) + r" \\")
    lines.append(r"\hline")
    for row in rows:
        lines.append(" & ".join(_tex_escape(_fmt_cell(cell)) for cell in row) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_csv_rows(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    pd.DataFrame(rows, columns=list(columns)).to_csv(path, index=False)


def _is_correction_metric(metric_name: str) -> bool:
    return is_correction_metric(metric_name)


def _columns_for_rows(rows: Sequence[Mapping[str, Any]], minimum: Sequence[str]) -> tuple[str, ...]:
    columns = list(minimum)
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    return tuple(columns)


def _leaderboard_keys(leaderboards: Sequence[Any]) -> tuple[str, ...]:
    keys: list[str] = []
    for row in leaderboards:
        for key in row.component_values:
            if key not in keys:
                keys.append(str(key))
    return tuple(keys)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_scope_metric_rows(
    metrics: MetricBundle,
    metric_names: frozenset[str],
) -> list[dict[str, Any]]:
    """Collect per-series and aggregate rows for disagreement or sensitivity tables.

    Args:
        metrics: Evaluated :class:`MetricBundle`.
        metric_names: Subset of canonical metric names to include.

    Returns:
        List of flat row dictionaries serialisable directly to CSV.
    """
    return [
        {
            "scope": "per_series" if m.record_id is not None else "aggregate",
            "record_id": m.record_id,
            "estimator_name": m.estimator_name,
            "metric_name": m.metric_name,
            "value": m.value,
            "stratum_json": json.dumps(dict(m.stratum), sort_keys=True),
            "metadata_json": json.dumps(dict(m.metadata), sort_keys=True),
        }
        for m in (*metrics.per_series, *metrics.aggregate)
        if m.metric_name in metric_names
    ]


def _failure_map_rows(metrics: MetricBundle) -> list[dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for m in metrics.aggregate:
        if m.stratum.get("level") == "balanced_global":
            continue
        stratum = dict(m.stratum)
        stratum_key = json.dumps(stratum, sort_keys=True)
        key = (m.estimator_name, stratum_key)
        row = rows.setdefault(
            key,
            {
                "estimator_name": m.estimator_name,
                "stratum_json": stratum_key,
                **{f"stratum__{k}": v for k, v in sorted(stratum.items())},
            },
        )
        metric_key = f"metric__{m.metric_name}"
        nominal = m.metadata.get("nominal")
        if nominal is not None:
            metric_key = f"{metric_key}__nominal_{nominal}"
        row[metric_key] = m.value
    return list(rows.values())


def _failure_rows(
    metrics: MetricBundle,
    *,
    estimates: Sequence[EstimateResult] = (),
    records: Sequence[SeriesRecord] = (),
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    has_validity_metric = any(
        m.record_id is not None and m.metric_name == "validity_rate" for m in metrics.per_series
    )
    for m in metrics.per_series:
        if m.record_id is None:
            continue
        stratum_key = json.dumps(dict(m.stratum), sort_keys=True)
        key = (m.estimator_name, stratum_key)
        row = grouped.setdefault(
            key,
            {
                "estimator_name": m.estimator_name,
                "stratum_json": stratum_key,
                "n_metric_rows": 0,
                "n_missing_values": 0,
                "n_missing_uncertainty": 0,
                "n_validity_observations": 0,
                "n_invalid_estimates": 0,
                **{f"stratum__{k}": v for k, v in sorted(dict(m.stratum).items())},
            },
        )
        row["n_metric_rows"] += 1
        if m.value is None and not m.metadata.get("aggregation_components"):
            row["n_missing_values"] += 1
        if m.metadata.get("missing_ci"):
            row["n_missing_uncertainty"] += 1
        if m.metric_name == "validity_rate":
            row["n_validity_observations"] += 1
            if m.value == 0.0:
                row["n_invalid_estimates"] += 1

    if estimates and not has_validity_metric:
        rec_map = {r.record_id: r for r in records}
        for est in estimates:
            rec = rec_map.get(est.record_id)
            stratum = dict(stratum_from_record(rec)) if rec is not None else {}
            stratum_key = json.dumps(stratum, sort_keys=True)
            key = (est.estimator_name, stratum_key)
            row = grouped.setdefault(
                key,
                {
                    "estimator_name": est.estimator_name,
                    "stratum_json": stratum_key,
                    "n_metric_rows": 0,
                    "n_missing_values": 0,
                    "n_missing_uncertainty": 0,
                    "n_validity_observations": 0,
                    "n_invalid_estimates": 0,
                    **{f"stratum__{k}": v for k, v in sorted(stratum.items())},
                },
            )
            row["n_validity_observations"] += 1
            if not est.valid:
                row["n_invalid_estimates"] += 1

    for row in grouped.values():
        n_valid = int(row["n_validity_observations"])
        row["invalid_rate"] = float(row["n_invalid_estimates"]) / n_valid if n_valid > 0 else None
        row["missing_value_rate"] = (
            float(row["n_missing_values"]) / int(row["n_metric_rows"])
            if int(row["n_metric_rows"]) > 0
            else None
        )
    return list(grouped.values())


def _environment_snapshot(manifest: BenchmarkManifest, run_id: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "manifest_id": manifest.manifest_id,
        "created_at": _created_at(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "package_versions": {
            "lrdbench": _package_version("lrdbench"),
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
        },
        "seed_policy": dict(manifest.seed_spec),
        "seed_derivation_version": SEED_DERIVATION_VERSION,
        "execution": dict(manifest.execution_spec),
        "uncertainty": dict(manifest.uncertainty_spec),
    }
