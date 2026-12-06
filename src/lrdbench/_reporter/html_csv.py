"""HTML, CSV, LaTeX, and PNG benchmark reporter implementation."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from lrdbench._evaluator.constants import (
    DISAGREEMENT_METRICS,
    SENSITIVITY_METRICS,
    is_correction_metric,
)
from lrdbench._reporter.figures import (
    render_benchmark_uncertainty_intervals,
    render_degradation_curve,
    render_false_positive_lrd,
    render_scope_heatmap,
)
from lrdbench._reporter.tables import (
    _BENCHMARK_UNCERTAINTY_COLUMNS,
    _CORRECTION_COLUMNS,
    _DISAGREEMENT_COLUMNS,
    _FAILURE_MAP_COLUMNS,
    _FAILURES_COLUMNS,
    _LEADERBOARD_COLUMNS,
    _SENSITIVITY_COLUMNS,
    _STRESS_METRIC_NAMES,
    _UNCERTAINTY_CALIBRATION_COLUMNS,
    _columns_for_rows,
    _created_at,
    _environment_snapshot,
    _failure_map_rows,
    _failure_rows,
    _file_sha256,
    _fmt_cell,
    _html_table,
    _leaderboard_keys,
    _write_csv_rows,
    _write_latex_table,
    collect_scope_metric_rows,
)
from lrdbench.enums import BenchmarkMode
from lrdbench.interfaces import BaseReporter
from lrdbench.output_contract import PUBLIC_OUTPUT_CONTRACT
from lrdbench.schema import (
    ArtefactRecord,
    BenchmarkManifest,
    EstimateResult,
    MetricBundle,
    ReportBundle,
    ReportSpec,
    SeriesRecord,
)


class SimpleHtmlCsvReporter(BaseReporter):
    """Build contract-compliant CSV tables, HTML summaries, LaTeX snippets, and figures."""

    def build(
        self,
        manifest: BenchmarkManifest,
        metrics: MetricBundle,
        leaderboards: Sequence[Any],
        *,
        report_spec: ReportSpec,
        run_id: str,
        extra_artefacts: Sequence[ArtefactRecord] = (),
        estimates: Sequence[EstimateResult] = (),
        records: Sequence[SeriesRecord] = (),
    ) -> ReportBundle:
        """Build HTML/CSV/LaTeX/PNG artefacts under ``<export_root>/<run_id>``.

        Args:
            manifest: Validated benchmark manifest.
            metrics: Evaluated :class:`MetricBundle`.
            leaderboards: Ranked :class:`LeaderboardRow` sequence.
            report_spec: Report format, table, and figure selection config.
            run_id: Unique benchmark run identifier.
            extra_artefacts: Upstream artefacts (e.g. ML models) recorded in ``artefact_index.csv``.
            estimates: Fitted estimator results for failure diagnostics.
            records: Source series records for stratum attribution.

        Returns:
            Populated :class:`ReportBundle` describing generated paths and digests.
        """
        export_root = Path(report_spec.export_root)
        run_dir = export_root / run_id
        tables = run_dir / "tables"
        html_dir = run_dir / "html"
        tables.mkdir(parents=True, exist_ok=True)
        html_dir.mkdir(parents=True, exist_ok=True)

        artefacts: list[ArtefactRecord] = []
        figure_paths: list[str] = []
        environment_path = run_dir / "manifest" / "environment.json"
        environment_path.parent.mkdir(parents=True, exist_ok=True)

        def _record_artifact(
            *, artefact_id: str, artefact_type: str, format: str, path: Path
        ) -> None:
            digest = _file_sha256(path) if path.is_file() else None
            artefacts.append(
                ArtefactRecord(
                    artefact_id=artefact_id,
                    run_id=run_id,
                    artefact_type=artefact_type,
                    format=format,
                    path=str(path.as_posix()),
                    hash=digest,
                    created_at=_created_at(),
                )
            )

        run_summary_path = tables / "run_summary.csv"
        _write_csv_rows(
            run_summary_path,
            [
                {
                    "run_id": run_id,
                    "manifest_id": manifest.manifest_id,
                    "benchmark_name": manifest.name,
                    "mode": manifest.mode.value,
                }
            ],
            PUBLIC_OUTPUT_CONTRACT["required_columns"]["tables/run_summary.csv"],
        )
        _record_artifact(
            artefact_id=f"{run_id}_run_summary",
            artefact_type="metric_export",
            format="csv",
            path=run_summary_path,
        )

        estimator_metadata_path = tables / "estimator_metadata.csv"
        _write_csv_rows(
            estimator_metadata_path,
            [
                {
                    "estimator_name": e.name,
                    "family": e.family,
                    "target_estimand": e.target_estimand,
                    "supports_ci": e.supports_ci,
                    "supports_diagnostics": e.supports_diagnostics,
                    "assumptions_json": json.dumps(tuple(e.assumptions)),
                    "params_json": json.dumps(dict(e.parameter_schema), sort_keys=True),
                    "version": e.version,
                }
                for e in manifest.estimator_specs
            ],
            PUBLIC_OUTPUT_CONTRACT["required_columns"]["tables/estimator_metadata.csv"],
        )
        _record_artifact(
            artefact_id=f"{run_id}_estimator_metadata_csv",
            artefact_type="estimator_metadata",
            format="csv",
            path=estimator_metadata_path,
        )

        env = _environment_snapshot(manifest, run_id)
        environment_path.write_text(json.dumps(env, indent=2, sort_keys=True), encoding="utf-8")
        _record_artifact(
            artefact_id=f"{run_id}_environment_json",
            artefact_type="environment_snapshot",
            format="json",
            path=environment_path,
        )

        lb_rows = [
            {
                "estimator_name": r.estimator_name,
                "rank": r.rank,
                "score": r.score,
                **{f"metric__{k}": v for k, v in r.component_values.items()},
            }
            for r in leaderboards
        ]
        lb_path = tables / "leaderboard.csv"
        leaderboard_columns = (
            *_LEADERBOARD_COLUMNS,
            *(f"metric__{k}" for k in _leaderboard_keys(leaderboards)),
        )
        _write_csv_rows(lb_path, lb_rows, leaderboard_columns)
        _record_artifact(
            artefact_id=f"{run_id}_leaderboard_csv",
            artefact_type="leaderboard_export",
            format="csv",
            path=lb_path,
        )

        agg = list(metrics.aggregate)
        agg_path = tables / "per_stratum_metrics.csv"
        _write_csv_rows(
            agg_path,
            [
                {
                    "estimator_name": m.estimator_name,
                    "metric_name": m.metric_name,
                    "value": m.value,
                    "stratum_json": json.dumps(dict(m.stratum), sort_keys=True),
                    "metadata_json": json.dumps(dict(m.metadata), sort_keys=True),
                }
                for m in agg
            ],
            PUBLIC_OUTPUT_CONTRACT["required_columns"]["tables/per_stratum_metrics.csv"],
        )
        _record_artifact(
            artefact_id=f"{run_id}_metrics_csv",
            artefact_type="metric_export",
            format="csv",
            path=agg_path,
        )

        failure_map_path = tables / "failure_map.csv"
        failure_rows = _failure_map_rows(metrics)
        _write_csv_rows(
            failure_map_path, failure_rows, _columns_for_rows(failure_rows, _FAILURE_MAP_COLUMNS)
        )
        _record_artifact(
            artefact_id=f"{run_id}_failure_map_csv",
            artefact_type="metric_export",
            format="csv",
            path=failure_map_path,
        )

        disagreement_path = tables / "estimator_disagreement.csv"
        disagreement_rows = collect_scope_metric_rows(metrics, DISAGREEMENT_METRICS)
        _write_csv_rows(disagreement_path, disagreement_rows, _DISAGREEMENT_COLUMNS)
        _record_artifact(
            artefact_id=f"{run_id}_estimator_disagreement_csv",
            artefact_type="metric_export",
            format="csv",
            path=disagreement_path,
        )

        sensitivity_path = tables / "scale_window_sensitivity.csv"
        sensitivity_rows = collect_scope_metric_rows(metrics, SENSITIVITY_METRICS)
        _write_csv_rows(sensitivity_path, sensitivity_rows, _SENSITIVITY_COLUMNS)
        _record_artifact(
            artefact_id=f"{run_id}_scale_window_sensitivity_csv",
            artefact_type="metric_export",
            format="csv",
            path=sensitivity_path,
        )

        unc = [m for m in agg if m.metric_name in ("coverage", "ci_width", "coverage_error")]
        unc_path = tables / "uncertainty_calibration.csv"
        _write_csv_rows(
            unc_path,
            [
                {
                    "estimator_name": m.estimator_name,
                    "metric_name": m.metric_name,
                    "value": m.value,
                    "nominal": m.metadata.get("nominal"),
                    "stratum_json": json.dumps(dict(m.stratum), sort_keys=True),
                }
                for m in unc
            ],
            _UNCERTAINTY_CALIBRATION_COLUMNS,
        )
        _record_artifact(
            artefact_id=f"{run_id}_uncertainty_csv",
            artefact_type="metric_export",
            format="csv",
            path=unc_path,
        )

        benchmark_uncertainty_path = tables / "benchmark_uncertainty.csv"
        benchmark_uncertainty_rows = [
            {
                "estimator_name": m.estimator_name,
                "metric_name": m.metric_name,
                "value": m.value,
                "uncertainty_type": m.metadata.get("uncertainty_type"),
                "aggregation": m.metadata.get("aggregation"),
                "nominal": m.metadata.get("nominal"),
                "ci_low": m.metadata.get("ci_low"),
                "ci_high": m.metadata.get("ci_high"),
                "stratum_json": json.dumps(dict(m.stratum), sort_keys=True),
                "metadata_json": json.dumps(dict(m.metadata), sort_keys=True),
            }
            for m in metrics.uncertainty
        ]
        _write_csv_rows(
            benchmark_uncertainty_path,
            benchmark_uncertainty_rows,
            _BENCHMARK_UNCERTAINTY_COLUMNS,
        )
        _record_artifact(
            artefact_id=f"{run_id}_benchmark_uncertainty_csv",
            artefact_type="metric_export",
            format="csv",
            path=benchmark_uncertainty_path,
        )

        failure_summary_rows = _failure_rows(metrics, estimates=estimates, records=records)
        failures_path = tables / "failures.csv"
        _write_csv_rows(
            failures_path,
            failure_summary_rows,
            _columns_for_rows(failure_summary_rows, _FAILURES_COLUMNS),
        )
        _record_artifact(
            artefact_id=f"{run_id}_failures_csv",
            artefact_type="failure_export",
            format="csv",
            path=failures_path,
        )

        artefact_index_path = run_dir / "artefacts" / "artefact_index.csv"
        artefact_index_path.parent.mkdir(parents=True, exist_ok=True)

        if manifest.mode is BenchmarkMode.STRESS_TEST:
            stress_rows = [
                {
                    "record_id": m.record_id,
                    "estimator_name": m.estimator_name,
                    "metric_name": m.metric_name,
                    "value": m.value,
                    "stratum_json": json.dumps(dict(m.stratum), sort_keys=True),
                    "contamination_operator": m.metadata.get("contamination_operator"),
                    "clean_record_id": m.metadata.get("clean_record_id"),
                    "nominal": m.metadata.get("nominal"),
                }
                for m in metrics.per_series
                if m.record_id is not None and m.metric_name in _STRESS_METRIC_NAMES
            ]
            stress_path = tables / "stress_metrics.csv"
            _write_csv_rows(
                stress_path,
                stress_rows,
                PUBLIC_OUTPUT_CONTRACT["required_columns"]["tables/stress_metrics.csv"],
            )
            _record_artifact(
                artefact_id=f"{run_id}_stress_metrics_csv",
                artefact_type="metric_export",
                format="csv",
                path=stress_path,
            )

        correction_rows = [
            {
                "record_id": m.record_id,
                "estimator_name": m.estimator_name,
                "metric_name": m.metric_name,
                "value": m.value,
                "stratum_json": json.dumps(dict(m.stratum), sort_keys=True),
                "preprocessing_operator": m.metadata.get("preprocessing_operator"),
                "preprocessing_kind": m.metadata.get("preprocessing_kind"),
                "correction_target": m.metadata.get("correction_target"),
                "raw_record_id": m.metadata.get("raw_record_id"),
                "oracle_record_id": m.metadata.get("oracle_record_id"),
                "oracle_operator": m.metadata.get("oracle_operator"),
            }
            for m in metrics.per_series
            if m.record_id is not None and is_correction_metric(m.metric_name)
        ]
        if correction_rows or any(is_correction_metric(m.name) for m in manifest.metric_specs):
            correction_path = tables / "correction_metrics.csv"
            _write_csv_rows(correction_path, correction_rows, _CORRECTION_COLUMNS)
            _record_artifact(
                artefact_id=f"{run_id}_correction_metrics_csv",
                artefact_type="metric_export",
                format="csv",
                path=correction_path,
            )

        fig_dir = run_dir / "figures"
        rendered: list[tuple[str, Path | None]] = []
        if (
            manifest.mode is BenchmarkMode.STRESS_TEST
            and "degradation_curve" in report_spec.figure_set
        ):
            rendered.append(("degradation_curve", render_degradation_curve(metrics, fig_dir)))
        if "disagreement_heatmap" in report_spec.figure_set:
            rendered.append(
                (
                    "disagreement_heatmap",
                    render_scope_heatmap(
                        disagreement_rows,
                        fig_dir=fig_dir,
                        filename="disagreement_heatmap.png",
                        title="Estimator disagreement",
                        cmap="viridis",
                    ),
                )
            )
        if "sensitivity_heatmap" in report_spec.figure_set:
            rendered.append(
                (
                    "sensitivity_heatmap",
                    render_scope_heatmap(
                        sensitivity_rows,
                        fig_dir=fig_dir,
                        filename="sensitivity_heatmap.png",
                        title="Scale/window sensitivity",
                        cmap="magma",
                    ),
                )
            )
        if "benchmark_uncertainty_intervals" in report_spec.figure_set:
            rendered.append(
                (
                    "benchmark_uncertainty_intervals",
                    render_benchmark_uncertainty_intervals(benchmark_uncertainty_rows, fig_dir),
                )
            )
        if "false_positive_lrd" in report_spec.figure_set:
            rendered.append(("false_positive_lrd", render_false_positive_lrd(metrics, fig_dir)))

        for fig_id, fig_path in rendered:
            if fig_path is None:
                continue
            figure_paths.append(str(fig_path.as_posix()))
            _record_artifact(
                artefact_id=f"{run_id}_{fig_id}",
                artefact_type="figure",
                format="png",
                path=fig_path,
            )

        latex_paths: list[str] = []
        if "latex" in report_spec.formats:
            latex_dir = run_dir / "latex"
            latex_dir.mkdir(parents=True, exist_ok=True)
            tex_path = latex_dir / "metrics_summary.tex"
            _write_latex_table(
                tex_path,
                ("Estimator", "Metric", "Nominal", "Value"),
                [
                    (m.estimator_name, m.metric_name, m.metadata.get("nominal", "--"), m.value)
                    for m in unc
                ],
            )
            latex_paths.append(str(tex_path.as_posix()))
            _record_artifact(
                artefact_id=f"{run_id}_latex_metrics",
                artefact_type="latex_table",
                format="tex",
                path=tex_path,
            )

            latex_specs = (
                (
                    "disagreement_summary",
                    ("Estimator", "Metric", "Value", "Scope"),
                    [
                        (r["estimator_name"], r["metric_name"], r["value"], r["scope"])
                        for r in disagreement_rows
                        if r["scope"] == "aggregate"
                    ],
                ),
                (
                    "sensitivity_summary",
                    ("Estimator", "Metric", "Value", "Scope"),
                    [
                        (r["estimator_name"], r["metric_name"], r["value"], r["scope"])
                        for r in sensitivity_rows
                        if r["scope"] == "aggregate"
                    ],
                ),
                (
                    "benchmark_uncertainty",
                    ("Estimator", "Metric", "Value", "CI low", "CI high"),
                    [
                        (r["estimator_name"], r["metric_name"], r["value"], r["ci_low"], r["ci_high"])
                        for r in benchmark_uncertainty_rows
                    ],
                ),
                (
                    "failure_summary",
                    ("Estimator", "Invalid", "Missing UQ", "Invalid Rate"),
                    [
                        (
                            r["estimator_name"],
                            r["n_invalid_estimates"],
                            r["n_missing_uncertainty"],
                            r["invalid_rate"],
                        )
                        for r in failure_summary_rows
                    ],
                ),
            )
            for stem, headers, rows_for_table in latex_specs:
                path = latex_dir / f"{stem}.tex"
                _write_latex_table(path, headers, rows_for_table)
                latex_paths.append(str(path.as_posix()))
                _record_artifact(
                    artefact_id=f"{run_id}_latex_{stem}",
                    artefact_type="latex_table",
                    format="tex",
                    path=path,
                )

        title = html.escape(manifest.name)

        def _primary_component(vals: dict[str, float | None]) -> float:
            for v in vals.values():
                if v is not None:
                    return float(v)
            return float("nan")

        rows_html = "".join(
            f"<tr><td>{html.escape(r.estimator_name)}</td><td>{int(r.rank)}</td>"
            f"<td>{float(r.score):.6g}</td><td>{_primary_component(dict(r.component_values)):.6g}</td></tr>"
            for r in leaderboards
        )
        unc_rows = "".join(
            f"<tr><td>{html.escape(m.estimator_name)}</td>"
            f"<td>{html.escape(m.metric_name)}</td>"
            f"<td>{html.escape(str(m.metadata.get('nominal', '')))}</td>"
            f"<td>{html.escape(_fmt_cell(None if m.value is None else float(m.value)))}</td></tr>"
            for m in unc
        )
        unc_table = (
            '<table border="1" cellpadding="4">'
            "<thead><tr><th>Estimator</th><th>Metric</th><th>Nominal</th><th>Value</th></tr></thead>"
            f"<tbody>{unc_rows or '<tr><td colspan=4>No uncertainty metrics</td></tr>'}</tbody></table>"
        )
        failure_table = _html_table(
            ("Estimator", "Invalid", "Missing Values", "Missing UQ", "Invalid Rate"),
            [
                (
                    r["estimator_name"],
                    r["n_invalid_estimates"],
                    r["n_missing_values"],
                    r["n_missing_uncertainty"],
                    r["invalid_rate"],
                )
                for r in failure_summary_rows[:25]
            ],
            empty="No failure rows",
        )
        disagreement_table = _html_table(
            ("Estimator", "Metric", "Value", "Scope"),
            [
                (r["estimator_name"], r["metric_name"], r["value"], r["scope"])
                for r in disagreement_rows
                if r["scope"] == "aggregate"
            ][:25],
            empty="No estimator disagreement metrics",
        )
        sensitivity_table = _html_table(
            ("Estimator", "Metric", "Value", "Scope"),
            [
                (r["estimator_name"], r["metric_name"], r["value"], r["scope"])
                for r in sensitivity_rows
                if r["scope"] == "aggregate"
            ][:25],
            empty="No scale/window sensitivity metrics",
        )
        benchmark_uncertainty_table = _html_table(
            ("Estimator", "Metric", "Value", "CI low", "CI high"),
            [
                (r["estimator_name"], r["metric_name"], r["value"], r["ci_low"], r["ci_high"])
                for r in benchmark_uncertainty_rows[:25]
            ],
            empty="No benchmark uncertainty intervals",
        )

        body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title></head>
<body>
<h1>{title}</h1>
<p>Mode: <strong>{html.escape(manifest.mode.value)}</strong></p>
<p>Manifest: <code>{html.escape(manifest.manifest_id)}</code></p>
<h2>Leaderboard</h2>
<table border="1" cellpadding="4">
<thead><tr><th>Estimator</th><th>Rank</th><th>Score</th><th>Primary component</th></tr></thead>
<tbody>{rows_html or "<tr><td colspan=4>No leaderboard rows</td></tr>"}</tbody>
</table>
<h2>Failure Summary</h2>
{failure_table}
<h2>Estimator Disagreement</h2>
{disagreement_table}
<h2>Scale/window Sensitivity</h2>
{sensitivity_table}
<h2>Benchmark Uncertainty</h2>
{benchmark_uncertainty_table}
<h2>Uncertainty Calibration</h2>
{unc_table}
<h2>Audit Artefacts</h2>
<ul>
<li><code>{html.escape(str(estimator_metadata_path.as_posix()))}</code></li>
<li><code>{html.escape(str(failures_path.as_posix()))}</code></li>
<li><code>{html.escape(str(benchmark_uncertainty_path.as_posix()))}</code></li>
<li><code>{html.escape(str(environment_path.as_posix()))}</code></li>
<li><code>{html.escape(str(artefact_index_path.as_posix()))}</code></li>
</ul>
<p><em>Observational safeguards:</em> this report is mode-aware; ground-truth metrics are omitted in observational mode by construction.</p>
</body></html>"""
        html_path = html_dir / "report.html"
        html_path.write_text(body, encoding="utf-8")
        _record_artifact(
            artefact_id=f"{run_id}_html",
            artefact_type="html_report",
            format="html",
            path=html_path,
        )

        if extra_artefacts:
            artefacts.extend(extra_artefacts)
        _record_artifact(
            artefact_id=f"{run_id}_artefact_index_csv",
            artefact_type="artefact_index",
            format="csv",
            path=artefact_index_path,
        )
        pd.DataFrame(
            [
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
                for a in artefacts
            ]
        ).to_csv(artefact_index_path, index=False)

        return ReportBundle(
            run_id=run_id,
            summary_table_path=str(run_summary_path.as_posix()),
            leaderboard_paths=(str(lb_path.as_posix()),),
            figure_paths=tuple(figure_paths),
            latex_table_paths=tuple(latex_paths),
            html_report_path=str(html_path.as_posix()),
            result_store_path=None,
            artefacts=tuple(artefacts),
        )
