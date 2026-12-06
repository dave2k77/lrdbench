"""Backwards-compatible public facade for CSV, HTML, LaTeX, and PNG benchmark reporting.

All reporting logic resides in focused submodules under :mod:`lrdbench._reporter`.
"""

from __future__ import annotations

from lrdbench._reporter.figures import _load_plotting
from lrdbench._reporter.html_csv import SimpleHtmlCsvReporter
from lrdbench._reporter.tables import (
    _BENCHMARK_UNCERTAINTY_COLUMNS,
    _CORRECTION_COLUMNS,
    _CORRECTION_METRIC_NAMES,
    _DISAGREEMENT_COLUMNS,
    _DISAGREEMENT_METRIC_NAMES,
    _FAILURE_MAP_COLUMNS,
    _FAILURES_COLUMNS,
    _LEADERBOARD_COLUMNS,
    _SENSITIVITY_COLUMNS,
    _SENSITIVITY_METRIC_NAMES,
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
    _is_correction_metric,
    _leaderboard_keys,
    _package_version,
    _tex_escape,
    _write_csv_rows,
    _write_latex_table,
)

__all__ = [
    "SimpleHtmlCsvReporter",
    "_BENCHMARK_UNCERTAINTY_COLUMNS",
    "_CORRECTION_COLUMNS",
    "_CORRECTION_METRIC_NAMES",
    "_DISAGREEMENT_COLUMNS",
    "_DISAGREEMENT_METRIC_NAMES",
    "_FAILURES_COLUMNS",
    "_FAILURE_MAP_COLUMNS",
    "_LEADERBOARD_COLUMNS",
    "_SENSITIVITY_COLUMNS",
    "_SENSITIVITY_METRIC_NAMES",
    "_STRESS_METRIC_NAMES",
    "_UNCERTAINTY_CALIBRATION_COLUMNS",
    "_columns_for_rows",
    "_created_at",
    "_environment_snapshot",
    "_failure_map_rows",
    "_failure_rows",
    "_file_sha256",
    "_fmt_cell",
    "_html_table",
    "_is_correction_metric",
    "_leaderboard_keys",
    "_load_plotting",
    "_package_version",
    "_tex_escape",
    "_write_csv_rows",
    "_write_latex_table",
]
