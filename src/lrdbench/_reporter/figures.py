"""Matplotlib and seaborn figure rendering for benchmark reports."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pandas as pd

from lrdbench.schema import MetricBundle


def _load_plotting() -> tuple[Any, Any]:
    try:
        if not os.environ.get("MPLCONFIGDIR"):
            mpl_config_dir = Path(tempfile.gettempdir()) / "lrdbench_matplotlib"
            mpl_config_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:
        raise RuntimeError(
            "Figure generation requires the core plotting stack: matplotlib and seaborn."
        ) from exc
    sns.set_theme(style="whitegrid", context="paper")
    return plt, sns


def render_degradation_curve(metrics: MetricBundle, fig_dir: Path) -> Path | None:
    """Render paired stress degradation curve figure if eligible rows exist.

    Args:
        metrics: Evaluated :class:`MetricBundle` containing stress pair rows.
        fig_dir: Output figure directory.

    Returns:
        Path to ``degradation_curve.png``, or ``None`` if no eligible rows exist.
    """
    rows = [
        {
            "metric_name": m.metric_name,
            "value": m.value,
            "contamination_operator": m.metadata.get("contamination_operator"),
            "estimator_name": m.estimator_name,
        }
        for m in metrics.per_series
        if m.record_id is not None
        and m.metric_name in ("relative_degradation_ratio", "estimate_drift")
        and m.value is not None
        and m.metadata.get("contamination_operator") is not None
    ]
    if not rows:
        return None
    plt, _sns = _load_plotting()
    fig_dir.mkdir(parents=True, exist_ok=True)
    dfp = pd.DataFrame(rows)
    fig_path = fig_dir / "degradation_curve.png"
    groups = list(dfp.groupby("metric_name", sort=True))
    fig, axes = plt.subplots(len(groups), 1, figsize=(9, 4.5 * len(groups)), squeeze=False)
    try:
        labels = {
            "estimate_drift": "Mean absolute paired drift",
            "relative_degradation_ratio": "Mean per-record error ratio",
        }
        for ax, (metric_name, frame) in zip(axes.flat, groups, strict=True):
            pivot = frame.pivot_table(
                index="contamination_operator",
                columns="estimator_name",
                values="value",
                aggfunc="mean",
            )
            pivot.plot(kind="bar", ax=ax)
            ax.set_xlabel("Operator (record-weighted; all severities)")
            ax.set_ylabel(labels[str(metric_name)])
            ax.set_title(f"Stress: {metric_name}")
            ax.legend(title="Estimator", fontsize="small")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=120)
    finally:
        plt.close(fig)
    return fig_path


def render_scope_heatmap(
    source_rows: Sequence[dict[str, Any]],
    *,
    fig_dir: Path,
    filename: str,
    title: str,
    cmap: str,
) -> Path | None:
    """Render a shared pivot heatmap for aggregate disagreement or sensitivity rows.

    Args:
        source_rows: Table row dicts filtered by ``scope == 'aggregate'``.
        fig_dir: Output figure directory.
        filename: Output PNG filename inside ``fig_dir``.
        title: Plot title string.
        cmap: Matplotlib colormap name.

    Returns:
        Path to rendered PNG image, or ``None`` when no aggregate rows exist.
    """
    rows = [r for r in source_rows if r["scope"] == "aggregate" and r["value"] is not None]
    if not rows:
        return None
    plt, sns = _load_plotting()
    fig_dir.mkdir(parents=True, exist_ok=True)
    dfp = pd.DataFrame(rows)
    pivot = dfp.pivot_table(
        index="estimator_name",
        columns="metric_name",
        values="value",
        aggfunc="mean",
    ).fillna(0.0)
    fig_path = fig_dir / filename
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(pivot.index))))
    try:
        sns.heatmap(pivot, ax=ax, cmap=cmap, cbar_kws={"label": "mean value"})
        ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
        ax.set_title(title)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=140)
    finally:
        plt.close(fig)
    return fig_path


def render_benchmark_uncertainty_intervals(
    benchmark_uncertainty_rows: Sequence[dict[str, Any]], fig_dir: Path
) -> Path | None:
    """Render horizontal confidence-interval summary across balanced-global bootstrap rows.

    Args:
        benchmark_uncertainty_rows: Rows formatted for ``benchmark_uncertainty.csv``.
        fig_dir: Output figure directory.

    Returns:
        Path to ``benchmark_uncertainty_intervals.png``, or ``None`` when empty.
    """
    rows = [
        r
        for r in benchmark_uncertainty_rows
        if r["value"] is not None
        and r["ci_low"] is not None
        and r["ci_high"] is not None
        and r["uncertainty_type"] == "aggregate_bootstrap"
        and json.loads(str(r["stratum_json"])).get("level") == "balanced_global"
        and all(
            math.isfinite(float(cast(float | str, r[k]))) for k in ("value", "ci_low", "ci_high")
        )
        and float(cast(float | str, r["ci_low"])) <= float(cast(float | str, r["ci_high"]))
    ]
    if not rows:
        return None
    plt, _sns = _load_plotting()
    fig_dir.mkdir(parents=True, exist_ok=True)
    groups_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        meta = json.loads(str(row["metadata_json"]))
        key = (
            str(row["metric_name"]),
            str(meta.get("metric_nominal", "")),
            str(row["nominal"]),
        )
        groups_by_key.setdefault(key, []).append(row)
    groups = sorted(groups_by_key.items())
    fig_path = fig_dir / "benchmark_uncertainty_intervals.png"
    heights = [max(3.0, 0.32 * len(group)) for _, group in groups]
    fig, axes = plt.subplots(
        len(groups),
        1,
        figsize=(9, sum(heights)),
        squeeze=False,
        gridspec_kw={"height_ratios": heights},
    )
    try:
        for ax, (key, group) in zip(axes.flat, groups, strict=True):
            group.sort(key=lambda r: str(r["estimator_name"]))
            values = [float(r["value"]) for r in group]
            low = [float(r["ci_low"]) for r in group]
            high = [float(r["ci_high"]) for r in group]
            y = list(range(len(group)))
            ax.hlines(y, low, high, color="steelblue")
            ax.plot(values, y, "o", color="black")
            ax.set_yticks(y)
            ax.set_yticklabels([str(r["estimator_name"]) for r in group])
            ax.invert_yaxis()
            ax.set_xlabel(key[0])
            metric_level = f" (metric nominal {key[1]})" if key[1] else ""
            ax.set_title(f"{key[0]}{metric_level}: balanced global, CI level {key[2]}")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=140)
    finally:
        plt.close(fig)
    return fig_path


def render_false_positive_lrd(metrics: MetricBundle, fig_dir: Path) -> Path | None:
    """Render horizontal bar chart of balanced-global false-positive LRD rates.

    Args:
        metrics: Evaluated :class:`MetricBundle`.
        fig_dir: Output figure directory.

    Returns:
        Path to ``false_positive_lrd.png``, or ``None`` if no rows exist.
    """
    rows = [
        {"estimator_name": m.estimator_name, "value": m.value}
        for m in metrics.aggregate
        if m.metric_name == "false_positive_lrd_rate"
        and m.stratum.get("level") == "balanced_global"
        and m.value is not None
    ]
    if not rows:
        return None
    plt, _sns = _load_plotting()
    fig_dir.mkdir(parents=True, exist_ok=True)
    dfp = pd.DataFrame(rows).groupby("estimator_name", as_index=True)["value"].mean()
    fig_path = fig_dir / "false_positive_lrd.png"
    fig, ax = plt.subplots(figsize=(6, max(3.0, 0.35 * len(dfp.index))))
    try:
        dfp.sort_values().plot(kind="barh", ax=ax, color="indianred")
        ax.set_xlabel("False-positive LRD rate")
        ax.set_ylabel("Estimator")
        ax.set_title("False-positive LRD")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=140)
    finally:
        plt.close(fig)
    return fig_path
