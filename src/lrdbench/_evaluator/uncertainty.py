"""Chunked bootstrap uncertainty and paired difference intervals over evaluated metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np

from lrdbench.schema import BenchmarkManifest, MetricValue
from lrdbench.validation import validate_ratio_uncertainty


def _pool_stratum_metric_values(metric_name: str, values: np.ndarray | Sequence[float]) -> float:
    arr = np.asarray(values, dtype=float)
    if metric_name == "rmse":
        return float(np.sqrt(np.mean(arr * arr)))
    return float(np.mean(arr))


def _metric_aggregate_value(metric_name: str, vals: Sequence[float]) -> float:
    if metric_name == "rmse":
        return float((sum(vals) / len(vals)) ** 0.5)
    return float(sum(vals) / len(vals))


def _bootstrap_agg_samples(
    rng: np.random.Generator,
    values: np.ndarray,
    metric_name: str,
    n_boot: int,
    *,
    pooled_strata: bool = False,
) -> np.ndarray:
    if n_boot <= 0 or values.size == 0:
        return np.empty(0, dtype=float)
    m = int(values.size)
    chunk = max(1, min(n_boot, 2_000_000 // max(1, m)))
    out = np.empty(n_boot, dtype=float)
    use_rms = metric_name == "rmse"
    base = (values * values) if (pooled_strata and use_rms) else values
    pos = 0
    while pos < n_boot:
        b = min(chunk, n_boot - pos)
        idx = rng.integers(0, m, size=(b, m))
        means = np.mean(base[idx], axis=1)
        out[pos : pos + b] = np.sqrt(means) if use_rms else means
        pos += b
    return out


def _bootstrap_paired_diff_samples(
    rng: np.random.Generator,
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    metric_name: str,
    n_boot: int,
    *,
    pooled_strata: bool = False,
) -> np.ndarray:
    if n_boot <= 0 or a_vals.size == 0:
        return np.empty(0, dtype=float)
    m = int(a_vals.size)
    chunk = max(1, min(n_boot, 1_500_000 // max(1, m)))
    out = np.empty(n_boot, dtype=float)
    use_rms = metric_name == "rmse"
    base_a = (a_vals * a_vals) if (pooled_strata and use_rms) else a_vals
    base_b = (b_vals * b_vals) if (pooled_strata and use_rms) else b_vals
    pos = 0
    while pos < n_boot:
        b = min(chunk, n_boot - pos)
        idx = rng.integers(0, m, size=(b, m))
        mean_a = np.mean(base_a[idx], axis=1)
        mean_b = np.mean(base_b[idx], axis=1)
        if use_rms:
            out[pos : pos + b] = np.sqrt(mean_a) - np.sqrt(mean_b)
        else:
            out[pos : pos + b] = mean_a - mean_b
        pos += b
    return out


def _percentile_interval(
    samples: Sequence[float] | np.ndarray, level: float
) -> tuple[float, float]:
    arr = np.asarray(samples, dtype=float)
    tail = (1.0 - float(level)) / 2.0
    return (float(np.quantile(arr, tail)), float(np.quantile(arr, 1.0 - tail)))


def compute_aggregate_bootstrap_uncertainty(
    *,
    run_id: str,
    per_series: list[MetricValue],
    aggregate: list[MetricValue],
    rng: np.random.Generator,
    n_boot: int,
    levels: tuple[float, ...],
    metric_filter: set[str],
) -> list[MetricValue]:
    """Bootstrap within-stratum and over-strata benchmark aggregate intervals.

    Args:
        run_id: Benchmark run identifier.
        per_series: Evaluated per-series :class:`MetricValue` rows.
        aggregate: Evaluated stratum-level aggregate :class:`MetricValue` rows.
        rng: NumPy random number generator for bootstrap resampling.
        n_boot: Number of bootstrap replicates.
        levels: Nominal confidence interval coverage levels in ``(0, 1)``.
        metric_filter: Metric names to bootstrap (empty boots all eligible metrics).

    Returns:
        List of ``uncertainty`` scope :class:`MetricValue` rows.
    """
    grouped: dict[tuple[str, str, Any, Any], list[float]] = defaultdict(list)
    strata: dict[tuple[str, str, Any, Any], dict[str, Any]] = {}
    for mv in per_series:
        if mv.value is None or not np.isfinite(mv.value) or mv.record_id is None:
            continue
        if metric_filter and mv.metric_name not in metric_filter:
            continue
        sk_t = mv.metadata.get("stratum_key")
        if not isinstance(sk_t, tuple):
            continue
        key = (mv.estimator_name, mv.metric_name, sk_t, mv.metadata.get("nominal"))
        grouped[key].append(float(mv.value))
        strata[key] = dict(mv.stratum)

    rows: list[MetricValue] = []
    for key, vals in grouped.items():
        if not vals:
            continue
        ename, metric_name, sk_t, nominal = key
        values = np.asarray(vals, dtype=float)
        samples = _bootstrap_agg_samples(rng, values, metric_name, n_boot, pooled_strata=False)
        point = _metric_aggregate_value(metric_name, vals)
        for level in levels:
            lo, hi = _percentile_interval(samples, level)
            metadata: dict[str, Any] = {
                "uncertainty_type": "aggregate_bootstrap",
                "aggregation": "bootstrap_within_stratum",
                "stratum_key": sk_t,
                "n_bootstrap": n_boot,
                "n_observations": len(vals),
                "nominal": level,
                "ci_low": lo,
                "ci_high": hi,
            }
            if nominal is not None:
                metadata["metric_nominal"] = nominal
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=None,
                    estimator_name=ename,
                    metric_name=metric_name,
                    value=point,
                    stratum=strata[key],
                    metadata=metadata,
                )
            )

    global_grouped: dict[tuple[str, str, Any], list[MetricValue]] = defaultdict(list)
    for mv in aggregate:
        if mv.value is None or not np.isfinite(mv.value):
            continue
        if metric_filter and mv.metric_name not in metric_filter:
            continue
        if mv.stratum.get("level") == "balanced_global":
            continue
        global_grouped[(mv.estimator_name, mv.metric_name, mv.metadata.get("nominal"))].append(mv)

    for (ename, metric_name, metric_nominal), mvs in global_grouped.items():
        values = np.asarray(
            [float(mv.value) for mv in mvs if mv.value is not None and np.isfinite(mv.value)],
            dtype=float,
        )
        if values.size == 0:
            continue
        samples = _bootstrap_agg_samples(rng, values, metric_name, n_boot, pooled_strata=True)
        point = _pool_stratum_metric_values(metric_name, values)
        for level in levels:
            lo, hi = _percentile_interval(samples, level)
            metadata = {
                "uncertainty_type": "aggregate_bootstrap",
                "aggregation": "bootstrap_over_strata",
                "n_bootstrap": n_boot,
                "n_strata": int(values.size),
                "nominal": level,
                "ci_low": lo,
                "ci_high": hi,
            }
            if metric_nominal is not None:
                metadata["metric_nominal"] = metric_nominal
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=None,
                    estimator_name=ename,
                    metric_name=metric_name,
                    value=point,
                    stratum={"level": "balanced_global"},
                    metadata=metadata,
                )
            )
    return rows


def compute_paired_difference_uncertainty(
    *,
    run_id: str,
    per_series: list[MetricValue],
    rng: np.random.Generator,
    n_boot: int,
    levels: tuple[float, ...],
    metric_filter: set[str],
) -> list[MetricValue]:
    """Bootstrap within-stratum and over-strata paired estimator difference intervals.

    Args:
        run_id: Benchmark run identifier.
        per_series: Evaluated per-series :class:`MetricValue` rows.
        rng: NumPy random number generator for paired resampling.
        n_boot: Number of bootstrap replicates.
        levels: Nominal confidence interval coverage levels in ``(0, 1)``.
        metric_filter: Metric names eligible for paired comparison.

    Returns:
        List of paired difference :class:`MetricValue` rows.
    """
    by_group: dict[tuple[str, Any, Any], dict[str, dict[str, MetricValue]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for mv in per_series:
        if mv.value is None or not np.isfinite(mv.value) or mv.record_id is None:
            continue
        if metric_filter and mv.metric_name not in metric_filter:
            continue
        sk_t = mv.metadata.get("stratum_key")
        if not isinstance(sk_t, tuple):
            continue
        by_group[(mv.metric_name, sk_t, mv.metadata.get("nominal"))][mv.record_id][
            mv.estimator_name
        ] = mv

    rows: list[MetricValue] = []
    stratum_pairs: dict[tuple[str, Any, str, str], list[tuple[float, float]]] = defaultdict(list)
    for (metric_name, sk_t, metric_nominal), by_record in by_group.items():
        estimator_names = sorted(
            {ename for estimator_map in by_record.values() for ename in estimator_map}
        )
        for est_a, est_b in combinations(estimator_names, 2):
            a_list: list[float] = []
            b_list: list[float] = []
            stratum: dict[str, Any] | None = None
            for estimator_map in by_record.values():
                mv_a = estimator_map.get(est_a)
                mv_b = estimator_map.get(est_b)
                if mv_a is None or mv_b is None or mv_a.value is None or mv_b.value is None:
                    continue
                a_list.append(float(mv_a.value))
                b_list.append(float(mv_b.value))
                stratum = dict(mv_a.stratum)
            if not a_list:
                continue
            a_vals = np.asarray(a_list, dtype=float)
            b_vals = np.asarray(b_list, dtype=float)
            agg_a = _metric_aggregate_value(metric_name, a_list)
            agg_b = _metric_aggregate_value(metric_name, b_list)
            stratum_pairs[(metric_name, metric_nominal, est_a, est_b)].append((agg_a, agg_b))
            point = agg_a - agg_b
            samples = _bootstrap_paired_diff_samples(
                rng, a_vals, b_vals, metric_name, n_boot, pooled_strata=False
            )
            for level in levels:
                lo, hi = _percentile_interval(samples, level)
                metadata: dict[str, Any] = {
                    "uncertainty_type": "paired_bootstrap_difference",
                    "aggregation": "paired_bootstrap_within_stratum",
                    "stratum_key": sk_t,
                    "estimator_a": est_a,
                    "estimator_b": est_b,
                    "n_bootstrap": n_boot,
                    "n_pairs": int(a_vals.size),
                    "nominal": level,
                    "ci_low": lo,
                    "ci_high": hi,
                }
                if metric_nominal is not None:
                    metadata["metric_nominal"] = metric_nominal
                rows.append(
                    MetricValue(
                        run_id=run_id,
                        record_id=None,
                        estimator_name=f"{est_a}__minus__{est_b}",
                        metric_name=metric_name,
                        value=point,
                        stratum=stratum or {},
                        metadata=metadata,
                    )
                )

    for (metric_name, metric_nominal, est_a, est_b), pairs in sorted(stratum_pairs.items()):
        sa = np.asarray([p[0] for p in pairs], dtype=float)
        sb = np.asarray([p[1] for p in pairs], dtype=float)
        point_global = _pool_stratum_metric_values(metric_name, sa) - _pool_stratum_metric_values(
            metric_name, sb
        )
        samples_global = _bootstrap_paired_diff_samples(
            rng, sa, sb, metric_name, n_boot, pooled_strata=True
        )
        for level in levels:
            lo, hi = _percentile_interval(samples_global, level)
            metadata_global: dict[str, Any] = {
                "uncertainty_type": "paired_bootstrap_difference",
                "aggregation": "paired_bootstrap_over_strata",
                "estimator_a": est_a,
                "estimator_b": est_b,
                "n_bootstrap": n_boot,
                "n_strata": int(sa.size),
                "nominal": level,
                "ci_low": lo,
                "ci_high": hi,
            }
            if metric_nominal is not None:
                metadata_global["metric_nominal"] = metric_nominal
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=None,
                    estimator_name=f"{est_a}__minus__{est_b}",
                    metric_name=metric_name,
                    value=point_global,
                    stratum={"level": "balanced_global"},
                    metadata=metadata_global,
                )
            )
    return rows


def compute_benchmark_uncertainty(
    run_id: str,
    per_series: list[MetricValue],
    aggregate: list[MetricValue],
    manifest: BenchmarkManifest,
) -> list[MetricValue]:
    """Compute bootstrap aggregate and optional paired-difference uncertainty rows.

    Args:
        run_id: Benchmark run identifier.
        per_series: Evaluated per-series :class:`MetricValue` rows.
        aggregate: Evaluated stratum-level aggregate :class:`MetricValue` rows.
        manifest: Validated benchmark manifest carrying ``uncertainty_spec``.

    Returns:
        Combined list of aggregate and paired-difference uncertainty rows.
    """
    spec = dict(manifest.uncertainty_spec)
    if not spec or spec.get("enabled") is False:
        return []

    validate_ratio_uncertainty({m.name for m in manifest.metric_specs}, spec)

    n_boot = int(spec.get("n_bootstrap", 200))
    levels = tuple(float(x) for x in spec.get("ci_levels", (0.95,)))
    seed = int(spec.get("seed", manifest.seed_spec.get("global_seed", 0)))
    rng = np.random.default_rng(seed)

    metric_filter = {str(x) for x in spec.get("metrics", ())}
    paired_filter = {str(x) for x in spec.get("paired_metrics", ())}

    rows: list[MetricValue] = []
    rows.extend(
        compute_aggregate_bootstrap_uncertainty(
            run_id=run_id,
            per_series=per_series,
            aggregate=aggregate,
            rng=rng,
            n_boot=n_boot,
            levels=levels,
            metric_filter=metric_filter,
        )
    )
    if bool(spec.get("paired", False)):
        rows.extend(
            compute_paired_difference_uncertainty(
                run_id=run_id,
                per_series=per_series,
                rng=rng,
                n_boot=n_boot,
                levels=levels,
                metric_filter=paired_filter or metric_filter,
            )
        )
    return rows
