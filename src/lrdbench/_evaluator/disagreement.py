"""Cross-estimator disagreement and parameter-variant sensitivity metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
from math import sqrt
from typing import Any

import numpy as np

from lrdbench._evaluator.constants import DISAGREEMENT_METRICS, SENSITIVITY_METRICS
from lrdbench.schema import EstimateResult, EstimatorSpec, MetricSpec, MetricValue, SeriesRecord


def _valid_point(est: EstimateResult | None) -> float | None:
    if est is None or not est.valid or est.point is None or not np.isfinite(est.point):
        return None
    return float(est.point)


def _population_std(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    mean = sum(vals) / len(vals)
    return sqrt(sum((x - mean) ** 2 for x in vals) / len(vals))


def _mean_abs_pairwise(vals: Sequence[float]) -> float:
    pairs = list(combinations(vals, 2))
    if not pairs:
        return 0.0
    return float(sum(abs(a - b) for a, b in pairs) / len(pairs))


def compute_estimator_disagreement_rows(
    *,
    run_id: str,
    record: SeriesRecord,
    metric_specs: Sequence[MetricSpec],
    estimator_specs: Sequence[EstimatorSpec],
    idx: dict[tuple[str, str], EstimateResult],
    stratum_dict: dict[str, Any],
    sk: tuple[tuple[str, Any], ...],
) -> list[MetricValue]:
    """Compute per-record cross-estimator, pairwise, and family-level disagreement metrics.

    Args:
        run_id: Benchmark run identifier.
        record: Evaluated series record.
        metric_specs: Manifest metric specifications.
        estimator_specs: Manifest estimator specifications.
        idx: Mapping ``(record_id, estimator_name) -> EstimateResult``.
        stratum_dict: Stratum attributes copied onto output rows.
        sk: Hashable sorted stratum key tuple.

    Returns:
        List of emitted disagreement :class:`MetricValue` rows.
    """
    requested = {m.name: m for m in metric_specs if m.name in DISAGREEMENT_METRICS}
    if not requested:
        return []

    min_estimators = min(
        int(dict(ms.parameters).get("min_estimators", 2)) for ms in requested.values()
    )
    specs_by_estimand: dict[str, list[EstimatorSpec]] = defaultdict(list)
    for es in estimator_specs:
        specs_by_estimand[es.target_estimand].append(es)
    multi_estimand = len(specs_by_estimand) > 1

    rows: list[MetricValue] = []
    for target_estimand, group_specs in specs_by_estimand.items():
        valid: list[tuple[EstimatorSpec, float]] = []
        missing: list[str] = []
        for es in group_specs:
            point = _valid_point(idx.get((record.record_id, es.name)))
            if point is None:
                missing.append(es.name)
            else:
                valid.append((es, point))

        if len(valid) < min_estimators:
            continue

        suffix = f"::{target_estimand}" if multi_estimand else ""
        meta_base: dict[str, Any] = {
            "stratum_key": sk,
            "target_estimand": target_estimand,
            "n_estimators": len(valid),
            "estimator_names": tuple(es.name for es, _ in valid),
            "estimator_families": tuple(es.family for es, _ in valid),
        }
        if missing:
            meta_base["missing_estimator_names"] = tuple(missing)

        if "cross_estimator_dispersion" in requested:
            points = [point for _, point in valid]
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=f"__all_estimators__{suffix}",
                    metric_name="cross_estimator_dispersion",
                    value=_population_std(points),
                    stratum=stratum_dict,
                    metadata={**meta_base, "center": sum(points) / len(points)},
                )
            )

        if "pairwise_estimator_disagreement" in requested:
            for (es_a, point_a), (es_b, point_b) in combinations(valid, 2):
                rows.append(
                    MetricValue(
                        run_id=run_id,
                        record_id=record.record_id,
                        estimator_name=f"{es_a.name}__vs__{es_b.name}",
                        metric_name="pairwise_estimator_disagreement",
                        value=abs(point_a - point_b),
                        stratum=stratum_dict,
                        metadata={
                            **meta_base,
                            "estimator_a": es_a.name,
                            "estimator_b": es_b.name,
                            "family_a": es_a.family,
                            "family_b": es_b.family,
                        },
                    )
                )

        if "family_level_disagreement" in requested:
            by_family: dict[str, list[tuple[EstimatorSpec, float]]] = defaultdict(list)
            for es, point in valid:
                by_family[es.family].append((es, point))

            for family, family_vals in by_family.items():
                if len(family_vals) < min_estimators:
                    continue
                rows.append(
                    MetricValue(
                        run_id=run_id,
                        record_id=record.record_id,
                        estimator_name=f"family:{family}{suffix}",
                        metric_name="family_level_disagreement",
                        value=_mean_abs_pairwise([point for _, point in family_vals]),
                        stratum=stratum_dict,
                        metadata={
                            **meta_base,
                            "comparison_scope": "within_family",
                            "family": family,
                            "family_estimator_names": tuple(es.name for es, _ in family_vals),
                        },
                    )
                )

            for family_a, family_b in combinations(sorted(by_family), 2):
                vals_a = by_family[family_a]
                vals_b = by_family[family_b]
                disagreements = [
                    abs(point_a - point_b) for _, point_a in vals_a for _, point_b in vals_b
                ]
                rows.append(
                    MetricValue(
                        run_id=run_id,
                        record_id=record.record_id,
                        estimator_name=f"family:{family_a}__vs__{family_b}{suffix}",
                        metric_name="family_level_disagreement",
                        value=float(sum(disagreements) / len(disagreements)),
                        stratum=stratum_dict,
                        metadata={
                            **meta_base,
                            "comparison_scope": "between_family",
                            "family_a": family_a,
                            "family_b": family_b,
                            "family_a_estimator_names": tuple(es.name for es, _ in vals_a),
                            "family_b_estimator_names": tuple(es.name for es, _ in vals_b),
                        },
                    )
                )

    return rows


def compute_parameter_variant_sensitivity_rows(
    *,
    run_id: str,
    record: SeriesRecord,
    metric_specs: Sequence[MetricSpec],
    estimator_specs: Sequence[EstimatorSpec],
    idx: dict[tuple[str, str], EstimateResult],
    stratum_dict: dict[str, Any],
    sk: tuple[tuple[str, Any], ...],
) -> list[MetricValue]:
    """Compute per-record dispersion and max drift across variants of each base estimator.

    Args:
        run_id: Benchmark run identifier.
        record: Evaluated series record.
        metric_specs: Manifest metric specifications.
        estimator_specs: Manifest estimator specifications containing variants.
        idx: Mapping ``(record_id, estimator_name) -> EstimateResult``.
        stratum_dict: Stratum attributes copied onto output rows.
        sk: Hashable sorted stratum key tuple.

    Returns:
        List of emitted variant sensitivity :class:`MetricValue` rows.
    """
    requested = {m.name: m for m in metric_specs if m.name in SENSITIVITY_METRICS}
    if not requested:
        return []

    grouped: dict[str, list[tuple[EstimatorSpec, str, float]]] = defaultdict(list)
    for es in estimator_specs:
        params = dict(es.parameter_schema)
        base_name = params.get("_base_estimator_name")
        variant_name = params.get("_variant_name")
        if base_name is None or variant_name is None:
            continue
        point = _valid_point(idx.get((record.record_id, es.name)))
        if point is None:
            continue
        grouped[str(base_name)].append((es, str(variant_name), point))

    if not grouped:
        return []

    min_variants = min(
        int(dict(ms.parameters).get("min_variants", 2)) for ms in requested.values()
    )
    rows: list[MetricValue] = []
    for base_name, variants in sorted(grouped.items()):
        if len(variants) < min_variants:
            continue
        points = [point for _, _, point in variants]
        meta_base: dict[str, Any] = {
            "stratum_key": sk,
            "base_estimator_name": base_name,
            "n_variants": len(variants),
            "variant_estimator_names": tuple(es.name for es, _, _ in variants),
            "variant_names": tuple(name for _, name, _ in variants),
        }

        if "parameter_variant_sensitivity" in requested:
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=base_name,
                    metric_name="parameter_variant_sensitivity",
                    value=_population_std(points),
                    stratum=stratum_dict,
                    metadata={**meta_base, "center": sum(points) / len(points)},
                )
            )

        if "max_variant_drift" in requested:
            drift = max(abs(a - b) for a, b in combinations(points, 2))
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=base_name,
                    metric_name="max_variant_drift",
                    value=float(drift),
                    stratum=stratum_dict,
                    metadata=meta_base,
                )
            )

    return rows
