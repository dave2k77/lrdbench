"""Ground-truth and stress-test benchmark metric evaluation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from lrdbench._evaluator.classification import _classification_metric_rows
from lrdbench._evaluator.constants import (
    CORRECTION_PAIR_METRICS,
    DISAGREEMENT_METRICS,
    SENSITIVITY_METRICS,
    _default_false_positive_null_max,
    _default_false_positive_threshold,
    _metric_applies_per_series,
)
from lrdbench._evaluator.disagreement import (
    compute_estimator_disagreement_rows,
    compute_parameter_variant_sensitivity_rows,
)
from lrdbench._evaluator.uncertainty import (
    _metric_aggregate_value,
    _pool_stratum_metric_values,
    compute_aggregate_bootstrap_uncertainty,
    compute_benchmark_uncertainty,
    compute_paired_difference_uncertainty,
)
from lrdbench.enums import BenchmarkMode
from lrdbench.interfaces import BaseEvaluator
from lrdbench.metrics_catalog import METRIC_SPECS
from lrdbench.paired_metrics import (
    STRESS_PAIR_METRICS,
    aggregate_paired_mae_ratio,
    stress_pair_rows,
)
from lrdbench.schema import (
    BenchmarkManifest,
    EstimateResult,
    EstimatorSpec,
    MetricBundle,
    MetricSpec,
    MetricValue,
    SeriesRecord,
)
from lrdbench.strata import stratum_from_record, stratum_key
from lrdbench.validation import (
    ManifestValidationError,
    truth_for,
    validate_metric_admissibility,
    validate_truth_compatibility,
)


def _index_estimates(estimates: Sequence[EstimateResult]) -> dict[tuple[str, str], EstimateResult]:
    out: dict[tuple[str, str], EstimateResult] = {}
    for e in estimates:
        out[(e.record_id, e.estimator_name)] = e
    return out


def _ci_interval(est: EstimateResult, alpha: float) -> tuple[float, float] | None:
    if not est.valid or est.point is None or not np.isfinite(est.point):
        return None
    for a, lo, hi in est.bootstrap_cis:
        if abs(float(a) - float(alpha)) < 1e-9 and np.isfinite(lo) and np.isfinite(hi) and lo <= hi:
            return (float(lo), float(hi))
    if (
        not est.bootstrap_cis
        and est.ci_low is not None
        and est.ci_high is not None
        and np.isfinite(est.ci_low)
        and np.isfinite(est.ci_high)
        and est.ci_low <= est.ci_high
        and abs(float(alpha) - 0.95) < 1e-9
    ):
        return (float(est.ci_low), float(est.ci_high))
    return None


class GroundTruthEvaluator(BaseEvaluator):
    """Evaluate estimators on canonical ground-truth and controlled stress-test series."""

    def _collect_record_cross_metrics(
        self,
        *,
        resolved_run_id: str,
        rec: SeriesRecord,
        manifest: BenchmarkManifest,
        idx: dict[tuple[str, str], EstimateResult],
        per_series: list[MetricValue],
    ) -> None:
        sk = stratum_key(rec)
        stratum_dict: dict[str, Any] = dict(stratum_from_record(rec))
        for ms in manifest.metric_specs:
            if ms.name in DISAGREEMENT_METRICS or ms.name in SENSITIVITY_METRICS:
                validate_metric_admissibility(ms, manifest.mode, rec)
        per_series.extend(
            self._estimator_disagreement_rows(
                run_id=resolved_run_id,
                record=rec,
                metric_specs=manifest.metric_specs,
                estimator_specs=manifest.estimator_specs,
                idx=idx,
                stratum_dict=stratum_dict,
                sk=sk,
            )
        )
        per_series.extend(
            self._parameter_variant_sensitivity_rows(
                run_id=resolved_run_id,
                record=rec,
                metric_specs=manifest.metric_specs,
                estimator_specs=manifest.estimator_specs,
                idx=idx,
                stratum_dict=stratum_dict,
                sk=sk,
            )
        )

    def _finalise_bundle(
        self,
        *,
        resolved_run_id: str,
        records: Sequence[SeriesRecord],
        idx: dict[tuple[str, str], EstimateResult],
        per_series: list[MetricValue],
        manifest: BenchmarkManifest,
    ) -> MetricBundle:
        aggregate = list(self._aggregate(resolved_run_id, per_series, manifest))
        aggregate.extend(_classification_metric_rows(resolved_run_id, records, idx, manifest))
        uncertainty = self._benchmark_uncertainty(resolved_run_id, per_series, aggregate, manifest)
        return MetricBundle(
            per_series=tuple(per_series),
            aggregate=tuple(aggregate),
            uncertainty=tuple(uncertainty),
            metadata={},
        )

    def evaluate(
        self,
        manifest: BenchmarkManifest,
        records: Sequence[SeriesRecord],
        estimates: Sequence[EstimateResult],
        *,
        run_id: str | None = None,
    ) -> MetricBundle:
        """Evaluate per-series, aggregate, and uncertainty metrics for GT or stress runs.

        Args:
            manifest: Validated manifest in ``ground_truth`` or ``stress_test`` mode.
            records: Materialised synthetic, contaminated, or corrected series records.
            estimates: Fitted estimator results aligned to ``records``.
            run_id: Optional run identifier overriding ``manifest.manifest_id``.

        Returns:
            Evaluated :class:`MetricBundle`.

        Raises:
            ValueError: If ``manifest.mode`` is not ``GROUND_TRUTH`` or ``STRESS_TEST``.
        """
        if manifest.mode not in (BenchmarkMode.GROUND_TRUTH, BenchmarkMode.STRESS_TEST):
            raise ValueError(f"GroundTruthEvaluator does not support mode {manifest.mode.value!r}")
        idx = _index_estimates(estimates)
        records_by_id = {record.record_id: record for record in records}
        oracle_index: dict[tuple[Any, Any], list[SeriesRecord]] = defaultdict(list)
        for rec in records:
            if rec.annotations.get("preprocessing_kind") == "oracle":
                oracle_index[
                    (rec.annotations.get("pair_group_id"), rec.annotations.get("raw_record_id"))
                ].append(rec)
        for rec_list in oracle_index.values():
            rec_list.sort(key=lambda r: r.record_id)
        per_series: list[MetricValue] = []
        resolved_run_id = run_id or manifest.manifest_id

        for rec in records:
            for es in manifest.estimator_specs:
                est = idx.get((rec.record_id, es.name))
                if est is None and not (
                    manifest.mode is BenchmarkMode.STRESS_TEST
                    and rec.annotations.get("stress_role") == "contaminated"
                ):
                    continue
                try:
                    validate_truth_compatibility(es, rec)
                    compatible = True
                except ManifestValidationError:
                    compatible = False
                sk = stratum_key(rec)
                stratum_dict: dict[str, Any] = dict(stratum_from_record(rec))

                for ms in manifest.metric_specs:
                    validate_metric_admissibility(ms, manifest.mode, rec)
                    if not _metric_applies_per_series(ms, es.target_estimand):
                        continue
                    if ms.name in STRESS_PAIR_METRICS:
                        if manifest.mode is not BenchmarkMode.STRESS_TEST:
                            continue
                        if rec.annotations.get("stress_role") != "contaminated":
                            continue
                        per_series.extend(
                            self._stress_pair_rows(
                                run_id=resolved_run_id,
                                record=rec,
                                estimator_spec=es,
                                est=est,
                                ms=ms,
                                stratum_dict=stratum_dict,
                                sk=sk,
                                idx=idx,
                            )
                        )
                        continue
                    if est is None:
                        continue
                    if ms.name in CORRECTION_PAIR_METRICS:
                        per_series.extend(
                            self._correction_pair_rows(
                                run_id=resolved_run_id,
                                records_by_id=records_by_id,
                                record=rec,
                                estimator_spec=es,
                                est=est,
                                ms=ms,
                                stratum_dict=stratum_dict,
                                sk=sk,
                                idx=idx,
                                oracle_index=oracle_index,
                            )
                        )
                        continue
                    if ms.name in ("bias", "mae", "rmse") and not compatible:
                        continue
                    if ms.name == "coverage_error":
                        continue
                    per_series.extend(
                        self._per_series_rows(
                            run_id=resolved_run_id,
                            record=rec,
                            estimator_spec=es,
                            est=est,
                            ms=ms,
                            stratum_dict=stratum_dict,
                            sk=sk,
                            compatible=compatible,
                        )
                    )

            self._collect_record_cross_metrics(
                resolved_run_id=resolved_run_id,
                rec=rec,
                manifest=manifest,
                idx=idx,
                per_series=per_series,
            )

        return self._finalise_bundle(
            resolved_run_id=resolved_run_id,
            records=records,
            idx=idx,
            per_series=per_series,
            manifest=manifest,
        )

    def _stress_pair_rows(
        self,
        *,
        run_id: str,
        record: SeriesRecord,
        estimator_spec: EstimatorSpec,
        est: EstimateResult | None,
        ms: MetricSpec,
        stratum_dict: dict[str, Any],
        sk: tuple[tuple[str, Any], ...],
        idx: dict[tuple[str, str], EstimateResult],
    ) -> list[MetricValue]:
        clean_id = record.annotations.get("clean_record_id")
        clean_estimate = (
            idx.get((clean_id, estimator_spec.name)) if isinstance(clean_id, str) else None
        )
        return stress_pair_rows(
            run_id=run_id,
            record=record,
            estimator_spec=estimator_spec,
            est=est,
            clean_estimate=clean_estimate,
            ms=ms,
            stratum=stratum_dict,
            stratum_key=sk,
            interval=_ci_interval,
        )

    def _correction_pair_rows(
        self,
        *,
        run_id: str,
        records_by_id: dict[str, SeriesRecord],
        record: SeriesRecord,
        estimator_spec: EstimatorSpec,
        est: EstimateResult,
        ms: MetricSpec,
        stratum_dict: dict[str, Any],
        sk: tuple[tuple[str, Any], ...],
        idx: dict[tuple[str, str], EstimateResult],
        oracle_index: dict[tuple[Any, Any], list[SeriesRecord]] | None = None,
    ) -> list[MetricValue]:
        if record.annotations.get("preprocessing_role") != "corrected":
            return []
        raw_id = record.annotations.get("raw_record_id")
        if not isinstance(raw_id, str):
            return []
        raw_est = idx.get((raw_id, estimator_spec.name))
        if raw_est is None:
            return []

        meta_base: dict[str, Any] = {
            "stratum_key": sk,
            "raw_record_id": raw_id,
            "preprocessing_operator": record.annotations.get("preprocessing_operator"),
            "preprocessing_kind": record.annotations.get("preprocessing_kind"),
            "correction_target": record.annotations.get("correction_target"),
        }

        if ms.name == "correction_drift":
            if (
                not est.valid
                or est.point is None
                or not np.isfinite(est.point)
                or not raw_est.valid
                or raw_est.point is None
                or not np.isfinite(raw_est.point)
            ):
                return []
            return [
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=estimator_spec.name,
                    metric_name=ms.name,
                    value=abs(float(est.point) - float(raw_est.point)),
                    stratum=stratum_dict,
                    metadata=meta_base,
                )
            ]

        truth = truth_for(record, estimator_spec.target_estimand)
        if truth is None or truth.target_value is None or not np.isfinite(truth.target_value):
            return []
        if not est.valid or est.point is None or not np.isfinite(est.point):
            return []
        y = float(truth.target_value)

        if ms.name == "correction_degradation_ratio":
            if not raw_est.valid or raw_est.point is None or not np.isfinite(raw_est.point):
                return []
            raw_err = abs(float(raw_est.point) - y)
            if raw_err < 1e-12:
                return []
            corrected_err = abs(float(est.point) - y)
            return [
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=estimator_spec.name,
                    metric_name=ms.name,
                    value=corrected_err / raw_err,
                    stratum=stratum_dict,
                    metadata=meta_base,
                )
            ]

        if ms.name == "oracle_gap":
            params = dict(ms.parameters)
            if record.annotations.get("preprocessing_kind") != "empirical":
                return []
            empirical_operator = params.get("empirical_operator")
            if (
                empirical_operator is not None
                and record.annotations.get("preprocessing_operator") != empirical_operator
            ):
                return []
            empirical_target = params.get("empirical_target")
            if (
                empirical_target is not None
                and record.annotations.get("correction_target") != empirical_target
            ):
                return []
            oracle = self._find_oracle_record(
                record, records_by_id, params, oracle_index=oracle_index
            )
            if oracle is None:
                return []
            oracle_est = idx.get((oracle.record_id, estimator_spec.name))
            if (
                oracle_est is None
                or not oracle_est.valid
                or oracle_est.point is None
                or not np.isfinite(oracle_est.point)
            ):
                return []
            empirical_err = abs(float(est.point) - y)
            oracle_err = abs(float(oracle_est.point) - y)
            label = params.get("label")
            metric_name = f"oracle_gap:{label}" if label else ms.name
            return [
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=estimator_spec.name,
                    metric_name=metric_name,
                    value=empirical_err - oracle_err,
                    stratum=stratum_dict,
                    metadata={
                        **meta_base,
                        "oracle_gap_label": label,
                        "oracle_record_id": oracle.record_id,
                        "oracle_operator": oracle.annotations.get("preprocessing_operator"),
                        "oracle_correction_target": oracle.annotations.get("correction_target"),
                    },
                )
            ]

        return []

    def _find_oracle_record(
        self,
        record: SeriesRecord,
        records_by_id: dict[str, SeriesRecord],
        params: dict[str, Any],
        *,
        oracle_index: dict[tuple[Any, Any], list[SeriesRecord]] | None = None,
    ) -> SeriesRecord | None:
        group_id = record.annotations.get("pair_group_id")
        raw_id = record.annotations.get("raw_record_id")
        requested_operator = params.get("oracle_operator")
        requested_target = params.get("oracle_target")
        if oracle_index is not None:
            candidates = list(oracle_index.get((group_id, raw_id), ()))
        else:
            candidates = sorted(
                (
                    rec
                    for rec in records_by_id.values()
                    if rec.annotations.get("pair_group_id") == group_id
                    and rec.annotations.get("raw_record_id") == raw_id
                    and rec.annotations.get("preprocessing_kind") == "oracle"
                ),
                key=lambda rec: rec.record_id,
            )
        if requested_operator is not None:
            candidates = [
                rec
                for rec in candidates
                if rec.annotations.get("preprocessing_operator") == requested_operator
            ]
        if requested_target is not None:
            candidates = [
                rec
                for rec in candidates
                if rec.annotations.get("correction_target") == requested_target
            ]
        if not candidates:
            return None
        return candidates[0]

    def _per_series_rows(
        self,
        *,
        run_id: str,
        record: SeriesRecord,
        estimator_spec: EstimatorSpec,
        est: EstimateResult,
        ms: MetricSpec,
        stratum_dict: dict[str, Any],
        sk: tuple[tuple[str, Any], ...],
        compatible: bool,
    ) -> list[MetricValue]:
        truth = truth_for(record, estimator_spec.target_estimand)
        rows: list[MetricValue] = []
        meta_base: dict[str, Any] = {"stratum_key": sk}

        if ms.name == "validity_rate":
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=estimator_spec.name,
                    metric_name=ms.name,
                    value=1.0 if est.valid else 0.0,
                    stratum=stratum_dict,
                    metadata=meta_base,
                )
            )
            return rows
        if ms.name == "runtime":
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=estimator_spec.name,
                    metric_name=ms.name,
                    value=float(est.runtime_seconds or 0.0),
                    stratum=stratum_dict,
                    metadata=meta_base,
                )
            )
            return rows
        if ms.name in ("bias", "mae", "rmse"):
            if truth is None or truth.target_value is None or not np.isfinite(truth.target_value):
                return rows
            if not est.valid or est.point is None or not np.isfinite(est.point):
                return [
                    MetricValue(
                        run_id=run_id,
                        record_id=record.record_id,
                        estimator_name=estimator_spec.name,
                        metric_name=ms.name,
                        value=None,
                        stratum=stratum_dict,
                        metadata={**meta_base, "missing_reason": "invalid_point"},
                    )
                ]
            y = float(truth.target_value)
            yhat = float(est.point)
            err = yhat - y
            val: float = err if ms.name == "bias" else (abs(err) if ms.name == "mae" else err**2)
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=estimator_spec.name,
                    metric_name=ms.name,
                    value=val,
                    stratum=stratum_dict,
                    metadata=meta_base,
                )
            )
            return rows

        if ms.name == "coverage":
            if (
                not compatible
                or truth is None
                or truth.target_value is None
                or not np.isfinite(truth.target_value)
            ):
                return rows
            y_star = float(truth.target_value)
            for alpha in ms.nominal_levels:
                bounds = _ci_interval(est, alpha)
                if bounds is None:
                    rows.append(
                        MetricValue(
                            run_id=run_id,
                            record_id=record.record_id,
                            estimator_name=estimator_spec.name,
                            metric_name=ms.name,
                            value=None,
                            stratum=stratum_dict,
                            metadata={**meta_base, "nominal": alpha, "missing_ci": True},
                        )
                    )
                    continue
                lo, hi = bounds
                rows.append(
                    MetricValue(
                        run_id=run_id,
                        record_id=record.record_id,
                        estimator_name=estimator_spec.name,
                        metric_name=ms.name,
                        value=1.0 if lo <= y_star <= hi else 0.0,
                        stratum=stratum_dict,
                        metadata={**meta_base, "nominal": alpha},
                    )
                )
            return rows

        if ms.name == "ci_availability":
            for alpha in ms.nominal_levels:
                rows.append(
                    MetricValue(
                        run_id=run_id,
                        record_id=record.record_id,
                        estimator_name=estimator_spec.name,
                        metric_name=ms.name,
                        value=float(_ci_interval(est, alpha) is not None),
                        stratum=stratum_dict,
                        metadata={**meta_base, "nominal": alpha},
                    )
                )
            return rows

        if ms.name == "ci_width":
            for alpha in ms.nominal_levels:
                bounds = _ci_interval(est, alpha)
                if bounds is None:
                    rows.append(
                        MetricValue(
                            run_id=run_id,
                            record_id=record.record_id,
                            estimator_name=estimator_spec.name,
                            metric_name=ms.name,
                            value=None,
                            stratum=stratum_dict,
                            metadata={**meta_base, "nominal": alpha, "missing_ci": True},
                        )
                    )
                else:
                    lo, hi = bounds
                    rows.append(
                        MetricValue(
                            run_id=run_id,
                            record_id=record.record_id,
                            estimator_name=estimator_spec.name,
                            metric_name=ms.name,
                            value=float(hi - lo),
                            stratum=stratum_dict,
                            metadata={**meta_base, "nominal": alpha},
                        )
                    )
            return rows

        if ms.name in {"false_positive_lrd_rate", "persistence_exceedance_rate"}:
            if (
                not compatible
                or truth is None
                or truth.target_value is None
                or not np.isfinite(truth.target_value)
            ):
                return rows
            if not est.valid or est.point is None or not np.isfinite(est.point):
                return rows
            params = dict(ms.parameters)
            default_threshold = _default_false_positive_threshold(estimator_spec.target_estimand)
            default_null_max = _default_false_positive_null_max(estimator_spec.target_estimand)
            raw_threshold = params.get("threshold", default_threshold)
            raw_null_max = params.get("null_max", default_null_max)
            if raw_threshold is None or raw_null_max is None:
                return rows
            threshold = float(raw_threshold)
            null_max = float(raw_null_max)
            if float(truth.target_value) > null_max:
                return rows
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=estimator_spec.name,
                    metric_name=ms.name,
                    value=1.0 if float(est.point) >= threshold else 0.0,
                    stratum=stratum_dict,
                    metadata={
                        **meta_base,
                        "threshold": threshold,
                        "null_max": null_max,
                        "truth_target_value": float(truth.target_value),
                        "decision_rule": "point_estimate_at_or_above_threshold",
                        "calibrated_significance_test": False,
                    },
                )
            )
            return rows

        if ms.name == "instability":
            if not est.valid:
                return rows
            raw = est.diagnostics.get("bootstrap_point_std")
            if raw is None or not np.isfinite(raw):
                return rows
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=estimator_spec.name,
                    metric_name=ms.name,
                    value=float(raw),
                    stratum=stratum_dict,
                    metadata=meta_base,
                )
            )
            return rows

        if ms.name not in METRIC_SPECS:
            raise ValueError(f"unsupported metric: {ms.name}")
        return rows

    def _estimator_disagreement_rows(
        self,
        *,
        run_id: str,
        record: SeriesRecord,
        metric_specs: Sequence[MetricSpec],
        estimator_specs: Sequence[EstimatorSpec],
        idx: dict[tuple[str, str], EstimateResult],
        stratum_dict: dict[str, Any],
        sk: tuple[tuple[str, Any], ...],
    ) -> list[MetricValue]:
        return compute_estimator_disagreement_rows(
            run_id=run_id,
            record=record,
            metric_specs=metric_specs,
            estimator_specs=estimator_specs,
            idx=idx,
            stratum_dict=stratum_dict,
            sk=sk,
        )

    def _parameter_variant_sensitivity_rows(
        self,
        *,
        run_id: str,
        record: SeriesRecord,
        metric_specs: Sequence[MetricSpec],
        estimator_specs: Sequence[EstimatorSpec],
        idx: dict[tuple[str, str], EstimateResult],
        stratum_dict: dict[str, Any],
        sk: tuple[tuple[str, Any], ...],
    ) -> list[MetricValue]:
        return compute_parameter_variant_sensitivity_rows(
            run_id=run_id,
            record=record,
            metric_specs=metric_specs,
            estimator_specs=estimator_specs,
            idx=idx,
            stratum_dict=stratum_dict,
            sk=sk,
        )

    def _aggregate(
        self,
        run_id: str,
        per_series: list[MetricValue],
        manifest: BenchmarkManifest,
    ) -> list[MetricValue]:
        grouped: dict[tuple[str, str, Any, Any], list[MetricValue]] = defaultdict(list)
        ratio_rows = []
        for mv in per_series:
            if mv.metric_name == "paired_mae_ratio":
                ratio_rows.append(mv)
                continue
            sk = mv.metadata.get("stratum_key")
            if isinstance(sk, tuple):
                grouped[(mv.estimator_name, mv.metric_name, sk, mv.metadata.get("nominal"))].append(
                    mv
                )

        out: list[MetricValue] = []
        for (ename, mname, sk, nominal), group in grouped.items():
            vals = [float(m.value) for m in group if m.value is not None and np.isfinite(m.value)]
            value = _metric_aggregate_value(mname, vals) if vals else None
            meta: dict[str, Any] = {
                "aggregation": "mean_within_stratum",
                "stratum_key": sk,
                "n_attempted": len(group),
                "n_included": len(vals),
                "n_missing": len(group) - len(vals),
            }
            if nominal is not None:
                meta["nominal"] = nominal
            out.append(
                MetricValue(
                    run_id=run_id,
                    record_id=None,
                    estimator_name=ename,
                    metric_name=mname,
                    value=value,
                    stratum=dict(group[0].stratum),
                    metadata=meta,
                )
            )

        cov_err_specs = [m for m in manifest.metric_specs if m.name == "coverage_error"]
        if cov_err_specs:
            requested_levels = {
                round(float(level), 9)
                for spec in cov_err_specs
                for level in spec.nominal_levels
            }
            for mv in list(out):
                nominal = mv.metadata.get("nominal")
                if (
                    mv.metric_name == "coverage"
                    and nominal is not None
                    and (not requested_levels or round(float(nominal), 9) in requested_levels)
                ):
                    out.append(
                        replace(
                            mv,
                            metric_name="coverage_error",
                            value=abs(mv.value - float(nominal)) if mv.value is not None else None,
                            metadata={**mv.metadata, "aggregation": "coverage_error_from_coverage"},
                        )
                    )

        by_key: dict[tuple[str, str, Any], list[MetricValue]] = defaultdict(list)
        for mv in out:
            by_key[(mv.estimator_name, mv.metric_name, mv.metadata.get("nominal"))].append(mv)
        global_rows: list[MetricValue] = []
        for (ename, mname, nominal), group in by_key.items():
            values = [float(m.value) for m in group if m.value is not None]
            metadata = {
                "aggregation": "rms_over_strata" if mname == "rmse" else "mean_over_strata",
                "n_strata_attempted": len(group),
                "n_strata_included": len(values),
                "n_attempted": sum(m.metadata["n_attempted"] for m in group),
                "n_included": sum(m.metadata["n_included"] for m in group),
                "n_missing": sum(m.metadata["n_missing"] for m in group),
            }
            if nominal is not None:
                metadata["nominal"] = nominal
            global_rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=None,
                    estimator_name=ename,
                    metric_name=mname,
                    value=_pool_stratum_metric_values(mname, values) if values else None,
                    stratum={"level": "balanced_global"},
                    metadata=metadata,
                )
            )
        if ratio_rows:
            metric = next(m for m in manifest.metric_specs if m.name == "paired_mae_ratio")
            out.extend(
                aggregate_paired_mae_ratio(
                    run_id, ratio_rows, float(metric.parameters.get("denominator_epsilon", 1e-12))
                )
            )
        return out + global_rows

    def _benchmark_uncertainty(
        self,
        run_id: str,
        per_series: list[MetricValue],
        aggregate: list[MetricValue],
        manifest: BenchmarkManifest,
    ) -> list[MetricValue]:
        return compute_benchmark_uncertainty(run_id, per_series, aggregate, manifest)

    def _aggregate_bootstrap_uncertainty(
        self,
        *,
        run_id: str,
        per_series: list[MetricValue],
        aggregate: list[MetricValue],
        rng: np.random.Generator,
        n_boot: int,
        levels: tuple[float, ...],
        metric_filter: set[str],
    ) -> list[MetricValue]:
        return compute_aggregate_bootstrap_uncertainty(
            run_id=run_id,
            per_series=per_series,
            aggregate=aggregate,
            rng=rng,
            n_boot=n_boot,
            levels=levels,
            metric_filter=metric_filter,
        )

    def _paired_difference_uncertainty(
        self,
        *,
        run_id: str,
        per_series: list[MetricValue],
        rng: np.random.Generator,
        n_boot: int,
        levels: tuple[float, ...],
        metric_filter: set[str],
    ) -> list[MetricValue]:
        return compute_paired_difference_uncertainty(
            run_id=run_id,
            per_series=per_series,
            rng=rng,
            n_boot=n_boot,
            levels=levels,
            metric_filter=metric_filter,
        )
