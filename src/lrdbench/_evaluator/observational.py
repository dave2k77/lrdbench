"""Observational (truth-free) benchmark evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from lrdbench._evaluator.constants import _metric_applies_per_series
from lrdbench._evaluator.ground_truth import GroundTruthEvaluator, _index_estimates
from lrdbench.enums import BenchmarkMode
from lrdbench.paired_metrics import STRESS_PAIR_METRICS
from lrdbench.registries import EstimatorRegistry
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
from lrdbench.validation import validate_metric_admissibility, validate_truth_compatibility


class ObservationalEvaluator(GroundTruthEvaluator):
    """Observational metrics (no truth): runtime, CI width, instability, scale sensitivity proxy."""

    def __init__(self, estimators: EstimatorRegistry) -> None:
        """Initialise the observational evaluator with an estimator registry.

        Args:
            estimators: Registry used to refit estimators on perturbed series
                when computing ``preprocessing_sensitivity``.
        """
        self._estimator_registry = estimators

    def evaluate(
        self,
        manifest: BenchmarkManifest,
        records: Sequence[SeriesRecord],
        estimates: Sequence[EstimateResult],
        *,
        run_id: str | None = None,
    ) -> MetricBundle:
        """Evaluate truth-free metrics for an observational benchmark run.

        Args:
            manifest: Validated manifest in ``observational`` mode.
            records: Observational :class:`SeriesRecord` inputs.
            estimates: Fitted estimator results aligned to ``records``.
            run_id: Optional run identifier overriding ``manifest.manifest_id``.

        Returns:
            Evaluated :class:`MetricBundle` containing only truth-free metrics.

        Raises:
            ValueError: If ``manifest.mode`` is not ``BenchmarkMode.OBSERVATIONAL``.
        """
        if manifest.mode is not BenchmarkMode.OBSERVATIONAL:
            raise ValueError(
                f"ObservationalEvaluator does not support mode {manifest.mode.value!r}"
            )
        idx = _index_estimates(estimates)
        per_series: list[MetricValue] = []
        resolved_run_id = run_id or manifest.manifest_id

        for rec in records:
            for es in manifest.estimator_specs:
                est = idx.get((rec.record_id, es.name))
                if est is None:
                    continue
                validate_truth_compatibility(es, rec)
                sk = stratum_key(rec)
                stratum_dict: dict[str, Any] = dict(stratum_from_record(rec))

                for ms in manifest.metric_specs:
                    validate_metric_admissibility(ms, manifest.mode, rec)
                    if ms.name in STRESS_PAIR_METRICS:
                        continue
                    if ms.name == "preprocessing_sensitivity":
                        per_series.extend(
                            self._preprocessing_sensitivity_rows(
                                run_id=resolved_run_id,
                                manifest=manifest,
                                record=rec,
                                estimator_spec=es,
                                est=est,
                                ms=ms,
                                stratum_dict=stratum_dict,
                                sk=sk,
                            )
                        )
                        continue
                    if not _metric_applies_per_series(ms, es.target_estimand):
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
                            compatible=True,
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

    def _preprocessing_sensitivity_rows(
        self,
        *,
        run_id: str,
        manifest: BenchmarkManifest,
        record: SeriesRecord,
        estimator_spec: EstimatorSpec,
        est: EstimateResult,
        ms: MetricSpec,
        stratum_dict: dict[str, Any],
        sk: tuple[tuple[str, Any], ...],
    ) -> list[MetricValue]:
        meta_base: dict[str, Any] = {"stratum_key": sk}
        if not est.valid or est.point is None or not np.isfinite(est.point):
            return []
        pp_spec = dict(manifest.preprocessing_spec)
        mode_name = str(pp_spec.get("sensitivity_mode", "perturbations")).lower()
        estimator_params = dict(estimator_spec.parameter_schema)
        registry_name = str(
            estimator_params.get("_base_estimator_name", estimator_spec.name)
        ).split("::", 1)[0]
        builder = self._estimator_registry.get(registry_name)
        point_spec = replace(
            estimator_spec,
            supports_ci=False,
            parameter_schema={**estimator_params, "n_bootstrap": 0},
        )
        point_estimator = builder(point_spec)

        if mode_name == "scale":
            eps = float(pp_spec.get("sensitivity_eps", 1e-4))
            scaled = replace(record, values=record.values * (1.0 + eps))
            est2 = point_estimator.fit(scaled)
            if not est2.valid or est2.point is None or not np.isfinite(est2.point):
                return [
                    MetricValue(
                        run_id=run_id,
                        record_id=record.record_id,
                        estimator_name=estimator_spec.name,
                        metric_name=ms.name,
                        value=None,
                        stratum=stratum_dict,
                        metadata={
                            **meta_base,
                            "missing_alt": True,
                            "sensitivity_mode": "scale",
                            "sensitivity_eps": eps,
                        },
                    )
                ]
            sens = abs(float(est2.point) - float(est.point)) / max(eps, 1e-12)
            return [
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=estimator_spec.name,
                    metric_name=ms.name,
                    value=sens,
                    stratum=stratum_dict,
                    metadata={**meta_base, "sensitivity_mode": "scale", "sensitivity_eps": eps},
                )
            ]

        if mode_name != "perturbations":
            raise ValueError(f"unsupported preprocessing.sensitivity_mode: {mode_name!r}")

        x = np.asarray(record.values, dtype=float)
        n = x.size
        perturbations: list[tuple[str, np.ndarray, np.ndarray | None]] = []
        t = np.linspace(-1.0, 1.0, n, dtype=float)
        coef = np.polyfit(t, x, deg=1)
        perturbations.append(("linear_detrend", x - np.polyval(coef, t), record.time_axis))
        lo_q, hi_q = np.quantile(x, [0.005, 0.995])
        perturbations.append(("winsorize_1pct", np.clip(x, float(lo_q), float(hi_q)), record.time_axis))
        trim = max(1, int(round(0.025 * n)))
        if n - 2 * trim >= 4:
            ta_trim = record.time_axis[trim : n - trim] if record.time_axis is not None else None
            perturbations.append(("edge_trim_5pct", x[trim : n - trim], ta_trim))

        deltas: dict[str, float] = {}
        for pname, pvals, ptime in perturbations:
            pert_rec = replace(record, values=np.asarray(pvals, dtype=float), time_axis=ptime)
            est_p = point_estimator.fit(pert_rec)
            if est_p.valid and est_p.point is not None and np.isfinite(est_p.point):
                deltas[pname] = abs(float(est_p.point) - float(est.point))

        if not deltas:
            return [
                MetricValue(
                    run_id=run_id,
                    record_id=record.record_id,
                    estimator_name=estimator_spec.name,
                    metric_name=ms.name,
                    value=None,
                    stratum=stratum_dict,
                    metadata={
                        **meta_base,
                        "missing_alt": True,
                        "sensitivity_mode": "perturbations",
                    },
                )
            ]
        sens = float(np.mean(list(deltas.values())))
        return [
            MetricValue(
                run_id=run_id,
                record_id=record.record_id,
                estimator_name=estimator_spec.name,
                metric_name=ms.name,
                value=sens,
                stratum=stratum_dict,
                metadata={
                    **meta_base,
                    "sensitivity_mode": "perturbations",
                    "perturbation_deltas": deltas,
                    "n_perturbations_valid": len(deltas),
                },
            )
        ]
