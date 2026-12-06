"""Population-level classification metrics for decision (``lrd_class``) estimators."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from lrdbench._evaluator.constants import CLASSIFICATION_METRICS, estimand_kind
from lrdbench.schema import BenchmarkManifest, EstimateResult, MetricValue, SeriesRecord
from lrdbench.validation import truth_for


def _roc_auc(scores: Sequence[float], labels: Sequence[float]) -> float | None:
    """Rank-based ROC-AUC (Mann-Whitney U), robust to ties; ``None`` if single-class."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y >= 0.5]
    neg = [s for s, y in zip(scores, labels, strict=True) if y < 0.5]
    if not pos or not neg:
        return None
    scores_arr = np.asarray(scores, dtype=float)
    order = np.argsort(scores_arr, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores_arr[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based average rank for ties
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    labels_arr = np.asarray(labels, dtype=float)
    rank_pos = float(ranks[labels_arr >= 0.5].sum())
    n_pos = len(pos)
    n_neg = len(neg)
    auc = (rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _confusion_at_threshold(
    scores: Sequence[float], labels: Sequence[float], threshold: float
) -> tuple[float, float] | None:
    """Return ``(TPR, FPR)`` at ``threshold``; ``None`` if a class is absent."""
    pos = [(s, y) for s, y in zip(scores, labels, strict=True) if y >= 0.5]
    neg = [(s, y) for s, y in zip(scores, labels, strict=True) if y < 0.5]
    if not pos or not neg:
        return None
    tpr = float(np.mean([1.0 if s >= threshold else 0.0 for s, _ in pos]))
    fpr = float(np.mean([1.0 if s >= threshold else 0.0 for s, _ in neg]))
    return tpr, fpr


def _classification_metric_rows(
    run_id: str,
    records: Sequence[SeriesRecord],
    idx: dict[tuple[str, str], EstimateResult],
    manifest: BenchmarkManifest,
) -> list[MetricValue]:
    """Emit aggregate ``balanced_global`` classification metric rows for ``lrd_class`` estimators."""
    class_metrics = [ms for ms in manifest.metric_specs if ms.name in CLASSIFICATION_METRICS]
    if not class_metrics:
        return []
    rows: list[MetricValue] = []
    for es in manifest.estimator_specs:
        if estimand_kind(es.target_estimand) != "classification":
            continue
        scores: list[float] = []
        labels: list[float] = []
        for rec in records:
            truth = truth_for(rec, es.target_estimand)
            if truth is None or truth.target_value is None or not np.isfinite(truth.target_value):
                continue
            est = idx.get((rec.record_id, es.name))
            if est is None or not est.valid or est.point is None or not np.isfinite(est.point):
                continue
            scores.append(float(est.point))
            labels.append(float(truth.target_value))
        n_pos = int(sum(1 for y in labels if y >= 0.5))
        meta_base = {"n_scored": len(scores), "n_positive": n_pos}
        for ms in class_metrics:
            threshold = float(dict(ms.parameters).get("threshold", 0.5))
            value: float | None
            if ms.name == "roc_auc":
                value = _roc_auc(scores, labels) if len(scores) >= 2 else None
            else:
                conf = _confusion_at_threshold(scores, labels, threshold)
                if conf is None:
                    value = None
                elif ms.name == "balanced_accuracy":
                    value = 0.5 * (conf[0] + (1.0 - conf[1]))
                elif ms.name == "true_positive_rate":
                    value = conf[0]
                elif ms.name == "false_positive_rate":
                    value = conf[1]
                else:
                    value = None
            rows.append(
                MetricValue(
                    run_id=run_id,
                    record_id=None,
                    estimator_name=es.name,
                    metric_name=ms.name,
                    value=value,
                    stratum={"level": "balanced_global"},
                    metadata={**meta_base, "threshold": threshold},
                )
            )
    return rows
