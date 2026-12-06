"""Evaluators for ground-truth, stress-test, and observational benchmarks.

This module serves as the backwards-compatible public entry point delegating to
modular implementations in :mod:`lrdbench._evaluator`.
"""

from __future__ import annotations

from lrdbench._evaluator.classification import (
    _classification_metric_rows,
    _confusion_at_threshold,
    _roc_auc,
)
from lrdbench._evaluator.constants import (
    CLASSIFICATION_ESTIMANDS,
    CLASSIFICATION_METRICS,
    CORRECTION_PAIR_METRICS,
    DISAGREEMENT_METRICS,
    SENSITIVITY_METRICS,
    _default_false_positive_null_max,
    _default_false_positive_threshold,
    _metric_applies_per_series,
    estimand_kind,
)
from lrdbench._evaluator.disagreement import _mean_abs_pairwise, _population_std, _valid_point
from lrdbench._evaluator.ground_truth import (
    GroundTruthEvaluator,
    _ci_interval,
    _index_estimates,
)
from lrdbench._evaluator.observational import ObservationalEvaluator
from lrdbench._evaluator.uncertainty import (
    _bootstrap_agg_samples,
    _bootstrap_paired_diff_samples,
    _metric_aggregate_value,
    _percentile_interval,
    _pool_stratum_metric_values,
)

__all__ = [
    "CLASSIFICATION_ESTIMANDS",
    "CLASSIFICATION_METRICS",
    "CORRECTION_PAIR_METRICS",
    "DISAGREEMENT_METRICS",
    "GroundTruthEvaluator",
    "ObservationalEvaluator",
    "SENSITIVITY_METRICS",
    "_bootstrap_agg_samples",
    "_bootstrap_paired_diff_samples",
    "_ci_interval",
    "_classification_metric_rows",
    "_confusion_at_threshold",
    "_default_false_positive_null_max",
    "_default_false_positive_threshold",
    "_index_estimates",
    "_mean_abs_pairwise",
    "_metric_aggregate_value",
    "_metric_applies_per_series",
    "_percentile_interval",
    "_pool_stratum_metric_values",
    "_population_std",
    "_roc_auc",
    "_valid_point",
    "estimand_kind",
]
