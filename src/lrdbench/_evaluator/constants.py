"""Metric-group constants and estimand routing predicates for evaluation and reporting."""

from __future__ import annotations

from lrdbench.schema import MetricSpec

DISAGREEMENT_METRICS = frozenset(
    {
        "cross_estimator_dispersion",
        "pairwise_estimator_disagreement",
        "family_level_disagreement",
    }
)

SENSITIVITY_METRICS = frozenset(
    {
        "parameter_variant_sensitivity",
        "max_variant_drift",
    }
)

CORRECTION_PAIR_METRICS = frozenset(
    {
        "correction_drift",
        "correction_degradation_ratio",
        "oracle_gap",
    }
)

CLASSIFICATION_ESTIMANDS = frozenset({"lrd_class"})
CLASSIFICATION_METRICS = frozenset(
    {"roc_auc", "balanced_accuracy", "true_positive_rate", "false_positive_rate"}
)


def is_correction_metric(metric_name: str) -> bool:
    """Return whether ``metric_name`` belongs to nonstationary correction pair metrics.

    Args:
        metric_name: Canonical or suffixed metric name.

    Returns:
        ``True`` for correction pair metrics or ``oracle_gap:*`` labels.
    """
    return metric_name in CORRECTION_PAIR_METRICS or metric_name.startswith("oracle_gap:")


def estimand_kind(target_estimand: str) -> str:
    """Classify an estimand as decision (``'classification'``) or scalar (``'regression'``).

    Args:
        target_estimand: Estimand name declared on an estimator spec.

    Returns:
        ``'classification'`` or ``'regression'``.
    """
    return "classification" if target_estimand in CLASSIFICATION_ESTIMANDS else "regression"


def _metric_applies_per_series(ms: MetricSpec, target_estimand: str) -> bool:
    """Route a metric to an estimator by estimand kind."""
    kind = getattr(ms, "kind", "regression")
    if kind == "classification":
        return False
    if kind == "neutral":
        return True
    return estimand_kind(target_estimand) == "regression"


def _default_false_positive_threshold(target_estimand: str) -> float | None:
    if target_estimand == "long_memory_parameter":
        return 0.1
    if target_estimand == "spectral_exponent_beta":
        return 0.2
    if target_estimand == "hurst_scaling_proxy":
        return 0.6
    return None


def _default_false_positive_null_max(target_estimand: str) -> float | None:
    if target_estimand in {"long_memory_parameter", "spectral_exponent_beta"}:
        return 0.0
    if target_estimand == "hurst_scaling_proxy":
        return 0.5
    return None
