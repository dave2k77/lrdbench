"""Explicit failure-mode taxonomy and reason classification for estimator outputs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FailureMode:
    """Category describing why an estimator failed or returned an incomplete result.

    Attributes:
        code: Stable machine-readable failure category identifier.
        label: Short human-readable label for summary tables.
        description: Explanation of the failure mode semantics.
        reason_prefixes: Substring prefixes matched against ``EstimateResult.failure_reason``.
    """

    code: str
    label: str
    description: str
    reason_prefixes: tuple[str, ...] = ()


FAILURE_MODES: tuple[FailureMode, ...] = (
    FailureMode(
        code="insufficient_signal",
        label="Insufficient signal",
        description="Estimator input is too short, degenerate, or otherwise lacks usable scale support.",
        reason_prefixes=("insufficient_signal_for_", "series_shorter_than_"),
    ),
    FailureMode(
        code="estimator_exception",
        label="Estimator exception",
        description="Estimator raised an exception that was captured as an invalid estimate.",
        reason_prefixes=("exception:",),
    ),
    FailureMode(
        code="missing_uncertainty",
        label="Missing uncertainty",
        description="Estimator produced a point estimate but did not produce requested intervals.",
        reason_prefixes=("missing_uncertainty",),
    ),
    FailureMode(
        code="invalid_fit",
        label="Invalid fit",
        description="Estimator returned no admissible point estimate for reasons not covered above.",
        reason_prefixes=(
            "acf_has_no_finite_decay_timescale",
            "missing_optional_dependency:",
            "missing_trained_model_path",
            "non_finite_prediction",
            "input_representation_must_be_",
        ),
    ),
)

_BY_CODE = {mode.code: mode for mode in FAILURE_MODES}


def failure_mode_codes() -> tuple[str, ...]:
    """Return all registered failure mode codes in canonical taxonomy order.

    Returns:
        Tuple of failure mode code strings.
    """
    return tuple(mode.code for mode in FAILURE_MODES)


def classify_failure_reason(reason: str | None) -> str:
    """Map an estimator ``failure_reason`` string to a canonical failure mode code.

    Args:
        reason: Optional free-form or prefixed failure reason from ``EstimateResult``.

    Returns:
        Canonical failure mode code (defaults to ``'invalid_fit'`` when unknown).
    """
    if reason is None or not reason:
        return "invalid_fit"
    for mode in FAILURE_MODES:
        if any(reason.startswith(prefix) for prefix in mode.reason_prefixes):
            return mode.code
    return "invalid_fit"


def failure_mode_for_code(code: str) -> FailureMode:
    """Look up the :class:`FailureMode` metadata entry for ``code``.

    Args:
        code: Canonical failure mode identifier.

    Returns:
        Matching :class:`FailureMode` instance.

    Raises:
        KeyError: If ``code`` is not in the failure mode taxonomy.
    """
    return _BY_CODE[code]
