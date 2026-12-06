"""Stratum extraction and canonical sorting helpers for stratified benchmark evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from lrdbench.schema import SeriesRecord


def stratum_from_record(record: SeriesRecord) -> Mapping[str, Any]:
    """Extract canonical stratum attributes from a :class:`SeriesRecord`.

    Args:
        record: Input series record carrying annotations and optional truth.

    Returns:
        Dictionary of ordered stratum fields present on ``record``.
    """
    keys = (
        "process_family",
        "simulation_method",
        "n",
        "H",
        "d",
        "sigma",
        "stress_role",
        "contamination_operator",
        "contamination_family",
        "contamination_severity",
        "preprocessing_role",
        "preprocessing_operator",
        "preprocessing_family",
        "preprocessing_kind",
        "preprocessing_severity",
        "correction_target",
        "nonstationary_case",
        "nonstationarity_source",
        "nonstationarity_family",
        "source_kind",
        "source_path",
        "series_index",
        "subject",
        "session",
        "channel",
        "condition",
        "segment_id",
    )
    out: dict[str, Any] = {}
    for k in keys:
        if k in record.annotations:
            out[k] = record.annotations[k]
    if record.truth is not None:
        out["target_estimand"] = record.truth.target_estimand
        out["target_value"] = record.truth.target_value
    return out


def stratum_key(record: SeriesRecord) -> tuple[tuple[str, Any], ...]:
    """Return a sorted hashable tuple key uniquely identifying ``record``'s stratum.

    Args:
        record: Input series record.

    Returns:
        Sorted tuple of ``(field_name, field_value)`` pairs.
    """
    d = stratum_from_record(record)
    return tuple(sorted(d.items(), key=lambda kv: kv[0]))
