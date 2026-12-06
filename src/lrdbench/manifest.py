"""Manifest YAML loading and conversion into validated :class:`BenchmarkManifest` objects."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from lrdbench.enums import BenchmarkMode
from lrdbench.metrics_catalog import metric_specs_from_manifest_entries
from lrdbench.schema import (
    BenchmarkManifest,
    EstimatorSpec,
    LeaderboardSpec,
    ReportSpec,
)


def estimator_spec_from_mapping(m: Mapping[str, Any]) -> EstimatorSpec:
    """Build an :class:`EstimatorSpec` from a raw manifest estimator mapping.

    Args:
        m: Raw YAML mapping describing an estimator entry.

    Returns:
        Constructed :class:`EstimatorSpec`.
    """
    assumptions_raw = m.get("assumptions", ())
    if isinstance(assumptions_raw, str):
        assumptions: tuple[str, ...] = (assumptions_raw,)
    else:
        assumptions = tuple(str(x) for x in assumptions_raw)
    cites_raw = m.get("reference_citations", ())
    cites = tuple(str(x) for x in cites_raw) if cites_raw else ()
    return EstimatorSpec(
        name=str(m["name"]),
        family=str(m.get("family", "unknown")),
        target_estimand=str(m["target_estimand"]),
        assumptions=assumptions,
        supports_ci=bool(m.get("supports_ci", False)),
        supports_diagnostics=bool(m.get("supports_diagnostics", False)),
        input_requirements=dict(m.get("input_requirements", {})),
        parameter_schema=dict(m.get("params", {})),
        reference_citations=cites,
        version=m.get("version"),
    )


def leaderboard_spec_from_mapping(m: Mapping[str, Any]) -> LeaderboardSpec:
    """Build a :class:`LeaderboardSpec` from a raw manifest leaderboard mapping.

    Args:
        m: Raw YAML mapping describing a composite leaderboard.

    Returns:
        Constructed :class:`LeaderboardSpec`.
    """
    weights = {str(k): float(v) for k, v in m["weights"].items()}
    return LeaderboardSpec(
        mode=BenchmarkMode(str(m["mode"])),
        component_metrics=tuple(str(x) for x in m["component_metrics"]),
        weights=weights,
        ranking_rule=str(m.get("ranking_rule", "weighted_rank")),
        tie_break_rule=str(m.get("tie_break_rule", "best_primary_metric")),
        name=str(m["name"]) if m.get("name") is not None else None,
    )


def report_spec_from_mapping(m: Mapping[str, Any]) -> ReportSpec:
    """Build a :class:`ReportSpec` from a raw manifest report mapping.

    Args:
        m: Raw YAML mapping describing report output formats and assets.

    Returns:
        Constructed :class:`ReportSpec`.
    """
    lbs_raw = m.get("leaderboards", [])
    lbs = tuple(leaderboard_spec_from_mapping(x) for x in lbs_raw)
    return ReportSpec(
        formats=tuple(str(x) for x in m.get("formats", ("html", "csv"))),
        leaderboards=lbs,
        figure_set=tuple(str(x) for x in m.get("figure_set", ())),
        table_set=tuple(str(x) for x in m.get("table_set", ())),
        include_raw_exports=bool(m.get("include_raw_exports", True)),
        include_provenance=bool(m.get("include_provenance", True)),
        include_environment=bool(m.get("include_environment", True)),
        export_root=str(m.get("export_root", "reports")),
        naming_policy=str(m.get("naming_policy", "deterministic")),
        compression_policy=m.get("compression_policy"),
    )


def load_manifest_yaml(path: str | Path) -> dict[str, Any]:
    """Load a manifest YAML file from disk into a root mapping.

    Args:
        path: Path to the YAML manifest file.

    Returns:
        Parsed top-level dictionary.

    Raises:
        ManifestValidationError: If the YAML root node is not a mapping.
    """
    from lrdbench.validation import ManifestValidationError

    p = Path(path)
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ManifestValidationError("manifest root must be a mapping")
    return data


def _estimator_specs_from_manifest_entries(entries: list[Any]) -> tuple[EstimatorSpec, ...]:
    from lrdbench.validation import ManifestValidationError

    out: list[EstimatorSpec] = []
    for raw in entries:
        if not isinstance(raw, Mapping):
            raise ManifestValidationError("each estimator entry must be a mapping")
        base = estimator_spec_from_mapping(raw)
        variants = raw.get("variants")
        if variants is None:
            out.append(base)
            continue
        if not isinstance(variants, list) or not variants:
            raise ManifestValidationError("estimator variants must be a non-empty list")
        base_params = dict(base.parameter_schema)
        for variant_raw in variants:
            if not isinstance(variant_raw, Mapping):
                raise ManifestValidationError("each estimator variant must be a mapping")
            variant_name = str(variant_raw["name"])
            variant_params = dict(variant_raw.get("params") or {})
            merged_params = {
                **base_params,
                **variant_params,
                "_base_estimator_name": base.name,
                "_variant_name": variant_name,
            }
            out.append(
                EstimatorSpec(
                    name=f"{base.name}::{variant_name}",
                    family=base.family,
                    target_estimand=base.target_estimand,
                    assumptions=base.assumptions,
                    supports_ci=base.supports_ci,
                    supports_diagnostics=base.supports_diagnostics,
                    input_requirements=base.input_requirements,
                    parameter_schema=merged_params,
                    reference_citations=base.reference_citations,
                    version=base.version,
                )
            )
    return tuple(out)


def manifest_from_mapping(data: Mapping[str, Any]) -> BenchmarkManifest:
    """Construct and validate a :class:`BenchmarkManifest` from a dictionary.

    Args:
        data: Top-level manifest mapping (e.g. from YAML).

    Returns:
        Validated :class:`BenchmarkManifest`.

    Raises:
        ManifestValidationError: If metric specs or validation rules fail.
    """
    from lrdbench.validation import ManifestValidationError, validate_manifest

    mode = BenchmarkMode(str(data["mode"]))
    estimators = _estimator_specs_from_manifest_entries(list(data["estimators"]))
    metrics_list: list[Any] = list(data["metrics"])
    try:
        metric_specs = metric_specs_from_manifest_entries(metrics_list)
    except (TypeError, ValueError) as exc:
        raise ManifestValidationError(str(exc)) from exc

    lbs_raw = data.get("leaderboards") or []
    leaderboard_specs = tuple(leaderboard_spec_from_mapping(x) for x in lbs_raw)

    report_spec = None
    if "report" in data and data["report"] is not None:
        report_spec = report_spec_from_mapping(data["report"])

    manifest = BenchmarkManifest(
        manifest_id=str(data["manifest_id"]),
        name=str(data["name"]),
        mode=mode,
        source_spec=dict(data["source"]),
        contamination_spec=dict(data.get("contamination") or {}),
        segmentation_spec=dict(data.get("segmentation") or {}),
        preprocessing_spec=dict(data.get("preprocessing") or {}),
        estimator_specs=estimators,
        metric_specs=metric_specs,
        leaderboard_specs=leaderboard_specs,
        report_spec=report_spec,
        execution_spec=dict(data.get("execution") or {}),
        uncertainty_spec=dict(data.get("uncertainty") or {}),
        ml_training_spec=dict(data.get("ml_training") or {}),
        seed_spec=dict(data.get("seeds") or {}),
        raw_yaml=dict(data),
    )
    strict = bool((data.get("validation") or {}).get("reject_unknown_keys", True))
    validate_manifest(manifest, strict_unknown_keys=strict)
    return manifest


def load_manifest(path: str | Path) -> BenchmarkManifest:
    """Load, parse, and validate a benchmark manifest YAML file from ``path``.

    Args:
        path: Path to a YAML manifest file.

    Returns:
        Validated :class:`BenchmarkManifest`.
    """
    return manifest_from_mapping(load_manifest_yaml(path))
