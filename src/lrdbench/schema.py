"""Immutable core dataclasses forming the public lrdbench data contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lrdbench.enums import BenchmarkMode, OptimisationDirection, SourceType


@dataclass(frozen=True)
class TruthSpec:
    """Declared ground-truth parameter or class label for a synthetic series.

    Attributes:
        process_family: Generator family name (e.g. ``'fGn'``).
        generating_params: Parameters passed to the generator.
        target_estimand: Canonical estimand identifier (e.g. ``'hurst_scaling_proxy'``).
        target_value: True scalar target value or numeric class code, or ``None``.
        validity_domain: Optional parameter domain metadata.
        notes: Optional explanatory note for downstream reports.
    """

    process_family: str
    generating_params: Mapping[str, Any]
    target_estimand: str
    target_value: float | None
    validity_domain: Mapping[str, Any] = field(default_factory=dict)
    notes: str | None = None


@dataclass(frozen=True)
class TransformationRecord:
    """Audit record describing a single contamination or preprocessing transform.

    Attributes:
        name: Registered transform operator name.
        family: Broad transform category.
        params: Parameter mapping supplied to the operator.
        severity: Optional human-readable severity tier.
        version: Operator implementation version string.
        parent_id: Identifier of the input record prior to transformation.
        notes: Optional explanatory metadata.
    """

    name: str
    family: str
    params: Mapping[str, Any]
    severity: str | None = None
    version: str | None = None
    parent_id: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class ProvenanceRecord:
    """Lineage metadata binding a series record to its manifest and RNG stream.

    Attributes:
        record_id: Deterministic series identifier.
        parent_id: Upstream record identifier when derived by transformation.
        manifest_id: Manifest identifier under which the record was materialised.
        created_at: UTC ISO-8601 timestamp string.
        source_version: Generator or source loader version string.
        software_version: ``lrdbench`` package version string.
        git_commit: Optional Git commit hash captured at materialisation time.
        seed: Deterministic 31-bit integer RNG seed used for materialisation.
    """

    record_id: str
    parent_id: str | None
    manifest_id: str | None
    created_at: str
    source_version: str | None = None
    software_version: str | None = None
    git_commit: str | None = None
    seed: int | None = None


@dataclass(frozen=True)
class PluginProvenanceRecord:
    """Provenance and discovery status for a third-party estimator plugin.

    Attributes:
        plugin_name: Declared estimator name.
        module_name_or_path: Entry-point target or Python file path.
        entry_point_name: Discovery mechanism or entry-point identifier.
        version: Plugin version string when available.
        status: Load status (e.g. ``'ok'`` or ``'failed'``).
        failure_reason: Error reason when loading failed.
        source_hash: SHA-256 hex digest of the plugin source file when available.
    """

    plugin_name: str
    module_name_or_path: str
    entry_point_name: str
    version: str | None = None
    status: str = "ok"
    failure_reason: str | None = None
    source_hash: str | None = None


@dataclass(frozen=True)
class SeriesRecord:
    """Time-series record evaluated in synthetic, contaminated, or observational runs.

    Attributes:
        record_id: Unique deterministic record identifier.
        values: 1-D ``float64`` signal array (coerced on construction).
        time_axis: Optional explicit monotonic timestamp array.
        sampling_rate: Optional sampling frequency in Hz.
        source_type: Origin classification (:class:`SourceType`).
        source_name: Generator family or observational source name.
        truth: Primary :class:`TruthSpec`, or ``None`` for observational data.
        additional_truths: Companion ground truths defined on the same realisation.
        contamination_history: Ordered sequence of contamination steps applied.
        preprocessing_history: Ordered sequence of preprocessing steps applied.
        annotations: Stratum, pairing, and QC metadata mapping.
        latent_components: Optional latent arrays exposed for oracle baselines.
        provenance: Generation lineage metadata.
    """

    record_id: str
    values: np.ndarray
    time_axis: np.ndarray | None
    sampling_rate: float | None
    source_type: SourceType
    source_name: str
    truth: TruthSpec | None = None
    # Companion ground truths for other estimands (e.g. spectral_exponent_beta,
    # timescale_tau) defined on the same realisation. ``truth`` remains the
    # primary estimand (typically hurst_scaling_proxy); see ``truth_for``.
    additional_truths: tuple[TruthSpec, ...] = ()
    contamination_history: tuple[TransformationRecord, ...] = ()
    preprocessing_history: tuple[TransformationRecord, ...] = ()
    annotations: Mapping[str, Any] = field(default_factory=dict)
    latent_components: Mapping[str, Any] = field(default_factory=dict)
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", np.asarray(self.values, dtype=float))
        if self.time_axis is not None:
            object.__setattr__(self, "time_axis", np.asarray(self.time_axis, dtype=float))


@dataclass(frozen=True)
class EstimatorSpec:
    """Manifest declaration describing an estimator variant and its estimand.

    Attributes:
        name: Unique estimator or variant display name.
        family: Estimator family (e.g. ``'temporal'``, ``'spectral'``, ``'wavelet'``).
        target_estimand: Declared target quantity estimated by this variant.
        assumptions: Qualitative modelling assumptions declared by the estimator.
        supports_ci: Whether bootstrap or parametric confidence intervals are requested.
        supports_diagnostics: Whether diagnostic metadata is populated.
        input_requirements: Structural input requirements declared in the manifest.
        parameter_schema: Resolved parameter mapping passed to the estimator constructor.
        reference_citations: Bibliographic references for the estimator.
        version: Optional declared estimator version string.
    """

    name: str
    family: str
    target_estimand: str
    assumptions: tuple[str, ...]
    supports_ci: bool
    supports_diagnostics: bool
    input_requirements: Mapping[str, Any] = field(default_factory=dict)
    parameter_schema: Mapping[str, Any] = field(default_factory=dict)
    reference_citations: tuple[str, ...] = ()
    version: str | None = None


@dataclass(frozen=True)
class EstimateResult:
    """Output produced by fitting an estimator to a single :class:`SeriesRecord`.

    Attributes:
        record_id: Evaluated series record identifier.
        estimator_name: Estimator variant name matching :attr:`EstimatorSpec.name`.
        point: Scalar point estimate or probability score, or ``None`` when invalid.
        ci_low: Lower bound of the primary (normally 95%) confidence interval.
        ci_high: Upper bound of the primary confidence interval.
        stderr: Estimated standard error of ``point``, if available.
        diagnostics: Estimator-specific diagnostic mapping.
        runtime_seconds: Total wall-clock runtime including any bootstrap CIs.
        valid: Whether estimation succeeded cleanly with an admissible finite output.
        warnings: Tuple of non-fatal warning strings collected during fitting.
        failure_reason: Explicit failure tag when ``valid`` is ``False``.
        estimator_version: Version string of the estimator implementation.
        bootstrap_cis: Sequence of ``(nominal_level, ci_low, ci_high)`` intervals.
        point_runtime_seconds: Wall-clock runtime in seconds for the point estimate
            alone, excluding bootstrap resampling.
    """

    record_id: str
    estimator_name: str
    point: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    stderr: float | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    runtime_seconds: float | None = None
    valid: bool = True
    warnings: tuple[str, ...] = ()
    failure_reason: str | None = None
    estimator_version: str | None = None
    # Phase 2: symmetric bootstrap CIs per nominal level (alpha, lo, hi), alpha in (0,1)
    bootstrap_cis: tuple[tuple[float, float, float], ...] = ()
    point_runtime_seconds: float | None = None


@dataclass(frozen=True)
class MetricSpec:
    """Definition of a benchmark metric.

    Attributes:
        name: Machine-readable metric identifier (e.g. ``'bias'``).
        symbol: Short symbol for tables (e.g. ``'B'``).
        requires_truth: Whether the metric needs a ground-truth target value.
        admissible_modes: Benchmark modes where this metric is valid.
        aggregation_rule: How stratum-level values are combined (e.g.
            ``'mean'``, ``'median'``).
        optimisation_direction: Whether lower or higher values are better.
        unit: Optional unit string for reporting.
        null_policy: How missing values are handled.
        kind: Metric family for estimand routing (``'regression'``,
            ``'classification'``, or ``'neutral'``).
        nominal_levels: Coverage levels (e.g. ``(0.95,)``) for uncertainty
            metrics; empty tuple uses evaluator defaults.
        parameters: Extra metric-specific parameters.
    """
    name: str
    symbol: str
    requires_truth: bool
    admissible_modes: tuple[BenchmarkMode, ...]
    aggregation_rule: str
    optimisation_direction: OptimisationDirection
    unit: str | None = None
    null_policy: str = "explicit_null"
    # Metric family for estimand routing: "regression" metrics apply to scalar
    # estimands (bias/MAE/coverage); "classification" metrics apply to decision
    # estimands (lrd_class: roc_auc/balanced_accuracy); "neutral" applies to both
    # (validity_rate/runtime). See evaluator estimand_kind routing.
    kind: str = "regression"
    # Nominal levels (e.g. 0.95) for coverage / ci_width / coverage_error; empty () uses defaults in evaluator
    nominal_levels: tuple[float, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MetricValue:
    """Evaluated metric entry at per-series, aggregate, or uncertainty scope.

    Attributes:
        run_id: Identifier of the benchmark run.
        record_id: Associated record identifier for per-series rows, else ``None``.
        estimator_name: Estimator name or delimited pair identifier.
        metric_name: Canonical metric identifier.
        value: Finite scalar value, or ``None`` under explicit-null failure policy.
        stratum: Grouping key-value pairs defining the evaluation stratum.
        metadata: Auxiliary counts, target labels, or diagnostic tags.
    """

    run_id: str
    record_id: str | None
    estimator_name: str
    metric_name: str
    value: float | None
    stratum: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MetricBundle:
    """Grouped collection of per-series, aggregate, and uncertainty metric rows.

    Attributes:
        per_series: Row-level metrics computed per ``(record, estimator)`` or group.
        aggregate: Stratum-level and global summary metrics.
        uncertainty: Benchmark-level bootstrap CIs and paired comparison rows.
        metadata: Optional bundle-level summary metadata.
    """

    per_series: tuple[MetricValue, ...]
    aggregate: tuple[MetricValue, ...]
    uncertainty: tuple[MetricValue, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LeaderboardSpec:
    """Definition of a composite weighted-rank leaderboard.

    Attributes:
        mode: Benchmark mode to which this leaderboard applies.
        component_metrics: Ordered metric names combined in the ranking.
        weights: Nonnegative per-metric weights summing to 1.0.
        ranking_rule: Aggregation rule (currently ``'weighted_rank'``).
        tie_break_rule: Tie-breaking policy across equal composite scores.
        name: Optional display title for the leaderboard table.
    """

    mode: BenchmarkMode
    component_metrics: tuple[str, ...]
    weights: Mapping[str, float]
    ranking_rule: str = "weighted_rank"
    tie_break_rule: str = "best_primary_metric"
    name: str | None = None


@dataclass(frozen=True)
class LeaderboardRow:
    """Single estimator entry in a computed benchmark leaderboard.

    Attributes:
        run_id: Benchmark run identifier.
        estimator_name: Ranked estimator variant name.
        rank: 1-based ordinal rank.
        score: Weighted composite score.
        component_values: Mapping from component metric names to global aggregate values.
        metadata: Optional tie-break or ranking provenance metadata.
    """

    run_id: str
    estimator_name: str
    rank: int
    score: float
    component_values: Mapping[str, float | None]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReportSpec:
    """Configuration controlling report generation, tables, and figures.

    Attributes:
        formats: Output artefact formats (e.g. ``('html', 'csv')``).
        leaderboards: Leaderboard specifications to include in the report.
        figure_set: Requested figure identifiers to render.
        table_set: Requested summary table identifiers to emit.
        include_raw_exports: Whether to write ``raw/*.csv`` and ``.npy`` files.
        include_provenance: Whether to export provenance tables and environment info.
        include_environment: Whether to capture Python and dependency metadata.
        export_root: Root directory under which ``<run_id>/`` reports are written.
        naming_policy: Output directory naming strategy.
        compression_policy: Optional archive/compression setting.
    """

    formats: tuple[str, ...]
    leaderboards: tuple[LeaderboardSpec, ...]
    figure_set: tuple[str, ...] = ()
    table_set: tuple[str, ...] = ()
    include_raw_exports: bool = True
    include_provenance: bool = True
    include_environment: bool = True
    export_root: str = "reports"
    naming_policy: str = "deterministic"
    compression_policy: str | None = None


@dataclass(frozen=True)
class ArtefactRecord:
    """Inventory entry describing a single file emitted by report generation.

    Attributes:
        artefact_id: Identifier unique within the run.
        run_id: Benchmark run identifier.
        artefact_type: Semantic category (e.g. ``'table'``, ``'figure'``, ``'report'``).
        format: File format or extension.
        path: Output file path relative or resolved under the run directory.
        hash: Optional SHA-256 digest of the file contents.
        created_at: UTC ISO-8601 creation timestamp.
        depends_on: Identifiers of upstream artefacts used to derive this output.
    """

    artefact_id: str
    run_id: str
    artefact_type: str
    format: str
    path: str
    hash: str | None = None
    created_at: str | None = None
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReportBundle:
    """Paths and artefact ledger returned after building a benchmark report.

    Attributes:
        run_id: Benchmark run identifier.
        summary_table_path: Path to the global summary CSV table.
        leaderboard_paths: Paths to exported leaderboard CSV files.
        figure_paths: Paths to rendered figure files.
        latex_table_paths: Paths to generated LaTeX table snippets.
        html_report_path: Path to the interactive/static HTML summary report.
        markdown_report_path: Path to an optional Markdown report.
        manifest_copy_path: Path to the saved copy of the input manifest YAML.
        result_store_path: Root directory path of the persisted run store.
        artefacts: Complete tuple of :class:`ArtefactRecord` entries.
    """

    run_id: str
    summary_table_path: str | None = None
    leaderboard_paths: tuple[str, ...] = ()
    figure_paths: tuple[str, ...] = ()
    latex_table_paths: tuple[str, ...] = ()
    html_report_path: str | None = None
    markdown_report_path: str | None = None
    manifest_copy_path: str | None = None
    result_store_path: str | None = None
    artefacts: tuple[ArtefactRecord, ...] = ()


@dataclass(frozen=True)
class BenchmarkManifest:
    """Parsed and validated specification for a complete benchmark suite run.

    Attributes:
        manifest_id: Short canonical suite identifier.
        name: Human-readable suite name.
        mode: Evaluation mode (:class:`BenchmarkMode`).
        source_spec: Raw dictionary specifying synthetic grids or observational series.
        contamination_spec: Contamination grid configuration (stress-test mode).
        segmentation_spec: Optional segmentation specification.
        preprocessing_spec: Preprocessing/correction grid specification.
        estimator_specs: Tuple of enrolled estimator specifications.
        metric_specs: Tuple of metrics to evaluate.
        leaderboard_specs: Tuple of composite leaderboard definitions.
        report_spec: Report generation configuration, or ``None``.
        execution_spec: Concurrency and estimate-cache settings.
        uncertainty_spec: Benchmark-level bootstrap uncertainty settings.
        ml_training_spec: Training configuration for data-driven estimators.
        seed_spec: Global RNG seeding configuration.
        raw_yaml: Original parsed YAML mapping when loaded from a manifest file.
    """

    manifest_id: str
    name: str
    mode: BenchmarkMode
    source_spec: Mapping[str, Any]
    contamination_spec: Mapping[str, Any] = field(default_factory=dict)
    segmentation_spec: Mapping[str, Any] = field(default_factory=dict)
    preprocessing_spec: Mapping[str, Any] = field(default_factory=dict)
    estimator_specs: tuple[EstimatorSpec, ...] = ()
    metric_specs: tuple[MetricSpec, ...] = ()
    leaderboard_specs: tuple[LeaderboardSpec, ...] = ()
    report_spec: ReportSpec | None = None
    execution_spec: Mapping[str, Any] = field(default_factory=dict)
    uncertainty_spec: Mapping[str, Any] = field(default_factory=dict)
    ml_training_spec: Mapping[str, Any] = field(default_factory=dict)
    seed_spec: Mapping[str, Any] = field(default_factory=dict)
    raw_yaml: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class BenchmarkRunOutput:
    """Complete in-memory return value of :meth:`BenchmarkRunner.run`.

    Attributes:
        run_id: Unique benchmark run identifier.
        records: Materialised input and transformed series records.
        estimates: Fitted estimator results across the record grid.
        metrics: Evaluated per-series, aggregate, and uncertainty metrics.
        leaderboards: Ranked leaderboard rows.
        report_bundle: Paths and artefact metadata for written reports, or ``None``.
        result_store_path: Resolved path to the run output directory, or ``None``.
        plugin_provenance: Provenance records for discovered estimator plugins.
    """

    run_id: str
    records: tuple[SeriesRecord, ...]
    estimates: tuple[EstimateResult, ...]
    metrics: MetricBundle
    leaderboards: tuple[LeaderboardRow, ...]
    report_bundle: ReportBundle | None
    result_store_path: str | None = None
    plugin_provenance: tuple[PluginProvenanceRecord, ...] = ()
