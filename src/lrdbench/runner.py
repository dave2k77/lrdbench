"""End-to-end benchmark orchestration loop connecting manifests, fits, metrics, and reports."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from lrdbench._record_grid import (
    contaminated_record_id,
    expand_generator_grid,
    expand_operator_grid,
    materialise_synthetic_records,
    synthetic_record_id,
)
from lrdbench.defaults import (
    build_default_contamination_registry,
    build_default_estimator_registry,
    build_default_generator_registry,
    build_default_preprocessing_registry,
)
from lrdbench.enums import BenchmarkMode
from lrdbench.evaluator import GroundTruthEvaluator, ObservationalEvaluator
from lrdbench.execution import collect_fit_jobs, run_fit_jobs
from lrdbench.interfaces import BaseEvaluator
from lrdbench.leaderboard import WeightedRankLeaderboardBuilder
from lrdbench.manifest import load_manifest, manifest_from_mapping
from lrdbench.ml_training import prepare_data_driven_estimators
from lrdbench.observational_sources import load_observational_records
from lrdbench.registries import (
    ContaminationRegistry,
    EstimatorRegistry,
    GeneratorRegistry,
    PreprocessingRegistry,
)
from lrdbench.reporter import SimpleHtmlCsvReporter
from lrdbench.result_store import CsvResultStore
from lrdbench.schema import (
    ArtefactRecord,
    BenchmarkManifest,
    BenchmarkRunOutput,
    EstimatorSpec,
    MetricBundle,
    PluginProvenanceRecord,
    ReportSpec,
    SeriesRecord,
)
from lrdbench.seeding import canonical_parameter_items
from lrdbench.seeding import derive_seed as _stable_seed


def _record_id(manifest_id: str, family: str, params: dict[str, Any], rep: int) -> str:
    return synthetic_record_id(manifest_id, family, params, rep)


def _contam_record_id(
    manifest_id: str, clean_id: str, op_name: str, op_params: dict[str, Any]
) -> str:
    return contaminated_record_id(manifest_id, clean_id, op_name, op_params)


def _preproc_record_id(
    manifest_id: str, raw_id: str, op_name: str, op_params: dict[str, Any]
) -> str:
    key = f"{manifest_id}|{raw_id}|preproc|{op_name}|{canonical_parameter_items(op_params)}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _select_estimator_specs(
    estimator_specs: tuple[EstimatorSpec, ...],
    estimator_filter: Sequence[str] | None,
) -> tuple[EstimatorSpec, ...]:
    if not estimator_filter:
        return estimator_specs
    requested = [name.strip() for name in estimator_filter if name.strip()]
    if not requested:
        return estimator_specs
    wanted = set(requested)
    selected = tuple(
        espec
        for espec in estimator_specs
        if espec.name in wanted or espec.name.split("::", 1)[0] in wanted
    )
    matched = {es.name for es in selected} | {es.name.split("::", 1)[0] for es in selected}
    unknown = sorted(wanted - matched)
    if unknown:
        raise ValueError(f"unknown estimator filter name(s): {unknown}")
    return selected


def _validate_shard(shard: tuple[int, int] | None) -> tuple[int, int] | None:
    if shard is None:
        return None
    idx, total = int(shard[0]), int(shard[1])
    if total < 1 or idx < 1 or idx > total:
        raise ValueError(f"shard must satisfy 1 <= index <= total, got {idx}/{total}")
    return (idx, total)


def _ml_model_artefacts(run_id: str, export_root: Path) -> tuple[ArtefactRecord, ...]:
    model_dir = export_root / run_id / "ml_models"
    if not model_dir.is_dir():
        return ()
    out: list[ArtefactRecord] = []
    for path in sorted(model_dir.iterdir()):
        if not path.is_file():
            continue
        out.append(
            ArtefactRecord(
                artefact_id=f"{run_id}_ml_model_{path.stem}",
                run_id=run_id,
                artefact_type="ml_model" if path.suffix != ".json" else "ml_training_summary",
                format=path.suffix.lstrip(".") or "binary",
                path=str(path.as_posix()),
                hash=_file_sha256(path),
            )
        )
    return tuple(out)


def _expand_generator_grid(source: dict[str, Any]) -> list[tuple[str, dict[str, Any], int]]:
    return expand_generator_grid(source, validate_arfima=True, error_context="runner")


def _expand_contamination_grid(
    contamination: Mapping[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    return expand_operator_grid(contamination)


def _expand_preprocessing_grid(
    preprocessing: Mapping[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    return expand_operator_grid(preprocessing)


class BenchmarkRunner:
    """Orchestrate a complete benchmark run.

    The runner implements the full benchmark loop:

    1. Load and validate the manifest.
    2. Materialise records from generators or observational sources.
    3. Optionally train data-driven estimators.
    4. Fit every enrolled estimator to every record.
    5. Evaluate mode-appropriate metrics.
    6. Build leaderboards.
    7. Persist results to a :class:`CsvResultStore`.
    8. Generate HTML/CSV/LaTeX report artefacts.

    Example::

        from lrdbench.runner import BenchmarkRunner
        from lrdbench.manifest import load_manifest

        runner = BenchmarkRunner()
        manifest = load_manifest("my_suite.yaml")
        output = runner.run(manifest)
        print(output.run_id)
    """

    def __init__(
        self,
        *,
        generators: GeneratorRegistry | None = None,
        estimators: EstimatorRegistry | None = None,
        contaminations: ContaminationRegistry | None = None,
        preprocessing: PreprocessingRegistry | None = None,
        discover_plugins: bool = True,
    ) -> None:
        """Initialise default registries and optionally load third-party estimator plugins.

        Args:
            generators: Optional custom generator registry.
            estimators: Optional explicit estimator registry (bypasses plugin discovery).
            contaminations: Optional custom contamination registry.
            preprocessing: Optional custom preprocessing registry.
            discover_plugins: Discover estimator plugins from environment variables when
                ``estimators`` is not provided.
        """
        self.generators = generators or build_default_generator_registry()
        self.contaminations = contaminations or build_default_contamination_registry()
        self.preprocessing = preprocessing or build_default_preprocessing_registry()
        self._plugin_provenance: list[PluginProvenanceRecord] = []
        if estimators is not None:
            self.estimators = estimators
        elif discover_plugins:
            from lrdbench.plugin_loader import build_estimator_registry_with_plugins

            reg, results = build_estimator_registry_with_plugins()
            self.estimators = reg
            self._plugin_provenance = [
                PluginProvenanceRecord(
                    plugin_name=r.plugin_name,
                    module_name_or_path=r.module_name_or_path,
                    entry_point_name=r.entry_point_name,
                    version=r.version,
                    status=r.status,
                    failure_reason=r.failure_reason,
                    source_hash=r.source_hash,
                )
                for r in results
            ]
        else:
            self.estimators = build_default_estimator_registry()
        self._gt_evaluator = GroundTruthEvaluator()
        self._leaderboard = WeightedRankLeaderboardBuilder()
        self._reporter = SimpleHtmlCsvReporter()

    def run(
        self,
        manifest: BenchmarkManifest,
        *,
        manifest_path: Path | None = None,
        base_dir: Path | None = None,
        estimator_filter: Sequence[str] | None = None,
        shard: tuple[int, int] | None = None,
        cache_dir: str | Path | None = None,
        fit_only: bool = False,
        evaluate_from_cache: bool = False,
        executor: str | None = None,
        max_workers: int | None = None,
    ) -> BenchmarkRunOutput:
        """Execute the full benchmark loop for ``manifest``.

        Args:
            manifest: A validated :class:`BenchmarkManifest`.
            manifest_path: Path to the manifest file, used to resolve
                relative paths (e.g. observational CSV files).
            base_dir: Alternative directory for relative path resolution.
                If ``None``, defaults to ``manifest_path.parent`` or
                :obj:`Path.cwd()`.
            estimator_filter: Optional subset of estimator/variant names to run.
            shard: Optional 1-based ``(index, total)`` job shard (requires ``fit_only=True``).
            cache_dir: Optional directory overriding ``execution.estimate_cache_dir``.
            fit_only: Run only estimation jobs to populate cache, skipping evaluation/reports.
            evaluate_from_cache: Evaluate/report strictly from pre-populated cache entries.
            executor: Optional backend override (``'thread'`` or ``'process'``).
            max_workers: Optional worker count override (``>= 1``).

        Returns:
            A :class:`BenchmarkRunOutput` containing the run ID, records,
            estimates, metrics, leaderboards, and report bundle (or empty
            evaluation fields when ``fit_only=True``).

        Raises:
            NotImplementedError: If the manifest mode is not supported.
            ValueError: If options conflict, estimators/shards are invalid, or cache is required.
            FileNotFoundError: If ``evaluate_from_cache=True`` and cached estimates are missing.
        """
        if manifest.mode not in (
            BenchmarkMode.GROUND_TRUTH,
            BenchmarkMode.STRESS_TEST,
            BenchmarkMode.OBSERVATIONAL,
        ):
            raise NotImplementedError(
                f"mode {manifest.mode.value!r} is not implemented in this release "
                f"(supported: ground_truth, stress_test, observational)"
            )
        if fit_only and evaluate_from_cache:
            raise ValueError("--fit-only and --evaluate-from-cache cannot be combined")
        parsed_shard = _validate_shard(shard)
        if parsed_shard is not None and not fit_only:
            raise ValueError("--shard requires --fit-only to avoid writing partial reports")

        selected_specs = _select_estimator_specs(manifest.estimator_specs, estimator_filter)
        manifest = replace(manifest, estimator_specs=selected_specs)

        effective_exec = dict(manifest.execution_spec)
        if cache_dir is not None:
            effective_exec["estimate_cache_dir"] = str(cache_dir)
            effective_exec["cache_read"] = True
            effective_exec["cache_write"] = True
        if executor is not None:
            effective_exec["executor"] = executor
        if max_workers is not None:
            effective_exec["max_workers"] = max_workers
        if (fit_only or evaluate_from_cache) and not effective_exec.get("estimate_cache_dir"):
            raise ValueError(
                "--fit-only and --evaluate-from-cache require a cache directory "
                "(pass --cache-dir or configure execution.estimate_cache_dir)"
            )
        if evaluate_from_cache:
            effective_exec["cache_read"] = True
            effective_exec["cache_write"] = False
            effective_exec["require_cache"] = True

        run_id = str(uuid.uuid4())
        global_seed = int(manifest.seed_spec.get("global_seed", 0))

        resolve_dir = (
            base_dir
            if base_dir is not None
            else (manifest_path.parent if manifest_path is not None else Path.cwd())
        )

        if manifest.mode is BenchmarkMode.GROUND_TRUTH:
            records = self._generate_records_ground_truth(manifest, global_seed)
            evaluator: BaseEvaluator = self._gt_evaluator
        elif manifest.mode is BenchmarkMode.STRESS_TEST:
            records = self._generate_records_stress_test(manifest, global_seed)
            evaluator = self._gt_evaluator
        else:
            records = load_observational_records(
                manifest, base_dir=resolve_dir, global_seed=global_seed
            )
            evaluator = ObservationalEvaluator(self.estimators)

        records = self._apply_preprocessing(manifest, records, global_seed)

        report_spec = manifest.report_spec or ReportSpec(
            formats=("html", "csv"),
            leaderboards=tuple(manifest.leaderboard_specs),
        )
        if not report_spec.leaderboards and manifest.leaderboard_specs:
            report_spec = replace(report_spec, leaderboards=tuple(manifest.leaderboard_specs))
        export_root = Path(report_spec.export_root)

        manifest = prepare_data_driven_estimators(
            manifest,
            generators=self.generators,
            contaminations=self.contaminations,
            run_id=run_id,
            artefact_root=export_root,
            global_seed=global_seed,
        )

        jobs = collect_fit_jobs(records, manifest.estimator_specs)
        if parsed_shard is not None:
            s_idx, s_total = parsed_shard
            jobs = jobs[s_idx - 1 :: s_total]

        estimates = run_fit_jobs(
            jobs,
            estimators=self.estimators,
            execution_spec=effective_exec,
            cwd=resolve_dir,
        )

        if fit_only:
            return BenchmarkRunOutput(
                run_id=run_id,
                records=tuple(records),
                estimates=tuple(estimates),
                metrics=MetricBundle(per_series=(), aggregate=()),
                leaderboards=(),
                report_bundle=None,
                result_store_path=None,
                plugin_provenance=tuple(self._plugin_provenance),
            )

        metrics = evaluator.evaluate(manifest, records, estimates, run_id=run_id)
        boards = self._leaderboard.build(manifest, metrics, run_id=run_id)

        store_root = export_root / run_id
        store = CsvResultStore(store_root)
        store.write_run_metadata(manifest, run_id)
        store.write_records(records)
        store.write_estimates(estimates)
        store.write_metrics(metrics)
        store.write_leaderboards(boards)

        model_artefacts = _ml_model_artefacts(run_id, export_root)
        bundle = self._reporter.build(
            manifest,
            metrics,
            boards,
            report_spec=report_spec,
            run_id=run_id,
            extra_artefacts=model_artefacts,
            estimates=estimates,
            records=records,
        )

        store.write_plugin_provenance(self._plugin_provenance)
        store.write_artefacts(bundle.artefacts)
        store_path = store.finalise()
        bundle = replace(bundle, result_store_path=store_path)

        return BenchmarkRunOutput(
            run_id=run_id,
            records=tuple(records),
            estimates=tuple(estimates),
            metrics=metrics,
            leaderboards=boards,
            report_bundle=bundle,
            result_store_path=store_path,
            plugin_provenance=tuple(self._plugin_provenance),
        )

    def preview(
        self,
        manifest: BenchmarkManifest,
        *,
        manifest_path: Path | None = None,
        base_dir: Path | None = None,
        estimator_filter: Sequence[str] | None = None,
        shard: tuple[int, int] | None = None,
    ) -> dict[str, object]:
        """Dry-run preview: materialise records and report grid size without fitting.

        Args:
            manifest: Validated :class:`BenchmarkManifest`.
            manifest_path: Path to the manifest file used for relative path resolution.
            base_dir: Explicit override directory for resolving relative observational paths.
            estimator_filter: Optional subset of estimator/variant names to include.
            shard: Optional 1-based ``(index, total)`` job shard specification.

        Returns:
            Summary dictionary with keys ``mode``, ``n_records``, ``n_estimators``,
            ``n_fit_jobs``, ``n_clean``, ``n_contaminated``, ``n_preprocessed``,
            and ``global_seed``.

        Raises:
            NotImplementedError: If ``manifest.mode`` is unsupported.
            ValueError: If ``estimator_filter`` or ``shard`` is invalid.
        """
        if manifest.mode not in (
            BenchmarkMode.GROUND_TRUTH,
            BenchmarkMode.STRESS_TEST,
            BenchmarkMode.OBSERVATIONAL,
        ):
            raise NotImplementedError(
                f"mode {manifest.mode.value!r} is not implemented in this release "
                f"(supported: ground_truth, stress_test, observational)"
            )
        parsed_shard = _validate_shard(shard)
        selected_specs = _select_estimator_specs(manifest.estimator_specs, estimator_filter)
        global_seed = int(manifest.seed_spec.get("global_seed", 0))
        resolve_dir = (
            base_dir
            if base_dir is not None
            else (manifest_path.parent if manifest_path is not None else Path.cwd())
        )

        if manifest.mode is BenchmarkMode.GROUND_TRUTH:
            records = self._generate_records_ground_truth(manifest, global_seed)
        elif manifest.mode is BenchmarkMode.STRESS_TEST:
            records = self._generate_records_stress_test(manifest, global_seed)
        else:
            records = load_observational_records(
                manifest, base_dir=resolve_dir, global_seed=global_seed
            )
        records = self._apply_preprocessing(manifest, records, global_seed)

        n_records = len(records)
        n_estimators = len(selected_specs)
        total_jobs = n_records * n_estimators
        n_fit_jobs = (
            len(range(parsed_shard[0] - 1, total_jobs, parsed_shard[1]))
            if parsed_shard is not None
            else total_jobs
        )
        n_clean = sum(1 for r in records if r.annotations.get("stress_role") != "contaminated")
        n_contaminated = n_records - n_clean
        n_preprocessed = sum(
            1 for r in records if r.annotations.get("preprocessing_role") == "corrected"
        )
        return {
            "mode": manifest.mode.value,
            "n_records": n_records,
            "n_estimators": n_estimators,
            "n_fit_jobs": n_fit_jobs,
            "n_clean": n_clean,
            "n_contaminated": n_contaminated,
            "n_preprocessed": n_preprocessed,
            "global_seed": global_seed,
        }

    def _generate_records_ground_truth(
        self, manifest: BenchmarkManifest, global_seed: int
    ) -> list[SeriesRecord]:
        return materialise_synthetic_records(
            manifest_id=manifest.manifest_id,
            source_spec=dict(manifest.source_spec),
            generators=self.generators,
            global_seed=global_seed,
            validate_arfima=True,
            error_context="runner",
        )

    def _generate_records_stress_test(
        self, manifest: BenchmarkManifest, global_seed: int
    ) -> list[SeriesRecord]:
        return materialise_synthetic_records(
            manifest_id=manifest.manifest_id,
            source_spec=dict(manifest.source_spec),
            generators=self.generators,
            global_seed=global_seed,
            validate_arfima=True,
            error_context="runner",
            contaminations=self.contaminations,
            contamination_spec=dict(manifest.contamination_spec),
            include_clean=True,
            contam_seed_tag="contam",
            annotate_stress=True,
        )

    def _apply_preprocessing(
        self,
        manifest: BenchmarkManifest,
        records: list[SeriesRecord],
        global_seed: int,
    ) -> list[SeriesRecord]:
        spec = dict(manifest.preprocessing_spec)
        if not spec:
            return records
        scenarios = _expand_preprocessing_grid(spec)
        if not scenarios:
            return records
        include_raw = bool(spec.get("include_raw", True))
        out: list[SeriesRecord] = []
        for rec in records:
            raw = replace(
                rec,
                annotations={
                    **dict(rec.annotations),
                    "preprocessing_role": "raw",
                    "pair_group_id": str(rec.annotations.get("pair_group_id", rec.record_id)),
                    "preprocessing_operator": "raw",
                    "preprocessing_family": "raw",
                    "preprocessing_kind": "raw",
                    "preprocessing_severity": "raw",
                    "correction_target": "raw",
                },
            )
            if include_raw:
                out.append(raw)
            for op_name, op_params in scenarios:
                op = self.preprocessing.get(op_name)
                nid = _preproc_record_id(manifest.manifest_id, raw.record_id, op_name, op_params)
                pseed = _stable_seed(
                    global_seed,
                    manifest.manifest_id,
                    "preproc",
                    raw.record_id,
                    op_name,
                    tuple(canonical_parameter_items(op_params)),
                )
                out.append(
                    op.apply(
                        raw,
                        params=op_params,
                        seed=pseed,
                        manifest_id=manifest.manifest_id,
                        new_record_id=nid,
                    )
                )
        return out


def run_manifest_path(
    path: str | Path,
    *,
    discover_plugins: bool = True,
    estimator_filter: Sequence[str] | None = None,
    shard: tuple[int, int] | None = None,
    cache_dir: str | Path | None = None,
    fit_only: bool = False,
    evaluate_from_cache: bool = False,
    executor: str | None = None,
    max_workers: int | None = None,
) -> BenchmarkRunOutput:
    """Convenience entry-point: load a manifest from disk and run it.

    Args:
        path: Path to the benchmark manifest YAML file.
        discover_plugins: Whether to discover third-party estimator plugins.
        estimator_filter: Optional subset of estimator or variant names to run.
        shard: Optional 1-based ``(index, total)`` job shard for ``fit_only`` runs.
        cache_dir: Optional directory overriding ``execution.estimate_cache_dir``.
        fit_only: Execute fits into the cache without evaluation or reporting.
        evaluate_from_cache: Evaluate and report strictly from pre-populated cache entries.
        executor: Optional execution backend override (``'thread'`` or ``'process'``).
        max_workers: Optional worker concurrency override.

    Returns:
        Completed :class:`BenchmarkRunOutput`.
    """
    p = Path(path)
    manifest = load_manifest(p)
    return BenchmarkRunner(discover_plugins=discover_plugins).run(
        manifest,
        manifest_path=p,
        estimator_filter=estimator_filter,
        shard=shard,
        cache_dir=cache_dir,
        fit_only=fit_only,
        evaluate_from_cache=evaluate_from_cache,
        executor=executor,
        max_workers=max_workers,
    )


def run_manifest_mapping(
    data: dict[str, Any],
    *,
    base_dir: Path | None = None,
    discover_plugins: bool = True,
    estimator_filter: Sequence[str] | None = None,
    shard: tuple[int, int] | None = None,
    cache_dir: str | Path | None = None,
    fit_only: bool = False,
    evaluate_from_cache: bool = False,
    executor: str | None = None,
    max_workers: int | None = None,
) -> BenchmarkRunOutput:
    """Convenience entry-point: run a benchmark from an in-memory dictionary.

    Args:
        data: Top-level manifest mapping equivalent to parsed YAML.
        base_dir: Base directory for resolving relative observational file paths.
        discover_plugins: Whether to discover third-party estimator plugins.
        estimator_filter: Optional subset of estimator or variant names to run.
        shard: Optional 1-based ``(index, total)`` job shard for ``fit_only`` runs.
        cache_dir: Optional directory overriding ``execution.estimate_cache_dir``.
        fit_only: Execute fits into the cache without evaluation or reporting.
        evaluate_from_cache: Evaluate and report strictly from pre-populated cache entries.
        executor: Optional execution backend override (``'thread'`` or ``'process'``).
        max_workers: Optional worker concurrency override.

    Returns:
        Completed :class:`BenchmarkRunOutput`.
    """
    manifest = manifest_from_mapping(data)
    return BenchmarkRunner(discover_plugins=discover_plugins).run(
        manifest,
        base_dir=base_dir or Path.cwd(),
        estimator_filter=estimator_filter,
        shard=shard,
        cache_dir=cache_dir,
        fit_only=fit_only,
        evaluate_from_cache=evaluate_from_cache,
        executor=executor,
        max_workers=max_workers,
    )
