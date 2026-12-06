"""Manifest-driven training orchestration for data-driven ML and neural estimators."""

from __future__ import annotations

import json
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
from lrdbench.estimators.data_driven import (
    DATA_DRIVEN_ESTIMATORS,
    train_sklearn_model,
    train_torch_model,
    training_feature_cache,
)
from lrdbench.registries import ContaminationRegistry, GeneratorRegistry
from lrdbench.schema import BenchmarkManifest, EstimatorSpec, SeriesRecord
from lrdbench.seeding import SEED_DERIVATION_VERSION
from lrdbench.seeding import derive_seed as _stable_seed  # noqa: F401


def _expand_generator_grid(source: Mapping[str, Any]) -> list[tuple[str, dict[str, Any], int]]:
    return expand_generator_grid(source, validate_arfima=False, error_context="ml_training")


def _expand_contamination_grid(
    contamination: Mapping[str, Any] | None,
) -> list[tuple[str, dict[str, Any]]]:
    return expand_operator_grid(contamination)


def _record_id(manifest_id: str, family: str, params: Mapping[str, Any], rep: int) -> str:
    return synthetic_record_id(manifest_id, family, params, rep, prefix="ml_train")


def _contam_record_id(
    manifest_id: str, clean_id: str, op_name: str, op_params: Mapping[str, Any]
) -> str:
    return contaminated_record_id(manifest_id, clean_id, op_name, op_params, prefix="ml_train")


def requested_data_driven_estimators(estimator_specs: Sequence[EstimatorSpec]) -> tuple[str, ...]:
    """Return unique data-driven base estimator names requested in ``estimator_specs``.

    Args:
        estimator_specs: Sequence of configured :class:`EstimatorSpec` entries.

    Returns:
        Ordered tuple of unique built-in data-driven base estimator names.
    """
    names: list[str] = []
    for spec in estimator_specs:
        base = str(dict(spec.parameter_schema).get("_base_estimator_name", spec.name))
        base = base.split("::", 1)[0]
        if base in DATA_DRIVEN_ESTIMATORS and base not in names:
            names.append(base)
    return tuple(names)


def _spec_base_name(spec: EstimatorSpec) -> str:
    return str(dict(spec.parameter_schema).get("_base_estimator_name", spec.name)).split("::", 1)[0]


def _materialize_training_records(
    manifest: BenchmarkManifest,
    *,
    generators: GeneratorRegistry,
    contaminations: ContaminationRegistry,
    global_seed: int,
) -> list[SeriesRecord]:
    spec = dict(manifest.ml_training_spec)
    source = dict(spec["source"])
    contamination = dict(spec.get("contamination") or {})
    include_clean = bool(contamination.get("include_clean", True))
    return materialise_synthetic_records(
        manifest_id=manifest.manifest_id,
        source_spec=source,
        generators=generators,
        global_seed=global_seed,
        error_context="ml_training",
        id_prefix="ml_train",
        seed_scope=("ml_train",),
        contaminations=contaminations,
        contamination_spec=contamination,
        include_clean=include_clean,
        contam_seed_tag="ml_train_contam",
        role_key="ml_training_role",
    )


def prepare_data_driven_estimators(
    manifest: BenchmarkManifest,
    *,
    generators: GeneratorRegistry,
    contaminations: ContaminationRegistry,
    run_id: str,
    artefact_root: Path,
    global_seed: int,
) -> BenchmarkManifest:
    """Train requested data-driven estimators inside a shared feature cache scope.

    Materialises the training synthetic/contaminated dataset once per run, trains
    any ML/neural estimator variant lacking an explicit ``model_path``, writes
    model artefacts and ``training_summary.json`` under ``<run_id>/ml_models/``,
    and injects ``_trained_model_path`` into the returned manifest specs.

    Args:
        manifest: Validated benchmark manifest.
        generators: Generator registry used to simulate training records.
        contaminations: Contamination registry applied during training generation.
        run_id: Active benchmark run identifier.
        artefact_root: Base export root directory under which ``<run_id>/ml_models`` lives.
        global_seed: Deterministic global benchmark seed.

    Returns:
        Updated :class:`BenchmarkManifest` with trained artefact paths bound into
        estimator ``parameter_schema`` dictionaries.

    Raises:
        ValueError: If an estimator's ``target_estimand`` disagrees with
            ``ml_training.target_estimand``.
    """
    requested = requested_data_driven_estimators(manifest.estimator_specs)
    if not requested:
        return manifest
    spec = dict(manifest.ml_training_spec)
    if not bool(spec.get("enabled", False)):
        return manifest
    records = _materialize_training_records(
        manifest,
        generators=generators,
        contaminations=contaminations,
        global_seed=global_seed,
    )
    model_dir = artefact_root / run_id / "ml_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    target_estimand = str(spec.get("target_estimand", "hurst_scaling_proxy"))
    summaries: dict[str, Mapping[str, Any]] = {}
    paths: dict[str, Path] = {}
    with training_feature_cache():
        for espec in manifest.estimator_specs:
            base_name = _spec_base_name(espec)
            if base_name not in DATA_DRIVEN_ESTIMATORS:
                continue
            if espec.target_estimand != target_estimand:
                raise ValueError(
                    f"data-driven estimator {espec.name!r} targets {espec.target_estimand!r}, "
                    f"which does not match ml_training.target_estimand {target_estimand!r}"
                )
            espec_params = dict(espec.parameter_schema)
            if espec_params.get("model_path"):
                continue
            params = dict(espec_params)
            params.setdefault("_validation_fraction", spec.get("validation_fraction", 0.0))
            safe_stem = espec.name.replace("::", "__")
            if base_name in ("MLRandomForest", "MLSVR"):
                path = model_dir / f"{safe_stem}.pkl"
                summary = train_sklearn_model(
                    base_name,
                    records,
                    params=params,
                    artefact_path=path,
                )
            else:
                path = model_dir / f"{safe_stem}.pt"
                summary = train_torch_model(
                    base_name,
                    records,
                    params=params,
                    artefact_path=path,
                )
            paths[espec.name] = path
            summaries[espec.name] = summary

    manifest_summary = {
        "run_id": run_id,
        "manifest_id": manifest.manifest_id,
        "seed_derivation_version": SEED_DERIVATION_VERSION,
        "target_estimand": target_estimand,
        "n_training_records": len(records),
        "models": {
            name: {"path": str(paths[name].as_posix()), "summary": dict(summaries[name])}
            for name in sorted(paths)
        },
    }
    (model_dir / "training_summary.json").write_text(
        json.dumps(manifest_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    updated_specs: list[EstimatorSpec] = []
    for espec in manifest.estimator_specs:
        params = dict(espec.parameter_schema)
        if espec.name in paths:
            params["_trained_model_path"] = str(paths[espec.name].resolve())
            params["_ml_training_summary_path"] = str((model_dir / "training_summary.json").resolve())
        updated_specs.append(replace(espec, parameter_schema=params))
    return replace(manifest, estimator_specs=tuple(updated_specs))
