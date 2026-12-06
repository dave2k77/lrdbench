"""Command-line interface implementation for running and validating benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lrdbench.validation import ManifestValidationError


def _parse_estimator_filter(raw: list[str] | None) -> list[str] | None:
    if not raw:
        return None
    out = [item.strip() for chunk in raw for item in chunk.split(",") if item.strip()]
    return out or None


def _parse_shard_spec(raw: str | None) -> tuple[int, int] | None:
    if raw is None:
        return None
    parts = raw.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"--shard must have format I/N (e.g. 1/4), got {raw!r}")
    try:
        idx = int(parts[0])
        total = int(parts[1])
    except ValueError as exc:
        raise ValueError(f"--shard must contain integers I/N, got {raw!r}") from exc
    if total < 1 or idx < 1 or idx > total:
        raise ValueError(f"--shard must satisfy 1 <= I <= N, got {raw!r}")
    return (idx, total)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch ``lrdbench`` CLI subcommands.

    Args:
        argv: Optional list of CLI tokens (defaults to ``sys.argv[1:]``).

    Returns:
        Integer process exit code (``0`` on success, ``2`` on validation or
        execution errors).
    """
    parser = argparse.ArgumentParser(prog="lrdbench", description="lrdbench benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a benchmark from a YAML manifest")
    run_p.add_argument("manifest", type=Path, help="Path to benchmark_manifest.yaml")
    run_p.add_argument("--no-plugins", action="store_true", help="Skip automatic third-party estimator plugin discovery")
    run_p.add_argument("--dry-run", action="store_true", help="Preview the record-estimator grid without fitting")
    run_p.add_argument(
        "--estimators",
        action="append",
        default=None,
        help="Subset of manifest estimator or variant names (comma-separated or repeated)",
    )
    run_p.add_argument(
        "--shard",
        type=str,
        default=None,
        help="1-based job shard I/N (e.g. 1/4) for --fit-only cache population",
    )
    run_p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override execution.estimate_cache_dir with a portable JSON cache directory",
    )
    run_p.add_argument(
        "--fit-only",
        action="store_true",
        help="Fit selected/sharded jobs into --cache-dir without running evaluation or reports",
    )
    run_p.add_argument(
        "--evaluate-from-cache",
        action="store_true",
        help="Evaluate and build reports strictly from pre-populated estimate cache",
    )
    run_p.add_argument(
        "--executor",
        choices=("thread", "process"),
        default=None,
        help="Override execution backend ('thread' or 'process')",
    )
    run_p.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Override maximum parallel workers (>= 1)",
    )

    validate_p = sub.add_parser("validate", help="Validate a YAML benchmark manifest")
    validate_p.add_argument("manifest", type=Path, help="Path to benchmark_manifest.yaml")

    metrics_p = sub.add_parser("list-metrics", help="List built-in metric catalog entries")
    metrics_p.add_argument("--format", choices=("text", "json"), default="text")

    estimators_p = sub.add_parser("list-estimators", help="List estimator registry entries (built-in + plugins)")
    estimators_p.add_argument("--format", choices=("text", "json"), default="text")
    estimators_p.add_argument("--no-plugins", action="store_true", help="Show only built-in estimators")

    preprocessing_p = sub.add_parser("list-preprocessing", help="List preprocessing/correction operators")
    preprocessing_p.add_argument("--format", choices=("text", "json"), default="text")

    plugins_p = sub.add_parser("list-plugins", help="List discovered third-party estimator plugins")
    plugins_p.add_argument("--format", choices=("text", "json"), default="text")

    suites_p = sub.add_parser("list-suites", help="List packaged public suite manifests")
    suites_p.add_argument("--format", choices=("text", "json"), default="text")

    output_p = sub.add_parser("validate-output", help="Validate a generated run output directory")
    output_p.add_argument("run_root", type=Path, help="Path to <report.export_root>/<run_id>")

    args = parser.parse_args(argv)

    if args.command == "run":
        from lrdbench.public_assets import resolve_manifest_argument
        from lrdbench.runner import BenchmarkRunner, run_manifest_path

        try:
            estimator_filter = _parse_estimator_filter(args.estimators)
            shard = _parse_shard_spec(args.shard)
            with resolve_manifest_argument(args.manifest) as manifest_path:
                if args.dry_run:
                    from lrdbench.manifest import load_manifest

                    manifest = load_manifest(manifest_path)
                    runner = BenchmarkRunner(discover_plugins=not args.no_plugins)
                    preview = runner.preview(
                        manifest,
                        manifest_path=manifest_path,
                        estimator_filter=estimator_filter,
                        shard=shard,
                    )
                    print(f"mode={preview['mode']}")
                    print(f"n_records={preview['n_records']}")
                    print(f"n_estimators={preview['n_estimators']}")
                    print(f"n_fit_jobs={preview['n_fit_jobs']}")
                    if preview["n_contaminated"]:
                        print(f"n_clean={preview['n_clean']}")
                        print(f"n_contaminated={preview['n_contaminated']}")
                    if preview["n_preprocessed"]:
                        print(f"n_preprocessed={preview['n_preprocessed']}")
                    print(f"global_seed={preview['global_seed']}")
                    print("dry_run=completed (no estimators were fitted)")
                    return 0
                out = run_manifest_path(
                    manifest_path,
                    discover_plugins=not args.no_plugins,
                    estimator_filter=estimator_filter,
                    shard=shard,
                    cache_dir=args.cache_dir,
                    fit_only=args.fit_only,
                    evaluate_from_cache=args.evaluate_from_cache,
                    executor=args.executor,
                    max_workers=args.max_workers,
                )
        except (FileNotFoundError, ManifestValidationError, ValueError, TypeError) as exc:
            print(f"error={exc}", file=sys.stderr)
            return 2
        print(f"run_id={out.run_id}")
        if args.fit_only:
            print("fit_only=completed")
            print(f"n_estimates={len(out.estimates)}")
            if args.cache_dir is not None:
                print(f"cache_dir={args.cache_dir}")
        else:
            print(f"result_store={out.result_store_path}")
            if out.report_bundle and out.report_bundle.html_report_path:
                print(f"html_report={out.report_bundle.html_report_path}")
        if out.plugin_provenance:
            print(f"plugins_discovered={len(out.plugin_provenance)}")
            failed = [p for p in out.plugin_provenance if p.status != "ok"]
            if failed:
                print(f"plugins_failed={len(failed)} (see result store)", file=sys.stderr)
        return 0

    if args.command == "validate":
        from lrdbench.manifest import load_manifest
        from lrdbench.public_assets import resolve_manifest_argument

        try:
            with resolve_manifest_argument(args.manifest) as manifest_path:
                manifest = load_manifest(manifest_path)
        except (FileNotFoundError, ManifestValidationError, KeyError, TypeError, ValueError) as exc:
            print(f"manifest_invalid={args.manifest}", file=sys.stderr)
            print(f"error={exc}", file=sys.stderr)
            return 2

        print(f"manifest_valid={args.manifest}")
        print(f"manifest_id={manifest.manifest_id}")
        print(f"mode={manifest.mode.value}")
        print(f"estimators={len(manifest.estimator_specs)}")
        print(f"metrics={len(manifest.metric_specs)}")
        return 0

    if args.command == "list-metrics":
        from lrdbench.metrics_catalog import METRIC_SPECS

        rows = [
            {
                "name": spec.name,
                "symbol": spec.symbol,
                "requires_truth": spec.requires_truth,
                "admissible_modes": [mode.value for mode in spec.admissible_modes],
                "aggregation_rule": spec.aggregation_rule,
                "optimisation_direction": spec.optimisation_direction.value,
                "unit": spec.unit,
                "null_policy": spec.null_policy,
            }
            for spec in sorted(METRIC_SPECS.values(), key=lambda item: item.name)
        ]
        if args.format == "json":
            print(json.dumps(rows, indent=2, sort_keys=True))
        else:
            for row in rows:
                admissible_modes = row["admissible_modes"]
                modes = (
                    ",".join(str(mode) for mode in admissible_modes)
                    if isinstance(admissible_modes, list)
                    else str(admissible_modes)
                )
                truth = "truth" if row["requires_truth"] else "truth_free"
                print(
                    f"{row['name']}\t{row['symbol']}\t{truth}\t{modes}\t"
                    f"{row['aggregation_rule']}\t{row['optimisation_direction']}"
                )
        return 0

    if args.command == "list-estimators":
        from lrdbench.defaults import build_default_estimator_registry

        if args.no_plugins:
            rows = [{"name": name} for name in build_default_estimator_registry().list()]
        else:
            from lrdbench.plugin_loader import build_estimator_registry_with_plugins

            reg, _ = build_estimator_registry_with_plugins()
            rows = [{"name": name} for name in reg.list()]
        if args.format == "json":
            print(json.dumps(rows, indent=2, sort_keys=True))
        else:
            for row in rows:
                print(row["name"])
        return 0

    if args.command == "list-preprocessing":
        from lrdbench.defaults import build_default_preprocessing_registry

        rows = [{"name": name} for name in build_default_preprocessing_registry().list()]
        if args.format == "json":
            print(json.dumps(rows, indent=2, sort_keys=True))
        else:
            for row in rows:
                print(row["name"])
        return 0

    if args.command == "list-plugins":
        from lrdbench.plugin_loader import discover_plugins_from_env

        results = discover_plugins_from_env()
        rows = [
            {
                "plugin_name": r.plugin_name,
                "module_or_path": r.module_name_or_path,
                "entry_point": r.entry_point_name,
                "version": r.version,
                "status": r.status,
                "failure_reason": r.failure_reason,
                "source_hash": r.source_hash,
            }
            for r in results
        ]
        if args.format == "json":
            print(json.dumps(rows, indent=2, sort_keys=True))
        else:
            for r in rows:
                status_mark = "OK" if r["status"] == "ok" else r["status"]
                ver = r["version"] or "?"
                print(f"{r['plugin_name']}\t{status_mark}\t{ver}\t{r['module_or_path']}")
        return 0

    if args.command == "list-suites":
        from lrdbench.public_assets import list_public_suites

        rows = [{"name": name} for name in list_public_suites()]
        if args.format == "json":
            print(json.dumps(rows, indent=2, sort_keys=True))
        else:
            for row in rows:
                print(row["name"])
        return 0

    if args.command == "validate-output":
        from lrdbench.output_contract import (
            PUBLIC_OUTPUT_CONTRACT_VERSION,
            validate_output_contract,
        )

        errors = validate_output_contract(args.run_root)
        if errors:
            print(f"output_invalid={args.run_root}", file=sys.stderr)
            print(f"contract_version={PUBLIC_OUTPUT_CONTRACT_VERSION}", file=sys.stderr)
            for err in errors:
                print(f"error={err}", file=sys.stderr)
            return 2
        print(f"output_valid={args.run_root}")
        print(f"contract_version={PUBLIC_OUTPUT_CONTRACT_VERSION}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
