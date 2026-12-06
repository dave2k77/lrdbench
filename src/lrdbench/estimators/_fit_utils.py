from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from lrdbench.bootstrap import (
    basic_bootstrap_cis,
    bootstrap_statistic_distribution,
    symmetric_percentile_cis,
)
from lrdbench.schema import EstimateResult, EstimatorSpec, SeriesRecord
from lrdbench.seeding import derive_seed


def fit_with_block_bootstrap(
    record: SeriesRecord,
    spec: EstimatorSpec,
    *,
    statistic: Callable[[np.ndarray], float | None],
    estimator_version: str,
    failure_reason: str,
    seed_offset: int = 0,
    bootstrap_values: np.ndarray | None = None,
    bootstrap_statistic: Callable[[np.ndarray], float | None] | None = None,
    unbounded_hurst: bool = False,
) -> EstimateResult:
    """Run point estimate plus optional circular block-bootstrap CIs."""
    t0 = time.perf_counter()
    params = dict(spec.parameter_schema)
    default_n_boot = 200 if spec.supports_ci else 0
    n_boot = int(params.get("n_bootstrap", default_n_boot))
    ci_method_raw = str(params.get("ci_method", "percentile")).lower()
    if ci_method_raw not in {"percentile", "circular_block_bootstrap", "basic"}:
        raise ValueError(f"unsupported ci_method: {ci_method_raw!r}")
    resample_values = record.values if bootstrap_values is None else bootstrap_values
    resample_statistic = statistic if bootstrap_statistic is None else bootstrap_statistic
    block_len = int(params.get("bootstrap_block_len", 0)) or max(4, resample_values.size // 10)
    levels_raw = params.get("ci_levels")
    ci_levels = tuple(float(x) for x in levels_raw) if levels_raw is not None else (0.95,)
    base_name = str(params.get("_base_estimator_name", spec.name)).split("::", 1)[0]
    record_seed = 0
    if record.provenance is not None and record.provenance.seed is not None:
        record_seed = int(record.provenance.seed)
    boot_seed = derive_seed(record_seed, "estimator_bootstrap", base_name, int(seed_offset))
    rng = np.random.default_rng(boot_seed)

    try:
        point = statistic(record.values)
        dt = time.perf_counter() - t0
        if point is None or not np.isfinite(point):
            return EstimateResult(
                record_id=record.record_id,
                estimator_name=spec.name,
                point=None,
                runtime_seconds=dt,
                valid=False,
                failure_reason=failure_reason,
                estimator_version=estimator_version,
            )

        bootstrap_diagnostics: dict[str, object] = {}
        samples = bootstrap_statistic_distribution(
            resample_values,
            rng,
            resample_statistic,
            n_boot=n_boot,
            block_len=block_len,
            diagnostics=bootstrap_diagnostics,
        )
        if samples.size < 5:
            cis: tuple[tuple[float, float, float], ...] = ()
        elif ci_method_raw == "basic":
            cis = basic_bootstrap_cis(samples, float(point), ci_levels)
        else:
            cis = symmetric_percentile_cis(samples, ci_levels)
        bstd = float(np.std(samples)) if samples.size >= 2 else None
        ci_low = ci_high = None
        for a, lo, hi in cis:
            if abs(a - 0.95) < 1e-9:
                ci_low, ci_high = lo, hi
                break

        diag: dict[str, object] = {
            "ci_method": "circular_block_bootstrap_basic"
            if ci_method_raw == "basic"
            else "circular_block_bootstrap",
            "bootstrap_calibration": "not_established_under_lrd",
            "n_bootstrap": n_boot,
            "bootstrap_block_len": block_len,
            "bootstrap_replicates_used": int(samples.size),
            "bootstrap_point_std": bstd,
            **bootstrap_diagnostics,
            "ci_available_levels": tuple(a for a, _, _ in cis),
            "ci_unavailable_reason": (
                "disabled"
                if n_boot == 0
                else "insufficient_replicates"
                if samples.size < 5
                else "no_valid_levels"
            )
            if not cis
            else None,
        }
        warnings: tuple[str, ...] = ("bootstrap_draws_discarded",) if samples.size < n_boot else ()
        if unbounded_hurst:
            outside = not 0.0 < point < 1.0
            diag.update(
                point_clipped=False,
                outside_nominal_hurst_range=outside,
                bootstrap_points_outside_nominal_hurst_range=int(
                    np.count_nonzero((samples <= 0.0) | (samples >= 1.0))
                ),
                input_interpretation="stationary_increment_scaling_proxy",
                method_parameters=params,
            )
            if outside:
                warnings += ("estimate_outside_nominal_hurst_range",)
        return EstimateResult(
            record_id=record.record_id,
            estimator_name=spec.name,
            point=float(point),
            ci_low=ci_low,
            ci_high=ci_high,
            runtime_seconds=dt,
            valid=True,
            estimator_version=estimator_version,
            diagnostics=diag,
            warnings=warnings,
            bootstrap_cis=cis,
        )
    except Exception as exc:  # noqa: BLE001
        dt = time.perf_counter() - t0
        return EstimateResult(
            record_id=record.record_id,
            estimator_name=spec.name,
            point=None,
            runtime_seconds=dt,
            valid=False,
            failure_reason=f"exception:{type(exc).__name__}:{exc}",
            estimator_version=estimator_version,
        )
