from __future__ import annotations

import numpy as np
import pytest

from lrdbench.enums import BenchmarkMode, SourceType
from lrdbench.evaluator import GroundTruthEvaluator, ObservationalEvaluator
from lrdbench.manifest import manifest_from_mapping
from lrdbench.registries import EstimatorRegistry
from lrdbench.schema import (
    BenchmarkManifest,
    EstimateResult,
    EstimatorSpec,
    SeriesRecord,
    TruthSpec,
)
from lrdbench.validation import ManifestValidationError


def _record(record_id: str, h: float) -> SeriesRecord:
    return SeriesRecord(
        record_id=record_id,
        values=np.asarray([0.0, 1.0, -1.0, 0.5], dtype=float),
        time_axis=None,
        sampling_rate=None,
        source_type=SourceType.SYNTHETIC,
        source_name="synthetic",
        truth=TruthSpec(
            process_family="fGn",
            generating_params={"H": h},
            target_estimand="hurst_scaling_proxy",
            target_value=h,
        ),
        annotations={"process_family": "fGn", "H": h, "n": 4},
    )


def _estimator(name: str) -> EstimatorSpec:
    return EstimatorSpec(
        name=name,
        family="test",
        target_estimand="hurst_scaling_proxy",
        assumptions=(),
        supports_ci=False,
        supports_diagnostics=False,
    )


def test_benchmark_uncertainty_adds_aggregate_and_paired_bootstrap_rows() -> None:
    manifest = BenchmarkManifest(
        manifest_id="uq",
        name="uq",
        mode=BenchmarkMode.GROUND_TRUTH,
        source_spec={"type": "test"},
        estimator_specs=(_estimator("A"), _estimator("B")),
        metric_specs=manifest_from_mapping(
            {
                "manifest_id": "inner",
                "name": "inner",
                "mode": "ground_truth",
                "source": {"type": "generator_grid", "generators": []},
                "estimators": [
                    {
                        "name": "A",
                        "family": "test",
                        "target_estimand": "hurst_scaling_proxy",
                    }
                ],
                "metrics": ["mae"],
            }
        ).metric_specs,
        uncertainty_spec={
            "enabled": True,
            "n_bootstrap": 32,
            "ci_levels": [0.95],
            "metrics": ["mae"],
            "paired": True,
            "paired_metrics": ["mae"],
            "seed": 123,
        },
    )
    records = (_record("r1", 0.5), _record("r2", 0.5))
    estimates = (
        EstimateResult(record_id="r1", estimator_name="A", point=0.6, valid=True),
        EstimateResult(record_id="r2", estimator_name="A", point=0.7, valid=True),
        EstimateResult(record_id="r1", estimator_name="B", point=0.8, valid=True),
        EstimateResult(record_id="r2", estimator_name="B", point=0.9, valid=True),
    )

    bundle = GroundTruthEvaluator().evaluate(manifest, records, estimates)

    aggregate_rows = [
        m
        for m in bundle.uncertainty
        if m.metadata.get("uncertainty_type") == "aggregate_bootstrap"
        and m.estimator_name == "A"
        and m.metric_name == "mae"
    ]
    assert {m.metadata["aggregation"] for m in aggregate_rows} == {
        "bootstrap_within_stratum",
        "bootstrap_over_strata",
    }
    assert all(m.metadata["ci_low"] <= m.value <= m.metadata["ci_high"] for m in aggregate_rows)

    paired = [
        m
        for m in bundle.uncertainty
        if m.metadata.get("uncertainty_type") == "paired_bootstrap_difference"
    ]
    assert len(paired) == 2
    by_agg = {str(m.metadata["aggregation"]): m for m in paired}
    assert set(by_agg) == {"paired_bootstrap_within_stratum", "paired_bootstrap_over_strata"}
    for row in by_agg.values():
        assert row.estimator_name == "A__minus__B"
        assert row.value == pytest.approx(-0.2)
        assert row.metadata["ci_low"] == pytest.approx(-0.2)
        assert row.metadata["ci_high"] == pytest.approx(-0.2)


def test_uncertainty_block_validation_rejects_invalid_levels() -> None:
    data = {
        "manifest_id": "bad_uq",
        "name": "bad uq",
        "mode": "ground_truth",
        "source": {"type": "generator_grid", "generators": []},
        "estimators": [
            {
                "name": "RS",
                "family": "temporal",
                "target_estimand": "hurst_scaling_proxy",
            }
        ],
        "metrics": ["mae"],
        "uncertainty": {"enabled": True, "ci_levels": [1.5]},
    }

    with pytest.raises(ManifestValidationError, match="uncertainty.ci_levels"):
        manifest_from_mapping(data)


def test_rmse_pools_quadratically_over_strata_and_pairs_exact_rmse_differences() -> None:
    def make_rec(record_id: str, family: str, h: float = 0.5) -> SeriesRecord:
        return SeriesRecord(
            record_id=record_id,
            values=np.asarray([0.0, 1.0, -1.0, 0.5], dtype=float),
            time_axis=None,
            sampling_rate=None,
            source_type=SourceType.SYNTHETIC,
            source_name="synthetic",
            truth=TruthSpec(
                process_family=family,
                generating_params={"H": h},
                target_estimand="hurst_scaling_proxy",
                target_value=h,
            ),
            annotations={"process_family": family, "H": h, "n": 4},
        )

    manifest = BenchmarkManifest(
        manifest_id="uq_rmse",
        name="uq rmse",
        mode=BenchmarkMode.GROUND_TRUTH,
        source_spec={"type": "test"},
        estimator_specs=(_estimator("A"), _estimator("B")),
        metric_specs=manifest_from_mapping(
            {
                "manifest_id": "inner_rmse",
                "name": "inner_rmse",
                "mode": "ground_truth",
                "source": {"type": "generator_grid", "generators": []},
                "estimators": [
                    {
                        "name": "A",
                        "family": "test",
                        "target_estimand": "hurst_scaling_proxy",
                    }
                ],
                "metrics": ["rmse"],
            }
        ).metric_specs,
        uncertainty_spec={
            "enabled": True,
            "n_bootstrap": 32,
            "ci_levels": [0.95],
            "metrics": ["rmse"],
            "paired": True,
            "paired_metrics": ["rmse"],
            "seed": 99,
        },
    )
    records = (
        make_rec("g1", "fGn", 0.5),
        make_rec("g2", "fGn", 0.5),
        make_rec("b1", "fBm", 0.5),
        make_rec("b2", "fBm", 0.5),
    )
    estimates = (
        EstimateResult(record_id="g1", estimator_name="A", point=0.8, valid=True),
        EstimateResult(record_id="g2", estimator_name="A", point=0.8, valid=True),
        EstimateResult(record_id="b1", estimator_name="A", point=0.9, valid=True),
        EstimateResult(record_id="b2", estimator_name="A", point=0.9, valid=True),
        EstimateResult(record_id="g1", estimator_name="B", point=0.6, valid=True),
        EstimateResult(record_id="g2", estimator_name="B", point=0.6, valid=True),
        EstimateResult(record_id="b1", estimator_name="B", point=0.7, valid=True),
        EstimateResult(record_id="b2", estimator_name="B", point=0.7, valid=True),
    )

    bundle = GroundTruthEvaluator().evaluate(manifest, records, estimates)

    expected_a = float(np.sqrt(0.125))
    expected_b = float(np.sqrt(0.025))
    global_rmse = {
        m.estimator_name: m
        for m in bundle.aggregate
        if m.metric_name == "rmse" and m.stratum.get("level") == "balanced_global"
    }
    assert global_rmse["A"].value == pytest.approx(expected_a)
    assert global_rmse["A"].metadata["aggregation"] == "rms_over_strata"
    assert global_rmse["B"].value == pytest.approx(expected_b)
    assert global_rmse["B"].metadata["aggregation"] == "rms_over_strata"

    paired = [
        m
        for m in bundle.uncertainty
        if m.metadata.get("uncertainty_type") == "paired_bootstrap_difference"
        and m.metric_name == "rmse"
    ]
    within = [m for m in paired if m.metadata.get("aggregation") == "paired_bootstrap_within_stratum"]
    over_strata = [m for m in paired if m.metadata.get("aggregation") == "paired_bootstrap_over_strata"]
    assert len(within) == 2
    assert all(m.value == pytest.approx(0.2) for m in within)
    assert len(over_strata) == 1
    assert over_strata[0].stratum.get("level") == "balanced_global"
    assert over_strata[0].value == pytest.approx(expected_a - expected_b)


def test_evaluator_propagates_run_id_and_ignores_nonfinite_points_and_diagnostics() -> None:
    manifest = BenchmarkManifest(
        manifest_id="nan_guard",
        name="nan guard",
        mode=BenchmarkMode.GROUND_TRUTH,
        source_spec={"type": "test"},
        estimator_specs=(_estimator("A"),),
        metric_specs=manifest_from_mapping(
            {
                "manifest_id": "inner_nan",
                "name": "inner_nan",
                "mode": "ground_truth",
                "source": {"type": "generator_grid", "generators": []},
                "estimators": [{"name": "A", "family": "test", "target_estimand": "hurst_scaling_proxy"}],
                "metrics": ["mae"],
            }
        ).metric_specs,
    )
    records = (_record("r1", 0.5), _record("r2", 0.5))
    estimates = (
        EstimateResult(
            record_id="r1",
            estimator_name="A",
            point=float("nan"),
            valid=True,
            diagnostics={"bootstrap_point_std": float("nan")},
        ),
        EstimateResult(
            record_id="r2",
            estimator_name="A",
            point=0.7,
            valid=True,
            diagnostics={"bootstrap_point_std": 0.05},
        ),
    )

    bundle = GroundTruthEvaluator().evaluate(manifest, records, estimates, run_id="uuid-run-1")
    assert all(m.run_id == "uuid-run-1" for m in (*bundle.per_series, *bundle.aggregate))
    global_mae = next(
        m for m in bundle.aggregate if m.metric_name == "mae" and m.stratum.get("level") == "balanced_global"
    )
    assert global_mae.value == pytest.approx(0.2)

    obs_manifest = BenchmarkManifest(
        manifest_id="obs_nan_guard",
        name="obs nan guard",
        mode=BenchmarkMode.OBSERVATIONAL,
        source_spec={"type": "test"},
        estimator_specs=(_estimator("A"),),
        metric_specs=manifest_from_mapping(
            {
                "manifest_id": "inner_obs_nan",
                "name": "inner_obs_nan",
                "mode": "observational",
                "source": {
                    "type": "inline_table",
                    "series": [{"record_id": "r1", "values": [0.0, 1.0, -1.0, 0.5]}],
                },
                "estimators": [{"name": "A", "family": "test", "target_estimand": "hurst_scaling_proxy"}],
                "metrics": ["instability"],
            }
        ).metric_specs,
    )
    obs_records = (
        SeriesRecord(
            record_id="r1",
            values=np.asarray([0.0, 1.0, -1.0, 0.5], dtype=float),
            time_axis=None,
            sampling_rate=None,
            source_type=SourceType.OBSERVATIONAL,
            source_name="inline_table",
            truth=None,
        ),
        SeriesRecord(
            record_id="r2",
            values=np.asarray([0.0, 1.0, -1.0, 0.5], dtype=float),
            time_axis=None,
            sampling_rate=None,
            source_type=SourceType.OBSERVATIONAL,
            source_name="inline_table",
            truth=None,
        ),
    )
    obs_bundle = ObservationalEvaluator(EstimatorRegistry()).evaluate(
        obs_manifest, obs_records, estimates, run_id="uuid-run-2"
    )
    assert all(m.run_id == "uuid-run-2" for m in (*obs_bundle.per_series, *obs_bundle.aggregate))
    instab = [m for m in obs_bundle.per_series if m.metric_name == "instability"]
    assert len(instab) == 1 and instab[0].value == pytest.approx(0.05)
