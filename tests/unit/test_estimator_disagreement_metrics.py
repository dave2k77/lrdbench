from __future__ import annotations

import numpy as np
import pytest

from lrdbench.enums import BenchmarkMode, SourceType
from lrdbench.evaluator import GroundTruthEvaluator
from lrdbench.metrics_catalog import metric_specs_from_manifest_entries
from lrdbench.schema import (
    BenchmarkManifest,
    EstimateResult,
    EstimatorSpec,
    SeriesRecord,
    TruthSpec,
)


def _record(record_id: str) -> SeriesRecord:
    return SeriesRecord(
        record_id=record_id,
        values=np.asarray([0.0, 1.0, -1.0, 0.5], dtype=float),
        time_axis=None,
        sampling_rate=None,
        source_type=SourceType.SYNTHETIC,
        source_name="synthetic",
        truth=TruthSpec(
            process_family="fGn",
            generating_params={"H": 0.5},
            target_estimand="hurst_scaling_proxy",
            target_value=0.5,
        ),
        annotations={"process_family": "fGn", "H": 0.5, "n": 4},
    )


def _estimator(name: str, family: str) -> EstimatorSpec:
    return EstimatorSpec(
        name=name,
        family=family,
        target_estimand="hurst_scaling_proxy",
        assumptions=(),
        supports_ci=False,
        supports_diagnostics=False,
    )


def test_estimator_disagreement_metrics_preserve_record_pairing_and_family_summaries() -> None:
    estimators = (
        _estimator("A", "temporal"),
        _estimator("B", "temporal"),
        _estimator("C", "spectral"),
    )
    metrics = metric_specs_from_manifest_entries(
        [
            "cross_estimator_dispersion",
            "pairwise_estimator_disagreement",
            "family_level_disagreement",
        ]
    )
    manifest = BenchmarkManifest(
        manifest_id="disagree",
        name="disagree",
        mode=BenchmarkMode.GROUND_TRUTH,
        source_spec={"type": "test"},
        estimator_specs=estimators,
        metric_specs=metrics,
    )
    records = (_record("r1"),)
    estimates = (
        EstimateResult(record_id="r1", estimator_name="A", point=0.5, valid=True),
        EstimateResult(record_id="r1", estimator_name="B", point=0.7, valid=True),
        EstimateResult(record_id="r1", estimator_name="C", point=1.1, valid=True),
    )

    bundle = GroundTruthEvaluator().evaluate(manifest, records, estimates)

    dispersion = [
        m for m in bundle.per_series if m.metric_name == "cross_estimator_dispersion"
    ]
    assert len(dispersion) == 1
    assert dispersion[0].record_id == "r1"
    assert dispersion[0].estimator_name == "__all_estimators__"
    assert dispersion[0].value == pytest.approx(0.2494438258)

    pairwise = {
        m.estimator_name: m.value
        for m in bundle.per_series
        if m.metric_name == "pairwise_estimator_disagreement"
    }
    assert pairwise["A__vs__B"] == pytest.approx(0.2)
    assert pairwise["A__vs__C"] == pytest.approx(0.6)
    assert pairwise["B__vs__C"] == pytest.approx(0.4)

    family = {
        m.estimator_name: m
        for m in bundle.per_series
        if m.metric_name == "family_level_disagreement"
    }
    assert family["family:temporal"].value == pytest.approx(0.2)
    assert family["family:spectral__vs__temporal"].value == pytest.approx(0.5)
    assert family["family:temporal"].metadata["comparison_scope"] == "within_family"
    assert (
        family["family:spectral__vs__temporal"].metadata["comparison_scope"]
        == "between_family"
    )

    global_dispersion = [
        m
        for m in bundle.aggregate
        if m.metric_name == "cross_estimator_dispersion"
        and m.stratum.get("level") == "balanced_global"
    ]
    assert len(global_dispersion) == 1
    assert global_dispersion[0].value == pytest.approx(dispersion[0].value)


def test_estimator_disagreement_metrics_separate_incompatible_target_estimands() -> None:
    def make_est(name: str, family: str, target_estimand: str) -> EstimatorSpec:
        return EstimatorSpec(
            name=name,
            family=family,
            target_estimand=target_estimand,
            assumptions=(),
            supports_ci=False,
            supports_diagnostics=False,
        )

    estimators = (
        make_est("A", "temporal", "hurst_scaling_proxy"),
        make_est("B", "temporal", "hurst_scaling_proxy"),
        make_est("T1", "timescale", "timescale_tau"),
        make_est("T2", "timescale", "timescale_tau"),
    )
    metrics = metric_specs_from_manifest_entries(
        [
            "cross_estimator_dispersion",
            "pairwise_estimator_disagreement",
            "family_level_disagreement",
        ]
    )
    manifest = BenchmarkManifest(
        manifest_id="disagree_multi",
        name="disagree_multi",
        mode=BenchmarkMode.GROUND_TRUTH,
        source_spec={"type": "test"},
        estimator_specs=estimators,
        metric_specs=metrics,
    )
    records = (_record("r1"),)
    estimates = (
        EstimateResult(record_id="r1", estimator_name="A", point=0.5, valid=True),
        EstimateResult(record_id="r1", estimator_name="B", point=0.7, valid=True),
        EstimateResult(record_id="r1", estimator_name="T1", point=10.0, valid=True),
        EstimateResult(record_id="r1", estimator_name="T2", point=22.0, valid=True),
    )

    bundle = GroundTruthEvaluator().evaluate(manifest, records, estimates)

    dispersion = {
        m.estimator_name: m.value
        for m in bundle.per_series
        if m.metric_name == "cross_estimator_dispersion"
    }
    assert dispersion == {
        "__all_estimators__::hurst_scaling_proxy": pytest.approx(0.1),
        "__all_estimators__::timescale_tau": pytest.approx(6.0),
    }

    pairwise = {
        m.estimator_name: m.value
        for m in bundle.per_series
        if m.metric_name == "pairwise_estimator_disagreement"
    }
    assert set(pairwise) == {"A__vs__B", "T1__vs__T2"}
    assert pairwise["A__vs__B"] == pytest.approx(0.2)
    assert pairwise["T1__vs__T2"] == pytest.approx(12.0)

    family = {
        m.estimator_name: m.value
        for m in bundle.per_series
        if m.metric_name == "family_level_disagreement"
    }
    assert family == {
        "family:temporal::hurst_scaling_proxy": pytest.approx(0.2),
        "family:timescale::timescale_tau": pytest.approx(12.0),
    }
