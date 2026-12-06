from __future__ import annotations

import numpy as np
import pytest

from lrdbench.enums import BenchmarkMode, SourceType
from lrdbench.evaluator import GroundTruthEvaluator
from lrdbench.manifest import manifest_from_mapping
from lrdbench.metrics_catalog import metric_specs_from_manifest_entries
from lrdbench.schema import (
    BenchmarkManifest,
    EstimateResult,
    EstimatorSpec,
    SeriesRecord,
    TruthSpec,
)
from lrdbench.validation import ManifestValidationError


def _record(record_id: str, target_value: float) -> SeriesRecord:
    return SeriesRecord(
        record_id=record_id,
        values=np.asarray([0.0, 1.0, -1.0, 0.5], dtype=float),
        time_axis=None,
        sampling_rate=None,
        source_type=SourceType.SYNTHETIC,
        source_name="synthetic_null",
        truth=TruthSpec(
            process_family="fGn",
            generating_params={"H": target_value},
            target_estimand="hurst_scaling_proxy",
            target_value=target_value,
        ),
        annotations={"process_family": "fGn", "H": target_value, "n": 4},
    )


def test_false_positive_metric_manifest_parameters_are_preserved() -> None:
    specs = metric_specs_from_manifest_entries(
        [{"name": "false_positive_lrd_rate", "threshold": 0.62, "null_max": 0.51}]
    )

    assert specs[0].name == "false_positive_lrd_rate"
    assert specs[0].parameters == {"threshold": 0.62, "null_max": 0.51}


def test_false_positive_metric_counts_only_null_truth_records() -> None:
    espec = EstimatorSpec(
        name="Toy",
        family="test",
        target_estimand="hurst_scaling_proxy",
        assumptions=(),
        supports_ci=False,
        supports_diagnostics=False,
    )
    metric = metric_specs_from_manifest_entries(
        [{"name": "false_positive_lrd_rate", "threshold": 0.6, "null_max": 0.5}]
    )[0]
    manifest = BenchmarkManifest(
        manifest_id="fp",
        name="fp",
        mode=BenchmarkMode.GROUND_TRUTH,
        source_spec={"type": "test"},
        estimator_specs=(espec,),
        metric_specs=(metric,),
    )
    records = (_record("null_high", 0.5), _record("null_low", 0.5), _record("non_null", 0.8))
    estimates = (
        EstimateResult(record_id="null_high", estimator_name="Toy", point=0.7, valid=True),
        EstimateResult(record_id="null_low", estimator_name="Toy", point=0.55, valid=True),
        EstimateResult(record_id="non_null", estimator_name="Toy", point=0.9, valid=True),
    )

    bundle = GroundTruthEvaluator().evaluate(manifest, records, estimates)

    per_series = [m for m in bundle.per_series if m.metric_name == "false_positive_lrd_rate"]
    assert [(m.record_id, m.value) for m in per_series] == [
        ("null_high", 1.0),
        ("null_low", 0.0),
    ]
    global_rows = [
        m
        for m in bundle.aggregate
        if m.metric_name == "false_positive_lrd_rate"
        and m.stratum.get("level") == "balanced_global"
    ]
    assert len(global_rows) == 1
    assert global_rows[0].value == 0.5


def test_false_positive_metric_rejected_in_observational_mode() -> None:
    data = {
        "manifest_id": "fp_obs",
        "name": "fp_obs",
        "mode": "observational",
        "source": {
            "type": "inline_table",
            "series": [{"record_id": "s1", "values": [0.0, 1.0, 0.0, -1.0] * 20}],
        },
        "estimators": [
            {
                "name": "RS",
                "family": "temporal",
                "target_estimand": "hurst_scaling_proxy",
                "params": {"n_bootstrap": 8},
            },
        ],
        "metrics": [{"name": "false_positive_lrd_rate", "threshold": 0.6}],
    }

    with pytest.raises(ManifestValidationError, match="not admissible"):
        manifest_from_mapping(data)


def test_false_positive_metric_beta_defaults_and_non_lrd_estimand_skip() -> None:
    beta_spec = EstimatorSpec(
        name="BetaEst",
        family="spectral",
        target_estimand="spectral_exponent_beta",
        assumptions=(),
        supports_ci=False,
        supports_diagnostics=False,
    )
    tau_spec = EstimatorSpec(
        name="TauEst",
        family="timescale",
        target_estimand="timescale_tau",
        assumptions=(),
        supports_ci=False,
        supports_diagnostics=False,
    )
    metric = metric_specs_from_manifest_entries(["false_positive_lrd_rate"])[0]
    manifest = BenchmarkManifest(
        manifest_id="fp_beta",
        name="fp_beta",
        mode=BenchmarkMode.GROUND_TRUTH,
        source_spec={"type": "test"},
        estimator_specs=(beta_spec, tau_spec),
        metric_specs=(metric,),
    )

    def make_beta_rec(record_id: str, target_value: float) -> SeriesRecord:
        return SeriesRecord(
            record_id=record_id,
            values=np.asarray([0.0, 1.0, -1.0, 0.5], dtype=float),
            time_axis=None,
            sampling_rate=None,
            source_type=SourceType.SYNTHETIC,
            source_name="synthetic_null",
            truth=TruthSpec(
                process_family="fGn",
                generating_params={"beta": target_value},
                target_estimand="spectral_exponent_beta",
                target_value=target_value,
            ),
            annotations={"process_family": "fGn", "beta": target_value, "n": 4},
        )

    records = (
        make_beta_rec("null_high", 0.0),
        make_beta_rec("null_low", 0.0),
        make_beta_rec("true_lrd", 0.4),
    )
    estimates = (
        EstimateResult(record_id="null_high", estimator_name="BetaEst", point=0.25, valid=True),
        EstimateResult(record_id="null_low", estimator_name="BetaEst", point=0.15, valid=True),
        EstimateResult(record_id="true_lrd", estimator_name="BetaEst", point=0.5, valid=True),
        EstimateResult(record_id="null_high", estimator_name="TauEst", point=5.0, valid=True),
        EstimateResult(record_id="null_low", estimator_name="TauEst", point=2.0, valid=True),
        EstimateResult(record_id="true_lrd", estimator_name="TauEst", point=10.0, valid=True),
    )

    bundle = GroundTruthEvaluator().evaluate(manifest, records, estimates)
    beta_rows = [
        m
        for m in bundle.per_series
        if m.metric_name == "false_positive_lrd_rate" and m.estimator_name == "BetaEst"
    ]
    assert [(m.record_id, m.value) for m in beta_rows] == [
        ("null_high", 1.0),
        ("null_low", 0.0),
    ]
    tau_rows = [
        m
        for m in bundle.per_series
        if m.metric_name == "false_positive_lrd_rate" and m.estimator_name == "TauEst"
    ]
    assert tau_rows == []


def test_observational_preprocessing_sensitivity_perturbations_and_scale_modes() -> None:
    from lrdbench.defaults import build_default_estimator_registry
    from lrdbench.evaluator import ObservationalEvaluator
    from lrdbench.generators._signal import simulate_fgn

    rng = np.random.default_rng(77)
    x = simulate_fgn(512, 0.7, rng, sigma=1.0) + np.linspace(0.0, 5.0, 512)
    x[25] += 25.0
    record = SeriesRecord(
        record_id="obs_1",
        values=x,
        time_axis=np.arange(512, dtype=float),
        sampling_rate=1.0,
        source_type=SourceType.OBSERVATIONAL,
        source_name="obs_fixture",
        truth=None,
        annotations={"cohort": "fixture", "n": 512},
    )
    dfa_spec = EstimatorSpec(
        name="DFA",
        family="temporal",
        target_estimand="hurst_scaling_proxy",
        assumptions=(),
        supports_ci=False,
        supports_diagnostics=True,
        parameter_schema={"n_bootstrap": 0},
    )
    reg = build_default_estimator_registry()
    est = reg.get("DFA")(dfa_spec).fit(record)
    assert est.valid and est.point is not None

    metrics = metric_specs_from_manifest_entries(["preprocessing_sensitivity"])
    manifest_pert = BenchmarkManifest(
        manifest_id="obs_pert",
        name="obs_pert",
        mode=BenchmarkMode.OBSERVATIONAL,
        source_spec={"type": "inline_table"},
        preprocessing_spec={},
        estimator_specs=(dfa_spec,),
        metric_specs=metrics,
    )
    bundle_pert = ObservationalEvaluator(reg).evaluate(
        manifest_pert, (record,), (est,)
    )
    pert_rows = [m for m in bundle_pert.per_series if m.metric_name == "preprocessing_sensitivity"]
    assert len(pert_rows) == 1
    assert pert_rows[0].metadata["sensitivity_mode"] == "perturbations"
    assert pert_rows[0].metadata["n_perturbations_valid"] == 3
    assert pert_rows[0].metadata["perturbation_deltas"]["linear_detrend"] > 0.01

    manifest_scale = BenchmarkManifest(
        manifest_id="obs_scale",
        name="obs_scale",
        mode=BenchmarkMode.OBSERVATIONAL,
        source_spec={"type": "inline_table"},
        preprocessing_spec={"sensitivity_mode": "scale", "sensitivity_eps": 1e-4},
        estimator_specs=(dfa_spec,),
        metric_specs=metrics,
    )
    bundle_scale = ObservationalEvaluator(reg).evaluate(
        manifest_scale, (record,), (est,)
    )
    scale_rows = [
        m for m in bundle_scale.per_series if m.metric_name == "preprocessing_sensitivity"
    ]
    assert len(scale_rows) == 1
    assert scale_rows[0].metadata["sensitivity_mode"] == "scale"
    assert scale_rows[0].value is not None and scale_rows[0].value < 1e-6
