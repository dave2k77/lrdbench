from __future__ import annotations

import numpy as np

from lrdbench.enums import SourceType
from lrdbench.execution import estimate_cache_key
from lrdbench.schema import EstimatorSpec, SeriesRecord


def _dummy_record(record_id: str, values: list[float]) -> SeriesRecord:
    return SeriesRecord(
        record_id=record_id,
        values=np.asarray(values, dtype=float),
        time_axis=None,
        sampling_rate=None,
        source_type=SourceType.SYNTHETIC,
        source_name="test",
        truth=None,
    )


def _dummy_espec(
    name: str = "RS", *, target_estimand: str = "hurst_scaling_proxy", **params: object
) -> EstimatorSpec:
    return EstimatorSpec(
        name=name,
        family="temporal",
        target_estimand=target_estimand,
        assumptions=(),
        supports_ci=False,
        supports_diagnostics=False,
        parameter_schema=params,
    )


def test_estimate_cache_key_stable_for_identical_inputs() -> None:
    r1 = _dummy_record("a", [0.0, 1.0, -1.0])
    r2 = _dummy_record("a", [0.0, 1.0, -1.0])
    e = _dummy_espec(n_bootstrap=10)
    assert estimate_cache_key(r1, e) == estimate_cache_key(r2, e)


def test_estimate_cache_key_differs_when_params_change() -> None:
    r = _dummy_record("a", [0.0, 1.0])
    e1 = _dummy_espec(n_bootstrap=10)
    e2 = _dummy_espec(n_bootstrap=11)
    assert estimate_cache_key(r, e1) != estimate_cache_key(r, e2)


def test_estimate_cache_key_differs_when_target_estimand_changes() -> None:
    # Same record/estimator/params but a different estimand yields a different
    # output (d vs H=d+0.5 for spectral estimators), so the key must differ.
    r = _dummy_record("a", [0.0, 1.0, -1.0])
    e_h = _dummy_espec(name="GPH", target_estimand="hurst_scaling_proxy", m=32)
    e_d = _dummy_espec(name="GPH", target_estimand="long_memory_parameter", m=32)
    assert estimate_cache_key(r, e_h) != estimate_cache_key(r, e_d)


def test_estimate_cache_key_differs_when_impl_version_changes() -> None:
    # A bump to the estimator implementation version must invalidate the cache.
    r = _dummy_record("a", [0.0, 1.0, -1.0])
    e = _dummy_espec(name="GPH", m=32)
    assert estimate_cache_key(r, e, impl_version="0.3.0") != estimate_cache_key(
        r, e, impl_version="0.4.0"
    )


def test_estimate_cache_key_tracks_time_axis_sampling_rate_and_model_mtime(tmp_path) -> None:
    from dataclasses import replace

    r_base = _dummy_record("a", [0.0, 1.0, -1.0])
    r_sr = replace(r_base, sampling_rate=250.0)
    r_ta = replace(r_base, time_axis=np.array([0.0, 0.1, 0.2]))
    e = _dummy_espec(name="DFA")
    assert estimate_cache_key(r_base, e) != estimate_cache_key(r_sr, e)
    assert estimate_cache_key(r_base, e) != estimate_cache_key(r_ta, e)

    mpath = tmp_path / "model.pkl"
    mpath.write_bytes(b"v1")
    em = _dummy_espec(name="MLRandomForest", _trained_model_path=str(mpath))
    k1 = estimate_cache_key(r_base, em)
    mpath.write_bytes(b"v2_longer")
    k2 = estimate_cache_key(r_base, em)
    assert k1 != k2


def test_estimate_cache_key_tracks_supports_ci_and_base_variant_split() -> None:
    from dataclasses import replace

    r = _dummy_record("a", [0.0, 1.0, -1.0])
    e_no_ci = _dummy_espec(name="DFA::short")
    e_ci = replace(e_no_ci, supports_ci=True)
    assert estimate_cache_key(r, e_no_ci) != estimate_cache_key(r, e_ci)


def test_estimate_cache_key_normalizes_signed_zero_and_portable_model_path(tmp_path) -> None:
    from lrdbench.execution import ESTIMATE_CACHE_VERSION

    assert ESTIMATE_CACHE_VERSION == "4"
    r_pos = _dummy_record("z", [0.0, 1.0, -1.0])
    r_neg = _dummy_record("z", [-0.0, 1.0, -1.0])
    e = _dummy_espec(name="RS")
    assert estimate_cache_key(r_pos, e) == estimate_cache_key(r_neg, e)

    d1 = tmp_path / "host_a"
    d2 = tmp_path / "host_b"
    d1.mkdir()
    d2.mkdir()
    m1 = d1 / "model.pkl"
    m2 = d2 / "model.pkl"
    m1.write_bytes(b"same-weights")
    m2.write_bytes(b"same-weights")
    assert estimate_cache_key(
        r_pos, _dummy_espec(name="MLRandomForest", _trained_model_path=str(m1))
    ) == estimate_cache_key(
        r_pos, _dummy_espec(name="MLRandomForest", _trained_model_path=str(m2))
    )


def test_portable_json_cache_roundtrip_and_picklable_defaults(tmp_path) -> None:
    import json
    import math
    import pickle

    import pytest

    from lrdbench.defaults import build_default_estimator_registry
    from lrdbench.execution import _try_load_estimate_cache, _write_estimate_cache, run_fit_jobs
    from lrdbench.schema import EstimateResult

    reg = build_default_estimator_registry()
    for name in reg.list():
        cls = reg.get(name)
        assert pickle.loads(pickle.dumps(cls)) is cls

    est = EstimateResult(
        record_id="r_json",
        estimator_name="RS",
        point=0.72,
        ci_low=float("-inf"),
        ci_high=float("inf"),
        stderr=float("nan"),
        diagnostics={"nested": ("a", 1), "nan_diag": float("nan"), "zero": -0.0},
        runtime_seconds=0.012,
        valid=True,
        warnings=("warn_a", "warn_b"),
        failure_reason=None,
        estimator_version="0.5.0",
        bootstrap_cis=((0.95, 0.6, 0.84),),
    )
    path = tmp_path / "estimate_test.json"
    _write_estimate_cache(path, est)
    parsed_raw = json.loads(path.read_text(encoding="utf-8"))
    assert parsed_raw["cache_version"] == "4"
    loaded = _try_load_estimate_cache(path, record_id="r_json", estimator_name="RS")
    assert loaded is not None
    assert loaded.point == pytest.approx(0.72)
    assert loaded.ci_low == float("-inf")
    assert loaded.ci_high == float("inf")
    assert loaded.stderr is not None and math.isnan(loaded.stderr)
    assert loaded.warnings == ("warn_a", "warn_b")
    assert loaded.bootstrap_cis == ((0.95, 0.6, 0.84),)
    assert loaded.diagnostics["nested"] == ("a", 1)
    assert math.isnan(float(loaded.diagnostics["nan_diag"]))

    r = _dummy_record("r_miss", [0.1, 0.2, 0.3])
    e = _dummy_espec(name="RS")
    with pytest.raises(FileNotFoundError, match="missing"):
        run_fit_jobs(
            [(0, r, e)],
            estimators=reg,
            execution_spec={"estimate_cache_dir": str(tmp_path / "empty_cache"), "require_cache": True},
        )
