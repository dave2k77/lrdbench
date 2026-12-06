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
