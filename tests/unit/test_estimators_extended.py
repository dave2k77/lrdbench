from __future__ import annotations

import numpy as np
import pytest

from lrdbench.defaults import build_default_estimator_registry
from lrdbench.enums import SourceType
from lrdbench.estimators.data_driven import feature_vector, fixed_length_sequence
from lrdbench.estimators.geometric import _ghe_hurst
from lrdbench.estimators.spectral import _log_periodogram_regression_d, _log_periodogram_slope_d
from lrdbench.estimators.temporal import _anis_lloyd_expected_rs, _rs_hurst_proxy
from lrdbench.generators._signal import simulate_arfima_zero_d_zero, simulate_fgn
from lrdbench.schema import EstimatorSpec, SeriesRecord


def _record(values: np.ndarray, record_id: str = "t0") -> SeriesRecord:
    return SeriesRecord(
        record_id=record_id,
        values=values,
        time_axis=None,
        sampling_rate=None,
        source_type=SourceType.SYNTHETIC,
        source_name="test",
        truth=None,
    )


def test_default_registry_lists_new_estimators() -> None:
    reg = build_default_estimator_registry()
    names = set(reg.list())
    for name in (
        "AbsoluteMoment",
        "DFA",
        "DMA",
        "Higuchi",
        "GHE",
        "Periodogram",
        "WhittleMLE",
        "ModifiedLocalWhittle",
        "WaveletAbryVeitch",
        "WaveletBardet",
        "WaveletOLS",
        "WaveletJensen",
        "WaveletWhittle",
        "MLRandomForest",
        "MLSVR",
        "MLCNN",
        "MLLSTM",
        "Variance",
        "VarianceResidual",
    ):
        assert name in names


def test_data_driven_estimators_report_missing_optional_dependency() -> None:
    reg = build_default_estimator_registry()
    rec = _record(np.sin(np.linspace(0.0, 8.0, 128)))
    for est_name, package in (
        ("MLRandomForest", "scikit-learn"),
        ("MLSVR", "scikit-learn"),
        ("MLCNN", "torch"),
        ("MLLSTM", "torch"),
    ):
        spec = EstimatorSpec(
            name=est_name,
            family="data_driven",
            target_estimand="hurst_scaling_proxy",
            assumptions=(),
            supports_ci=False,
            supports_diagnostics=True,
            parameter_schema={"model_path": "/tmp/missing-model"},
        )
        out = reg.get(est_name)(spec).fit(rec)
        if out.valid:
            continue
        assert out.point is None
        assert out.failure_reason is not None
        assert out.failure_reason.startswith(
            f"missing_optional_dependency:{package}"
        ) or out.failure_reason.startswith("exception:")


def test_data_driven_preprocessing_is_fixed_shape_and_finite() -> None:
    x = np.sin(np.linspace(0.0, 12.0, 127))
    feats = feature_vector(x, max_lag=8)
    seq = fixed_length_sequence(x, length=64)
    assert feats.shape == (34,)
    assert seq.shape == (64,)
    assert np.all(np.isfinite(feats))
    assert np.all(np.isfinite(seq))


def test_rs_uses_multiscale_slope_not_full_record_ratio() -> None:
    rng = np.random.default_rng(44)
    x = simulate_fgn(2048, 0.7, rng, sigma=1.0)
    h = _rs_hurst_proxy(x, min_scale=16, max_scale=256, scale_ratio=1.5)
    assert h is not None
    full_record_ratio = _rs_hurst_proxy(x, min_scale=2048, max_scale=2048, scale_ratio=1.5)
    assert full_record_ratio is None
    assert 0.45 < h < 0.9


def test_rs_anis_lloyd_correction_reduces_white_noise_bias() -> None:
    expected = _anis_lloyd_expected_rs(64)
    assert expected > np.sqrt(64.0)

    rng = np.random.default_rng(45)
    x = rng.normal(size=2048)
    uncorrected = _rs_hurst_proxy(x, min_scale=16, max_scale=256, scale_ratio=1.5)
    corrected = _rs_hurst_proxy(
        x,
        use_correction=True,
        min_scale=16,
        max_scale=256,
        scale_ratio=1.5,
    )
    assert uncorrected is not None
    assert corrected is not None
    assert corrected < uncorrected
    assert abs(corrected - 0.5) < abs(uncorrected - 0.5)


def test_fgn_hurst_estimators_near_truth() -> None:
    rng = np.random.default_rng(42)
    n = 4096
    h_true = 0.7
    x = simulate_fgn(n, h_true, rng, sigma=1.0)
    rec = _record(x)
    reg = build_default_estimator_registry()
    cases: tuple[tuple[str, str, bool, dict[str, object]], ...] = (
        ("RS", "temporal", False, {"n_bootstrap": 0, "anis_lloyd": True}),
        ("DFA", "temporal", True, {"n_bootstrap": 30, "bootstrap_block_len": 64}),
        ("DMA", "temporal", True, {"n_bootstrap": 30, "bootstrap_block_len": 64}),
        ("WaveletAbryVeitch", "wavelet", False, {"n_bootstrap": 0}),
        ("WaveletBardet", "wavelet", False, {"n_bootstrap": 0}),
        ("WaveletOLS", "wavelet", True, {"n_bootstrap": 30, "bootstrap_block_len": 64}),
        ("WaveletWhittle", "wavelet", False, {"n_bootstrap": 0}),
        ("Variance", "temporal", False, {"n_bootstrap": 0}),
        ("AbsoluteMoment", "temporal", False, {"n_bootstrap": 0}),
        ("VarianceResidual", "temporal", False, {"n_bootstrap": 0}),
        ("Higuchi", "geometric", False, {"n_bootstrap": 0, "input_representation": "increments"}),
        ("GHE", "geometric", False, {"n_bootstrap": 0, "input_representation": "increments"}),
    )
    for est_name, family, supports_ci, params in cases:
        spec = EstimatorSpec(
            name=est_name,
            family=family,
            target_estimand="hurst_scaling_proxy",
            assumptions=(),
            supports_ci=supports_ci,
            supports_diagnostics=True,
            parameter_schema=params,
        )
        out = reg.get(est_name)(spec).fit(rec)
        assert out.valid, (est_name, out.failure_reason)
        assert out.point is not None
        assert abs(float(out.point) - h_true) < 0.12, (est_name, out.point)


def test_fgn_hurst_estimators_monotonic_across_regimes() -> None:
    reg = build_default_estimator_registry()
    cases: tuple[tuple[str, str, dict[str, object]], ...] = (
        ("RS", "temporal", {"n_bootstrap": 0, "anis_lloyd": True}),
        ("DFA", "temporal", {"n_bootstrap": 0}),
        ("DMA", "temporal", {"n_bootstrap": 0}),
        ("WaveletAbryVeitch", "wavelet", {"n_bootstrap": 0}),
        ("WaveletBardet", "wavelet", {"n_bootstrap": 0}),
        ("WaveletOLS", "wavelet", {"n_bootstrap": 0}),
        ("WaveletWhittle", "wavelet", {"n_bootstrap": 0}),
        ("Variance", "temporal", {"n_bootstrap": 0}),
        ("AbsoluteMoment", "temporal", {"n_bootstrap": 0}),
        ("VarianceResidual", "temporal", {"n_bootstrap": 0}),
        ("Higuchi", "geometric", {"n_bootstrap": 0, "input_representation": "increments"}),
        ("GHE", "geometric", {"n_bootstrap": 0, "input_representation": "increments"}),
    )
    by_h: dict[float, dict[str, float]] = {}
    for h_true in (0.30, 0.50, 0.80):
        x = simulate_fgn(4096, h_true, np.random.default_rng(100), sigma=1.0)
        rec = _record(x)
        by_h[h_true] = {}
        for est_name, family, params in cases:
            spec = EstimatorSpec(
                name=est_name,
                family=family,
                target_estimand="hurst_scaling_proxy",
                assumptions=(),
                supports_ci=False,
                supports_diagnostics=False,
                parameter_schema=params,
            )
            out = reg.get(est_name)(spec).fit(rec)
            assert out.valid and out.point is not None, (est_name, h_true, out.failure_reason)
            by_h[h_true][est_name] = float(out.point)

    for est_name, _, _ in cases:
        low, mid, high = by_h[0.30][est_name], by_h[0.50][est_name], by_h[0.80][est_name]
        assert low < mid < high, (est_name, low, mid, high)


def test_aggregation_hurst_estimators_fit_valid_on_fgn() -> None:
    rng = np.random.default_rng(43)
    x = simulate_fgn(4096, 0.7, rng, sigma=1.0)
    rec = _record(x)
    reg = build_default_estimator_registry()
    for est_name, params in (
        ("AbsoluteMoment", {"n_bootstrap": 12, "bootstrap_block_len": 64, "max_scale": 256}),
        ("Variance", {"n_bootstrap": 12, "bootstrap_block_len": 64, "max_scale": 256}),
        (
            "VarianceResidual",
            {
                "n_bootstrap": 12,
                "bootstrap_block_len": 64,
                "min_scale": 8,
                "max_scale": 256,
                "detrend_order": 1,
            },
        ),
    ):
        spec = EstimatorSpec(
            name=est_name,
            family="temporal",
            target_estimand="hurst_scaling_proxy",
            assumptions=(),
            supports_ci=True,
            supports_diagnostics=True,
            parameter_schema=params,
        )
        out = reg.get(est_name)(spec).fit(rec)
        assert out.valid, (est_name, out.failure_reason)
        assert out.point is not None
        assert 0.0 < float(out.point) < 1.0


def test_aggregation_hurst_estimators_report_invalid_for_short_signal() -> None:
    rec = _record(np.arange(32, dtype=float))
    reg = build_default_estimator_registry()
    for est_name in ("AbsoluteMoment", "Variance", "VarianceResidual"):
        spec = EstimatorSpec(
            name=est_name,
            family="temporal",
            target_estimand="hurst_scaling_proxy",
            assumptions=(),
            supports_ci=False,
            supports_diagnostics=True,
            parameter_schema={"n_bootstrap": 0},
        )
        out = reg.get(est_name)(spec).fit(rec)
        assert not out.valid
        assert out.point is None
        assert out.failure_reason is not None


def test_higuchi_and_ghe_fit_valid() -> None:
    rng = np.random.default_rng(11)
    x = simulate_fgn(2048, 0.6, rng, sigma=1.0)
    rec = _record(x)
    reg = build_default_estimator_registry()
    for est_name in ("Higuchi", "GHE"):
        spec = EstimatorSpec(
            name=est_name,
            family="geometric",
            target_estimand="hurst_scaling_proxy",
            assumptions=(),
            supports_ci=True,
            supports_diagnostics=True,
            parameter_schema={
                "n_bootstrap": 12,
                "bootstrap_block_len": 64,
                "input_representation": "increments",
            },
        )
        out = reg.get(est_name)(spec).fit(rec)
        assert out.valid, (est_name, out.failure_reason)
        assert out.point is not None
        assert 0.0 < float(out.point) < 1.0


def test_ghe_flat_slope_guard_is_removed() -> None:
    x = np.sin(np.linspace(0.0, 40.0, 2048))
    with pytest.raises(ValueError, match="removed"):
        _ghe_hurst(x, flat_slope_tol=10.0)
    unguarded = _ghe_hurst(x, flat_slope_tol=0.0)
    assert unguarded is not None
    assert unguarded != 0.5


def test_log_periodogram_alias_uses_shared_core_and_taper_is_case_insensitive() -> None:
    rng = np.random.default_rng(12)
    x = simulate_arfima_zero_d_zero(1024, 0.2, rng, sigma=1.0)
    direct = _log_periodogram_regression_d(x, m=32)
    alias = _log_periodogram_slope_d(x, m=32)
    tapered_lower = _log_periodogram_regression_d(x, m=32, taper="cosine")
    tapered_upper = _log_periodogram_regression_d(x, m=32, taper="COSINE")
    assert direct is not None
    assert alias == direct
    assert tapered_lower == tapered_upper


def test_gph_honours_bandwidth_parameter() -> None:
    rng = np.random.default_rng(13)
    x = simulate_arfima_zero_d_zero(2048, 0.25, rng, sigma=1.0)
    rec = _record(x)
    reg = build_default_estimator_registry()

    def fit_with_m(m: int) -> float:
        spec = EstimatorSpec(
            name="GPH",
            family="spectral",
            target_estimand="long_memory_parameter",
            assumptions=(),
            supports_ci=True,
            supports_diagnostics=True,
            parameter_schema={"n_bootstrap": 0, "bootstrap_block_len": 64, "m": m},
        )
        out = reg.get("GPH")(spec).fit(rec)
        assert out.valid, out.failure_reason
        assert out.point is not None
        assert out.diagnostics["m"] == m
        return float(out.point)

    assert fit_with_m(16) != fit_with_m(96)


def test_arfima_d_estimators_finite() -> None:
    rng = np.random.default_rng(7)
    d_true = 0.25
    x = simulate_arfima_zero_d_zero(4096, d_true, rng, sigma=1.0)
    rec = _record(x)
    reg = build_default_estimator_registry()
    for est_name in ("GPH", "Periodogram", "WhittleMLE", "ModifiedLocalWhittle"):
        spec = EstimatorSpec(
            name=est_name,
            family="spectral",
            target_estimand="long_memory_parameter",
            assumptions=(),
            supports_ci=True,
            supports_diagnostics=True,
            parameter_schema={"n_bootstrap": 20, "bootstrap_block_len": 64},
        )
        out = reg.get(est_name)(spec).fit(rec)
        assert out.valid, (est_name, out.failure_reason)
        assert out.point is not None
        assert abs(float(out.point) - d_true) < 0.10, (est_name, out.point)


def test_wavelet_estimators_return_bounded_points_on_fgn() -> None:
    rng = np.random.default_rng(17)
    x = simulate_fgn(2048, 0.7, rng, sigma=1.0)
    rec = _record(x)
    reg = build_default_estimator_registry()
    params_by_name = {
        "WaveletAbryVeitch": {
            "n_bootstrap": 0,
            "wavelet": "db2",
            "j_drop_low": 1,
            "j_drop_high": 1,
        },
        "WaveletBardet": {"n_bootstrap": 0, "wavelet": "db2", "j_drop_low": 1, "j_drop_high": 1},
        "WaveletOLS": {"n_bootstrap": 0, "wavelet": "db2", "j_drop_low": 1, "j_drop_high": 1},
        "WaveletJensen": {
            "n_bootstrap": 0,
            "wavelet": "db2",
            "fine_band": (2, 4),
            "coarse_band": (4, 6),
        },
        "WaveletWhittle": {"n_bootstrap": 0, "wavelet": "db2", "j_drop_low": 1, "j_drop_high": 1},
    }
    for est_name, params in params_by_name.items():
        spec = EstimatorSpec(
            name=est_name,
            family="wavelet",
            target_estimand="hurst_scaling_proxy",
            assumptions=(),
            supports_ci=False,
            supports_diagnostics=True,
            parameter_schema=params,
        )
        out = reg.get(est_name)(spec).fit(rec)
        assert out.valid, (est_name, out.failure_reason)
        assert out.point is not None
        assert 0.0 < float(out.point) < 1.0


def test_hurst_from_log2_slope_uses_fgn_convention() -> None:
    # fGn detail variance scales as 2^{level (2H-1)}, so slope = 2H - 1 and
    # H = (slope + 1) / 2. Locks the conversion against the old 0.5*(slope+2).
    from lrdbench.estimators.wavelet import _hurst_from_log2_slope

    assert abs(float(_hurst_from_log2_slope(0.0)) - 0.5) < 1e-9
    assert abs(float(_hurst_from_log2_slope(0.4)) - 0.7) < 1e-9
    assert abs(float(_hurst_from_log2_slope(0.8)) - 0.9) < 1e-9


def test_wavelet_log_scale_estimators_recover_and_track_hurst_on_fgn() -> None:
    # Regression guard for the wavelet log-scale convention. The earlier
    # reversed-index + wrong-conversion bug produced H_hat ~= 1.5 - H_true
    # (anti-correlated with H); this test requires estimates to both land near
    # the truth and increase monotonically with it.
    from lrdbench.estimators.wavelet import (
        _collect_detail_scales,
        _hurst_from_log2_slope,
        _ols_slope_log2,
        _wavelet_whittle_h,
    )

    def ols_h(x: np.ndarray) -> float | None:
        packed = _collect_detail_scales(x, wavelet="db4", j_drop_high=1, j_drop_low=1)
        if packed is None:
            return None
        j, v, _ = packed
        return _hurst_from_log2_slope(_ols_slope_log2(j, v))

    def whittle_h(x: np.ndarray) -> float | None:
        return _wavelet_whittle_h(x, wavelet="db4", j_drop_high=1, j_drop_low=1)

    for est in (ols_h, whittle_h):
        means = {}
        for h_true in (0.6, 0.9):
            vals = [
                est(simulate_fgn(4096, h_true, np.random.default_rng(900 + s))) for s in range(12)
            ]
            kept = [float(v) for v in vals if v is not None]
            means[h_true] = float(np.mean(kept))
            assert abs(means[h_true] - h_true) < 0.12, (est, h_true, means[h_true])
        assert means[0.9] - means[0.6] > 0.15, (est, means)


def test_wavelet_estimators_report_invalid_for_short_signal() -> None:
    rec = _record(np.arange(32, dtype=float))
    reg = build_default_estimator_registry()
    for est_name in ("WaveletAbryVeitch", "WaveletBardet", "WaveletOLS", "WaveletWhittle"):
        spec = EstimatorSpec(
            name=est_name,
            family="wavelet",
            target_estimand="hurst_scaling_proxy",
            assumptions=(),
            supports_ci=False,
            supports_diagnostics=True,
            parameter_schema={"n_bootstrap": 0, "wavelet": "db2"},
        )
        out = reg.get(est_name)(spec).fit(rec)
        assert not out.valid
        assert out.point is None
        assert out.failure_reason is not None


def test_qr_dfa_vr_and_cumsum_dma_match_reference() -> None:
    from lrdbench.estimators.temporal import (
        _aggregation_scales,
        _dfa_hurst,
        _dma_hurst,
        _variance_residual_hurst,
    )

    x = simulate_fgn(512, 0.72, np.random.default_rng(7), method="davies_harte")
    y = np.cumsum(x - np.mean(x))
    scales_dfa: list[int] = []
    s = 16
    while s <= 128:
        scales_dfa.append(s)
        s = int(max(s + 1, int(round(s * 1.25))))
    ls, lf = [], []
    for box in scales_dfa:
        n_seg = x.size // box
        a = np.vander(np.arange(box, dtype=float), 2, increasing=True)
        rss = 0.0
        for seg in range(n_seg):
            sy = y[seg * box : (seg + 1) * box]
            coef, *_ = np.linalg.lstsq(a, sy, rcond=None)
            r = sy - a @ coef
            rss += float(np.sum(r * r))
        ls.append(np.log(box))
        lf.append(np.log(np.sqrt(rss / (n_seg * box))))
    ref_dfa = float(
        np.sum((ls - np.mean(ls)) * (lf - np.mean(lf))) / np.sum((ls - np.mean(ls)) ** 2)
    )
    assert _dfa_hurst(x) == pytest.approx(ref_dfa, abs=1e-11)

    lsm, lvm = [], []
    for m in _aggregation_scales(512, min_scale=8, max_scale=None, scale_ratio=1.5, default_max_divisor=4):
        nb = x.size // m
        a2 = np.vander(np.arange(m, dtype=float), 3, increasing=True)
        bvs = []
        for k in range(nb):
            seg = y[k * m : (k + 1) * m]
            c, *_ = np.linalg.lstsq(a2, seg, rcond=None)
            bvs.append(float(np.var(seg - a2 @ c, ddof=1)))
        lsm.append(np.log(m))
        lvm.append(np.log(np.mean(bvs)))
    ref_vr = float(
        0.5 * np.sum((lsm - np.mean(lsm)) * (lvm - np.mean(lvm))) / np.sum((lsm - np.mean(lsm)) ** 2)
    )
    assert _variance_residual_hurst(x, detrend_order=2) == pytest.approx(ref_vr, abs=1e-11)

    scales_d: list[int] = []
    s = 8
    while s <= 128:
        scales_d.append(s)
        s = int(max(s + 1, int(round(s * 1.25))))
    lsd, lfd = [], []
    for w in scales_d:
        ma = np.convolve(y, np.ones(w) / w, mode="valid")
        z = y[w - 1 :] - ma
        lsd.append(np.log(w))
        lfd.append(np.log(np.sqrt(np.mean(z * z))))
    ref_dma = float(
        np.sum((lsd - np.mean(lsd)) * (lfd - np.mean(lfd))) / np.sum((lsd - np.mean(lsd)) ** 2)
    )
    assert _dma_hurst(x) == pytest.approx(ref_dma, abs=1e-11)


def test_stage_b2_estimator_edge_cases_and_telemetry() -> None:
    from lrdbench.estimators.discrimination import _ic_model_select_score
    from lrdbench.estimators.spectral import _as_target_estimand
    from lrdbench.estimators.wavelet import _wavelet_whittle_fit

    reg = build_default_estimator_registry()
    x = simulate_fgn(512, 0.7, np.random.default_rng(19), method="davies_harte")
    rec = _record(x)

    # 1. Invalid ci_method and non-bool center_increments return valid=False
    bad_ci = reg.get("RS")(
        EstimatorSpec("RS", "temporal", "hurst_scaling_proxy", (), True, True, parameter_schema={"ci_method": "bad"})
    ).fit(rec)
    assert not bad_ci.valid and "ci_method" in str(bad_ci.failure_reason)

    bad_center = reg.get("GHE")(
        EstimatorSpec(
            "GHE",
            "geometric",
            "hurst_scaling_proxy",
            (),
            False,
            True,
            parameter_schema={"input_representation": "increments", "center_increments": "yes"},
        )
    ).fit(rec)
    assert not bad_center.valid and bad_center.failure_reason == "center_increments_must_be_boolean"

    # 2. point_runtime_seconds is stored on EstimateResult (not diagnostics) and <= runtime_seconds
    rs_ok = reg.get("RS")(
        EstimatorSpec("RS", "temporal", "hurst_scaling_proxy", (), True, True, parameter_schema={"n_bootstrap": 10})
    ).fit(rec)
    assert rs_ok.valid and rs_ok.runtime_seconds is not None
    assert rs_ok.point_runtime_seconds is not None
    assert "point_runtime_seconds" not in rs_ok.diagnostics
    assert 0.0 <= rs_ok.point_runtime_seconds <= rs_ok.runtime_seconds + 1e-9

    # 3. Spectral m_power and _as_target_estimand validation
    for ename, estimand in (
        ("GPH", "long_memory_parameter"),
        ("Periodogram", "long_memory_parameter"),
        ("PeriodogramBeta", "spectral_exponent_beta"),
        ("WhittleMLE", "hurst_scaling_proxy"),
        ("ModifiedLocalWhittle", "hurst_scaling_proxy"),
    ):
        r_mp = reg.get(ename)(
            EstimatorSpec(ename, "spectral", estimand, (), False, True, parameter_schema={"m_power": 0.6})
        ).fit(rec)
        assert r_mp.valid, (ename, r_mp.failure_reason)

    with pytest.raises(ValueError, match="unsupported target_estimand"):
        _as_target_estimand(0.2, "timescale_tau")

    # 4. WaveletWhittle 0.01 lower bound and ICModelSelect amplitude invariance
    est_ww = reg.get("WaveletWhittle")(
        EstimatorSpec("WaveletWhittle", "wavelet", "hurst_scaling_proxy", (), False, True, parameter_schema={"wavelet": "db2"})
    ).fit(rec)
    assert est_ww.diagnostics["optimization_bounds"] == (0.01, 0.994)
    w_est, _ = _wavelet_whittle_fit(x, wavelet="db2", j_drop_high=1, j_drop_low=1)
    assert w_est is not None and w_est >= 0.01 - 1e-12

    s1 = _ic_model_select_score(x, ar_orders=(0, 1, 2), scale=4.0)
    s2 = _ic_model_select_score(x * 1e-12, ar_orders=(0, 1, 2), scale=4.0)
    assert s1 is not None and s2 is not None and s1 == pytest.approx(s2, abs=1e-12)

    bad_width = reg.get("ThresholdHurstDiscriminator")(
        EstimatorSpec("ThresholdHurstDiscriminator", "discrimination", "lrd_class", (), False, True, parameter_schema={"width": 0.0})
    ).fit(rec)
    assert not bad_width.valid and bad_width.failure_reason == "width_must_be_positive"
