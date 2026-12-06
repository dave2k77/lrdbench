from __future__ import annotations

from dataclasses import replace

import numpy as np

from lrdbench.enums import SourceType
from lrdbench.generators.nonstationary_lrd import NonstationaryLRDGenerator
from lrdbench.preprocessing import OracleGainPreprocessing, RollingZScorePreprocessing
from lrdbench.preprocessing._common import standardize
from lrdbench.runner import _expand_preprocessing_grid


def test_expand_preprocessing_grid_cartesian() -> None:
    spec = {
        "operators": [
            {
                "name": "rolling_zscore",
                "params": {"window": [32, 64], "center": True},
            },
            {"name": "oracle_gain", "params": {}},
        ],
    }

    out = _expand_preprocessing_grid(spec)

    assert out == [
        ("rolling_zscore", {"window": 32, "center": True}),
        ("rolling_zscore", {"window": 64, "center": True}),
        ("oracle_gain", {}),
    ]


def test_rolling_zscore_preprocessing_records_history() -> None:
    gen = NonstationaryLRDGenerator()
    rec = gen.generate(
        record_id="raw",
        params={"case": "lrd_randomwalk_gain", "H": 0.7, "n": 256},
        seed=123,
        manifest_id="m",
    )

    out = RollingZScorePreprocessing().apply(
        rec,
        params={"window": 64},
        seed=1,
        manifest_id="m",
        new_record_id="corrected",
    )

    assert out.source_type is SourceType.PREPROCESSED
    assert out.annotations["preprocessing_operator"] == "rolling_zscore"
    assert out.annotations["preprocessing_kind"] == "empirical"
    assert out.annotations["correction_target"] == "local_mean_variance"
    assert out.annotations["raw_record_id"] == "raw"
    assert len(out.preprocessing_history) == 1
    assert np.isfinite(out.values).all()
    assert abs(float(np.mean(out.values))) < 1e-8


def test_oracle_gain_uses_latent_gain() -> None:
    gen = NonstationaryLRDGenerator()
    rec = gen.generate(
        record_id="raw",
        params={"case": "lrd_smooth_gain", "H": 0.7, "n": 256, "gain_amplitude": 0.8},
        seed=123,
        manifest_id="m",
    )

    out = OracleGainPreprocessing().apply(
        rec,
        params={},
        seed=1,
        manifest_id="m",
        new_record_id="oracle",
    )

    assert out.annotations["preprocessing_operator"] == "oracle_gain"
    assert out.annotations["preprocessing_kind"] == "oracle"
    assert out.annotations["correction_target"] == "gain"
    assert np.isfinite(out.values).all()
    assert not np.allclose(out.values, rec.values)


def test_rolling_zscore_shift_invariant_at_large_dc_offset() -> None:
    rng = np.random.default_rng(77)
    gen = NonstationaryLRDGenerator()
    rec = gen.generate(
        record_id="base",
        params={"case": "lrd_smooth_gain", "H": 0.75, "n": 512},
        seed=88,
        manifest_id="m",
    )
    shifted_rec = replace(rec, record_id="shifted", values=rec.values + 1.0e8)
    _ = rng
    op = RollingZScorePreprocessing()
    out_base = op.apply(
        rec, params={"window": 64}, seed=1, manifest_id="m", new_record_id="out_base"
    )
    out_shifted = op.apply(
        shifted_rec,
        params={"window": 64},
        seed=1,
        manifest_id="m",
        new_record_id="out_shifted",
    )
    np.testing.assert_allclose(out_shifted.values, out_base.values, atol=1e-7, rtol=1e-6)


def test_oracle_gain_recovers_pre_standardized_zero_mean_without_gain_mean_drift() -> None:
    gen = NonstationaryLRDGenerator()
    rec = gen.generate(
        record_id="gain_bias",
        params={"case": "lrd_piecewise_gain", "H": 0.75, "n": 512, "gain_amplitude": 1.2},
        seed=404,
        manifest_id="m",
    )
    out = OracleGainPreprocessing().apply(
        rec, params={}, seed=1, manifest_id="m", new_record_id="oracle"
    )
    z = (
        rec.values / float(rec.annotations["sigma"]) * float(rec.latent_components["pre_standardized_std"])
        + float(rec.latent_components["pre_standardized_mean"])
    )
    expected = standardize(z / (np.asarray(rec.latent_components["gain"], dtype=float) + 1e-8))
    np.testing.assert_allclose(out.values, expected, atol=1e-12)
