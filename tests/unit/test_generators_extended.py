from __future__ import annotations

import numpy as np
import pytest

from lrdbench.defaults import build_default_generator_registry
from lrdbench.enums import SourceType
from lrdbench.generators._signal import (
    fgn_autocovariance,
    simulate_fbm,
    simulate_fgn,
    simulate_fou,
    simulate_mrw,
    simulate_multitimescale,
)
from lrdbench.generators.fbm import FBMGenerator
from lrdbench.generators.fgn import FGNGenerator
from lrdbench.generators.fou import FOUGenerator
from lrdbench.generators.mrw import MRWGenerator
from lrdbench.generators.nonstationary_lrd import NonstationaryLRDGenerator, _qsoc_state
from lrdbench.strata import stratum_from_record
from lrdbench.validation import truth_for


def test_default_generator_registry_lists_mrw_and_fou() -> None:
    reg = build_default_generator_registry()

    assert "MRW" in reg.list()
    assert "fOU" in reg.list()
    assert "NonstationaryLRD" in reg.list()


def test_mrw_generator_is_deterministic_and_records_truth() -> None:
    gen = MRWGenerator()
    params = {"H": 0.7, "n": 96, "sigma": 1.0, "lambda2": 0.04, "integral_scale": 24}

    a = gen.generate(record_id="mrw_a", params=params, seed=123, manifest_id="m")
    b = gen.generate(record_id="mrw_a", params=params, seed=123, manifest_id="m")

    assert a.source_type is SourceType.SYNTHETIC
    assert a.source_name == "MRW"
    assert a.truth is not None
    assert a.truth.target_estimand == "hurst_scaling_proxy"
    assert a.truth.target_value == 0.7
    assert a.annotations["lambda2"] == 0.04
    np.testing.assert_allclose(a.values, b.values)
    assert np.isfinite(a.values).all()
    assert float(np.std(a.values)) > 0.0


def test_fou_generator_is_deterministic_and_records_truth() -> None:
    gen = FOUGenerator()
    params = {"H": 0.65, "n": 96, "theta": 0.2, "sigma": 1.0, "dt": 1.0, "burnin": 32}

    a = gen.generate(record_id="fou_a", params=params, seed=123, manifest_id="m")
    b = gen.generate(record_id="fou_a", params=params, seed=123, manifest_id="m")

    assert a.source_type is SourceType.SYNTHETIC
    assert a.source_name == "fOU"
    assert a.truth is not None
    assert a.truth.target_estimand == "hurst_scaling_proxy"
    assert a.truth.target_value == 0.65
    assert a.annotations["theta"] == 0.2
    np.testing.assert_allclose(a.values, b.values)
    assert np.isfinite(a.values).all()
    assert float(np.std(a.values)) > 0.0


def test_nonstationary_lrd_generator_is_deterministic_and_records_truth() -> None:
    gen = NonstationaryLRDGenerator()
    params = {
        "case": "lrd_randomwalk_gain",
        "H": 0.7,
        "n": 128,
        "gain_amplitude": 0.8,
        "sigma": 1.0,
    }

    a = gen.generate(record_id="nlrd_a", params=params, seed=123, manifest_id="m")
    b = gen.generate(record_id="nlrd_a", params=params, seed=123, manifest_id="m")

    assert a.source_type is SourceType.SYNTHETIC
    assert a.source_name == "NonstationaryLRD"
    assert a.truth is not None
    assert a.truth.target_estimand == "hurst_scaling_proxy"
    assert a.truth.target_value == 0.7
    assert a.annotations["nonstationary_case"] == "lrd_randomwalk_gain"
    assert a.annotations["nonstationarity_source"] == "observational"
    assert a.annotations["nonstationarity_family"] == "randomwalk_gain"
    assert a.annotations["latent_gain_std"] > 0.0
    np.testing.assert_allclose(a.values, b.values)
    assert np.isfinite(a.values).all()
    assert float(np.std(a.values)) > 0.0


def test_nonstationary_lrd_short_case_uses_short_memory_target() -> None:
    gen = NonstationaryLRDGenerator()
    rec = gen.generate(
        record_id="nlrd_short",
        params={"case": "short_regime_switch", "H": 0.7, "n": 128},
        seed=123,
        manifest_id="m",
    )

    assert rec.truth is not None
    assert rec.truth.target_value == 0.5
    assert rec.annotations["target_H"] == 0.5
    assert rec.annotations["nonstationarity_source"] == "intrinsic"
    assert rec.annotations["nonstationarity_family"] == "regime_switch"


def test_nonstationary_lrd_cases_have_taxonomy_sources() -> None:
    gen = NonstationaryLRDGenerator()
    expected = {
        "pure_short": "control",
        "pure_lrd": "control",
        "short_smooth_gain": "observational",
        "short_piecewise_gain": "observational",
        "short_randomwalk_gain": "observational",
        "short_bursty_t": "intrinsic",
        "short_regime_switch": "intrinsic",
        "short_qsoc": "physical",
        "lrd_smooth_gain": "observational",
        "lrd_piecewise_gain": "observational",
        "lrd_randomwalk_gain": "observational",
        "lrd_drift": "intrinsic",
        "lrd_qsoc": "physical",
    }

    for case, source in expected.items():
        rec = gen.generate(
            record_id=f"nlrd_{case}",
            params={"case": case, "H": 0.7, "n": 128},
            seed=123,
            manifest_id="m",
        )
        assert rec.annotations["nonstationarity_source"] == source


def test_nonstationary_lrd_case_is_part_of_report_stratum() -> None:
    gen = NonstationaryLRDGenerator()
    rec = gen.generate(
        record_id="nlrd_case_stratum",
        params={"case": "lrd_qsoc", "H": 0.7, "n": 128},
        seed=123,
        manifest_id="m",
    )

    stratum = dict(stratum_from_record(rec))

    assert stratum["nonstationary_case"] == "lrd_qsoc"
    assert stratum["nonstationarity_source"] == "physical"
    assert stratum["nonstationarity_family"] == "qsoc_gain"
    assert stratum["target_value"] == 0.7


def test_mrw_signal_parameter_validation() -> None:
    rng = np.random.default_rng(1)

    with pytest.raises(ValueError, match="lambda2"):
        simulate_mrw(32, 0.6, rng, lambda2=-0.1)


def test_fou_signal_parameter_validation_and_stationary_no_demeaning() -> None:
    rng = np.random.default_rng(1)

    with pytest.raises(ValueError, match="theta"):
        simulate_fou(32, 0.6, 0.0, rng)
    with pytest.raises(ValueError, match="sigma"):
        simulate_fou(32, 0.6, 0.2, rng, sigma=0.0)
    # Without post-burnin sample demeaning, individual realizations have nonzero sample mean.
    out = simulate_fou(64, 0.7, 0.1, np.random.default_rng(42))
    assert abs(float(np.mean(out))) > 1e-6


def test_nonstationary_lrd_rejects_method_and_nonstationary_ar_phi() -> None:
    gen = NonstationaryLRDGenerator()
    with pytest.raises(ValueError, match="arfima_method"):
        gen.generate(
            record_id="bad_m",
            params={"case": "pure_lrd", "H": 0.7, "n": 64, "method": "cholesky"},
            seed=1,
            manifest_id="m",
        )
    with pytest.raises(ValueError, match="ar_phi"):
        gen.generate(
            record_id="bad_phi",
            params={"case": "pure_short", "H": 0.7, "n": 64, "ar_phi": 1.0},
            seed=1,
            manifest_id="m",
        )
    rec = gen.generate(
        record_id="ok_arfima",
        params={"case": "pure_lrd", "H": 0.7, "n": 64, "arfima_method": "cholesky"},
        seed=1,
        manifest_id="m",
    )
    assert rec.annotations["arfima_method"] == "cholesky"


def test_generators_default_to_davies_harte_and_exact_continuous() -> None:
    fgn_gen = FGNGenerator()
    fbm_gen = FBMGenerator()
    fou_gen = FOUGenerator()
    assert fgn_gen.version == "0.3.0"
    assert fbm_gen.version == "0.3.0"
    assert fou_gen.version == "0.3.0"

    r_fgn = fgn_gen.generate(record_id="fgn_d", params={"n": 64, "H": 0.7}, seed=11, manifest_id="m")
    r_fbm = fbm_gen.generate(record_id="fbm_d", params={"n": 64, "H": 0.7}, seed=11, manifest_id="m")
    r_fou = fou_gen.generate(
        record_id="fou_d", params={"n": 64, "H": 0.7, "theta": 0.2}, seed=11, manifest_id="m"
    )
    assert r_fgn.annotations["simulation_method"] == "davies_harte"
    assert r_fbm.annotations["simulation_method"] == "davies_harte"
    assert r_fou.annotations["simulation_method"] == "exact_continuous"

    with pytest.raises(ValueError, match="method"):
        simulate_fgn(16, 0.7, np.random.default_rng(1), method="bad")
    with pytest.raises(ValueError, match="method"):
        simulate_fbm(16, 0.7, np.random.default_rng(1), method="bad")


def test_davies_harte_fgn_and_fbm_match_theoretical_covariance_and_n2() -> None:
    rng = np.random.default_rng(99)
    path_n2 = simulate_fbm(2, 0.75, rng, sigma=2.5, method="davies_harte")
    assert path_n2.shape == (2,)
    assert path_n2[0] == 0.0
    assert np.isfinite(path_n2).all()

    n, hurst, sigma, trials = 24, 0.75, 1.5, 3000
    fgn_draws = np.array(
        [
            simulate_fgn(n, hurst, np.random.default_rng(1000 + i), sigma=sigma, method="davies_harte")
            for i in range(trials)
        ]
    )
    emp_fgn = (fgn_draws.T @ fgn_draws) / trials
    gamma = (sigma**2) * fgn_autocovariance(hurst, n)
    lags = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    np.testing.assert_allclose(emp_fgn, gamma[lags], rtol=0.1, atol=0.12)

    fbm_draws = np.array(
        [
            simulate_fbm(n + 1, hurst, np.random.default_rng(5000 + i), sigma=sigma, method="davies_harte")[1:]
            for i in range(trials)
        ]
    )
    emp_fbm = (fbm_draws.T @ fbm_draws) / trials
    idx = np.arange(1, n + 1, dtype=float)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    fbm_cov = (sigma**2) * 0.5 * (ii ** (2 * hurst) + jj ** (2 * hurst) - np.abs(ii - jj) ** (2 * hurst))
    np.testing.assert_allclose(emp_fbm, fbm_cov, rtol=0.12, atol=0.35)


def test_mrw_and_multitimescale_validate_sigma_and_nonstationary_lrd_class() -> None:
    rng = np.random.default_rng(3)
    for sim in (simulate_mrw, lambda n, _h, r, **kw: simulate_multitimescale(n, r, **kw)):
        with pytest.raises(ValueError, match="sigma"):
            sim(32, 0.7, rng, sigma=0.0)
        with pytest.raises(ValueError, match="sigma"):
            sim(32, 0.7, rng, sigma=float("nan"))

    with pytest.raises(ValueError, match="kappa \\+ dissipation"):
        _qsoc_state(
            32,
            rng,
            kappa=1.5,
            dissipation=0.6,
            drive_amplitude=0.03,
            noise_scale=0.08,
            drive_period=None,
        )
    with pytest.raises(ValueError, match="kappa \\+ dissipation"):
        _qsoc_state(
            32,
            rng,
            kappa=0.0,
            dissipation=0.0,
            drive_amplitude=0.03,
            noise_scale=0.08,
            drive_period=None,
        )

    gen = NonstationaryLRDGenerator()
    for case, expected_cls in (("pure_short", 0.0), ("short_qsoc", 0.0), ("pure_lrd", 1.0), ("lrd_qsoc", 1.0)):
        rec = gen.generate(
            record_id=f"cls_{case}",
            params={"case": case, "H": 0.75, "n": 64},
            seed=7,
            manifest_id="m",
        )
        cls_truth = truth_for(rec, "lrd_class")
        assert cls_truth is not None and cls_truth.target_value == expected_cls
