"""Wavelet-domain scaling estimators (Abry-Veitch, Bardet, OLS, Jensen heuristic, Whittle)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pywt
from scipy.optimize import minimize_scalar
from scipy.special import polygamma, psi

from lrdbench._numerics import ols_slope
from lrdbench.estimators._fit_utils import fit_with_block_bootstrap
from lrdbench.interfaces import BaseEstimator
from lrdbench.schema import EstimateResult, EstimatorSpec, SeriesRecord


def _wavelet_min_length(
    wavelet: str,
    j_drop_high: int,
    j_drop_low: int,
    *,
    min_retained_octaves: int = 3,
) -> int:
    dec_len = int(pywt.Wavelet(wavelet).dec_len)
    j_req = max(3, int(j_drop_high) + int(j_drop_low) + int(min_retained_octaves))
    return int(max(128, (dec_len - 1) * (1 << j_req)))


def _collect_detail_scales(
    x: np.ndarray,
    *,
    wavelet: str,
    j_drop_high: int,
    j_drop_low: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (level 1..J finest-to-coarse, sample variance, n_k) per retained detail level.

    ``pywt.wavedec`` returns ``[cA_J, cD_J, cD_{J-1}, ..., cD_1]``, so the k-th
    element of ``coeffs[1:]`` is ``cD_{J-k}`` and its DWT level (octave) is
    ``J - k``: level 1 is the finest detail (``cD_1``, highest frequency) and
    level J is the coarsest (``cD_J``, lowest frequency). For fGn-type signals
    the detail variance obeys ``Var(d_level) ∝ 2^{level (2H-1)}``, so a positive
    slope of log2-variance against level corresponds to long-range dependence.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 128 or not np.isfinite(x).all():
        return None
    x = x - np.mean(x)
    if not np.any(x):
        return None
    max_level = pywt.dwt_max_level(x.size, pywt.Wavelet(wavelet).dec_len)
    if max_level < 3:
        return None
    coeffs = pywt.wavedec(x, wavelet=wavelet, mode="symmetric", level=max_level)
    details = coeffs[1:]
    n_levels = len(details)
    j_keep: list[float] = []
    v_keep: list[float] = []
    n_keep: list[float] = []
    for k, d in enumerate(details):
        level = n_levels - k
        # ``j_drop_high`` removes the finest (highest-frequency) levels;
        # ``j_drop_low`` removes the coarsest (lowest-frequency) levels.
        if level <= j_drop_high or level > n_levels - j_drop_low:
            continue
        if d.size < 2:
            continue
        v = float(np.var(d, ddof=1))
        v = max(v, 1e-30)
        j_keep.append(float(level))
        v_keep.append(v)
        n_keep.append(float(d.size))
    if len(j_keep) < 3:
        return None
    return (
        np.asarray(j_keep, dtype=float),
        np.asarray(v_keep, dtype=float),
        np.asarray(n_keep, dtype=float),
    )


def _ols_slope_log2(j: np.ndarray, v: np.ndarray) -> float | None:
    return ols_slope(j, np.log2(np.maximum(v, 1e-30)), min_points=2)


def _wls_slope_log2(j: np.ndarray, v: np.ndarray, n: np.ndarray) -> float | None:
    """Inverse-variance weighted regression (Bardet-type weights on OLS scale)."""
    log2v = np.log2(np.maximum(v, 1e-30))
    w = np.maximum(n, 1.0)
    w = w / float(np.sum(w))
    jm = float(np.sum(w * j))
    ym = float(np.sum(w * log2v))
    num = float(np.sum(w * (j - jm) * (log2v - ym)))
    denom = float(np.sum(w * (j - jm) ** 2))
    if denom < 1e-20:
        return None
    s = num / denom
    return s if np.isfinite(s) else None


def _hurst_from_log2_slope(slope: float | None) -> float | None:
    if slope is None or not np.isfinite(slope):
        return None
    # fGn convention: with the detail variance scaling as 2^{level (2H-1)},
    # the slope of log2-variance versus DWT level equals (2H-1), so
    # H = (slope + 1) / 2.
    h = 0.5 * (slope + 1.0)
    return float(h)


def _wavelet_whittle_fit(
    x: np.ndarray,
    *,
    wavelet: str,
    j_drop_high: int,
    j_drop_low: int,
) -> tuple[float | None, bool]:
    packed = _collect_detail_scales(
        x, wavelet=wavelet, j_drop_high=j_drop_high, j_drop_low=j_drop_low
    )
    if packed is None:
        return None, False
    j_arr, v_arr, n_arr = packed

    def nll(h: float) -> float:
        if not 0.005 < h < 0.995:
            return 1e12
        # Detail variance scales as 2^{level (2H-1)} for fGn-type signals.
        beta = 2.0 * h - 1.0
        mu = 2.0 ** (beta * j_arr)
        den = float(np.sum(n_arr))
        if den <= 0.0 or not np.isfinite(den):
            return 1e12
        # Profile the stated likelihood: c = sum(n_j * v_j / mu_j) / sum(n_j).
        c_scale = float(np.sum(n_arr * v_arr / mu) / den)
        if c_scale <= 0.0 or not np.isfinite(c_scale):
            return 1e12
        pred = c_scale * mu
        return float(np.sum(n_arr * (np.log(pred) + v_arr / pred)))

    res = minimize_scalar(nll, bounds=(0.01, 0.994), method="bounded")
    if not res.success or not np.isfinite(res.fun):
        return None, False
    boundary_hit = bool(res.x <= 0.01 + 1e-4 or res.x >= 0.994 - 1e-4)
    return float(np.clip(res.x, 1e-4, 1.0 - 1e-4)), boundary_hit


def _wavelet_whittle_h(
    x: np.ndarray,
    *,
    wavelet: str,
    j_drop_high: int,
    j_drop_low: int,
) -> float | None:
    est, _ = _wavelet_whittle_fit(
        x, wavelet=wavelet, j_drop_high=j_drop_high, j_drop_low=j_drop_low
    )
    return est


def _abry_veitch_hurst(
    x: np.ndarray,
    *,
    wavelet: str,
    j_drop_high: int,
    j_drop_low: int,
) -> float | None:
    """Exact Abry & Veitch (1998) wavelet estimator with interior DWT and chi2 WLS.

    Uses boundary-free ``mode="valid"`` Mallat interior pyramid (preserving all
    vanishing moments of ``wavelet`` against polynomial trends), uncentered mean
    detail energy ``mu_j = mean(d_{j,k}^2)``, Gaussian chi2 digamma bias
    correction ``g_j = psi(n_j/2)/ln(2) - log2(n_j/2)``, and inverse-variance
    trigamma weights ``w_j = ln(2)^2 / psi_1(n_j/2)``.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or arr.size < 128 or not np.isfinite(arr).all():
        return None
    arr = arr - float(np.mean(arr))
    if not np.any(arr):
        return None
    w = pywt.Wavelet(wavelet)
    lo_filter = np.asarray(w.dec_lo, dtype=float)
    hi_filter = np.asarray(w.dec_hi, dtype=float)
    approx = arr
    raw_details: list[np.ndarray] = []
    while approx.size >= w.dec_len:
        detail = np.convolve(approx, hi_filter, mode="valid")[::2]
        if detail.size < 2:
            break
        raw_details.append(detail)
        approx = np.convolve(approx, lo_filter, mode="valid")[::2]
    n_levels = len(raw_details)
    if n_levels < 3:
        return None
    j_keep: list[float] = []
    y_keep: list[float] = []
    w_keep: list[float] = []
    ln2 = math.log(2.0)
    for idx, d_arr in enumerate(raw_details):
        level = idx + 1
        if level <= j_drop_high or level > n_levels - j_drop_low:
            continue
        nj = int(d_arr.size)
        if nj < 2:
            continue
        mu_hat = max(float(np.mean(d_arr * d_arr)), 1e-30)
        z = 0.5 * float(nj)
        g_j = float(psi(z)) / ln2 - math.log2(z)
        w_j = (ln2 * ln2) / max(float(polygamma(1, z)), 1e-20)
        j_keep.append(float(level))
        y_keep.append(math.log2(mu_hat) - g_j)
        w_keep.append(w_j)
    if len(j_keep) < 3:
        return None
    j_vec = np.asarray(j_keep, dtype=float)
    y_vec = np.asarray(y_keep, dtype=float)
    w_vec = np.asarray(w_keep, dtype=float)
    w_vec = w_vec / float(np.sum(w_vec))
    jm = float(np.sum(w_vec * j_vec))
    ym = float(np.sum(w_vec * y_vec))
    denom = float(np.sum(w_vec * (j_vec - jm) ** 2))
    if denom < 1e-20:
        return None
    slope = float(np.sum(w_vec * (j_vec - jm) * (y_vec - ym)) / denom)
    return _hurst_from_log2_slope(slope)


def _wavelet_jensen_h(
    x: np.ndarray,
    *,
    wavelet: str,
    fine_band: tuple[int, int],
    coarse_band: tuple[int, int],
) -> tuple[float | None, bool, float | None]:
    """Heuristic two-band linear slope extrapolation on log-scale wavelet slopes.

    Not an implementation of the Jensen (1999) frequency/wavelet MLE; retains
    the registry name ``WaveletJensen`` for backwards manifest compatibility.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 256:
        return None, False, None

    def band_slope(lo: int, hi: int) -> float | None:
        packed = _collect_detail_scales(x, wavelet=wavelet, j_drop_high=0, j_drop_low=0)
        if packed is None:
            return None
        j, v, n = packed
        mask = (j >= lo) & (j <= hi)
        if int(np.sum(mask)) < 2:
            return None
        return _wls_slope_log2(j[mask], v[mask], n[mask])

    s1 = band_slope(fine_band[0], fine_band[1])
    s2 = band_slope(coarse_band[0], coarse_band[1])
    h1 = _hurst_from_log2_slope(s1)
    h2 = _hurst_from_log2_slope(s2)
    if h1 is None or h2 is None:
        return None, False, None
    h_raw = float(2.0 * h1 - h2)
    h_clipped = float(np.clip(h_raw, 1e-4, 1.0 - 1e-4))
    clipped = abs(h_clipped - h_raw) > 1e-12
    return h_clipped, clipped, h_raw


class WaveletAbryVeitchEstimator(BaseEstimator):
    """Abry & Veitch (1998) interior-DWT digamma/trigamma WLS log-scale estimator."""

    VERSION = "0.4.0"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the Abry-Veitch wavelet estimator.

        Args:
            spec: Estimator specification declaring wavelet and octave drop bounds.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate Hurst scaling proxy via chi-square bias-corrected WLS across octaves.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)
        wavelet = str(params.get("wavelet", "db4"))
        j_hi = int(params.get("j_drop_high", 2))
        j_lo = int(params.get("j_drop_low", 0))
        min_n = _wavelet_min_length(wavelet, j_hi, j_lo)

        def stat(z: np.ndarray) -> float | None:
            return _abry_veitch_hurst(z, wavelet=wavelet, j_drop_high=j_hi, j_drop_low=j_lo)

        return fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason=f"insufficient_signal_for_wavelet_av:min_n={min_n}",
            seed_offset=401,
            unbounded_hurst=True,
        )


class WaveletBardetEstimator(BaseEstimator):
    """Weighted log-scale regression (Bardet-type wavelet Hurst proxy)."""

    VERSION = "0.3.0"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the Bardet-type weighted wavelet estimator.

        Args:
            spec: Estimator specification declaring wavelet and octave drop bounds.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate Hurst scaling proxy via coefficient-count weighted log-scale regression.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)
        wavelet = str(params.get("wavelet", "db4"))
        j_hi = int(params.get("j_drop_high", 1))
        j_lo = int(params.get("j_drop_low", 2))
        min_n = _wavelet_min_length(wavelet, j_hi, j_lo)

        def stat(z: np.ndarray) -> float | None:
            packed = _collect_detail_scales(z, wavelet=wavelet, j_drop_high=j_hi, j_drop_low=j_lo)
            if packed is None:
                return None
            j, v, n = packed
            return _hurst_from_log2_slope(_wls_slope_log2(j, v, n))

        return fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason=f"insufficient_signal_for_wavelet_bardet:min_n={min_n}",
            seed_offset=503,
            unbounded_hurst=True,
        )


class WaveletOLSEstimator(BaseEstimator):
    """Plain OLS on log2 wavelet detail variances vs scale index (log-scale regression)."""

    VERSION = "0.3.0"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the ordinary least-squares wavelet estimator.

        Args:
            spec: Estimator specification declaring wavelet and octave drop bounds.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate Hurst scaling proxy from unweighted log2 detail-variance regression.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)
        wavelet = str(params.get("wavelet", "db4"))
        j_hi = int(params.get("j_drop_high", 1))
        j_lo = int(params.get("j_drop_low", 1))
        min_n = _wavelet_min_length(wavelet, j_hi, j_lo)

        def stat(z: np.ndarray) -> float | None:
            packed = _collect_detail_scales(z, wavelet=wavelet, j_drop_high=j_hi, j_drop_low=j_lo)
            if packed is None:
                return None
            j, v, _ = packed
            return _hurst_from_log2_slope(_ols_slope_log2(j, v))

        return fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason=f"insufficient_signal_for_wavelet_ols:min_n={min_n}",
            seed_offset=607,
            unbounded_hurst=True,
        )


class WaveletJensenEstimator(BaseEstimator):
    """Heuristic two-band wavelet slope extrapolation (not Jensen 1999 MLE)."""

    VERSION = "0.3.1"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the two-band wavelet slope extrapolation estimator.

        Args:
            spec: Estimator specification declaring wavelet and fine/coarse octave bands.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate clipped two-band Hurst extrapolation while logging unclipped values.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)
        wavelet = str(params.get("wavelet", "db4"))
        fb = params.get("fine_band", (2, 4))
        cb = params.get("coarse_band", (4, 6))
        fine_band = (int(fb[0]), int(fb[1]))
        coarse_band = (int(cb[0]), int(cb[1]))
        min_n = max(256, int(pywt.Wavelet(wavelet).dec_len - 1) * (2 ** max(fine_band[1], coarse_band[1])))

        point_jensen: dict[str, object] = {}

        def stat(z: np.ndarray) -> float | None:
            val, clipped, h_raw = _wavelet_jensen_h(
                z, wavelet=wavelet, fine_band=fine_band, coarse_band=coarse_band
            )
            if z is record.values:
                point_jensen["clipped"] = clipped
                point_jensen["h_raw"] = h_raw
            return val

        result = fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason=f"insufficient_signal_for_wavelet_jensen:min_n={min_n}",
            seed_offset=709,
        )
        if not result.valid:
            return result
        clipped = bool(point_jensen.get("clipped", False))
        h_raw_obj = point_jensen.get("h_raw")
        h_raw = float(h_raw_obj) if isinstance(h_raw_obj, (int, float)) else None
        outside = h_raw is not None and not (0.0 <= h_raw <= 1.0)
        warnings_t = result.warnings
        if clipped:
            warnings_t += ("estimate_outside_nominal_hurst_range",)
        return replace(
            result,
            warnings=warnings_t,
            diagnostics={
                **result.diagnostics,
                "point_clipped": clipped,
                "unclipped_point": h_raw,
                "outside_nominal_hurst_range": outside,
                "clip_bounds": (1e-4, 1.0 - 1e-4),
            },
        )


class WaveletWhittleEstimator(BaseEstimator):
    """Wavelet-domain Gaussian Whittle-type fit to detail variances across scales."""

    VERSION = "0.3.1"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the wavelet Whittle estimator.

        Args:
            spec: Estimator specification declaring wavelet and octave drop bounds.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate Hurst scaling proxy by optimising the wavelet-domain Whittle likelihood.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)
        wavelet = str(params.get("wavelet", "db4"))
        j_hi = int(params.get("j_drop_high", 1))
        j_lo = int(params.get("j_drop_low", 1))
        min_n = _wavelet_min_length(wavelet, j_hi, j_lo)

        point_whittle: dict[str, bool] = {}

        def stat(z: np.ndarray) -> float | None:
            est, bh = _wavelet_whittle_fit(z, wavelet=wavelet, j_drop_high=j_hi, j_drop_low=j_lo)
            if z is record.values:
                point_whittle["boundary_hit"] = bh
            return est

        result = fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason=f"insufficient_signal_for_wavelet_whittle:min_n={min_n}",
            seed_offset=811,
        )
        if not result.valid:
            return result
        boundary_hit = point_whittle.get("boundary_hit", False)
        warnings_t = result.warnings + (("wavelet_whittle_boundary_hit",) if boundary_hit else ())
        return replace(
            result,
            warnings=warnings_t,
            diagnostics={
                **result.diagnostics,
                "optimization_bounds": (0.01, 0.994),
                "optimization_boundary_hit": boundary_hit,
                "point_clipped": False,
            },
        )
