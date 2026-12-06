"""Time-domain scaling estimators (R/S, DFA, DMA, Absolute Moment, Variance, Residual Variance)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.special import gammaln

from lrdbench._numerics import dfa_fluctuation_curve, generate_log_scales, ols_slope
from lrdbench.estimators._fit_utils import fit_with_block_bootstrap
from lrdbench.interfaces import BaseEstimator
from lrdbench.schema import EstimateResult, EstimatorSpec, SeriesRecord


def _anis_lloyd_expected_rs(n: int) -> float:
    """Expected R/S for Gaussian white noise of length n (Anis & Lloyd 1976).

    Uses the exact formula expressed via log-gamma for numerical stability:
    E[R/S] = Gamma((n-1)/2) / (sqrt(pi) * Gamma(n/2)) * sum_{i=1}^{n-1} sqrt((n-i)/i)
    """
    if n < 2:
        return 1.0
    i = np.arange(1, n, dtype=float)
    s = float(np.sum(np.sqrt((n - i) / i)))
    log_ratio = float(gammaln((n - 1) / 2.0) - gammaln(n / 2.0) - 0.5 * np.log(np.pi))
    return float(np.exp(log_ratio) * s)


def _rs_value(x: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        return None
    if x.size < 2:
        return None
    x = x - np.mean(x)
    y = np.cumsum(x)
    r = float(np.max(y) - np.min(y))
    s = float(np.std(x, ddof=0))
    if s <= 0.0 or r <= 0.0:
        return None
    return r / s


def _rs_scales(
    n: int,
    *,
    min_scale: int,
    max_scale: int | None,
    scale_ratio: float,
) -> list[int]:
    if n < 64:
        return []
    min_scale = max(8, int(min_scale))
    if max_scale is None:
        max_scale = max(min_scale + 2, n // 2)
    max_scale = min(int(max_scale), n // 2)
    if max_scale <= min_scale:
        return []
    scales: list[int] = []
    s = min_scale
    while s <= max_scale:
        scales.append(int(s))
        s = int(max(s + 1, round(s * max(1.01, float(scale_ratio)))))
    return scales


def _rs_hurst_proxy(
    x: np.ndarray,
    *,
    use_correction: bool = False,
    min_scale: int = 8,
    max_scale: int | None = None,
    scale_ratio: float = 1.5,
) -> float | None:
    """Rescaled-range Hurst proxy.

    Args:
        x: Input time series.
        use_correction: If ``True``, normalize each scale's average R/S by the
            Anis-Lloyd (1976) white-noise expectation ``E[R/S]_{H=0.5}`` and add
            ``0.5`` to the slope. Because that baseline corresponds specifically to
            ``H = 0.5``, enabling it typically introduces downward finite-sample
            bias (roughly ``-0.05`` to ``-0.11``) for strong LRD (``H >= 0.70``;
            Weron 2002). Keep ``False`` for raw R/S slopes or enroll both variants.
        min_scale: Minimum subseries length used for the log-log scaling fit.
        max_scale: Maximum subseries length. Defaults to ``n // 2`` and is capped
            at ``n // 2`` so each fitted scale has at least two subseries.
        scale_ratio: Geometric spacing factor between candidate subseries lengths.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        return None
    n = x.size
    if n < 64:
        return None
    log_scale: list[float] = []
    log_rs: list[float] = []
    for scale in _rs_scales(n, min_scale=min_scale, max_scale=max_scale, scale_ratio=scale_ratio):
        n_blocks = n // scale
        if n_blocks < 2:
            continue
        block_values: list[float] = []
        for idx in range(n_blocks):
            rs = _rs_value(x[idx * scale : (idx + 1) * scale])
            if rs is not None and np.isfinite(rs) and rs > 0.0:
                block_values.append(rs)
        if not block_values:
            continue
        avg_rs = float(np.mean(block_values))
        if use_correction:
            expected = _anis_lloyd_expected_rs(scale)
            if expected <= 0.0 or not np.isfinite(expected):
                continue
            avg_rs = avg_rs / expected
        if avg_rs <= 0.0 or not np.isfinite(avg_rs):
            continue
        log_scale.append(np.log(float(scale)))
        log_rs.append(np.log(avg_rs))
    slope = _ols_slope(log_scale, log_rs)
    if slope is None:
        return None
    if use_correction:
        slope += 0.5
    return float(slope)


class RSEstimator(BaseEstimator):
    """Rescaled-range Hurst proxy with optional block-bootstrap CIs.

    Parameters read from ``params``:

    - ``n_bootstrap`` (int, default 200) – number of bootstrap replicates.
    - ``bootstrap_block_len`` (int, default ``max(4, n//10)``) – block length.
    - ``ci_levels`` (list, default ``[0.95]``) – nominal coverage levels.
    - ``min_scale`` (int, default 8) – minimum R/S subseries length.
    - ``max_scale`` (int, optional) – maximum R/S subseries length.
    - ``scale_ratio`` (float, default 1.5) – geometric scale spacing.
    - ``use_anis_lloyd_correction`` (bool, default ``False``) – if ``True``,
      divide each scale's average R/S value by the ``H = 0.5`` Anis-Lloyd white-noise
      expectation before fitting the slope, then add ``0.5`` back (calibrates the
      ``H = 0.5`` null; introduces downward bias for ``H >= 0.70``, Weron 2002).
    """

    VERSION = "0.5.0"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the rescaled-range (R/S) estimator.

        Args:
            spec: Estimator specification declaring name and parameters.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate Hurst scaling proxy via log-log R/S block scaling.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)
        use_corr = bool(params.get("use_anis_lloyd_correction", False))
        min_scale = int(params.get("min_scale", 8))
        max_scale = int(params["max_scale"]) if params.get("max_scale") is not None else None
        scale_ratio = float(params.get("scale_ratio", 1.5))

        def stat(z: np.ndarray) -> float | None:
            return _rs_hurst_proxy(
                z,
                use_correction=use_corr,
                min_scale=min_scale,
                max_scale=max_scale,
                scale_ratio=scale_ratio,
            )

        result = fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason="insufficient_signal_for_rs",
            seed_offset=0,
            unbounded_hurst=True,
        )
        if not result.valid:
            return result
        return replace(
            result,
            diagnostics={
                **result.diagnostics,
                "min_scale": min_scale,
                "max_scale": max_scale,
                "scale_ratio": scale_ratio,
                "use_anis_lloyd_correction": use_corr,
                "point_clipped": False,
            },
        )


def _dfa_hurst(
    x: np.ndarray,
    *,
    detrend_order: int = 1,
    min_scale: int = 16,
    max_scale: int | None = None,
) -> float | None:
    """DFA scaling exponent as Hurst proxy (profile DFA on mean-centred series)."""
    curve = dfa_fluctuation_curve(
        x,
        detrend_order=detrend_order,
        min_scale=min_scale,
        max_scale=max_scale,
        ratio=1.25,
        min_points=3,
    )
    if curve is None:
        return None
    log_s, log_f = curve
    return ols_slope(log_s, log_f, min_points=3)


class DFAEstimator(BaseEstimator):
    """Detrended fluctuation analysis (DFA) scaling exponent as a Hurst proxy."""

    VERSION = "0.2.0"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the detrended fluctuation analysis (DFA) estimator.

        Args:
            spec: Estimator specification declaring name and parameters.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate DFA scaling exponent using per-scale QR polynomial detrending.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)

        def stat(z: np.ndarray) -> float | None:
            return _dfa_hurst(
                z,
                detrend_order=int(params.get("detrend_order", 1)),
                min_scale=int(params.get("min_scale", 16)),
                max_scale=int(params["max_scale"]) if params.get("max_scale") is not None else None,
            )

        return fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason="insufficient_signal_for_dfa",
            seed_offset=0,
            unbounded_hurst=True,
        )


def _dma_hurst(
    x: np.ndarray,
    *,
    min_scale: int = 8,
    max_scale: int | None = None,
    alignment: str = "backward",
) -> float | None:
    """Detrended moving average (DMA) scaling exponent as Hurst proxy.

    ``alignment="backward"`` (default, Alessio et al. 2002) uses the causal
    trailing window ``[t - w + 1, t]``. ``alignment="centered"`` (Gu & Zhou 2010)
    uses a symmetric odd window ``w_eff`` around ``t`` for zero phase lag.
    """
    if alignment not in {"backward", "centered"}:
        raise ValueError(f"DMA alignment must be 'backward' or 'centered', got {alignment!r}")
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        return None
    n = x.size
    if n < 64:
        return None
    x = x - np.mean(x)
    y = np.cumsum(x)
    if max_scale is None:
        max_scale = max(min_scale + 4, n // 4)
    max_scale = min(max_scale, n // 2)
    if max_scale <= min_scale:
        return None
    scales = generate_log_scales(min_scale, max_scale, ratio=1.25)
    log_s: list[float] = []
    log_f: list[float] = []
    seen_windows: set[int] = set()
    # Prefix cumulative sums permit O(n) exact boxcar moving averages per window width.
    cs = np.empty(n + 1, dtype=float)
    cs[0] = 0.0
    np.cumsum(y, out=cs[1:])
    for w in scales:
        w_eff = w if (alignment == "backward" or w % 2 == 1) else (w + 1)
        if w_eff < 2 or w_eff > n or w_eff in seen_windows:
            continue
        seen_windows.add(w_eff)
        ma = (cs[w_eff:] - cs[:-w_eff]) / float(w_eff)
        if alignment == "backward":
            z = y[w_eff - 1 :] - ma
        else:
            half = (w_eff - 1) // 2
            z = y[half : half + ma.size] - ma
        if z.size < 4:
            continue
        f = float(np.sqrt(np.mean(z * z)))
        if f <= 0.0:
            continue
        log_s.append(np.log(float(w_eff)))
        log_f.append(np.log(f))
    return ols_slope(log_s, log_f, min_points=3)


class DMAEstimator(BaseEstimator):
    """Detrended moving-average fluctuation scaling (Hurst proxy)."""

    VERSION = "0.3.0"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the detrended moving average (DMA) estimator.

        Args:
            spec: Estimator specification declaring alignment and scale bounds.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate DMA scaling exponent across logarithmic window widths.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)
        alignment = str(params.get("alignment", "backward")).lower()

        def stat(z: np.ndarray) -> float | None:
            return _dma_hurst(
                z,
                min_scale=int(params.get("min_scale", 8)),
                max_scale=int(params["max_scale"]) if params.get("max_scale") is not None else None,
                alignment=alignment,
            )

        result = fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason="insufficient_signal_for_dma",
            seed_offset=17,
            unbounded_hurst=True,
        )
        if not result.valid:
            return result
        return replace(result, diagnostics={**result.diagnostics, "alignment": alignment})


def _aggregation_scales(
    n: int,
    *,
    min_scale: int,
    max_scale: int | None,
    scale_ratio: float = 1.5,
    default_max_divisor: int = 10,
) -> list[int]:
    if n < 64:
        return []
    min_scale = max(2, int(min_scale))
    if max_scale is None:
        if default_max_divisor >= 10:
            max_scale = max(min_scale * 4, n // default_max_divisor)
        else:
            max_scale = max(min_scale + 2, n // default_max_divisor)
    max_scale = min(int(max_scale), n // 2)
    if max_scale <= min_scale:
        return []
    scales: list[int] = []
    s = min_scale
    while s <= max_scale:
        scales.append(int(s))
        s = int(max(s + 1, round(s * max(1.01, float(scale_ratio)))))
    return scales


def _block_means(x: np.ndarray, block_size: int) -> np.ndarray:
    n_blocks = x.size // block_size
    if n_blocks < 2:
        return np.empty(0, dtype=float)
    trimmed = x[: n_blocks * block_size]
    return np.asarray(np.mean(trimmed.reshape(n_blocks, block_size), axis=1), dtype=float)


def _ols_slope(xs: list[float], ys: list[float]) -> float | None:
    return ols_slope(xs, ys, min_points=3)


def _absolute_moment_hurst(
    x: np.ndarray,
    *,
    min_scale: int = 2,
    max_scale: int | None = None,
    scale_ratio: float = 1.5,
) -> float | None:
    """Aggregated absolute first moment slope mapped to a Hurst proxy."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        return None
    x = x - np.mean(x)
    log_m: list[float] = []
    log_moment: list[float] = []
    for m in _aggregation_scales(
        x.size, min_scale=min_scale, max_scale=max_scale, scale_ratio=scale_ratio
    ):
        agg = _block_means(x, m)
        if agg.size < 2:
            continue
        moment = float(np.mean(np.abs(agg - np.mean(agg))))
        if moment <= 0.0 or not np.isfinite(moment):
            continue
        log_m.append(np.log(float(m)))
        log_moment.append(np.log(moment))
    slope = _ols_slope(log_m, log_moment)
    if slope is None:
        return None
    return float(slope + 1.0)


def _variance_aggregation_hurst(
    x: np.ndarray,
    *,
    min_scale: int = 2,
    max_scale: int | None = None,
    scale_ratio: float = 1.5,
) -> float | None:
    """Aggregated-series variance slope mapped to a Hurst proxy."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        return None
    x = x - np.mean(x)
    log_m: list[float] = []
    log_var: list[float] = []
    for m in _aggregation_scales(
        x.size, min_scale=min_scale, max_scale=max_scale, scale_ratio=scale_ratio
    ):
        agg = _block_means(x, m)
        if agg.size < 2:
            continue
        var = float(np.var(agg, ddof=1))
        if var <= 0.0 or not np.isfinite(var):
            continue
        log_m.append(np.log(float(m)))
        log_var.append(np.log(var))
    slope = _ols_slope(log_m, log_var)
    if slope is None:
        return None
    return float(0.5 * slope + 1.0)


def _variance_residual_hurst(
    x: np.ndarray,
    *,
    min_scale: int = 8,
    max_scale: int | None = None,
    scale_ratio: float = 1.5,
    detrend_order: int = 1,
) -> float | None:
    """Mean block residual variance slope mapped to a Hurst proxy."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        return None
    n = x.size
    if n < 64:
        return None
    y = np.cumsum(x - np.mean(x))
    order = max(0, int(detrend_order))
    log_m: list[float] = []
    log_var: list[float] = []
    for m in _aggregation_scales(
        n, min_scale=min_scale, max_scale=max_scale, scale_ratio=scale_ratio, default_max_divisor=4
    ):
        if m < order + 2:
            continue
        n_blocks = n // m
        if n_blocks < 2:
            continue
        segs = y[: n_blocks * m].reshape(n_blocks, m)
        if order == 0:
            resid = segs - np.mean(segs, axis=1, keepdims=True)
        else:
            # Orthonormalise Vandermonde columns once per block length m via reduced QR
            # so every block detrends in O(m * n_blocks * order) with one GEMM.
            t = np.linspace(-1.0, 1.0, m)
            design = np.vander(t, order + 1, increasing=True)
            q, _ = np.linalg.qr(design, mode="reduced")
            resid = segs - (segs @ q) @ q.T
        avg_var = float(np.mean(np.var(resid, axis=1, ddof=1)))
        if avg_var <= 0.0 or not np.isfinite(avg_var):
            continue
        log_m.append(np.log(float(m)))
        log_var.append(np.log(avg_var))
    slope = _ols_slope(log_m, log_var)
    if slope is None:
        return None
    return float(0.5 * slope)


class AbsoluteMomentEstimator(BaseEstimator):
    """Absolute first moment of aggregated series as a Hurst proxy."""

    VERSION = "0.3.0"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the aggregated absolute-moment estimator.

        Args:
            spec: Estimator specification declaring name and scale bounds.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate Hurst scaling proxy from block-aggregated absolute first moments.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)

        def stat(z: np.ndarray) -> float | None:
            return _absolute_moment_hurst(
                z,
                min_scale=int(params.get("min_scale", 2)),
                max_scale=int(params["max_scale"]) if params.get("max_scale") is not None else None,
                scale_ratio=float(params.get("scale_ratio", 1.5)),
            )

        return fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason="insufficient_signal_for_absolute_moment",
            seed_offset=29,
            unbounded_hurst=True,
        )


class VarianceEstimator(BaseEstimator):
    """Variance of aggregated series as a Hurst proxy."""

    VERSION = "0.3.0"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the aggregated-variance estimator.

        Args:
            spec: Estimator specification declaring name and scale bounds.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate Hurst scaling proxy from block-aggregated variance decay.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)

        def stat(z: np.ndarray) -> float | None:
            return _variance_aggregation_hurst(
                z,
                min_scale=int(params.get("min_scale", 2)),
                max_scale=int(params["max_scale"]) if params.get("max_scale") is not None else None,
                scale_ratio=float(params.get("scale_ratio", 1.5)),
            )

        return fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason="insufficient_signal_for_variance",
            seed_offset=31,
            unbounded_hurst=True,
        )


class VarianceResidualEstimator(BaseEstimator):
    """Variance of block residuals as a Hurst proxy."""

    VERSION = "0.2.0"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the variance-of-residuals estimator.

        Args:
            spec: Estimator specification declaring scale bounds and ``detrend_order``.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate Hurst proxy from block-wise detrended residual variances.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)

        def stat(z: np.ndarray) -> float | None:
            return _variance_residual_hurst(
                z,
                min_scale=int(params.get("min_scale", 8)),
                max_scale=int(params["max_scale"]) if params.get("max_scale") is not None else None,
                scale_ratio=float(params.get("scale_ratio", 1.5)),
                detrend_order=int(params.get("detrend_order", 1)),
            )

        return fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason="insufficient_signal_for_variance_residual",
            seed_offset=37,
            unbounded_hurst=True,
        )
