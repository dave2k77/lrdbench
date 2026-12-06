"""Timescale estimators: characteristic autocorrelation-decay time ``tau``.

These estimators target the ``timescale_tau`` estimand -- the exponential
decay constant ``tau0`` of the autocorrelation function, ``rho(k) = exp(-k / tau0)``.
``tau`` is reported in **samples** (the fOU mean-reversion truth ``tau = 1/(theta*dt)``
is likewise defined in samples). For a true long-range-dependent process the ACF
decays as a power law rather than an exponential, so an exponential fit is
misspecified and ``tau`` becomes fit-window dependent -- this is the intended
diagnostic contrast between multi-timescale and scale-free dynamics, not a bug.
"""

from __future__ import annotations

import numpy as np

from lrdbench._numerics import ols_slope
from lrdbench.estimators._fit_utils import fit_with_block_bootstrap
from lrdbench.interfaces import BaseEstimator
from lrdbench.schema import EstimateResult, EstimatorSpec, SeriesRecord


def _autocorrelation(x: np.ndarray, max_lag: int, *, unbiased: bool = True) -> np.ndarray:
    """Sample autocorrelation ``rho[0..max_lag]`` via FFT (``rho[0] == 1``).

    When ``unbiased=True`` (default), scales each lag ``k`` by ``n / (n - k)`` to
    remove the triangular finite-sample tapering factor ``(n - k) / n`` relative to
    zero-lag sample variance.
    """
    n = x.size
    x = x - np.mean(x)
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    f = np.fft.rfft(x, nfft)
    acf = np.fft.irfft(f * np.conj(f), nfft)[: max_lag + 1]
    if acf[0] <= 0.0:
        return np.zeros(max_lag + 1)
    normed: np.ndarray = acf / acf[0]
    if unbiased:
        lags = np.arange(max_lag + 1, dtype=float)
        denom = np.maximum(float(n) - lags, 1.0)
        normed = normed * (float(n) / denom)
    return normed


def _acf_exponential_tau(
    x: np.ndarray, *, max_lag: int | None = None, rho_floor: float = 0.1
) -> float | None:
    """Effective timescale ``tau0`` from a log-linear fit of the unbiased sample ACF.

    Fits ``log rho(k) = a - k / tau0`` (free intercept) over the contiguous leading
    exponential decay band ``k = 1..upper`` where ``rho(k) > max(rho_floor, 0)``,
    capped by ``n // 4`` or an explicit ``max_lag`` (also capped at ``n - 1``).
    Because the contiguous threshold stop also applies when ``max_lag`` is set, tail
    noise spikes after the first drop below ``rho_floor`` are never included.
    Identifiable timescale regime is roughly ``tau0 in [2, n / 20]`` samples; very
    short (``tau0 < 1``) or very slow (``tau0 >= n / 4``) decays are weakly identified.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 16:
        return None
    if np.dot(x - np.mean(x), x - np.mean(x)) <= 0.0:
        return None

    cap = n // 4 if max_lag is None else min(int(max_lag), n - 1)
    if cap < 3:
        return None
    acf = _autocorrelation(x, cap, unbiased=True)

    cutoff = max(float(rho_floor), 0.0)
    below = np.where(acf[1:] <= cutoff)[0]
    upper = int(below[0]) if below.size else cap
    upper = min(upper, cap)
    if upper < 3:
        return None

    lags = np.arange(1, upper + 1, dtype=float)
    rho = acf[1 : upper + 1]
    mask = rho > 1e-6
    if int(mask.sum()) < 3:
        return None

    slope = ols_slope(lags[mask], np.log(rho[mask]), min_points=3)
    if slope is None or slope >= -1e-8:  # flat or growing ACF -> no finite decay timescale
        return None
    tau = -1.0 / slope
    if not np.isfinite(tau) or tau <= 0.0:
        return None
    return float(tau)


class ACFDecayEstimator(BaseEstimator):
    """Autocorrelation-decay timescale ``tau`` (log-linear ACF fit).

    Targets the ``timescale_tau`` estimand, reporting the exponential decay
    constant in samples. Correctly specified for AR(1)/OU-type single-timescale
    dynamics (``tau0 in [2, n / 20]``); deliberately misspecified under true LRD.
    """

    VERSION = "0.2.0"

    def __init__(self, spec: EstimatorSpec) -> None:
        """Initialise the ACF exponential-decay timescale estimator.

        Args:
            spec: Estimator specification declaring ``timescale_tau`` parameters.
        """
        self._spec = spec

    @property
    def spec(self) -> EstimatorSpec:
        """Return the bound :class:`EstimatorSpec`."""
        return self._spec

    def fit(self, record: SeriesRecord) -> EstimateResult:
        """Estimate exponential autocorrelation decay constant ``tau`` in samples.

        Args:
            record: Input time-series record.

        Returns:
            Populated :class:`EstimateResult`.
        """
        params = dict(self._spec.parameter_schema)
        max_lag = int(params["max_lag"]) if params.get("max_lag") is not None else None
        rho_floor = float(params.get("rho_floor", 0.1))

        def stat(z: np.ndarray) -> float | None:
            return _acf_exponential_tau(z, max_lag=max_lag, rho_floor=rho_floor)

        return fit_with_block_bootstrap(
            record,
            self._spec,
            statistic=stat,
            estimator_version=self.VERSION,
            failure_reason="acf_has_no_finite_decay_timescale",
            seed_offset=211,
        )
