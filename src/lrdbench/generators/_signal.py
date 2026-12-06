from __future__ import annotations

import math

import numpy as np
from numpy.linalg import cholesky
from numpy.polynomial.legendre import leggauss
from scipy.signal import fftconvolve, lfilter
from scipy.special import gammaln

GAUSSIAN_COVARIANCE_JITTER = 1e-10


def _davies_harte_from_autocovariance(
    gamma_ext: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Sample length ``n = gamma_ext.size - 1`` Gaussian stationary series via circulant embedding.

    ``gamma_ext`` must contain lags ``[gamma(0), gamma(1), ..., gamma(n)]`` so the
    size-``2n`` symmetric circulant row is ``[gamma_0, ..., gamma_{n-1}, gamma_n,
    gamma_{n-1}, ..., gamma_1]``. Returns ``None`` if negative circulant eigenvalues
    exceed numerical tolerance, signalling the caller to fall back to Cholesky.
    """
    n = int(gamma_ext.size) - 1
    if n < 2:
        raise ValueError("n must be at least 2 for Davies-Harte simulation")
    circulant_row = np.concatenate((gamma_ext[:-1], gamma_ext[-1:0:-1]))
    eigenvalues = np.fft.rfft(circulant_row).real
    tol = -1e-11 * max(float(gamma_ext[0]), 1.0)
    if float(np.min(eigenvalues)) < tol:
        return None
    eigenvalues = np.maximum(eigenvalues, 0.0)
    m = 2 * n
    spectrum = np.empty(n + 1, dtype=np.complex128)
    spectrum[0] = np.sqrt(eigenvalues[0] * m) * rng.standard_normal()
    spectrum[n] = np.sqrt(eigenvalues[n] * m) * rng.standard_normal()
    if n > 1:
        zr = rng.standard_normal(n - 1)
        zi = rng.standard_normal(n - 1)
        spectrum[1:n] = np.sqrt(0.5 * eigenvalues[1:n] * m) * (zr + 1j * zi)
    series = np.fft.irfft(spectrum, n=m)[:n]
    return np.asarray(series, dtype=float)


def _validate_gaussian_parameters(n: int, sigma: float) -> None:
    if n < 2:
        raise ValueError("n must be at least 2")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be finite and positive")


def fgn_autocovariance(hurst: float, n: int) -> np.ndarray:
    if not 0.0 < hurst < 1.0:
        raise ValueError("H must lie in (0, 1)")
    k = np.arange(n, dtype=np.float64)
    out: np.ndarray = 0.5 * (
        np.abs(k + 1.0) ** (2.0 * hurst)
        - 2.0 * np.abs(k) ** (2.0 * hurst)
        + np.abs(k - 1.0) ** (2.0 * hurst)
    )
    return out


def simulate_fgn(
    n: int,
    hurst: float,
    rng: np.random.Generator,
    *,
    sigma: float = 1.0,
) -> np.ndarray:
    """Gaussian fGn via Toeplitz Cholesky, with declared 1e-10 diagonal jitter."""
    _validate_gaussian_parameters(n, sigma)
    if n < 2:
        raise ValueError("n must be at least 2 for fGn")
    g = fgn_autocovariance(hurst, n)
    # Build symmetric Toeplitz covariance
    i = np.arange(n)
    j = np.arange(n)
    cov = g[np.abs(i[:, None] - j[None, :])]
    # numerical PD guard
    cov = cov + np.eye(n) * GAUSSIAN_COVARIANCE_JITTER
    chol = cholesky(cov)
    z = rng.standard_normal(n)
    x = chol @ z
    return float(sigma) * x


def simulate_fbm(
    n: int,
    hurst: float,
    rng: np.random.Generator,
    *,
    sigma: float = 1.0,
) -> np.ndarray:
    """fBm samples B(0),...,B(n-1) with B(0)=0 via covariance of fBm on integer times."""
    _validate_gaussian_parameters(n, sigma)
    if not 0.0 < hurst < 1.0:
        raise ValueError("H must lie in (0, 1)")
    if n < 2:
        raise ValueError("n must be at least 2 for fBm")
    idx = np.arange(1, n, dtype=float)
    m = idx.size
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    cov = 0.5 * (ii ** (2 * hurst) + jj ** (2 * hurst) - np.abs(ii - jj) ** (2 * hurst))
    cov = cov + np.eye(m) * GAUSSIAN_COVARIANCE_JITTER
    chol = cholesky(cov)
    z = rng.standard_normal(m)
    path_tail = float(sigma) * (chol @ z)
    path = np.zeros(n, dtype=float)
    path[1:] = path_tail
    return path


def arfima_ma_coefficients(d: float, trunc: int) -> np.ndarray:
    """MA(∞) coefficients of (1-B)^{-d} for stationary |d|<0.5."""
    if trunc < 1:
        raise ValueError("trunc must be positive")
    psi = np.zeros(trunc + 1, dtype=float)
    psi[0] = 1.0
    for j in range(1, trunc + 1):
        psi[j] = psi[j - 1] * (d + j - 1) / j
    return psi


def simulate_arfima_zero_d_zero(
    n: int,
    d: float,
    rng: np.random.Generator,
    *,
    sigma: float = 1.0,
    method: str = "davies_harte",
) -> np.ndarray:
    """ARFIMA(0,d,0), using exact Davies-Harte, exact Cholesky, or legacy truncated-MA.

    ``sigma`` is the innovation standard deviation. ``davies_harte`` (default) samples the
    exact stationary finite-dimensional Gaussian distribution in O(n log n) time via
    circulant embedding (falling back to Cholesky only if a non-PD circulant eigenvalue
    occurs). ``cholesky`` samples the exact covariance in O(n^3) time. ``truncated_ma``
    preserves the legacy truncated causal filter approximation.
    """
    _validate_gaussian_parameters(n, sigma)
    if not (-0.5 < d < 0.5):
        raise ValueError("d must lie in (-0.5, 0.5) for stationary ARFIMA(0,d,0)")
    if method == "davies_harte":
        g_ext = arfima_autocovariance(d, n + 1)
        sample = _davies_harte_from_autocovariance(g_ext, rng)
        if sample is not None:
            return np.asarray(float(sigma) * sample, dtype=float)
        g = g_ext[:n]
        lags = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
        cov = g[lags] + np.eye(n) * GAUSSIAN_COVARIANCE_JITTER
        return np.asarray(float(sigma) * (cholesky(cov) @ rng.standard_normal(n)))
    if method == "cholesky":
        g = arfima_autocovariance(d, n)
        lags = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
        return np.asarray(float(sigma) * (cholesky(g[lags]) @ rng.standard_normal(n)))
    if method != "truncated_ma":
        raise ValueError("ARFIMA method must be davies_harte, cholesky, or truncated_ma")
    trunc = min(10 * n, 50000)
    psi = arfima_ma_coefficients(d, trunc)
    eps = rng.standard_normal(n + trunc)
    # FFT convolution: O((n+trunc) log(n+trunc)) vs O(n*trunc) for the direct
    # method. The truncated MA filter can have ~50k taps, so the direct
    # ``np.convolve`` dominates generation cost for the larger benchmark suites.
    x = fftconvolve(eps, psi, mode="valid")[:n]
    return np.asarray(float(sigma) * x)


def arfima_autocovariance(d: float, n: int) -> np.ndarray:
    """Stationary ARFIMA(0,d,0) covariance for unit innovation variance.

    gamma(0) = Gamma(1-2d)/Gamma(1-d)² and
    gamma(k)/gamma(k-1) = (k-1+d)/(k-d), including negative d and d=0.
    """
    if not -0.5 < d < 0.5 or n < 1:
        raise ValueError("require -0.5 < d < 0.5 and n >= 1")
    covariance = np.empty(n, dtype=float)
    covariance[0] = np.exp(gammaln(1 - 2 * d) - 2 * gammaln(1 - d))
    for k in range(1, n):
        covariance[k] = covariance[k - 1] * (k - 1 + d) / (k - d)
    return covariance


def simulate_mrw(
    n: int,
    hurst: float,
    rng: np.random.Generator,
    *,
    sigma: float = 1.0,
    lambda2: float = 0.02,
    integral_scale: int | None = None,
) -> np.ndarray:
    """Approximate lognormal multifractal random walk increments.

    The implementation uses fGn innovations modulated by a correlated lognormal
    volatility field. It is intended as a reproducible benchmark generator, not
    an exact Bacry-Muzy simulation.
    """
    if n < 2:
        raise ValueError("n must be at least 2 for MRW")
    if not (0.0 < hurst < 1.0):
        raise ValueError("H must lie in (0, 1) for MRW")
    if lambda2 < 0.0:
        raise ValueError("lambda2 must be non-negative for MRW")
    if integral_scale is None:
        integral_scale = max(8, n // 4)
    scale_len = int(np.clip(integral_scale, 2, n))

    base = simulate_fgn(n, hurst, rng, sigma=1.0)
    if lambda2 == 0.0:
        return float(sigma) * base

    kernel = 1.0 / np.sqrt(np.arange(1, scale_len + 1, dtype=float))
    kernel = kernel / float(np.sqrt(np.sum(kernel * kernel)))
    white = rng.standard_normal(n + scale_len - 1)
    field = np.convolve(white, kernel, mode="valid")[:n]
    field = field - float(np.mean(field))
    sd = float(np.std(field))
    if sd < 1e-12:
        raise ValueError("failed to construct non-degenerate MRW volatility field")
    field = field / sd

    omega = np.sqrt(float(lambda2)) * field - 0.5 * float(lambda2)
    return np.asarray(float(sigma) * base * np.exp(omega), dtype=float)


def fou_continuous_autocovariance(
    n: int,
    hurst: float,
    theta: float,
    *,
    sigma: float = 1.0,
    dt: float = 1.0,
) -> np.ndarray:
    """Stationary continuous-time fractional Ornstein-Uhlenbeck autocovariance at lags 0..n-1.

    Follows Cheridito, Kawaguchi & Maejima (2003, *Bernoulli* 9(6):1013-1034) via the
    exact cosine transform of ``S(w) = sigma^2 * C_H * |w|^(1-2H) / (theta^2 + w^2)``.
    For small dimensionless lag ``z = theta * tau <= 5``, uses the convergent ``1F2`` series;
    for ``z > 5``, evaluates the non-oscillatory Cauchy principal-value Laplace contour
    integral via Gauss-Legendre quadrature to avoid ``cosh(z)`` cancellation.
    """
    if n < 1:
        raise ValueError("n must be >= 1 for fOU autocovariance")
    if not (0.0 < hurst < 1.0):
        raise ValueError("H must lie in (0, 1) for fOU")
    if theta <= 0.0 or dt <= 0.0 or sigma <= 0.0:
        raise ValueError("theta, dt, and sigma must be positive for fOU")

    lags_tau = np.arange(n, dtype=float) * float(dt)
    if abs(hurst - 0.5) < 1e-14:
        return np.asarray((float(sigma) ** 2 / (2.0 * float(theta))) * np.exp(-float(theta) * lags_tau))

    out = np.empty(n, dtype=float)
    z = float(theta) * lags_tau
    gamma_2h1 = float(np.exp(gammaln(2.0 * hurst + 1.0)))
    var0 = (float(sigma) ** 2) * gamma_2h1 / (2.0 * (float(theta) ** (2.0 * hurst)))

    small = z <= 5.0
    if np.any(small):
        zs = z[small]
        ts = lags_tau[small]
        term = np.ones_like(zs)
        series = np.ones_like(zs)
        z2_4 = 0.25 * zs * zs
        for k in range(1, 60):
            term = term * (z2_4 / ((hurst + k - 0.5) * (hurst + k)))
            series = series + term
            if float(np.max(np.abs(term))) < 1e-16:
                break
        out[small] = (float(sigma) ** 2) * (
            gamma_2h1 / (2.0 * (float(theta) ** (2.0 * hurst))) * np.cosh(zs)
            - 0.5 * (ts ** (2.0 * hurst)) * series
        )

    large_idx = np.flatnonzero(~small)
    if large_idx.size:
        p = max(2, int(math.ceil(1.5 / (1.0 - hurst))))
        tmax = 2.0 ** (1.0 / p)
        xi, wi = leggauss(96)
        t1 = 0.5 * (xi + 1.0)
        w1 = 0.5 * wi
        t2 = 1.0 + 0.5 * (tmax - 1.0) * (xi + 1.0)
        w2 = 0.5 * (tmax - 1.0) * wi
        t_nodes = np.concatenate((t1, t2))[None, :]
        w_nodes = np.concatenate((w1, w2))[None, :]
        u_nodes = t_nodes**p
        denom = 1.0 - u_nodes * u_nodes
        tp_smooth = p * (t_nodes ** (2.0 * p * (1.0 - hurst) - 1.0))
        tp_sub = p * (t_nodes ** (p - 1))

        s_nodes = 40.0 * (0.5 * (xi + 1.0)) ** 2
        ds_nodes = 40.0 * (0.5 * (xi + 1.0)) * wi
        exp_s = np.exp(-s_nodes)[None, :]

        c2 = gamma_2h1 * math.sin(math.pi * hurst) / math.pi
        theta_pow = float(theta) ** (-2.0 * hurst)
        half_ln3 = 0.5 * math.log(3.0)
        sin_pi_h = math.sin(math.pi * hurst)
        cos_pi_h = math.cos(math.pi * hurst)

        chunk_size = 512
        for start in range(0, large_idx.size, chunk_size):
            idx = large_idx[start : start + chunk_size]
            zl = z[idx][:, None]
            exp_minus_z = np.exp(-zl[:, 0])
            term_reg = tp_smooth * np.exp(-zl * u_nodes) - tp_sub * np.exp(-zl)
            pv1 = np.sum(w_nodes * (term_reg / denom), axis=1) + half_ln3 * exp_minus_z
            u_tail = 2.0 + s_nodes[None, :] / zl
            tail_val = (
                np.sum(
                    ds_nodes[None, :] * ((u_tail ** (1.0 - 2.0 * hurst)) / (1.0 - u_tail * u_tail)) * exp_s / zl,
                    axis=1,
                )
                * np.exp(-2.0 * zl[:, 0])
            )
            res = (0.5 * math.pi) * theta_pow * sin_pi_h * exp_minus_z
            out[idx] = (float(sigma) ** 2) * c2 * (res - cos_pi_h * theta_pow * (pv1 + tail_val))

    out[0] = var0
    return out


def simulate_fou(
    n: int,
    hurst: float,
    theta: float,
    rng: np.random.Generator,
    *,
    sigma: float = 1.0,
    dt: float = 1.0,
    burnin: int | None = None,
    method: str = "euler",
) -> np.ndarray:
    """Stationary fractional Ornstein-Uhlenbeck process sampled on an evenly spaced grid.

    ``method="euler"`` (or ``"discrete"``, default) runs the discrete AR(1)-filtered
    fGn scheme ``x_i = exp(-theta*dt) * x_{i-1} + epsilon_i`` with fGn innovations
    scaled by ``sigma * dt**H``, returning the zero-mean stationary post-burnin slice
    without artificial sample demeaning. ``method="exact_continuous"`` samples from the
    exact stationary continuous-time fOU Gaussian covariance (Cheridito, Kawaguchi &
    Maejima 2003) via Davies-Harte circulant embedding (Cholesky fallback).
    """
    _validate_gaussian_parameters(n, sigma)
    if not (0.0 < hurst < 1.0):
        raise ValueError("H must lie in (0, 1) for fOU")
    if theta <= 0.0:
        raise ValueError("theta must be positive for fOU")
    if dt <= 0.0:
        raise ValueError("dt must be positive for fOU")
    if method == "exact_continuous":
        g_ext = fou_continuous_autocovariance(n + 1, hurst, theta, sigma=sigma, dt=dt)
        sample = _davies_harte_from_autocovariance(g_ext, rng)
        if sample is not None:
            return sample
        lags = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
        cov = g_ext[:n][lags] + np.eye(n) * GAUSSIAN_COVARIANCE_JITTER
        return np.asarray(cholesky(cov) @ rng.standard_normal(n), dtype=float)
    if method not in {"euler", "discrete"}:
        raise ValueError("fOU method must be euler, discrete, or exact_continuous")
    if burnin is None:
        burnin = min(max(4 * n, 64), 4096)
    burn = max(0, int(burnin))

    total = n + burn
    innovations = simulate_fgn(total, hurst, rng, sigma=float(sigma) * (float(dt) ** hurst))
    rho = float(np.exp(-float(theta) * float(dt)))
    x = np.zeros(total, dtype=float)
    for i in range(1, total):
        x[i] = rho * x[i - 1] + innovations[i]
    return np.asarray(x[burn:], dtype=float)


def simulate_multitimescale(
    n: int,
    rng: np.random.Generator,
    *,
    n_components: int = 8,
    tau_min: float = 1.5,
    tau_max: float = 16.0,
    beta_target: float = 1.0,
    sigma: float = 1.0,
    burnin: int | None = None,
) -> np.ndarray:
    """Superposition of AR(1) processes with geometrically-spread timescales.

    Builds ``x_t = sum_i sqrt(w_i) * u_i,t`` where each ``u_i`` is a unit-variance
    AR(1) with decay ``rho_i = exp(-1/tau_i)`` driven by independent white noise,
    and the timescales ``tau_i`` are geometrically spaced over ``[tau_min, tau_max]``.
    Because the ``tau_i`` are geometrically spaced (constant density in ``log(tau)``,
    so ``d tau ~ tau d(log tau)``) and each unit-variance component has Lorentzian PSD
    ``S_i(w) ~ tau_i / (1 + (w * tau_i)^2)``, unnormalized weights ``tau_i**beta_target``
    approximate ``S(w) ~ w^(-(beta_target + 1))`` across ``[1/tau_max, 1/tau_min]``
    before plateauing at low frequencies.

    A *finite* sum of exponentially-decaying components has a summable
    autocovariance and a bounded, strictly positive spectral density at zero
    frequency -- it is genuinely short-memory (Hurst 0.5, no long-range
    dependence). Over finite samples, however, the spread of timescales mimics
    power-law scaling and can fool LRD estimators. This makes it a controlled null
    for true-vs-apparent-LRD discrimination.
    """
    if n < 2:
        raise ValueError("n must be at least 2 for multi_timescale")
    if n_components < 1:
        raise ValueError("n_components must be >= 1")
    if not (0.0 < tau_min <= tau_max):
        raise ValueError("require 0 < tau_min <= tau_max")

    if n_components == 1:
        taus = np.asarray([float(tau_min)])
    else:
        ratios = np.arange(n_components, dtype=float) / (n_components - 1)
        taus = float(tau_min) * (float(tau_max) / float(tau_min)) ** ratios
    rhos = np.exp(-1.0 / taus)
    weights = taus ** float(beta_target)
    weights = weights / float(np.sum(weights))

    if burnin is None:
        burnin = int(min(max(4.0 * float(tau_max), 64.0), 8192.0))
    burn = max(0, int(burnin))
    total = n + burn

    x = np.zeros(total, dtype=float)
    for rho, w in zip(rhos, weights, strict=True):
        # Unit-variance AR(1): innovation std = sqrt(1 - rho**2).
        innov = rng.standard_normal(total) * float(np.sqrt(1.0 - rho**2))
        comp = lfilter([1.0], [1.0, -float(rho)], innov)
        x += float(np.sqrt(w)) * comp

    out = x[burn:]
    out = out - float(np.mean(out))
    std = float(np.std(out))
    if std > 0.0:
        out = out / std
    scaled: np.ndarray = float(sigma) * out
    return scaled
